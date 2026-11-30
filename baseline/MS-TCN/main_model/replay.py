import time
import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import torch
from baseline.mstcn.analyses.reference import WristModel
from baseline.rep_benchmark.protocol import clips, clip_signature, rep, score, session_plan, utils

WORK = Path(__file__).parent
RUNS = Path('baseline/MS-TCN/experiment_runs')
PHASE = RUNS / 'feishu_wrist_rep_comparison/phase_sequence_model'
RAW = Path('strength_training/strength_training_data_clean')


def read(path):
    return json.loads(path.read_text())


def replay_fold(fold, fits, sessions, reference_signatures, fold_subjects, cadence=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    models, eligible_streams, rows = {}, {}, []
    for exercise, path in fits.items():
        data = read(path / 'data/manifest.json')
        people = {row['session']: row['subject'] for row in data['sessions']}
        streams = {row['session']: (row['source_session'], row['side']) for row in data['sessions']}
        for part, assignments in data['split'].items():
            assert {people[stream] for stream in assignments} == set(fold_subjects[part]), (fold, part, path)
        eligible_streams[exercise] = {streams[stream] for stream in data['split']['test']}
        decoder_path = path / ('cadence_decoder.json' if cadence else 'decoder.json')
        model = WristModel(path, 'cpu', decoder_path=decoder_path)
        if cadence:
            assert model.config.fast_rep_cadence_frames is not None and model.metadata['recover_fast_reps']
        assert model.motion_cycles, path
        assert (model.head, model.metadata['rep_inputs'], model.metadata['causal_similarity'],
                model.metadata['synthetic_reps'], model.metadata['start_rule']) == (
                    'complete', 'gravity', True, True, 'learned'), model.metadata
        models[exercise] = model
    for session in sessions:
        for wrist, exercise, t, x, y in clips(RAW / session):
            if exercise not in models or (session, wrist) not in eligible_streams[exercise]:
                continue
            signature = clip_signature(t, y)
            assert signature == reference_signatures[session, wrist, exercise], (session, wrist, exercise)
            model = models[exercise]
            gt, events, metrics, delays = score(model.predict(t, x), y)
            if cadence:
                matches, _, _ = rep.match_reps_greedy(gt, events)
                metrics.update(fast_rep_cadence_frames=model.config.fast_rep_cadence_frames,
                               decoder_sha256=model.metadata['decoder_sha256'],
                               subsecond_total=sum(r['end'] - r['start'] < utils.FS for r in gt),
                               subsecond_TP=sum(r['end'] - r['start'] < utils.FS for r, _ in matches))
            rows.append(dict(fold=fold, session=session, device=wrist, activity=exercise,
                             recover_fast_reps=models[exercise].metadata['recover_fast_reps'],
                             clip_sha256=signature, matched_delay_ms=delays, **metrics))
    print(f'Fold {fold}: {len(sessions)} test sessions, {len(rows)} exercise clips, {sum(r["total"] for r in rows)} labeled reps',
          flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--six-exercises', action='store_true', help='Replay the original 30 frozen fits.')
    args = parser.parse_args()
    manifest = read(PHASE / 'manifest.json')
    fold_subjects = {int(fold): splits for fold, splits in manifest['fold_subjects'].items()}
    plan, missing = session_plan(RAW, fold_subjects)
    assert sorted(missing) == sorted(manifest['missing_sessions'])
    assert len(plan) == len(manifest['sessions']) == 51
    holdouts = read(WORK / 'assignments.json')
    if args.six_exercises:
        holdouts = [r for r in holdouts if r['lane'] == 'existing']
    fits = {(r['fold'], r['exercise']): Path(r['report']).parent / r['exercise'] for r in holdouts}
    assert len(fits) == (30 if args.six_exercises else 70)
    exercises = {exercise for _, exercise in fits}
    from baseline.rep_benchmark.protocol import ACTIVITIES
    assert exercises <= set(ACTIVITIES) and len(fits) == 5 * len(exercises)
    last_complete = -1
    while True:
        complete = sum(
            (folder.parent / 'report.json').is_file() and
            all((folder / name).is_file() for name in (
                'model/best.pt', 'decoder.json', 'data/manifest.json', 'held_out_report.json', 'test/report.json'))
            for folder in fits.values()
        )
        if complete != last_complete:
            print(f'{complete}/{len(fits)} runs ready for the clip benchmark.', flush=True)
            last_complete = complete
        if complete == len(fits):
            break
        time.sleep(45)
    signatures = {}
    with (PHASE / 'intervals.jsonl').open() as stream:
        for line in stream:
            record = json.loads(line)
            if record['activity'] in exercises:
                signatures[record['session'], record['device'], record['activity']] = record['clip_sha256']
    rows = []
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [
            pool.submit(replay_fold, fold, {e: fits[fold, e] for e in exercises},
                        [item['session'] for item in plan if item['fold'] == fold and item['assignment'] == 'held_out'],
                        signatures, splits, args.six_exercises)
            for fold, splits in fold_subjects.items()
        ]
        for future in as_completed(futures):
            rows.extend(future.result())
    rows.sort(key=lambda row: (row['fold'], row['session'], row['device'], row['activity']))
    observed = {(r['session'], r['device'], r['activity']) for r in rows}
    held_out = {item['session'] for item in plan if item['assignment'] == 'held_out'}
    assert len(rows) == len(observed)
    assert observed == {clip for clip in signatures if clip[0] in held_out}, (
        len(observed), len(signatures), sorted({c for c in signatures if c[0] in held_out} - observed)[:8])
    for row in rows:
        assert row['total'] == row['TP'] + row['FN']
        assert row['FP'] == row['FP_rest'] + row['FP_activity']
        assert row['cnt_error'] == abs(row['total'] - row['pred'])
        assert len(row['matched_delay_ms']) == row['TP']
    output = WORK / 'six_exercise_kpis' if args.six_exercises else WORK
    output.mkdir(exist_ok=True)
    path = output / 'replayed_clips.json'
    pending = path.with_suffix('.json.pending')
    pending.write_text(json.dumps(rows, default=lambda value: value.item()))
    pending.replace(path)
    print(f'Verified all {len(rows)} matching clips from {len(held_out)} test sessions.', flush=True)


if __name__ == '__main__':
    main()
