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
OVERSAMPLED = WORK / 'oversampled_holdouts'
RUNS = Path('baseline/MS-TCN/experiment_runs')
PHASE = RUNS / 'feishu_wrist_rep_comparison/phase_sequence_model'
RAW = Path('strength_training/strength_training_data_clean')


def read(path):
    return json.loads(path.read_text())


def fit_path(assignment):
    return Path(assignment['report']).parent / assignment['exercise']


def oversampled_path(assignment):
    return OVERSAMPLED / f"fold_{assignment['fold']}" / assignment['exercise']


def fit_ready(folder):
    return (folder.parent / 'report.json').is_file() and all(
        (folder / name).is_file() for name in (
            'model/best.pt', 'decoder.json', 'data/manifest.json', 'held_out_report.json', 'test/report.json'))


def fine_tuned_ready(folder):
    return all((folder / name).is_file() for name in ('model/best.pt', 'cadence_decoder.json', 'data/manifest.json'))


def replay_fold(fold, fits, sessions, reference_signatures, fold_subjects, cadence=False, disable_gain=False):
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
        model = WristModel(path, 'cpu', decoder_path=decoder_path, disable_gain=disable_gain)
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
                             short_fast_oversampling=model.metadata['short_fast_oversampling'],
                             checkpoint_sha256=model.metadata['checkpoint_sha256'],
                             amplify_weak_motion=model.amplify,
                             recover_fast_reps=models[exercise].metadata['recover_fast_reps'],
                             clip_sha256=signature, matched_delay_ms=delays, **metrics))
    print(f'Fold {fold}: {len(sessions)} test sessions, {len(rows)} exercise clips, {sum(r["total"] for r in rows)} labeled reps',
          flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--six-exercises', action='store_true', help='Replay the original 30 frozen fits.')
    mode.add_argument('--available', action='store_true',
                      help='Replay finished, cadence-calibrated fits without waiting for all 70.')
    mode.add_argument('--snapshot', type=Path, help='Replay the exact clips and cadence decoders in a saved clip JSON.')
    parser.add_argument('--unamplified', action='store_true', help='Reproduce an unamplified snapshot as a control.')
    parser.add_argument('--parent', action='store_true',
                        help='With --available, score pre-fine-tuning checkpoints as a matched control.')
    args = parser.parse_args()
    if args.unamplified and not args.snapshot:
        parser.error('--unamplified requires the original --snapshot')
    if args.parent and not args.available:
        parser.error('--parent requires --available')
    snapshot = read(args.snapshot) if args.snapshot else None
    oversampled = not (args.six_exercises or args.parent)
    if snapshot is not None:
        variants = {r.get('short_fast_oversampling', False) for r in snapshot}
        if len(variants) != 1 or any(r.get('relax_start_on_cadence') for r in snapshot):
            parser.error('Snapshot requires a different model or decoder than the supported variants.')
        oversampled = variants.pop()
    locate = oversampled_path if oversampled else fit_path
    ready = fine_tuned_ready if oversampled else fit_ready
    available = args.available or args.snapshot is not None
    manifest = read(PHASE / 'manifest.json')
    fold_subjects = {int(fold): splits for fold, splits in manifest['fold_subjects'].items()}
    plan, missing = session_plan(RAW, fold_subjects)
    assert sorted(missing) == sorted(manifest['missing_sessions'])
    assert len(plan) == len(manifest['sessions']) == 51
    holdouts = read(WORK / 'assignments.json')
    if args.six_exercises:
        holdouts = [r for r in holdouts if r['lane'] == 'existing']
    fits = {(r['fold'], r['exercise']): locate(r) for r in holdouts}
    assert len(fits) == (30 if args.six_exercises else 70)
    exercises = {exercise for _, exercise in fits}
    from baseline.rep_benchmark.protocol import ACTIVITIES
    assert exercises <= set(ACTIVITIES) and len(fits) == 5 * len(exercises)
    if args.snapshot:
        keys = {(r['fold'], r['activity']) for r in snapshot}
        fits = {key: fits[key] for key in keys}
        print(f'Replaying {len(fits)} frozen fits and checking {len(snapshot)} clip signatures.', flush=True)
    elif args.available:
        finished = {key: path for key, path in fits.items() if ready(path)}
        fits = {key: path for key, path in finished.items() if (path / 'cadence_decoder.json').is_file()}
        print(f'{len(fits)}/{len(holdouts)} finished and calibrated fits ({len(finished)} finished).', flush=True)
        if not fits:
            parser.error('No finished fits for this model. Check calibration and fine-tuning.')
    else:
        last_complete = -1
        while True:
            complete = sum(ready(folder) for folder in fits.values())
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
            pool.submit(replay_fold, fold, {e: path for (i, e), path in fits.items() if i == fold},
                        [item['session'] for item in plan if item['fold'] == fold and item['assignment'] == 'held_out'],
                        signatures, splits, oversampled or args.six_exercises or available, args.unamplified)
            for fold, splits in fold_subjects.items()
        ]
        for future in as_completed(futures):
            rows.extend(future.result())
    rows.sort(key=lambda row: (row['fold'], row['session'], row['device'], row['activity']))
    observed = {(r['session'], r['device'], r['activity']) for r in rows}
    held_out = {item['session']: item['fold'] for item in plan if item['assignment'] == 'held_out'}
    expected = {clip for clip in signatures if (held_out.get(clip[0]), clip[2]) in fits}
    assert len(rows) == len(observed)
    assert observed == expected, (len(observed), len(expected), sorted(expected - observed)[:8])
    assert {(row['fold'], row['activity']) for row in rows} == set(fits)
    assert all(row['short_fast_oversampling'] == oversampled for row in rows)
    if snapshot is not None:
        fields = ['fold', 'session', 'device', 'activity', 'clip_sha256', 'decoder_sha256', 'total']
        if oversampled:
            fields.append('checkpoint_sha256')
        if args.unamplified or oversampled:
            fields += ['TP', 'FN', 'FP', 'FP_rest', 'FP_activity', 'cnt_error', 'matched_delay_ms']
        def signature(row):
            return tuple(row[key] for key in fields)
        if sorted(map(signature, rows)) != sorted(map(signature, snapshot)):
            raise ValueError('Replay differs from the supplied snapshot on ' + ', '.join(fields))
    for row in rows:
        assert row['total'] == row['TP'] + row['FN']
        assert row['FP'] == row['FP_rest'] + row['FP_activity']
        assert row['cnt_error'] == abs(row['total'] - row['pred'])
        assert len(row['matched_delay_ms']) == row['TP']
    output = WORK / 'six_exercise_kpis' if args.six_exercises or available else WORK
    if args.unamplified:
        output = output / 'unamplified'
    elif available and not oversampled:
        output = output / 'before_oversampling'
    output.mkdir(parents=True, exist_ok=True)
    path = output / ('replayed_clips_available.json' if available else 'replayed_clips.json')
    if args.snapshot and path.resolve() == args.snapshot.resolve():
        if not (args.unamplified or oversampled):
            parser.error('The gain replay needs a separate path from the original snapshot.')
        print(f'Reproduced all {len(rows)} original clip scores and matched delays.', flush=True)
        return
    pending = path.with_suffix('.json.pending')
    pending.write_text(json.dumps(rows, default=lambda value: value.item()))
    pending.replace(path)
    print(f'Verified all {len(rows)} matching clips from {len({r["session"] for r in rows})} test sessions.', flush=True)


if __name__ == '__main__':
    main()
