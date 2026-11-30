"""Replay the leg-raise holdouts and test wrist-only weak-motion recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from baseline.mstcn.analyses.reference import WristModel
from baseline.mstcn.constants import DT_MS
from baseline.mstcn.data import runs
from baseline.mstcn.decode import confirmed_end_peaks, decode_sequence
from baseline.mstcn.motion_cycles import _admitted_start, _waveform
from baseline.mstcn.orientation import RETENTION
from baseline.mstcn.runner import probabilities
from baseline.rep_benchmark.protocol import Prediction, clip_signature, clips, rep, score
from replay import PHASE, RAW, WORK, fit_path, read


FOLDS = (1, 3, 4)
COUNTS = ('total', 'TP', 'FN', 'FP', 'FP_rest', 'FP_activity', 'cnt_error')


def amplify(raw):
    """Increase small signals by up to 4x using a trailing 2 s gyro RMS."""
    gravity, _ = lfilter([1 - RETENTION], [1, -RETENTION], raw[:, :3], axis=0,
                         zi=RETENTION * raw[:1, :3].astype(float))
    speed_sq = np.square(raw[:, 3:6]).sum(axis=1)
    prefix = np.r_[0., np.cumsum(speed_sq, dtype=float)]
    end = np.arange(1, len(raw) + 1)
    start = np.maximum(0, end - 50)
    rms = np.sqrt((prefix[end] - prefix[start]) / (end - start))
    gain = np.clip(.5 / np.maximum(.001, rms), 1, 4)[:, None]
    scaled = raw.copy()
    scaled[:, :3] = gravity + gain * (raw[:, :3] - gravity)
    scaled[:, 3:6] *= gain
    return scaled


def repeated_candidates(raw, amplified):
    """Require a similar preceding amplified candidate before adding a weak rep."""
    smooth = lfilter(np.ones(3) / 3, [1], raw[:, :6], axis=0)
    previous = None
    for event in amplified:
        start, end = (event[field] // DT_MS for field in ('start_ms', 'end_ms'))
        duration = end - start
        shape, energy, _ = _waveform(smooth, start, end)
        if previous is not None:
            last_end, last_duration, last_shape, last_energy = previous
            ratio = energy / np.maximum(last_energy, 1e-8)
            if (0 <= start - last_end <= 10 and .65 <= duration / last_duration <= 1.55
                    and np.all((ratio >= .5) & (ratio <= 2))
                    and (shape * last_shape).sum(axis=(0, 2)).mean() >= .70
                    and np.square(raw[start:end, 3:6]).sum(axis=1).mean() < .5 ** 2):
                yield event
        previous = end, duration, shape, energy


def periodic_candidates(raw, amplified):
    """Check for three similar cycles ending at a weak-motion candidate."""
    smooth = lfilter(np.ones(3) / 3, [1], raw[:, :6], axis=0).reshape(-1, 2, 3)
    phase = np.linspace(0, 1, 24, endpoint=False)
    for event in amplified:
        start, end = (event[field] // DT_MS for field in ('start_ms', 'end_ms'))
        if np.square(raw[start:end, 3:6]).sum(axis=1).mean() >= .5 ** 2:
            continue
        duration = end - start
        periods = np.arange(max(16, int(np.ceil(.65 * duration))),
                            min(100, end // 3, int(2 * duration)) + 1)
        if not len(periods):
            continue
        # Compare signed, time-normalized waveforms over the trailing three cycles.
        offsets = np.rint(periods[:, None, None] * (np.arange(3)[:, None] + phase)).astype(int)
        waves = smooth[end - offsets]
        centered = waves - waves.mean(axis=2, keepdims=True)
        energy = np.sqrt(np.square(centered).sum(axis=(2, 4)))
        unit = centered / np.maximum(energy, 1e-8)[:, :, None, :, None]
        similarity = (unit[:, 1:] * unit[:, :-1]).sum(axis=(2, 4)).mean(axis=2)
        balance = energy.min(axis=1) / np.maximum(energy.max(axis=1), 1e-8)
        if np.any((similarity.min(axis=1) >= .6) & (balance.min(axis=1) >= 1/3)):
            yield event


def merge_events(baseline, extra):
    ordered = sorted([*baseline, *extra], key=lambda r: r['reported_at_ms'])
    last_end = None
    for event in ordered:
        start = _admitted_start(event['start_ms'], event['end_ms'], last_end)
        if start is not None:
            yield dict(event, start_ms=start)
            last_end = event['end_ms']


def replay_clip(model, t, x, controls=True):
    names = ['baseline', 'amplified', 'repeated', 'periodic']
    if controls:
        names.append('relaxed')
    events = {name: [] for name in names}
    peaks = []
    cuts = np.r_[0, np.flatnonzero(np.diff(t) != DT_MS) + 1, len(t)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        raw = x[a:b]
        valid = np.ones(len(raw), dtype=bool)
        config = model.config
        local_t = np.arange(len(raw)) * DT_MS

        def decode(p, q, cfg):
            return decode_sequence(local_t, p, q, valid, cfg, wrist_sensors=raw)['repetitions']

        p, q = probabilities(model.model, raw[:, model.columns], valid, model.norm)
        local = {'baseline': decode(p, q, config)}
        if controls:
            idx = confirmed_end_peaks(q[:, 0], config)
            peaks.extend((a + i, 1 - q[i, 3]) for i in idx)
            relaxed = replace(config, start_threshold=config.start_threshold / 2,
                              end_threshold=config.end_threshold / 2, release_threshold=.10)
            local['relaxed'] = decode(p, q, relaxed)
        p, q = probabilities(model.model, amplify(raw)[:, model.columns], valid, model.norm)
        local['amplified'] = decode(p, q, config)
        local['repeated'] = merge_events(local['baseline'], repeated_candidates(raw, local['amplified']))
        local['periodic'] = merge_events(local['baseline'], periodic_candidates(raw, local['amplified']))
        for name, predictions in local.items():
            for event in predictions:
                events[name].append({key: int(a + event[field] // DT_MS) for key, field in
                                     [('start', 'start_ms'), ('end', 'end_ms'),
                                      ('reported_at', 'reported_at_ms')]})
    return events, np.asarray(peaks).reshape(-1, 2)


def rest_check(model, fold, streams):
    """Score covered rest in six random one-minute windows per held-out stream."""
    rng = np.random.default_rng(566 + fold)
    rows = []
    for stream in sorted(streams):
        folder = WORK.parent / 'prepared_datasets' / 'separate_wrist_streams' / stream
        t, x, valid, cover, labels = (np.load(folder / f'{k}.npy', mmap_mode='r')
                                      for k in ('t', 'x', 'valid', 'coverage', 'y'))
        blocks = [(a, left) for a, b in runs(valid) for left in range(a, b - 1499, 1500)]
        for index in sorted(rng.choice(len(blocks), min(6, len(blocks)), replace=False)):
            a, left = blocks[index]
            a, b = max(a, left - 400), left + 1500
            rest = cover[a:b] & (labels[a:b] == 0)
            rest[:left-a] = False
            events, _ = replay_clip(model, t[a:b], x[a:b], controls=False)
            rows.append(dict(fold=fold, stream=stream, first_frame=left, rest_frames=int(rest.sum()),
                             **{name: sum(bool(rest[(e['start'] + e['end']) // 2]) for e in predictions)
                                for name, predictions in events.items()}))
    return rows


def inspect_reps(x, gt, events, peaks):
    matched = {}
    for name, predictions in events.items():
        pairs, _, _ = rep.match_reps_greedy(gt, sorted(predictions, key=lambda e: e['start']))
        matched[name] = {r['start']: (p['reported_at'] - r['end']) * DT_MS for r, p in pairs}
    for g in gt:
        start, end = g['start'], g['end']
        window = x[start:end]
        near_end = peaks[np.abs(peaks[:, 0] - end) <= 10, 1]
        yield dict(start=start, end=end, matched=start in matched['baseline'],
                   amplified_match=start in matched['amplified'], periodic_match=start in matched['periodic'],
                   baseline_delay_ms=matched['baseline'].get(start), periodic_delay_ms=matched['periodic'].get(start),
                   overlaps_prediction=any(rep.overlap(g, p) > 0 for p in events['baseline']),
                   gyro_rms=np.sqrt(np.square(window[:, 3:6]).sum(axis=1).mean()),
                   acc_rms=np.sqrt(window[:, :3].var(axis=0).sum()),
                   end_peak_400ms=bool(len(near_end)),
                   best_valid_start_near_end=near_end.max() if len(near_end) else np.nan)


def run_fold(fold, expected, unused):
    path = WORK / 'holdouts' / f'fold_{fold}' / 'leg_raise' / 'leg_raise'
    model = WristModel(path, 'cpu', decoder_path=path / 'cadence_decoder.json')
    assert model.lag == 0 and model.motion_cycles and not model.model.config.acausal
    manifest = read(path / 'data/manifest.json')
    assert manifest['analysis']['selection_exercise'] == 'rowing'
    assert manifest['analysis']['held_out_exercise'] == 'leg_raise'
    split = manifest['split']
    people = {s['session']: s['subject'] for s in manifest['sessions']}
    train_people, val_people, test_people = ({people[s] for s in split[part]}
                                             for part in ('train', 'validation', 'test'))
    assert train_people.isdisjoint(val_people | test_people) and val_people.isdisjoint(test_people)
    streams = {s['session']: (s['source_session'], s['side']) for s in manifest['sessions']}
    validation = {streams[s] for s in split['validation']}
    test = {streams[s] for s in split['test']}
    assert validation.isdisjoint(test) and set(expected) <= test
    subjects = {s['subject'] for s in manifest['sessions']}
    assert all(s['subject'] not in subjects for s in unused)
    extra_sessions = {s['session'] for s in unused if s['clips']}
    metrics_rows, rep_rows, supplemental = [], [], []
    observed = set()
    for session in sorted({s for s, _ in (validation | set(expected))} | extra_sessions):
        for wrist, activity, t, x, y in clips(RAW / session):
            key = session, wrist
            target = activity == 'leg_raise' and key in expected
            extra = activity == 'leg_raise' and session in extra_sessions
            if not (target or extra or (activity == 'rowing' and key in validation)):
                continue
            info = dict(fold=fold, session=session, wrist=wrist, activity=activity,
                        clip_sha256=clip_signature(t, y))
            events, peaks = replay_clip(model, t, x)
            for name, predictions in events.items():
                gt, _, counts, _ = score(Prediction(predictions), y)
                output = supplemental if extra else metrics_rows
                output.append(dict(**info, arm=name, **{k: counts[k] for k in COUNTS}))
                if target and name == 'baseline':
                    row = expected[key]
                    assert (row['clip_sha256'], row['decoder_sha256']) == (
                        info['clip_sha256'], model.metadata['decoder_sha256'])
                    assert all(row[k] == counts[k] for k in COUNTS)
                    observed.add(key)
                    rep_rows.extend(dict(**info, **r) for r in inspect_reps(x, gt, events, peaks))
    assert observed == set(expected)
    return metrics_rows, rep_rows, rest_check(model, fold, split['test']), supplemental


def check_other_exercises(fold, rows, assignments):
    torch.set_num_threads(1)
    models = {}
    for item in assignments:
        if item['fold'] == fold and any(r['activity'] == item['exercise'] for r in rows):
            path = fit_path(item)
            models[item['exercise']] = WristModel(path, 'cpu', decoder_path=path / 'cadence_decoder.json')
    expected = {(r['session'], r['device'], r['activity']): r for r in rows}
    result = []
    for session in sorted({r['session'] for r in rows}):
        for wrist, activity, t, x, y in clips(RAW / session):
            row = expected.pop((session, wrist, activity), None)
            if row is None:
                continue
            model = models[activity]
            assert row['clip_sha256'] == clip_signature(t, y)
            assert row['decoder_sha256'] == model.metadata['decoder_sha256']
            events, _ = replay_clip(model, t, x, controls=False)
            for name, predictions in events.items():
                _, _, counts, _ = score(Prediction(predictions), y)
                if name == 'baseline':
                    assert all(row[k] == counts[k] for k in COUNTS)
                result.append(dict(fold=fold, session=session, wrist=wrist, activity=activity,
                                   clip_sha256=row['clip_sha256'], arm=name, **{k: counts[k] for k in COUNTS}))
    assert not expected
    print(f'Checked {len(rows)} other-exercise clips in fold {fold}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 6), default=FOLDS,
                        help='Participant folds for the leg-raise diagnostic (default 1, 3, 4).')
    parser.add_argument('--other-exercises', action='store_true',
                        help='Check all other rows in the saved KPI snapshot.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    published = read(WORK / 'six_exercise_kpis' / 'replayed_clips_available.json')
    args.output.mkdir(exist_ok=True, parents=True)
    if args.other_exercises:
        assignments = read(WORK / 'assignments.json')
        with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn')) as pool:
            futures = [pool.submit(check_other_exercises, fold, [r for r in published
                                   if r['activity'] != 'leg_raise' and r['fold'] == fold], assignments)
                       for fold in range(1, 6)]
            rows = [row for future in futures for row in future.result()]
        pd.DataFrame(rows).to_csv(args.output / 'other_exercises.csv', index=False)
        return
    sessions = read(PHASE / 'manifest.json')['sessions']
    metrics, reps, rest, supplemental = [], [], [], []
    for fold in dict.fromkeys(args.folds):
        expected = {(r['session'], r['device']): r for r in published
                    if r['activity'] == 'leg_raise' and r['fold'] == fold}
        if not expected:
            parser.error(f'No scored leg-raise clips for fold {fold} in the saved KPI replay.')
        unused = [s for s in sessions if s['fold'] == fold and s['assignment'] == 'previously_unused']
        rows, detail, negatives, extra = run_fold(fold, expected, unused)
        metrics.extend(rows)
        reps.extend(detail)
        rest.extend(negatives)
        supplemental.extend(extra)
        print(f'Verified fold {fold} on {len(expected)} leg-raise clips', flush=True)
    pd.DataFrame(metrics).to_csv(args.output / 'clip_trials.csv', index=False)
    pd.DataFrame(reps).to_csv(args.output / 'reps.csv', index=False)
    pd.DataFrame(rest).to_csv(args.output / 'sampled_rest.csv', index=False)
    pd.DataFrame(supplemental).to_csv(args.output / 'supplemental.csv', index=False)


if __name__ == '__main__':
    main()
