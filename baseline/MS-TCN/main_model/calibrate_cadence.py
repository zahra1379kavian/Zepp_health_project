"""Select fast-rep cadence tolerance on each frozen fit's paired validation exercise."""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import torch
from replay import RAW, WORK, fit_path, fit_ready, read
from baseline.mstcn.analyses.reference import WristModel
from baseline.rep_benchmark.protocol import clips, score


def calibrate(fold, assignments):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fits = []
    sessions = set()
    for item in assignments:
        target = item['exercise']
        path = fit_path(item)
        original = read(path / 'decoder.json')
        # Preserve the cadence selection used by the original frozen holdouts.
        model = WristModel(path, 'cpu', decoder_path=path / 'decoder.json', disable_gain=True)
        selection = original['selection_exercise']
        assert selection == item.get('validation_exercise', selection)
        manifest = read(path / 'data/manifest.json')
        split = manifest['split']
        people = {s['session']: s['subject'] for s in manifest['sessions']}
        subjects = {part: {people[s] for s in streams} for part, streams in split.items()}
        assert subjects['validation'].isdisjoint(subjects['train'] | subjects['test'])
        assert selection != target and set(original['sessions']) == set(split['validation'])
        streams = {(s['source_session'], s['side']) for s in manifest['sessions']
                   if s['session'] in split['validation']}
        sessions.update(s for s, _ in streams)
        fits.append((path, original, model, streams, {n: Counter() for n in (1, 2, 3)}))
    for session in sorted(sessions):
        for wrist, activity, t, x, y in clips(RAW / session):
            for path, original, model, streams, trials in fits:
                if activity != original['selection_exercise'] or (session, wrist) not in streams:
                    continue
                for tolerance, totals in trials.items():
                    model.config = replace(model.config, fast_rep_cadence_frames=tolerance)
                    _, _, metrics, _ = score(model.predict(t, x), y)
                    totals.update({k: int(metrics[k]) for k in ('TP', 'FN', 'FP', 'FP_rest', 'cnt_error')})
                    totals['clips'] += 1
    for path, original, _, _, trials in fits:
        assert all(values['TP'] + values['FN'] > 0 for values in trials.values())
        def rank(n):
            v = trials[n]
            return v['FN'] + v['FP'], v['cnt_error'], v['FP_rest'], n
        best = min(trials, key=rank)
        original['config']['fast_rep_cadence_frames'] = best
        original['cadence_validation'] = dict(
            selection_rule='Minimize FN + FP, then clip count error, rest FP, then tolerance.',
            trials=trials)
        out = path / 'cadence_decoder.json'
        pending = out.with_suffix('.json.pending')
        pending.write_text(json.dumps(original, indent=2) + '\n')
        pending.replace(out)
        print(f'Fold {fold} {path.name}: {best} frames on {original["selection_exercise"]} '
              f'({trials[best]["clips"]} validation clips)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available', action='store_true',
                        help='Calibrate finished fits across all exercises that lack a cadence decoder.')
    args = parser.parse_args()
    assignments = read(WORK / 'assignments.json')
    if args.available:
        finished = [r for r in assignments if fit_ready(fit_path(r))]
        fits = [r for r in finished if not (fit_path(r) / 'cadence_decoder.json').is_file()]
        print(f'{len(finished)}/{len(assignments)} fits finished. Calibrating {len(fits)} new fits.', flush=True)
    else:
        fits = [r for r in assignments if r['lane'] == 'existing']
        assert len(fits) == 30
    if not fits:
        return
    with ProcessPoolExecutor(max_workers=5, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(calibrate, fold, [r for r in fits if r['fold'] == fold])
                for fold in sorted({r['fold'] for r in fits})]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
