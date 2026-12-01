"""Paired, five-fold pull-up holdout trial of short, high-speed training reps."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_quiet_reps import (
    DT_MS, LENGTH, WARMUP, Pool, WristModel, dense_loss, digest, features, mine, read, write_json,
)
from baseline.mstcn.constants import START_HISTORY
from baseline.rep_benchmark.protocol import RAW, clips, clip_signature, rep, score
from replay import PHASE, WORK

REPORT = WORK / 'six_exercise_kpis'
OUT = REPORT / 'short_fast_trial'
STEPS = 192
SEED = 23171
ARMS = ('control', 'oversampled')


def short_fast_windows(pool):
    """Require a complete qualifying rep inside the scored part of each window."""
    end_frames, lengths, speeds = [], [], []
    for stream in pool.data:
        ends = np.flatnonzero((stream['end'] == 1) & (stream['weight'] > 0))
        duration = START_HISTORY - stream['start_choice'][ends]
        usable = (duration > 0) & (duration <= START_HISTORY) & (ends >= duration)
        ends, duration = ends[usable], duration[usable]
        power = np.square(stream['x'][:, 3:6], dtype=np.float64).sum(axis=1)
        energy = np.r_[0., np.cumsum(np.where(stream['valid'], power, 0.))]
        speeds.append(np.sqrt((energy[ends] - energy[ends-duration]) / duration))
        end_frames.append(ends)
        lengths.append(duration)
    cutoff = float(np.quantile(np.concatenate(speeds), .75))
    eligible = []
    for ends, duration, speed in zip(end_frames, lengths, speeds):
        keep = (duration * DT_MS <= 1500) & (speed >= cutoff)
        eligible.append((ends[keep], (ends-duration)[keep]))
    selected = []
    for index, left in pool.positives:
        ends, starts = eligible[index]
        lo, hi = np.searchsorted(ends, [left+WARMUP, left+LENGTH])
        if np.any(starts[lo:hi] >= left+WARMUP):
            selected.append((index, left))
    if not selected:
        raise ValueError('No short, high-speed training windows')
    return selected, cutoff, sum(len(ends) for ends, starts in eligible)


def train(fold, parent, device, *, arms=ARMS, output=None, prepared=False):
    manifest = read(parent / 'data/manifest.json')
    if prepared:
        assert manifest['cross_validation']['fold'] == fold
    else:
        analysis = manifest['analysis']
        assert analysis['subject_fold'] == fold and analysis['held_out_exercise'] != analysis['selection_exercise']
    people = {r['session']:r['subject'] for r in manifest['sessions']}
    train_ids, val_ids, test_ids = [{people[s] for s in manifest['split'][part]}
                                    for part in ('train','validation','test')]
    assert train_ids.isdisjoint(val_ids | test_ids) and val_ids.isdisjoint(test_ids)
    base = WristModel(parent, device)
    pool = Pool(parent, manifest, prepared=prepared)
    focused, cutoff, eligible_reps = short_fast_windows(pool)
    negatives, screened = mine(pool, base, np.random.default_rng(SEED + fold), require_hits=not prepared)
    counts = np.array(manifest['train_class_counts'])
    weights = 1 / np.sqrt([counts[0], counts[1:].sum()])
    class_weights = torch.tensor(weights/weights.mean(), device=device, dtype=torch.float32)
    end_mass = sum(np.dot(z['end'], z['weight']) for z in pool.data)
    weight_mass = sum(z['weight'].sum(dtype=float) for z in pool.data)
    pos_weight = torch.tensor(np.clip((weight_mass-end_mass)/end_mass, 1, 100), device=device, dtype=torch.float32)
    recipe = dict(fold=fold, steps=STEPS, learning_rate=.0001, seed=SEED+fold,
                  train_only_gyro_rms_q75_rad_s=cutoff, max_duration_ms=1500,
                  eligible_reps=eligible_reps, focused_windows=len(focused),
                  positive_windows=len(pool.positives), rest_windows=len(pool.rest),
                  mined_rest_windows=len(negatives), screened_rest_windows=screened,
                  train_subjects=sorted(train_ids), parent_sha256=base.metadata['checkpoint_sha256'],
                  parent_decoder_sha256=base.metadata['decoder_sha256'])
    fold_out = output if output is not None else OUT / f'fold_{fold}'
    fold_out.mkdir(parents=True, exist_ok=True)
    write_json(fold_out/'recipe.json', recipe)
    print(f'Fold {fold}: {eligible_reps} eligible training reps, {len(focused)} windows, cutoff {cutoff:.2f} rad/s', flush=True)
    for arm in arms:
        torch.manual_seed(SEED + fold)
        rng = np.random.default_rng(SEED + fold)
        model = copy.deepcopy(base.model).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['learning_rate'], weight_decay=1e-4)
        extra_pool = focused if arm == 'oversampled' else pool.positives
        for step in range(STEPS):
            # Identical random draws in both arms, including the ordinary positives and negatives.
            draws = rng.random(8)
            hard = pool.reviewed if pool.reviewed and step % 16 == 0 else (negatives or pool.rest)
            pools = [pool.positives]*3 + [extra_pool]*3 + [pool.rest, hard]
            keys = [options[int(draw*len(options))] for draw, options in zip(draws, pools)]
            x = torch.from_numpy(np.stack([features(pool.raw(key),base) for key in keys])).to(device)
            y, end, valid, covered, choice, weight = [
                torch.from_numpy(np.stack(v)).to(device) for v in zip(*(pool.labels(key) for key in keys))]
            loss = dense_loss(model(x), y, end, valid, covered, class_weights, pos_weight,
                              start_choice=choice, rep_weights=weight)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        target = fold_out/arm
        (target/'model').mkdir(exist_ok=True, parents=True)
        if not (target/'data').exists():
            (target/'data').symlink_to((parent/'data').resolve())
        ckpt = torch.load(parent/'model/best.pt', map_location='cpu', weights_only=True)
        ckpt.update(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    short_fast_finetuning={**recipe, 'arm':arm})
        torch.save(ckpt, target/'model/best.pt')
        decoder = read(parent/'cadence_decoder.json')
        decoder.update(parent_decoder_sha256=base.metadata['decoder_sha256'],
                       checkpoint_sha256=digest(target/'model/best.pt'))
        write_json(target/'cadence_decoder.json', decoder)
        print(f'Fold {fold} completed {arm}', flush=True)


def evaluate(fold, parent, snapshot):
    models = {'published':WristModel(parent, 'cpu')}
    models.update({arm:WristModel(OUT/f'fold_{fold}'/arm, 'cpu') for arm in ARMS})
    expected = {(r['session'], r['device']):r for r in read(snapshot)
                if r['fold']==fold and r['activity']=='pull-up'}
    manifest = read(PHASE/'manifest.json')
    extra = {r['session'] for r in manifest['sessions'] if r['fold']==fold and r['assignment']=='previously_unused'}
    extra_clips = {}
    with (PHASE/'intervals.jsonl').open() as stream:
        import json
        for line in stream:
            r = json.loads(line)
            if r['session'] in extra and r['activity']=='pull-up':
                extra_clips[r['session'],r['device']] = r['clip_sha256']
    subjects = {r['subject'] for r in read(parent/'data/manifest.json')['sessions']}
    assert all(r['subject'] not in subjects for r in manifest['sessions'] if r['session'] in extra)
    rows = []
    for session in sorted({s for s,_ in expected} | extra):
        for wrist, activity, t, x, y in clips(RAW/session):
            if activity != 'pull-up' or (session not in extra and (session,wrist) not in expected):
                continue
            original = expected.pop((session,wrist), None)
            signature = clip_signature(t,y)
            if original is None:
                assert extra_clips.pop((session,wrist)) == signature
            for arm, model in models.items():
                gt, pred, metrics, delays = score(model.predict(t,x),y)
                pairs,_,_ = rep.match_reps_greedy(gt,pred)
                for prefix, max_frames in [('subsecond', 999//DT_MS), ('short', 1500//DT_MS)]:
                    metrics[prefix+'_total'] = sum(g['end']-g['start'] <= max_frames for g in gt)
                    metrics[prefix+'_TP'] = sum(g['end']-g['start'] <= max_frames for g,_ in pairs)
                metrics = {k:v.item() if isinstance(v, np.generic) else v for k,v in metrics.items()}
                if original:
                    assert signature==original['clip_sha256'] and original['total']==metrics['total']
                    if arm=='published':
                        assert all(metrics[k]==original[k] for k in ('TP','FN','FP','FP_rest','FP_activity','cnt_error','subsecond_TP'))
                        assert delays==original['matched_delay_ms'] and model.metadata['decoder_sha256']==original['decoder_sha256']
                rows.append(dict(fold=fold, session=session, device=wrist, activity=activity,
                                 cohort='figure' if original else 'supplemental', arm=arm,
                                 clip_sha256=signature, matched_delay_ms=delays, **metrics,
                                 fast_rep_cadence_frames=model.config.fast_rep_cadence_frames,
                                 checkpoint_sha256=model.metadata['checkpoint_sha256'],
                                 decoder_sha256=model.metadata['decoder_sha256'],
                                 amplify_weak_motion=model.amplify, recover_fast_reps=model.metadata['recover_fast_reps']))
    assert not expected and not extra_clips and rows
    write_json(OUT/f'fold_{fold}'/'clips.json', rows)
    print(f'Fold {fold} pull-up TP, FP: ' + str({arm:tuple(sum(r[k] for r in rows if r['arm']==arm and r['cohort']=='figure')
          for k in ('TP','FP')) for arm in models}), flush=True)


def summarize():
    rows = pd.DataFrame(r for fold in range(1,6) for r in read(OUT/f'fold_{fold}'/'clips.json'))
    counts = ['total','TP','FN','FP','FP_rest','FP_activity','cnt_error','short_total','short_TP']
    keys = ['cohort','fold','session','device','clip_sha256','total','short_total']
    assert not rows.duplicated(keys+['arm']).any()
    assert (rows.groupby(keys).arm.nunique()==rows.arm.nunique()).all()
    assert (rows.total==rows.TP+rows.FN).all() and (rows.cnt_error==(rows.FN-rows.FP).abs()).all()
    for by, name in [(['cohort','arm'],'summary'), (['cohort','fold','arm'],'per_fold')]:
        result = rows.groupby(by)[counts].sum()
        for key in ('TP','FN','FP','FP_rest','FP_activity','cnt_error'):
            result[key+'_pct'] = 100*result[key]/result.total
        result['short_TP_pct'] = 100*result.short_TP/result.short_total
        result.to_csv(OUT/(name+'.csv'),float_format='%.6f')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', type=int, nargs='+', default=range(1,6), choices=range(1,6))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    archived = OUT/'published/replayed_clips_available.json'
    parser.add_argument('--snapshot', type=Path, default=archived if archived.exists() else REPORT/'replayed_clips_available.json')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.summary_only:
        for fold in args.folds:
            parent = WORK/'holdouts'/f'fold_{fold}'/'pull-up'/'pull-up'
            if not args.evaluate_only:
                train(fold, parent, args.device)
            evaluate(fold, parent, args.snapshot)
    if args.summary_only or set(args.folds)==set(range(1,6)):
        summarize()
