"""Score the same exercise-blind model on all fourteen exercises within a participant fold."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from train_quiet_reps import ARMS, BASE, OUT, DT_MS, WristModel, amplify, parent_fit, read, runs
from leg_raise_trial import COUNTS
from replay import PHASE, RAW, clips, clip_signature, rep, score
from baseline.mstcn.decode import decode_sequence
from baseline.mstcn.runner import probabilities
from baseline.rep_benchmark.protocol import Prediction


def predict(model, t, x):
    """Both input conditions use physical recovery on the original sensor stream."""
    events = {name: [] for name in ('raw','gain4')}
    cuts=np.r_[0,np.flatnonzero(np.diff(t)!=DT_MS)+1,len(t)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        raw=x[a:b]
        valid=np.ones(len(raw),bool)
        for name,sensor in [('raw',raw),('gain4',amplify(raw))]:
            p,q=probabilities(model.model,sensor[:,model.columns],valid,model.norm,model.device)
            decoded=decode_sequence(np.arange(len(raw))*DT_MS,p,q,valid,model.config,wrist_sensors=raw)
            events[name].extend({key:int(a+r[field]//DT_MS) for key,field in
                                 [('start','start_ms'),('end','end_ms'),('reported_at','reported_at_ms')]}
                                for r in decoded['repetitions'])
    return events


def sampled_rest(fold, models, streams):
    rng=np.random.default_rng(566+fold)
    rows=[]
    for stream in sorted(streams):
        source=BASE/stream
        t,x,valid,coverage,y=(np.load(source/f'{k}.npy',mmap_mode='r') for k in ('t','x','valid','coverage','y'))
        windows=[(a,left) for a,b in runs(valid) for left in range(a,b-1499,1500)]
        for i in sorted(rng.choice(len(windows),min(6,len(windows)),replace=False)):
            a,left=windows[i]
            a,b=max(a,left-400),left+1500
            rest=coverage[a:b] & (y[a:b]==0)
            rest[:left-a]=False
            for arm,model in models.items():
                for inputs,events in predict(model,t[a:b],x[a:b]).items():
                    count=sum(bool(rest[(e['start']+e['end'])//2]) for e in events)
                    rows.append(dict(fold=fold,stream=stream,first_frame=left,arm=arm,inputs=inputs,
                                     rest_frames=int(rest.sum()),FP=count))
    return rows


def run(fold):
    torch.set_num_threads(1)
    directory=OUT/f'fold_{fold}'
    parent=parent_fit(fold)
    models={arm:WristModel(directory/arm,'cpu') for arm in ARMS}
    models['parent']=WristModel(parent,'cpu',decoder_path=directory/'frozen_decoder.json')
    for model in models.values():
        assert model.config == models['parent'].config and model.motion_cycles and model.lag==0
        assert not model.model.config.acausal
    data=read(parent/'data/manifest.json')
    streams={(s['source_session'],s['side']) for s in data['sessions'] if s['session'] in data['split']['test']}
    expected={}
    with (PHASE/'intervals.jsonl').open() as handle:
        for line in handle:
            r=json.loads(line)
            if r['fold']==fold and (r['session'],r['device']) in streams:
                expected[r['session'],r['device'],r['activity']]=r['clip_sha256']
    rows, matched_delays=[],[]
    for session in sorted({s for s,_ in streams}):
        for wrist,exercise,t,x,y in clips(RAW/session):
            if (session,wrist) not in streams:
                continue
            sig=clip_signature(t,y)
            assert expected.pop((session,wrist,exercise))==sig
            for arm,model in models.items():
                for inputs,events in predict(model,t,x).items():
                    gt,pred,counts,delay=score(Prediction(events),y)
                    pairs,_,_=rep.match_reps_greedy(gt,pred)
                    matched={r['start'] for r,_ in pairs}
                    first={r['start'] for i,r in enumerate(gt) if i==0 or r['start']-gt[i-1]['end']>250}
                    last={r['start'] for i,r in enumerate(gt) if i+1==len(gt) or gt[i+1]['start']-r['end']>250}
                    info=dict(fold=fold,session=session,wrist=wrist,exercise=exercise,arm=arm,inputs=inputs)
                    rows.append(dict(**info,clip_sha256=sig,first_total=len(first),first_tp=len(first&matched),
                                     last_total=len(last),last_tp=len(last&matched),**{k:counts[k] for k in COUNTS}))
                    if exercise=='leg_raise':
                        matched_delays.extend(dict(**info,delay_ms=ms) for ms in delay)
    assert not expected and rows
    pd.DataFrame(rows).to_csv(directory/'clips.csv',index=False)
    pd.DataFrame(matched_delays).to_csv(directory/'leg_raise_delays.csv',index=False)
    pd.DataFrame(sampled_rest(fold,models,data['split']['test'])).to_csv(directory/'rest.csv',index=False)
    print(f'Fold {fold} scored {len(rows)//6} clips and sampled rest.',flush=True)


def summarize():
    frames=pd.concat([pd.read_csv(OUT/f'fold_{fold}/clips.csv') for fold in range(1,6)],ignore_index=True)
    assert not frames.duplicated(['session','wrist','exercise','arm','inputs']).any()
    totals=frames.groupby(['arm','inputs'])[list(COUNTS)].sum()
    assert totals.total.nunique()==1 and (frames.TP+frames.FN==frames.total).all()
    assert (frames.FP==frames.FP_rest+frames.FP_activity).all() and (frames.cnt_error==(frames.FP-frames.FN).abs()).all()
    for group,df in [('per_exercise',frames),('pooled',frames.assign(exercise='all')),
                     ('other_13',frames[frames.exercise!='leg_raise'].assign(exercise='other_13')),
                     ('per_fold',frames[frames.exercise=='leg_raise'])]:
        by=['exercise','arm','inputs'] if group!='per_fold' else ['fold','arm','inputs']
        counts=df.groupby(by)[[*COUNTS,'first_total','first_tp','last_total','last_tp']].sum()
        for col,key in [('recall_pct','TP'),('fp_pct','FP'),('count_error_pct','cnt_error')]:
            counts[col]=100*counts[key]/counts.total
        counts.to_csv(OUT/f'{group}.csv')
    rest=pd.concat([pd.read_csv(OUT/f'fold_{fold}/rest.csv') for fold in range(1,6)])
    counts=rest.groupby(['arm','inputs'])[['rest_frames','FP']].sum()
    counts['hours']=counts.rest_frames*DT_MS/3_600_000
    counts['FP_per_hour']=counts.FP/counts.hours
    counts.to_csv(OUT/'rest_summary.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds',nargs='+',type=int,choices=range(1,6),default=list(range(1,6)))
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    if not args.summary_only:
        with ProcessPoolExecutor(max_workers=min(5,len(args.folds)),mp_context=get_context('spawn')) as pool:
            list(pool.map(run,args.folds))
    if args.summary_only or len(set(args.folds))==5:
        summarize()
