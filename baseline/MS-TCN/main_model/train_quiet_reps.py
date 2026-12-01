"""Paired fine-tuning experiment on real wrist reps, attenuated reps and hard negatives."""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from baseline.mstcn.complete import complete_targets
from baseline.mstcn.constants import CLASSES, DT_MS
from baseline.mstcn.data import load_arrays, phase_label_targets, runs, write_json
from baseline.mstcn.decode import decode_sequence
from baseline.mstcn.model import dense_loss
from baseline.mstcn.orientation import RETENTION, gravity_features
from baseline.mstcn.runner import digest
from leg_raise_trial import WristModel, amplify
from replay import WORK, read


BASE = WORK.parent / 'prepared_datasets/separate_wrist_streams'
REVIEWS = WORK.parent / 'experiment_runs/complete_rep_review/reviewed.json'
OUT = WORK / 'six_exercise_kpis/quiet_rep_training'
ARCHIVE = WORK.parent / 'experiment_runs/step_2/five_fold/gss_frozen_4d0b5e0/post_edit_fits'
LENGTH, WARMUP, STEPS = 512, 192, 640
ARMS = ('control', 'quiet')
SEED = 7529


def parent_fit(fold):
    # Keep fold 2's historical parent fixed for this experiment, even if the official fit is replaced.
    root = ARCHIVE if fold == 2 else WORK / 'holdouts'
    return root / f'fold_{fold}/leg_raise/leg_raise'


def attenuate(x, factor):
    """Scale acceleration fluctuations and orientation excursion while retaining gravity magnitude."""
    gravity, _ = lfilter([1-RETENTION], [1, -RETENTION], x[:, :3], axis=0,
                         zi=RETENTION*x[:1, :3].astype(float))
    magnitude = np.linalg.norm(gravity, axis=1, keepdims=True)
    direction = gravity / np.maximum(magnitude, 1e-8)
    near_anchor = direction[:1] + factor*(direction - direction[:1])
    out = x.copy()
    out[:, :3] = (near_anchor / np.maximum(np.linalg.norm(near_anchor,axis=1,keepdims=True),1e-8)
                  * magnitude + factor*(x[:, :3] - gravity))
    out[:, 3:6] *= factor
    return out


def arrays(folder, name, reviews, excluded):
    base = BASE / name
    def load(path, key):
        return np.load(path / (key+'.npy'), mmap_mode='r', allow_pickle=False)
    raw, t, y = (load(base,k) for k in ('x','t','y'))
    forbidden = np.isin(y, [CLASSES.index(exercise) for exercise in excluded])
    valid = load(base,'valid') & ~forbidden
    local = folder / 'data' / name
    if (local/'references.json').is_file():
        assert np.array_equal(valid, load(local,'valid'))
        coverage, refs = load(local,'coverage'), read(local/'references.json')
    else:
        _, coverage, refs, _ = phase_label_targets(t,load(base,'raw'),valid)
    assert not any(r['station'] in excluded for r in refs)
    sample = dict(x=raw, t=t, y=y, valid=valid, coverage=coverage)
    sample.update(complete_targets(sample, refs, reviews))
    return sample


class Pool:
    def __init__(self, folder, manifest, *, prepared=False):
        self.data = []
        self.positives, self.rest, self.reviewed = [], [], []
        self.review_count = 0
        reviews = [] if prepared else read(REVIEWS)['intervals']
        excluded = [] if prepared else [manifest['analysis'][key] for key in ('held_out_exercise', 'selection_exercise')]
        for i, name in enumerate(manifest['split']['train']):
            selected = [r for r in reviews if r['session']==name]
            if prepared:
                local = folder / 'data' / name
                z = load_arrays(local, include_phase=False)
                z.update(complete_targets(z, read(local / 'references.json')))
            else:
                z = arrays(folder,name,selected,excluded)
            self.data.append(z)
            for a,b in runs(z['valid']):
                for left in range(a,b-LENGTH+1,128):
                    target = slice(left+WARMUP,left+LENGTH)
                    if np.any((z['end'][target]==1) & (z['weight'][target]>0)):
                        self.positives.append((i,left))
                    elif not z['y'][target].any() and np.all(z['weight'][target]>0):
                        self.rest.append((i,left))
                for r in selected:
                    if r['review']!='confirmed_rest':
                        continue
                    lo,hi=np.searchsorted(z['t'],[r['start_ms'],r['end_ms']])
                    if a<=lo<hi<=b and b-a>=LENGTH:
                        self.review_count+=1
                        left=int(np.clip((lo+hi)//2-(LENGTH+WARMUP)//2,a,b-LENGTH))
                        assert np.any(z['weight'][left+WARMUP:left+LENGTH]>1)
                        self.reviewed.append((i,left))
        assert self.positives and self.rest

    def raw(self, index):
        stream, left = index
        return self.data[stream]['x'][left:left+LENGTH,:6]

    def labels(self,index):
        stream,left=index
        z=self.data[stream]
        sl=slice(left,left+LENGTH)
        y,weight=z['y'][sl], z['weight'][sl]
        valid = (np.arange(LENGTH)>=WARMUP) & ~(z['coverage'][sl] & (weight==0))
        return (y!=0).astype(np.int64), z['end'][sl], valid, weight>0, z['start_choice'][sl],weight


def features(x, base):
    values, _ = gravity_features(x)
    return ((values - np.asarray(base.norm['mean'],np.float32))
            / np.asarray(base.norm['std'],np.float32)).T


@torch.no_grad()
def mine(pool, base, rng, *, require_hits=True):
    # Use actual amplified-decoder events wholly inside the certified, scored rest region.
    chosen = rng.choice(len(pool.rest),size=min(1024,len(pool.rest)),replace=False)
    hits = []
    for i in range(0,len(chosen),16):
        keys=[pool.rest[j] for j in chosen[i:i+16]]
        x=torch.from_numpy(np.stack([features(amplify(pool.raw(k)),base) for k in keys])).to(base.device)
        p,q=base.model(x)[-1]
        station=p.softmax(1).transpose(1,2).cpu().numpy()
        rep=base.model.repetition_probabilities(q).transpose(1,2).cpu().numpy()
        for k,ps,qs in zip(keys,station,rep):
            predictions=decode_sequence(np.arange(LENGTH)*DT_MS, ps,qs,np.ones(LENGTH,bool),
                                        base.config,wrist_sensors=pool.raw(k))['repetitions']
            if any(e['start_ms']>=WARMUP*DT_MS for e in predictions):
                hits.append(k)
    if require_hits:
        assert hits
    return hits, len(chosen)


def calibrated_parent(fold):
    folder=parent_fit(fold)
    source=folder/'cadence_decoder.json'
    out=OUT/f'fold_{fold}'
    out.mkdir(parents=True,exist_ok=True)
    decoder=out/'frozen_decoder.json'
    if not decoder.exists():
        if not source.is_file():
            # The original validation-only calibration uses its fit folder for output.
            # Make an isolated view so the parent checkpoint and the benchmark remain immutable.
            import subprocess
            import tempfile
            with tempfile.TemporaryDirectory() as temp:
                fit=Path(temp)/'leg_raise'
                fit.mkdir()
                for name in ('model','data','decoder.json'):
                    (fit/name).symlink_to((folder/name).resolve())
                command = ("from calibrate_cadence import calibrate; import sys; "
                           "calibrate(int(sys.argv[1]),[dict(exercise='leg_raise', "
                           "validation_exercise='rowing',report=sys.argv[2])])")
                import os
                env={**os.environ, 'PYTHONPATH':str(WORK.resolve())}
                subprocess.run([sys.executable,'-B','-c',command,str(fold),str(Path(temp)/'report.json')],
                               env=env,check=True)
                decoder.write_bytes((fit/'cadence_decoder.json').read_bytes())
        else:
            decoder.write_bytes(source.read_bytes())
    return folder,decoder


def train(fold, device):
    folder,decoder=calibrated_parent(fold)
    out=decoder.parent
    manifest=read(folder/'data/manifest.json')
    people={s['session']:s['subject'] for s in manifest['sessions']}
    train_ids, val_ids, test_ids=({people[s] for s in manifest['split'][part]}
                                  for part in ('train','validation','test'))
    assert train_ids.isdisjoint(val_ids|test_ids) and val_ids.isdisjoint(test_ids)
    assert manifest['analysis']['held_out_exercise']=='leg_raise'
    assert manifest['analysis']['selection_exercise']=='rowing'
    base=WristModel(folder,device,decoder_path=decoder)
    pool=Pool(folder,manifest)
    mined,n=mine(pool,base,np.random.default_rng(SEED+fold))
    counts=np.asarray(manifest['train_class_counts'])
    weights=1/np.sqrt([counts[0],counts[1:].sum()])
    class_weights=torch.tensor(weights/weights.mean(),device=device,dtype=torch.float32)
    mass=sum(np.dot(z['end'],z['weight']) for z in pool.data)
    total=sum(z['weight'].sum(dtype=float) for z in pool.data)
    pos_weight=torch.tensor(np.clip((total-mass)/mass,1,100),device=device,dtype=torch.float32)
    recipe=dict(fold=fold,steps=STEPS,seed=SEED+fold,learning_rate=.0001,positive_windows=len(pool.positives),
                rest_windows=len(pool.rest),screened_rest_windows=n,mined_false_count_windows=len(mined),
                reviewed_intervals=pool.review_count,train_subjects=sorted(train_ids),test_subjects=sorted(test_ids),
                validation_subjects=sorted(val_ids),baseline_path=str(folder),parent_sha256=base.metadata['checkpoint_sha256'],
                decoder_sha256=digest(decoder),positive_weight=float(pos_weight),review_sha256=digest(REVIEWS))
    write_json(out/'recipe.json',recipe)
    print(f'Fold {fold}: {len(pool.positives)} positive windows, {len(mined)}/{n} hard negatives, '
          f'{pool.review_count} confirmed review intervals',flush=True)
    for arm in ARMS:
        torch.manual_seed(SEED+fold)
        rng=np.random.default_rng(SEED+fold)
        model=copy.deepcopy(base.model).train()
        opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=1e-4)
        losses=[]
        for step in range(STEPS):
            pos=[pool.positives[j] for j in rng.choice(len(pool.positives),3,replace=False)]
            negatives=pool.reviewed if pool.reviewed and step%16==0 else mined
            ids=pos+pos+[pool.rest[rng.integers(len(pool.rest))],negatives[rng.integers(len(negatives))]]
            factors=np.exp(rng.uniform(np.log(.125),np.log(.5),3))
            batch=[]
            for j,k in enumerate(ids):
                raw=pool.raw(k)
                if arm=='quiet' and 3<=j<6:
                    raw=attenuate(raw,factors[j-3])
                batch.append(features(raw,base))
            x=torch.from_numpy(np.stack(batch)).to(device)
            y,end,valid,covered,choice,weight=[torch.from_numpy(np.stack(v)).to(device)
                                              for v in zip(*(pool.labels(k) for k in ids))]
            loss=dense_loss(model(x),y,end,valid,covered,class_weights,pos_weight,
                            start_choice=choice,rep_weights=weight)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            losses.append(loss.item())
            if (step+1)%160==0:
                print(f'Fold {fold} {arm} step {step+1}: mean loss {np.mean(losses[-160:]):.3f}',flush=True)
        # A complete native checkpoint plus its original frozen decoder settings.
        ckpt=torch.load(folder/'model/best.pt',map_location='cpu',weights_only=True)
        ckpt.update(model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    quiet_rep_finetuning={**recipe,'arm':arm,'mean_loss':float(np.mean(losses))})
        target=out/arm
        (target/'model').mkdir(parents=True,exist_ok=True)
        if not (target/'data').is_symlink():
            (target/'data').symlink_to((folder/'data').resolve())
        torch.save(ckpt,target/'model/best.pt')
        cfg=read(decoder)
        cfg['parent_decoder_sha256']=digest(decoder)
        cfg['checkpoint_sha256']=digest(target/'model/best.pt')
        write_json(target/'cadence_decoder.json',cfg)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds',nargs='+',type=int,choices=range(1,6),default=[1,3,4,5,2])
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(1)
    for fold in args.folds:
        train(fold,args.device)
