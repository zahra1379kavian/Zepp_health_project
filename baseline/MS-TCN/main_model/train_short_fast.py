"""Fine-tune all exercise holdouts with the short, high-angular-speed sampler."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from multiprocessing import get_context
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from replay import WORK, fit_path, oversampled_path, read
from short_fast_trial import OUT as TRIAL, SEED, STEPS, train
from baseline.mstcn.runner import digest


def check_fit(folder, parent, fold):
    weights = folder / 'model/best.pt'
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    recipe = checkpoint['short_fast_finetuning']
    parent_decoder = parent / 'cadence_decoder.json'
    decoder = read(folder / 'cadence_decoder.json')
    if not (
        recipe['arm'] == 'oversampled' and recipe['fold'] == fold and recipe['steps'] == STEPS
        and recipe['seed'] == SEED + fold and recipe['parent_sha256'] == digest(parent / 'model/best.pt')
        and recipe['parent_decoder_sha256'] == decoder['parent_decoder_sha256'] == digest(parent_decoder)
        and decoder['config'] == read(parent_decoder)['config'] and decoder['checkpoint_sha256'] == digest(weights)
        and checkpoint['data_manifest_sha256'] == digest(folder / 'data/manifest.json') == digest(parent / 'data/manifest.json')
    ):
        raise ValueError(f'Fine-tuned checkpoint or decoder disagrees with its parent: {folder}')


def fit(assignment):
    torch.set_num_threads(1)
    fold, exercise = assignment['fold'], assignment['exercise']
    parent, target = fit_path(assignment), oversampled_path(assignment)
    analysis = read(parent / 'data/manifest.json')['analysis']
    if (analysis['held_out_exercise'], analysis['subject_fold']) != (exercise, fold):
        raise ValueError(f'Assignment disagrees with split: {parent}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f'.{exercise}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            check_fit(target, parent, fold)
            return
        with TemporaryDirectory(prefix=f'.{exercise}-', dir=target.parent) as temp:
            stage = Path(temp)
            trained = stage / 'oversampled'
            trial = TRIAL / f'fold_{fold}' / 'oversampled'
            if exercise == 'pull-up' and trial.is_dir():
                check_fit(trial, parent, fold)
                shutil.copytree(trial, trained, symlinks=True)
            else:
                train(fold, parent, 'cpu', arms=('oversampled',), output=stage)
            check_fit(trained, parent, fold)
            trained.rename(target)
    print(f'Complete: fold {fold}, {exercise}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    assignments = read(WORK / 'assignments.json')
    if args.workers < 1 or len({(r['fold'], r['exercise']) for r in assignments}) != 70:
        parser.error('Expected a positive worker count and the 70 exercise-fold assignments')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(fit, assignments))
    print('Verified 70 oversampled checkpoints and their decoders.', flush=True)
