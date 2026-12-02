"""Train independent NewStrength participant folds on the server."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from baseline.mstcn.data import subject_folds, training_statistics, write_json


def read(path):
    return json.loads(path.read_text())


def fit_parent(root, output, manifest, fold, split):
    from baseline.mstcn.__main__ import main
    from baseline.mstcn.runner import digest

    parent = output / f"fold_{fold}" / "parent"
    ready = parent / "training_complete.json"
    checkpoint = parent / "model/best.pt"
    if ready.is_file():
        state = read(ready)
        if state["checkpoint_sha256"] != digest(checkpoint) or read(parent / "data/manifest.json")["split"] != split:
            raise ValueError(f"Completed parent failed verification: {parent}")
        print(f"Fold {fold}: verified fresh parent checkpoint", flush=True)
        return
    data = parent / "data"
    data.mkdir(parents=True)
    for stream in manifest["sessions"]:
        name = stream["session"]
        (data / name).symlink_to(root / name, target_is_directory=True)
    fold_manifest = {**manifest, "split": split, "cross_validation": {"fold": fold, "folds": 5}}
    fold_manifest.update(training_statistics(root, split["train"], include_phase=False,
                                              classes=manifest["classes"], rep_inputs="gravity"))
    write_json(data / "manifest.json", fold_manifest)
    print(f"Fold {fold}: training parent from epoch 1 on CUDA", flush=True)
    main(["train", "--data", str(data), "--output", str(parent / "model"),
          "--repetition-head", "complete", "--rep-inputs", "gravity", "--causal-similarity", "--synthetic-reps",
          "--epochs", "30", "--batch-size", "8", "--window", "256", "--learning-rate", ".001",
          "--patience", "6", "--threads", "2", "--device", "cuda", "--seed", str(manifest["seed"])])
    write_json(ready, {"checkpoint_sha256": digest(checkpoint)})
    print(f"Fold {fold}: completed fresh parent checkpoint", flush=True)


def run_stage(stage, root, output, manifest, fold, split, parent_pid):
    folder = output / f"fold_{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stage}.log").open("a", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            if stage in ("parent", "all"):
                fit_parent(root, output, manifest, fold, split)
            if stage in ("final", "all"):
                import torch
                from evaluate_newstrength import finish_fold

                ready = folder / "parent/training_complete.json"
                if parent_pid is not None and not ready.is_file():
                    print(f"Fold {fold}: waiting for the server parent fit", flush=True)
                    while not ready.is_file():
                        try:
                            os.kill(parent_pid, 0)
                        except ProcessLookupError:
                            if ready.is_file():
                                break
                            raise RuntimeError(f"Server parent jobs exited before fold {fold} finished") from None
                        time.sleep(15)
                torch.set_num_threads(2)
                finish_fold(output, fold)
    print(f"Fold {fold}: {stage} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "parent", "final"), default="all")
    parser.add_argument("--parent-pid", type=int, help="Wait for an active run of the parent stage")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    args = parser.parse_args()
    root, output = args.data.resolve(), args.output.resolve()
    manifest = read(root / "manifest.json")
    splits = subject_folds(manifest["sessions"], 5, manifest["seed"])
    counts = {row["session"]: row["reference_repetitions"] for row in manifest["sessions"]}
    for fold, split in enumerate(splits, 1):
        if any(sum(counts[name] for name in streams) == 0 for streams in split.values()):
            raise ValueError(f"Fold {fold} has a partition with no labeled repetitions")
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(run_stage, args.stage, root, output, manifest, fold, splits[fold - 1], args.parent_pid)
                   for fold in args.folds]
        for future in futures:
            future.result()
    if args.stage in ("all", "final") and all((output / f"fold_{fold}" / "held_out_clips.json").is_file()
                                               for fold in range(1, 6)):
        from evaluate_newstrength import summarize

        summarize(output)


if __name__ == "__main__":
    main()
