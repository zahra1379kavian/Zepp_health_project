"""Run the additional paired exercise holdouts for the gravity + similarity + synthetic variant."""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
HOME = Path(__file__).resolve().parent
DATA = "baseline/MS-TCN/prepared_datasets/separate_wrist_streams"
REST = "baseline/MS-TCN/experiment_runs/complete_rep_review/reviewed.json"
EXISTING = Path("baseline/MS-TCN/experiment_runs/step_2/five_fold/holdout_results.csv")
VALIDATION = {
    "bench_press": "biceps_curls",
    "crunch": "lat_pulldown",
    "deadlift": "overhead_press_(ohp)",
    "dips": "hip_thrust",
    "leg_raise": "rowing",
    "lunges": "lat_pulldown",
    "pull-up": "squat",
    "rowing": "push-up",
}
JOBS = list(itertools.product(range(1, 6), VALIDATION))
MAC_JOBS = {(4, "crunch"), (4, "leg_raise"), (5, "bench_press"), (5, "rowing")}


def read(path):
    return json.loads(path.read_text())


def safe_write(path, obj):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(obj, indent=2) + "\n")
    pending.replace(path)


def check(exercise, fold, output):
    fit = output / exercise
    if any(not (fit / name).is_file() for name in ("model/best.pt", "decoder.json",
                                                  "data/manifest.json", "held_out_report.json",
                                                  "test/report.json")) or not (output / "report.json").is_file():
        return False
    metadata = read(output / "report.json")
    data = read(fit / "data/manifest.json")
    recipe = metadata["training"]
    assert (metadata["subject_fold"], metadata["repetition_head"], metadata["rep_inputs"],
            recipe["causal_similarity"], recipe["synthetic_reps"]) == (fold, "complete", "gravity", True, True)
    assert all((fit / "test" / f"{name}.json").is_file() for name in data["split"]["test"])
    assert metadata["split"] == data["split"]
    assert metadata["results"][exercise] == read(fit / "held_out_report.json")
    if exercise in VALIDATION:
        assert metadata["selection_exercises"][exercise] == VALIDATION[exercise]
    return True


def train(args):
    from baseline.mstcn.__main__ import main
    from baseline.mstcn.analyses.leave_one_exercise_out import PAIRS

    PAIRS.update(VALIDATION)
    main(["leave-one-exercise-out", "--data", DATA, "--rest-reviews", REST,
          "--protocol", "paired", "--repetition-head", "complete", "--rep-inputs", "gravity",
          "--causal-similarity", "--synthetic-reps", "--subject-folds", "5",
          "--subject-fold", str(args.fold), "--exercises", args.exercise, "--device", args.device,
          "--epochs", "30", "--batch-size", "8", "--window", "256", "--learning-rate", ".001",
          "--patience", "6", "--seed", "42", "--report-tolerances-ms", "200", "400",
          "--threads", "2", "--output", str(args.output)])


def run_job(job, device):
    fold, exercise = job
    output = HOME / "holdouts" / f"fold_{fold}" / exercise
    if check(exercise, fold, output):
        return job, True
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".log").open(mode="a", buffering=1) as log:
        if output.exists():
            output.rename(output.with_name(f"{output.name}.incomplete-{time.time_ns()}"))
        print(f"{time.strftime('%FT%TZ', time.gmtime())} START {fold} {exercise} {device}", flush=True)
        options = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        if device == "mps":
            options["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        code = subprocess.run([sys.executable, "-B", "-u", str(__file__), "train", "--fold",
                               str(fold), "--exercise", exercise, "--device", device,
                               "--output", str(output)], stdout=log, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, env={**os.environ, **options}).returncode
    complete = code == 0 and check(exercise, fold, output)
    state = {"fold": fold, "exercise": exercise, "device": device, "complete": complete, "exit_code": code}
    safe_write(output.with_suffix(".status.json"), state)
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {'DONE' if complete else 'FAILED'} "
          f"{fold} {exercise} {device}", flush=True)
    return job, complete


def queue(args):
    jobs = [job for job in JOBS if (job in MAC_JOBS) == (args.lane == "mac")]
    if args.exercise:
        jobs = [(args.fold, args.exercise)]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        outcomes = list(pool.map(lambda job: run_job(job, args.device), jobs))
    failures = [job for job, passed in outcomes if not passed]
    if failures:
        raise SystemExit(f"Failed jobs: {failures}")


def manifest():
    with EXISTING.open() as stream:
        old = {(int(row["fold"]), row["exercise"]): Path(row["report"]).resolve()
               for row in csv.DictReader(stream) if row["variant"] == "gravity_similarity_synthetic"}
    rows = [{"fold": fold, "exercise": exercise, "lane": "existing", "report": os.path.relpath(report, ROOT)}
            for (fold, exercise), report in old.items()]
    rows.extend({"fold": fold, "exercise": exercise, "lane": "mac" if (fold, exercise) in MAC_JOBS else "server",
                 "validation_exercise": VALIDATION[exercise],
                 "report": str(HOME.relative_to(ROOT) / "holdouts" / f"fold_{fold}" / exercise / "report.json")}
                for fold, exercise in JOBS)
    assert len(rows) == 70
    safe_write(HOME / "assignments.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "queue", "manifest"])
    parser.add_argument("--lane", choices=["server", "mac"])
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--exercise", choices=VALIDATION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"train": train, "queue": queue, "manifest": lambda _: manifest()}[args.action](args)


if __name__ == "__main__":
    main()
