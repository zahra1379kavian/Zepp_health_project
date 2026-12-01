"""Calibrate and score the latest model on independent NewStrength wrists."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from baseline.mstcn.analyses.reference import WristModel
from baseline.mstcn.constants import DT_MS
from baseline.mstcn.data import load_arrays, write_json
from baseline.mstcn.runner import digest
from baseline.rep_benchmark.protocol import rep, utils
from short_fast_trial import STEPS, train
from train_newstrength import read


COUNTS = ("total", "TP", "FN", "FP", "FP_rest", "FP_activity", "cnt_error")


def wrist_clips(data, manifest, partition):
    metadata = {record["session"]: record for record in manifest["sessions"]}
    for stream in manifest["split"][partition]:
        folder = data / stream
        arrays = load_arrays(folder, include_phase=False)
        refs = read(folder / "references.json")
        rests = (arrays["y"] == 0) & arrays["coverage"]
        for clip in read(folder / "clips.json"):
            a, b = clip["start"], clip["stop"]
            lo, hi = a, b
            while lo > max(0, a - 5 * utils.FS) and rests[lo - 1]:
                lo -= 1
            while hi < min(len(rests), b + 5 * utils.FS) and rests[hi]:
                hi += 1
            present = arrays["valid"][lo:hi]
            t = arrays["t"][lo:hi][present]
            x = arrays["x"][lo:hi][present]
            rest = rests[lo:hi][present]
            coverage = arrays["coverage"][lo:hi][present]
            y = np.where(rest, utils.REST_LABEL, 1)
            references = refs[clip["first_rep"]:clip["stop_rep"]]
            intervals = [{"start": int(np.searchsorted(t, item["start_ms"])),
                          "end": int(np.searchsorted(t, item["end_ms"]))} for item in references]
            if any(not 0 <= item["start"] < item["end"] <= len(t) for item in intervals):
                raise ValueError(f"Reference outside retained wrist clip: {stream}, {clip}")
            yield (metadata[stream], clip, t, x, y, coverage, intervals, references)


def score_clip(model, t, x, y, coverage, intervals, references):
    predictions = sorted(model.predict(t, x).intervals, key=lambda item: item["start"])
    predictions = [item for item in predictions if coverage[(item["start"] + item["end"]) // 2]
                   or any(rep.overlap(item, truth) > 0 for truth in intervals)]
    metrics, _, _ = rep.compute_rep_detection_metrics(intervals, predictions, y, fs=utils.FS)
    pairs, _, _ = rep.match_reps_greedy(intervals, predictions)
    clock = {truth["end"]: reference["end_ms"] for truth, reference in zip(intervals, references, strict=True)}
    delays = [int(t[prediction["reported_at"]]) - clock[truth["end"]] for truth, prediction in pairs]
    predictions = [{"start_ms": int(t[item["start"]]),
                    "end_ms": int(t[item["end"]]) if item["end"] < len(t) else int(t[-1]) + DT_MS,
                    "reported_at_ms": int(t[item["reported_at"]])} for item in predictions]
    return {**{key: int(metrics[key]) for key in COUNTS}, "dur_error_s": metrics["dur_error"],
            "matched_delay_ms": delays, "predictions": predictions, "references": references}


def calibrate(parent, manifest):
    original = read(parent / "decoder.json")
    model = WristModel(parent, "cpu", decoder_path=parent / "decoder.json", disable_gain=True)
    trials = {frames: Counter() for frames in (1, 2, 3)}
    for _, _, *clip in wrist_clips(parent / "data", manifest, "validation"):
        for frames, totals in trials.items():
            model.config = replace(model.config, fast_rep_cadence_frames=frames)
            result = score_clip(model, *clip)
            totals.update({key: result[key] for key in COUNTS})
            totals["clips"] += 1
    if any(totals["total"] == 0 for totals in trials.values()):
        raise ValueError("Cadence selection needs labeled validation reps")
    choice = min(trials, key=lambda n: (trials[n]["FN"] + trials[n]["FP"], trials[n]["cnt_error"],
                                        trials[n]["FP_rest"], n))
    original["config"]["fast_rep_cadence_frames"] = choice
    original["cadence_validation"] = {"selection_rule": "Minimize FN + FP, then clip count error, rest FP, and tolerance.",
                                       "trials": trials}
    write_json(parent / "cadence_decoder.json", original)


def finish_fold(output, fold):
    from baseline.mstcn.__main__ import main

    folder = output / f"fold_{fold}"
    parent = folder / "parent"
    checkpoint = parent / "model/best.pt"
    if read(parent / "training_complete.json")["checkpoint_sha256"] != digest(checkpoint):
        raise ValueError(f"Parent checkpoint failed verification: {parent}")
    manifest = read(parent / "data/manifest.json")
    if not (parent / "decoder.json").is_file():
        main(["tune", "--data", str(parent / "data"), "--checkpoint", str(checkpoint),
              "--output", str(parent / "decoder.json"), "--device", "cpu", "--threads", "2"])
    if not (parent / "cadence_decoder.json").is_file():
        calibrate(parent, manifest)
    target = folder / "oversampled"
    if not (target / "cadence_decoder.json").is_file():
        train(fold, parent, "cpu", arms=("oversampled",), output=folder, prepared=True)
    recipe = read(folder / "recipe.json")
    if recipe["steps"] != STEPS or recipe["parent_sha256"] != digest(checkpoint):
        raise ValueError(f"Oversampling recipe failed verification: {folder}")
    model = WristModel(target, "cpu")
    if not (model.motion_cycles and model.amplify and model.metadata["short_fast_oversampling"]
            and model.metadata["recover_fast_reps"] and model.config.fast_rep_cadence_frames in (1, 2, 3)):
        raise ValueError(f"Latest model configuration verification failed: {target}")
    rows = []
    for info, clip, t, *args in wrist_clips(parent / "data", manifest, "test"):
        rows.append({"fold": fold, "session": info["source_session"], "subject": info["subject"],
                     "wrist": info["side"], "activity": clip["station"], "clip_start_ms": int(t[0]),
                     "clip_stop_ms": int(t[-1]) + DT_MS, **score_clip(model, t, *args)})
    expected = sum(row["reference_repetitions"] for row in manifest["sessions"]
                   if row["session"] in manifest["split"]["test"])
    if not rows or sum(row["total"] for row in rows) != expected:
        raise ValueError(f"Held-out reference coverage check failed for fold {fold}")
    write_json(folder / "held_out_clips.json", rows)
    write_json(folder / "model_metadata.json", model.metadata)
    print(f"Fold {fold}: scored {len(rows)} wrist bouts with {expected} labeled repetitions", flush=True)


def summarize(output):
    rows = pd.DataFrame(row for fold in range(1, 6) for row in read(output / f"fold_{fold}" / "held_out_clips.json"))
    if (rows.duplicated(["session", "wrist", "activity", "clip_start_ms"]).any()
            or rows.groupby("subject").fold.nunique().ne(1).any()
            or (rows.TP + rows.FN != rows.total).any() or (rows.FP_rest + rows.FP_activity != rows.FP).any()):
        raise ValueError("Pooled results failed clip, participant, or count verification")
    output_rows = []
    for wrist, batch in [("both", rows), *rows.groupby("wrist")]:
        for activity, group in [("Overall", batch), *batch.groupby("activity")]:
            counts = group[list(COUNTS)].sum()
            output_rows.append({"wrist": wrist, "activity": activity, "clips": len(group), **counts.to_dict(),
                                **{f"{key}_pct": 100 * counts[key] / counts.total for key in COUNTS[1:]},
                                "dur_error_s": group.dur_error_s.mean()})
    pd.DataFrame(output_rows).to_csv(output / "holdout_kpis.csv", index=False, float_format="%.6f")
