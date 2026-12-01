"""Prepare the NewStrength wrist export for supervised complete-rep training."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from .constants import DT_MS, FEATURES, STATION_STATES
from .data import phase_label_targets, reference_targets, subject_split, training_statistics, wrist_reference, write_json


def prepare_newstrength(source, output, references=None, seed=42, *, annotations=None):
    if (references is None) == (annotations is None):
        raise ValueError("Supply either wrist phase annotations or validated endpoint references")
    source, output = (Path(path).resolve() for path in (source, output))
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate, non-nested directories")
    if output.exists():
        raise FileExistsError(output)

    entries = {}
    if references is not None:
        document = json.loads(Path(references).read_text())
        if document.get("version") != 1 or not document.get("sessions"):
            raise ValueError("Supply version 1 references with validated wrist repetition intervals")
        entries = document["sessions"]
    files = {}
    sides_by_session = defaultdict(set)
    for path in sorted(source.glob("*/imu.csv")):
        match = re.fullmatch(r"(\d{8}_.+)_(left_wrist|right_wrist)", path.parent.name)
        if match is None:
            raise ValueError(f"Invalid wrist recording folder: {path.parent}")
        session, side = match.groups()
        sides_by_session[session].add(side)
        files[session, side] = path
    if not files:
        raise ValueError(f"No wrist IMU files in {source}")
    for session, entry in entries.items():
        annotated_sides = set(entry["wrists"]) if "wrists" in entry else {entry.get("location")}
        if session not in sides_by_session or not annotated_sides <= sides_by_session[session]:
            raise ValueError(f"References name an unavailable session or wrist: {session}")

    manifest = {"version": 4, "source": str(source), "location": "wrist",
                "classes": STATION_STATES, "features": FEATURES, "sample_period_ms": DT_MS,
                "reference_mode": "endpoints", "references_source": str(Path(annotations or references).resolve()),
                "reference_convention": "Validated wrist-specific half-open repetition and coverage intervals",
                "seed": seed, "sessions": [], "excluded": [],
                "wrist_selection": "Every available wrist as a separate stream, split by participant",
                "stream_id_format": "<source_session>__<wrist_side>"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".newstrength-", dir=output.parent) as temp:
        dest = Path(temp) / "dataset"
        dest.mkdir()
        annotation_frames = {}
        for (session, side), path in files.items():
            entry = wrist_reference(entries.get(session), side)
            annotation = None
            if annotations is not None:
                if session not in annotation_frames:
                    frame = pd.read_csv(Path(annotations) / session / "label.csv", usecols=[
                        "sync_timestamp_2", "left_wrist", "right_wrist"], dtype={"sync_timestamp_2": np.int64})
                    if frame.empty or not frame["sync_timestamp_2"].is_monotonic_increasing or frame["sync_timestamp_2"].duplicated().any():
                        raise ValueError(f"Invalid annotation clock in {session}")
                    annotation_frames = {session: frame.set_index("sync_timestamp_2")}
                annotation = annotation_frames[session][side]
            manifest["sessions"].append(prepare_stream(dest, session, side, path, entry, annotation))
        sessions = manifest["sessions"]
        if not sum(record["reference_repetitions"] for record in sessions):
            raise ValueError("No validated repetitions remain on available sensor samples")
        manifest["split"] = subject_split(sessions, seed)
        manifest["subjects"] = len({record["subject"] for record in sessions})
        manifest["source_sessions"] = len(sides_by_session)
        manifest["streams_per_side"] = dict(Counter(record["side"] for record in sessions))
        manifest.update(training_statistics(dest, manifest["split"]["train"], include_phase=False,
                                            classes=STATION_STATES))
        write_json(dest / "manifest.json", manifest)
        dest.rename(output)
    return manifest


def activity(label):
    name, _, suffix = label.rpartition("_")
    return name if suffix in ("phase1", "phase2", "transition") else label


def phase_annotations(t, labels, indices, present):
    """Retain complete cycles and certified rest for this wrist only."""
    vocabulary = {value: activity(value) for value in np.unique(labels)}
    codes, unique = pd.factorize(labels)
    station_codes, stations = pd.factorize(np.asarray([vocabulary[value] for value in unique]))
    stations = np.asarray(stations, dtype=str)
    observed_stations = station_codes[codes]
    raw = np.full(len(t), "other", dtype=labels.dtype)
    raw[indices] = labels
    station_at = np.full(len(t), -1, dtype=np.int16)
    station_at[indices] = observed_stations
    valid = present & np.isin(raw, [label for label in vocabulary if label.endswith(("_phase1", "_phase2", "_transition")) or label == "rest"])
    boundary, coverage, repetitions, rejected = phase_label_targets(t, raw, valid, station_for_label=activity)
    # Entire bouts without a recognized complete cycle stay out of the fit and scoring.
    changes = np.r_[0, np.flatnonzero(np.diff(station_at)) + 1, len(t)]
    starts = np.searchsorted(t, [row["start_ms"] for row in repetitions])
    clips = []
    for a, b in zip(changes[:-1], changes[1:]):
        code = station_at[a]
        if code < 0 or stations[code] == "rest":
            continue
        lo, hi = np.searchsorted(starts, [a, b])
        if lo == hi:
            # A preceding rep's exclusive end can be the next bout's first tick.
            valid[a:b] &= boundary[a:b, 1] > 0
            continue
        clips.append({"station": str(stations[code]), "start": int(a), "stop": int(b),
                      "first_rep": int(lo), "stop_rep": int(hi)})
    y = (raw != "rest").astype(np.int64)
    return y, valid, boundary, coverage & valid, repetitions, rejected, clips


def prepare_stream(dest, session, side, path, entry, annotation=None):
    frame = pd.read_csv(path, usecols=["t", *FEATURES, "label"], dtype={"t": np.int64})
    observed = frame["t"].to_numpy(dtype=np.int64)
    sensors = frame[FEATURES].to_numpy(dtype=np.float32)
    if (not len(observed) or np.any(np.diff(observed) <= 0) or np.any((observed - observed[0]) % DT_MS)
            or not np.isfinite(sensors).all() or frame["label"].isna().any()):
        raise ValueError(f"Empty, unordered, off-grid, nonfinite, or unlabelled wrist data: {path}")

    t = np.arange(observed[0], observed[-1] + DT_MS, DT_MS, dtype=np.int64)
    indices = (observed - t[0]) // DT_MS
    labels = frame["label"].to_numpy(dtype=str)
    x = np.zeros((len(t), len(FEATURES)), np.float32)
    y = np.zeros(len(t), np.int64)
    valid = np.zeros(len(t), bool)
    x[indices] = sensors
    clips = None
    if annotation is None:
        y[indices] = labels != "rest"
        valid[indices] = labels != "others"
        boundary, coverage, repetitions, rejected = reference_targets(t, valid, entry, side, endpoints_only=True)
    else:
        matched = annotation.reindex(observed)
        if matched.isna().any():
            raise ValueError(f"Missing exact wrist annotation timestamps for {session} {side}")
        labels = matched.to_numpy(dtype=str)
        valid[indices] = True
        y, valid, boundary, coverage, repetitions, rejected, clips = phase_annotations(t, labels, indices, valid)

    stream = f"{session}__{side}"
    folder = dest / stream
    folder.mkdir()
    arrays = dict(x=x, t=t, y=y, valid=valid, boundary=boundary, coverage=coverage,
                  probe=np.zeros(len(t), bool))
    for key, array in arrays.items():
        np.save(folder / f"{key}.npy", array, allow_pickle=False)
    write_json(folder / "references.json", repetitions)
    if clips is not None:
        write_json(folder / "clips.json", clips)
    return {"session": stream, "source_session": session, "subject": session.split("_", 1)[1],
            "side": side, "sensor": str(path), "label_column": "label", "samples": len(t),
            "available_samples": len(observed), "valid_samples": int(valid.sum()),
            "reference_samples": int(coverage.sum()), "reference_repetitions": len(repetitions),
            "removed_references": rejected, "raw_label_counts": dict(Counter(map(str, labels)))}
