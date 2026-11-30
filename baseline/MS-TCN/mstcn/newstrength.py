"""Prepare the NewStrength wrist export for supervised complete-rep training."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from .constants import DT_MS, FEATURES, STATION_STATES
from .data import reference_targets, subject_split, training_statistics, wrist_reference, write_json


def prepare_newstrength(source, output, references, seed=42):
    source, output, references = (Path(path).resolve() for path in (source, output, references))
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate, non-nested directories")
    if output.exists():
        raise FileExistsError(output)

    document = json.loads(references.read_text())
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
                "reference_mode": "endpoints", "references_source": str(references),
                "reference_convention": "Validated wrist-specific half-open repetition and coverage intervals",
                "seed": seed, "sessions": [], "excluded": [],
                "wrist_selection": "Every available wrist as a separate stream, split by participant",
                "stream_id_format": "<source_session>__<wrist_side>"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".newstrength-", dir=output.parent) as temp:
        dest = Path(temp) / "dataset"
        dest.mkdir()
        for (session, side), path in files.items():
            entry = wrist_reference(entries.get(session), side)
            manifest["sessions"].append(prepare_stream(dest, session, side, path, entry))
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


def prepare_stream(dest, session, side, path, entry):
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
    y[indices] = labels != "rest"
    valid[indices] = labels != "others"
    boundary, coverage, repetitions, rejected = reference_targets(t, valid, entry, side, endpoints_only=True)

    stream = f"{session}__{side}"
    folder = dest / stream
    folder.mkdir()
    arrays = dict(x=x, t=t, y=y, valid=valid, boundary=boundary, coverage=coverage,
                  probe=np.zeros(len(t), bool))
    for key, array in arrays.items():
        np.save(folder / f"{key}.npy", array, allow_pickle=False)
    write_json(folder / "references.json", repetitions)
    return {"session": stream, "source_session": session, "subject": session.split("_", 1)[1],
            "side": side, "sensor": str(path), "label_column": "label", "samples": len(t),
            "available_samples": len(observed), "valid_samples": int(valid.sum()),
            "reference_samples": int(coverage.sum()), "reference_repetitions": len(repetitions),
            "removed_references": rejected, "raw_label_counts": dict(Counter(map(str, labels)))}
