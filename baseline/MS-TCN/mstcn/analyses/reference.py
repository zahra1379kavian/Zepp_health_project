"""Replay frozen MS-TCN folds through the shared wrist benchmark."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from baseline.rep_benchmark.protocol import Prediction, utils
from ..constants import DT_MS
from ..decode import decode_sequence
from .. import motion_cycles
from ..runner import decoder_config, digest, load_checkpoint, probabilities, prediction_mask


class WristModel:
    def __init__(self, fold, device, start_rule=None, refine_end=False, decoder_path=None, *, disable_gain=False):
        path = fold / "model/best.pt"
        self.model, ckpt = load_checkpoint(path, device, fold / "data")
        if decoder_path is None:
            calibrated = fold / "cadence_decoder.json"
            decoder_path = calibrated if calibrated.is_file() else fold / "decoder.json"
        self.config, _, _ = decoder_config(decoder_path, path, refine_end=refine_end)
        self.head = self.model.config.repetition_head
        if ckpt["station_only"] or any(f not in utils.REQUIRED_COLS for f in ckpt["features"]):
            raise ValueError("This benchmark requires a wrist-only repetition checkpoint")
        if (start_rule or refine_end) and self.head != "complete":
            raise ValueError("Start rule and end refinement require a complete-rep checkpoint")
        if start_rule:
            self.config = replace(self.config, start_rule=start_rule)
        self.columns = [utils.REQUIRED_COLS.index(f) for f in ckpt["features"]]
        self.norm = ckpt["normalization"]
        self.device = device
        self.lag = self.model.config.lookahead_samples
        self.motion_cycles = motion_cycles.enabled(ckpt, self.config)
        self.amplify = self.config.amplify_weak_motion and motion_cycles.is_main_model(ckpt) and not disable_gain
        self.metadata = dict(checkpoint=str(path), checkpoint_sha256=digest(path),
                             acausal=self.model.config.acausal, future_context_ms=self.model.future_samples * DT_MS,
                             decoder_sha256=digest(decoder_path), head=self.head,
                             causal_similarity=self.model.config.causal_similarity,
                             synthetic_reps=ckpt.get("synthetic_reps", False),
                             short_fast_oversampling=ckpt.get("short_fast_finetuning", {}).get("arm") == "oversampled",
                             features=ckpt["features"], model_features=ckpt.get("model_features", ckpt["features"]),
                             rep_inputs=self.norm.get("rep_inputs", "original"), start_rule=self.config.start_rule,
                             recover_starts_after_gap=(self.head == "complete" and self.config.start_rule == "learned"
                                                       and self.config.recover_starts_after_gap),
                             refine_end=self.config.refine_end,
                             amplify_weak_motion=self.amplify,
                             recover_fast_reps=self.motion_cycles and self.config.fresh_starts_enabled,
                             fast_rep_cadence_frames=self.config.fast_rep_cadence_frames,
                             model_lookahead_ms=None if self.model.config.acausal else self.lag * DT_MS,
                             decoder_confirmation_ms=self.config.confirmation_frames * DT_MS,
                             motion_cycle_confirmation_ms=(motion_cycles.CONFIRM_FRAMES * DT_MS
                                                           if self.motion_cycles else None),
                             simulated_input_buffer_ms=0)

    def predict(self, t, sensors):
        # Reset both network and decoder at clip boundaries and actual sensor gaps.
        intervals = []
        traces = np.full((len(t), self.model.config.replay_columns), np.nan, np.float32)
        cuts = np.r_[0, np.flatnonzero(np.diff(t) != DT_MS) + 1, len(t)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            valid = np.ones(b - a, bool)
            station, q = probabilities(self.model, sensors[a:b, self.columns], valid,
                                       self.norm, self.device, amplify=self.amplify)
            available = prediction_mask(valid, self.lag)
            traces[a:b][available] = q[available]
            local_ms = np.arange(b - a) * DT_MS
            reps = decode_sequence(local_ms, station, q, available, self.config,
                                   lookahead_ms=self.lag * DT_MS,
                                   wrist_sensors=sensors[a:b] if self.motion_cycles else None)["repetitions"]
            for r in reps:
                event = {key: int(a + round(r[field] / DT_MS))
                         for key, field in (("start", "start_ms"), ("end", "end_ms"), ("reported_at", "reported_at_ms"))}
                if self.model.config.acausal:
                    event["reported_at"] = len(t) - 1
                intervals.append(event)
        names = {"phase": ("background", "phase 1", "phase 2"),
                 "boundary": ("start", "end"), "complete": ("end",)}[self.head]
        return Prediction(intervals, {name: traces[:, i] for i, name in enumerate(names)})


def benchmark(args):
    from baseline.rep_benchmark.evaluate import evaluate

    root = Path(args.run_dir)
    subjects = {}
    for i in range(1, 6):
        manifest = json.loads((root / f"fold_{i}/data/manifest.json").read_text())
        people = {stream["session"]: stream["subject"] for stream in manifest["sessions"]}
        subjects[i] = {part: sorted({people[s] for s in streams})
                       for part, streams in manifest["split"].items()}

    def load(fold):
        return WristModel(root / f"fold_{fold}", args.device, args.start_rule, args.refine_end)

    evaluate(args.source, args.output, args.model_name, subjects, load)
