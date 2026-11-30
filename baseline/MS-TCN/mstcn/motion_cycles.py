"""Causal out-and-back wrist cycles for the gravity/similarity/synthetic model."""

from collections import deque

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import lfilter

from .constants import DT_MS, START_HISTORY


CONFIRM_FRAMES = 3
MAX_CYCLE = 120
# Include the learned start, confirmation, and smoothing history across chunks.
HISTORY = max(START_HISTORY, MAX_CYCLE) + 12


def enabled(checkpoint, decoder):
    model = checkpoint.get("config", {})
    return (decoder.recover_motion_cycles and decoder.start_rule == "learned"
            and model.get("repetition_head") == "complete" and model.get("causal_similarity", False)
            and not model.get("acausal", False) and not model.get("lookahead_samples", 0)
            and checkpoint.get("synthetic_reps", False) and not checkpoint["station_only"]
            and checkpoint["normalization"].get("rep_inputs") == "gravity")


def _cycle_candidates(raw, offset, first_new):
    """Yield one candidate per confirmed angular-speed minimum, in time order."""
    acc = lfilter(np.ones(5) / 5, [1], raw[:, :3], axis=0)
    gyro = lfilter(np.ones(3) / 3, [1], raw[:, 3:6], axis=0)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-7)
    speed = np.linalg.norm(gyro, axis=1)
    minima = np.flatnonzero((speed == minimum_filter1d(speed, 7)) & (speed < np.r_[np.inf, speed[:-1]]))
    minima = minima[(minima >= 5) & (minima + CONFIRM_FRAMES < len(raw))]
    starts, ends = [], []
    for end in minima[minima + CONFIRM_FRAMES >= first_new]:
        previous = minima[np.searchsorted(minima, end - MAX_CYCLE):np.searchsorted(minima, end - 15)]
        starts.extend(previous)
        ends.extend([end] * len(previous))
    if not ends:
        return
    start, end = np.asarray(starts), np.asarray(ends)
    # Round on the run clock so chunk boundaries cannot change half-frame ties.
    index = np.rint(offset + start[:, None] + (end-start)[:, None] * np.linspace(0, 1, 21)).astype(int) - offset
    halves = np.stack((gyro[index[:, 1:10]], gyro[index[:, 11:20]]), axis=1)
    velocity = halves.mean(axis=2)
    magnitude = np.linalg.norm(halves, axis=3)
    net = np.linalg.norm(velocity, axis=2)
    direction = velocity / np.maximum(net[:, :, None], 1e-7)
    reversal = -(direction[:, 0] * direction[:, 1]).sum(axis=1)
    coherence = (net / np.maximum(magnitude.mean(axis=2), 1e-7)).min(axis=1)
    balance = net.min(axis=1) / np.maximum(net.max(axis=1), 1e-7)

    def angle(a, b):
        return np.degrees(np.arccos(np.clip((acc[a] * acc[b]).sum(axis=1), -1, 1)))

    middle = index[:, 10]
    excursion = np.minimum(angle(start, middle), angle(middle, end))
    return_angle = angle(start, end)
    boundary_speed = (np.column_stack((speed[start], speed[end])) /
                      np.maximum(magnitude.max(axis=2), 1e-7)).max(axis=1)
    eligible = ((reversal >= .75) & (coherence >= .65) & (balance >= .5) &
                (excursion >= 30) & (return_angle <= .45 * excursion) & (boundary_speed <= .60))
    score = reversal + coherence + balance - return_angle / np.maximum(excursion, 1) - boundary_speed
    best = {}
    for i in np.flatnonzero(eligible):
        if end[i] not in best or score[i] > score[best[end[i]]]:
            best[end[i]] = i
    for i in best.values():
        yield start[i], end[i]


class MotionCycleRecovery:
    """Merge learned and physical intervals in emission order on one contiguous run."""

    def __init__(self, station_threshold=.5):
        self.station_threshold = station_threshold
        self.raw_tail = np.empty((0, 6), np.float32)
        self.station_tail = np.empty(0, np.float32)
        self.frames = 0
        self.templates = deque()
        self.last_end = None
        self.last_rest_before_tail = -np.inf

    def _confirmation(self, raw, start, end, clock, station_mean):
        duration = end - start
        samples = raw[end + np.rint(np.linspace(-duration, 0, 24)).astype(int)].reshape(24, 2, 3)
        centered = samples - samples.mean(axis=0, keepdims=True)
        energy = np.sqrt((centered**2).sum(axis=(0, 2)))
        shape = centered / np.maximum(energy, 1e-8)[None, :, None]
        while self.templates and clock - self.templates[0][0] > 12_000:
            self.templates.popleft()
        confidence = station_mean if station_mean >= .5 else None
        if confidence is None:
            for old_clock, length, old_energy, template in reversed(self.templates):
                gap_frames = (clock - old_clock) / DT_MS - duration
                if gap_frames < -.10 * min(duration, length) or not .65 <= duration / length <= 1.55:
                    continue
                ratio = energy / np.maximum(old_energy, 1e-8)
                similarity = (shape * template).sum(axis=(0, 2)).mean()
                if np.all((ratio >= .5) & (ratio <= 2)) and similarity >= .90:
                    confidence = float(similarity)
                    break
        self.templates.append((clock, duration, energy, shape))
        return confidence

    def process(self, t, raw, station, learned):
        """Consume raw samples and the learned events available at those sample clocks."""
        output = []
        event_times = [e["reported_at_ms"] for e in learned]
        event_index = 0
        for left in range(0, len(t), 512):
            right = min(len(t), left + 512)
            stop = np.searchsorted(event_times, t[right-1], side="right")
            pending = list(learned[event_index:stop])
            event_index = stop
            first = len(self.raw_tail)
            samples = np.concatenate((self.raw_tail, raw[left:right, :6]))
            probabilities = np.r_[self.station_tail, station[left:right, 1]]
            origin = int(t[left]) - first * DT_MS
            for start, end in _cycle_candidates(samples, self.frames - first, first):
                clock = int(origin + end * DT_MS)
                activity = float(probabilities[start:end+1].mean(dtype=np.float64))
                confidence = self._confirmation(samples, start, end, clock, activity)
                if confidence is not None:
                    pending.append(dict(station="unknown", start_ms=int(origin + start * DT_MS),
                                        end_ms=clock, reported_at_ms=clock + CONFIRM_FRAMES * DT_MS,
                                        activity_probability=activity, confidence=confidence,
                                        source="motion_cycle"))
            # Stable sort gives learned events priority when both become available together.
            rests = np.flatnonzero(probabilities < self.station_threshold)
            for event in sorted(pending, key=lambda e: e["reported_at_ms"]):
                start, end = event["start_ms"], event["end_ms"]
                if self.last_end is not None and start < self.last_end:
                    if end - self.last_end < max(6 * DT_MS, .65 * (end-start)):
                        continue
                    start = self.last_end
                pos = np.searchsorted(rests, (start-origin)//DT_MS, side="right")
                last_rest = origin + int(rests[pos-1])*DT_MS if pos else self.last_rest_before_tail
                new_set = self.last_end is None or (start > self.last_end and last_rest >= self.last_end)
                output.append(dict(event, start_ms=start, new_set=new_set))
                self.last_end = end
            self.frames += right - left
            tail = max(0, len(samples) - HISTORY)
            pos = np.searchsorted(rests, tail)
            if pos:
                self.last_rest_before_tail = origin + int(rests[pos-1])*DT_MS
            self.raw_tail = samples[tail:].copy()
            self.station_tail = probabilities[tail:].copy()
        return output
