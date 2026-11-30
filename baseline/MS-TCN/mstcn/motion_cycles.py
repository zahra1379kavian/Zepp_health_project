"""Causal out-and-back wrist cycles for the gravity/similarity/synthetic model."""

from collections import deque
from functools import lru_cache, partial

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import lfilter

from .constants import DT_MS, START_HISTORY
from .decode import confirmed_end_peaks


CONFIRM_FRAMES = 3
MAX_CYCLE = 120
# Include the learned start, confirmation, and smoothing history across chunks.
HISTORY = max(START_HISTORY, MAX_CYCLE) + 12


def is_main_model(checkpoint):
    model = checkpoint.get("config", {})
    return (model.get("repetition_head") == "complete" and model.get("causal_similarity", False)
            and not model.get("acausal", False) and not model.get("lookahead_samples", 0)
            and checkpoint.get("synthetic_reps", False) and not checkpoint["station_only"]
            and checkpoint["normalization"].get("rep_inputs") == "gravity")


def enabled(checkpoint, decoder):
    return decoder.recover_motion_cycles and decoder.start_rule == "learned" and is_main_model(checkpoint)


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


def _admitted_start(start, end, last_end):
    if last_end is None or start >= last_end:
        return start
    if end - last_end >= max(6 * DT_MS, .65 * (end - start)):
        return last_end
    return None


def _waveform(samples, start, end):
    index = start + np.rint(np.linspace(0, end-start, 20)).astype(int)
    window = samples[index].reshape(20, 2, 3)
    centered = window - window.mean(axis=0)
    energy = np.sqrt((centered**2).sum(axis=(0, 2)))
    shape = centered / np.maximum(energy, 1e-8)[None, :, None]
    # Keep the sign of the gyro. Speed alone cannot show a change of direction.
    halves = window[:, 1, :].reshape(2, 10, 3)
    vectors = halves.mean(axis=1)
    net = np.linalg.norm(vectors, axis=1)
    reversal = -np.dot(vectors[0], vectors[1]) / max(net.prod(), 1e-9)
    balance = net.min() / max(net.max(), 1e-9)
    coherence = np.min(net / np.maximum(np.linalg.norm(halves, axis=2).mean(axis=1), 1e-9))
    return shape, energy, reversal >= .5 and balance >= .33 and coherence >= .45


def _fresh_start(previous_start, last_end, end, waveform, previous_duration, cadence_frames):
    # At 25 Hz, search for a 0.40–0.96 s rep starting within 0.20 s of the last end.
    if not 10 <= end - last_end <= 29:
        return None
    best = None
    for start in range(max(last_end, end - 24), min(end - 10, last_end + 5) + 1):
        shape, energy, reversed_direction = waveform(start, end)
        if cadence_frames is None and not reversed_direction:
            continue
        duration = end - start
        cadence_match = (cadence_frames and reversed_direction and previous_duration is not None
                         and abs(duration - previous_duration) <= cadence_frames
                         and abs(duration - (last_end - previous_start)) <= cadence_frames)
        minimum_similarity = .70 if cadence_match else .80
        # A merged preceding rep can still have a matching final cycle.
        references = {max(previous_start, last_end - (end - start))}
        if 10 <= last_end - previous_start <= 32:
            references.add(previous_start)
        for reference in references:
            if last_end - reference < 8:
                continue
            template, old_energy, _ = waveform(reference, last_end)
            ratio = energy / np.maximum(old_energy, 1e-8)
            similarity = float((shape * template).sum(axis=(0, 2)).mean())
            if np.all((ratio >= .5) & (ratio <= 2)) and similarity >= minimum_similarity:
                if best is None or similarity > best[1]:
                    best = start, similarity
    return best


class FreshStartRecovery:
    """Revisit confirmed neural ends after learned and motion events have been merged."""

    def __init__(self, config):
        self.config = config
        self.previous_start = self.last_end = None
        self.penultimate_duration = None
        self.score_tail = np.empty(0, np.float32)

    def process(self, samples, activity, first_new, origin, end_scores, events):
        lag = self.config.lag_frames
        scores = np.r_[self.score_tail, end_scores]
        tail = len(self.score_tail)
        ends = confirmed_end_peaks(scores, self.config)
        # One preceding score tests the rising edge even for one-sample chunks.
        self.score_tail = scores[-(lag + 1):].copy()
        ends = ends[ends + lag >= tail] + first_new - tail
        pending = [(e["reported_at_ms"], 0, e["end_ms"], e) for e in events]
        for k in ends:
            clock = int(origin + k * DT_MS)
            pending.append((clock + lag * DT_MS, 1, clock, None))
        # The retained raw history exceeds two short cycles and the FIR warm-up.
        smooth = lfilter(np.ones(3) / 3, [1], samples[:, :6], axis=0)
        waveform = lru_cache(maxsize=128)(partial(_waveform, smooth))
        accepted = []
        for reported, _, end, event in sorted(pending, key=lambda item: item[:3]):
            if event is not None:
                start = _admitted_start(event["start_ms"], end, self.last_end)
                if start is None:
                    continue
                event = dict(event, start_ms=start)
            else:
                if self.last_end is None:
                    continue
                k = (end-origin) // DT_MS
                match = _fresh_start((self.previous_start-origin) // DT_MS,
                                     (self.last_end-origin) // DT_MS, k, waveform,
                                     self.penultimate_duration, self.config.fast_rep_cadence_frames)
                if match is None:
                    continue
                frame, confidence = match
                start = int(origin + frame * DT_MS)
                event = dict(station="unknown", start_ms=start, end_ms=end, reported_at_ms=reported,
                             activity_probability=float(activity[k]), confidence=confidence, source="fresh_start")
            accepted.append(event)
            # A pause breaks the cadence history. The first rep after it can seed a new pair.
            self.penultimate_duration = ((self.last_end - self.previous_start) // DT_MS
                                         if self.last_end is not None and start - self.last_end <= 5 * DT_MS
                                         else None)
            self.previous_start, self.last_end = start, end
        return accepted


class MotionCycleRecovery:
    """Merge learned and physical intervals in emission order on one contiguous run."""

    def __init__(self, station_threshold=.5, fresh_start_config=None):
        self.station_threshold = station_threshold
        self.fresh_starts = FreshStartRecovery(fresh_start_config) if fresh_start_config is not None else None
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

    def process(self, t, raw, station, learned, end_scores=None):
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
            previous_end = self.fresh_starts.last_end if self.fresh_starts is not None else self.last_end
            merged = []
            for event in sorted(pending, key=lambda e: e["reported_at_ms"]):
                start = _admitted_start(event["start_ms"], event["end_ms"], self.last_end)
                if start is not None:
                    merged.append(dict(event, start_ms=start))
                    self.last_end = event["end_ms"]
            if self.fresh_starts is not None:
                merged = self.fresh_starts.process(samples, probabilities, first, origin, end_scores[left:right], merged)
            rests = np.flatnonzero(probabilities < self.station_threshold)
            for event in merged:
                start = event["start_ms"]
                pos = np.searchsorted(rests, (start-origin)//DT_MS, side="right")
                last_rest = origin + int(rests[pos-1])*DT_MS if pos else self.last_rest_before_tail
                new_set = previous_end is None or (start > previous_end and last_rest >= previous_end)
                output.append(dict(event, new_set=new_set))
                previous_end = event["end_ms"]
            self.frames += right - left
            tail = max(0, len(samples) - HISTORY)
            pos = np.searchsorted(rests, tail)
            if pos:
                self.last_rest_before_tail = origin + int(rests[pos-1])*DT_MS
            self.raw_tail = samples[tail:].copy()
            self.station_tail = probabilities[tail:].copy()
        return output
