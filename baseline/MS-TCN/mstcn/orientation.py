"""Wrist accelerometer and gyroscope inputs at the prepared 25 Hz sample rate."""

import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation

from .constants import DT_MS, FEATURES


GRAVITY_FEATURES = ["acc_magnitude", "linear_acc_along_gravity", "linear_acc_across_gravity",
                    "gyro_magnitude", "gyro_about_gravity", "gyro_across_gravity"]
INPUT_MODES = ("original", "gravity", "rotated")
RETENTION = np.exp(-2 * np.pi * .3 * DT_MS / 1000)
GAIN_WINDOW = 2000 // DT_MS


def _gravity(acc, previous):
    initial = acc[0] if previous is None else previous
    gravity, _ = lfilter([1 - RETENTION], [1., -RETENTION], acc, axis=0,
                         zi=(RETENTION * initial.astype(np.float64))[None])
    return gravity


def amplify_weak_motion(raw, state=None):
    """Scale dynamic acceleration and gyro using a trailing 2 s gyro RMS, capped at 4×."""
    previous, history = (None, np.empty(0, raw.dtype)) if state is None else state
    gravity = _gravity(raw[:, :3], previous)
    speed_sq = np.concatenate((history, np.square(raw[:, 3:6]).sum(axis=1)))
    prefix = np.r_[0., np.cumsum(speed_sq, dtype=float)]
    end = np.arange(len(history) + 1, len(speed_sq) + 1)
    start = np.maximum(0, end - GAIN_WINDOW)
    rms = np.sqrt((prefix[end] - prefix[start]) / (end - start))
    gain = np.clip(.5 / np.maximum(.001, rms), 1, 4)[:, None]
    scaled = raw.copy()
    scaled[:, :3] = gravity + gain * (raw[:, :3] - gravity)
    scaled[:, 3:6] *= gain
    return scaled, (gravity[-1].copy(), speed_sq[-(GAIN_WINDOW - 1):].copy())


def gravity_features(x, previous=None):
    """Return six features and the last low-pass estimate for the next contiguous chunk."""
    acc, gyro = x[:, :3], x[:, 3:6]
    gravity = _gravity(acc, previous)
    norm = np.linalg.norm(gravity, axis=1, keepdims=True)
    direction = np.divide(gravity, norm, out=np.zeros_like(gravity), where=norm > 1e-12)
    linear = acc - gravity

    def components(values):
        along = (values * direction).sum(axis=1)
        across = np.linalg.norm(values - along[:, None] * direction, axis=1)
        return along, across

    features = np.column_stack((np.linalg.norm(acc, axis=1), *components(linear),
                                np.linalg.norm(gyro, axis=1), *components(gyro)))
    return features.astype(np.float32), gravity[-1]


def rep_values(x, valid, mode, *, amplify=False):
    if mode == "original":
        return x
    if mode == "rotated":
        return x[:, :6]
    if mode != "gravity":
        raise ValueError(f"Unknown repetition input mode {mode!r}")
    from .data import runs
    values = np.zeros((len(x), 6), dtype=np.float32)
    for a, b in runs(valid):
        raw = x[a:b]
        if amplify:
            raw, _ = amplify_weak_motion(raw)
        values[a:b], _ = gravity_features(raw)
    return values


def rotate_window(x, rng=None):
    """One Haar-uniform proper rotation for all sensor triads and every frame."""
    rotation = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
    return (x.reshape(-1, 3) @ rotation.T).reshape(x.shape)


def model_feature_names(mode, raw):
    return GRAVITY_FEATURES if mode == "gravity" else FEATURES[:6] if mode == "rotated" else raw
