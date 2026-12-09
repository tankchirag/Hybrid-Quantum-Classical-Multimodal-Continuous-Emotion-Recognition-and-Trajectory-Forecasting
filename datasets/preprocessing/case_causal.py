"""Prospective CASE physiology. A call processes one acquisition video."""
from dataclasses import dataclass
import hashlib

import numpy as np


CHANNELS = ("ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap")
VERSION = "case-causal-normalization-v1"
PERIOD_MS = 500
HISTORY_STEPS = 120
FORECAST_STEPS = 20


def sha256_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class VideoFrames:
    values: np.ndarray
    valid: np.ndarray
    latest_support_ms: np.ndarray


def past_only_frames(times_ms, calibrated, ticks_ms, *, start_ms, end_ms, max_age_ms):
    """Use the last acquired value within the video and the permitted sample age.

    Acquisition intervals are half-open. Unavailable frames have zero values
    and cannot be selected as history by the supervised dataset.
    """
    times = np.asarray(times_ms, dtype=np.float64)
    values = np.asarray(calibrated, dtype=np.float64)
    ticks = np.asarray(ticks_ms, dtype=np.float64)
    if times.ndim != 1 or values.shape != (times.size, len(CHANNELS)):
        raise ValueError("Invalid CASE physiology shape")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Raw CASE timestamps must be finite and strictly increasing")
    if ticks.ndim != 1 or not np.isfinite(ticks).all() or np.any(ticks % PERIOD_MS):
        raise ValueError("CASE ticks must lie on the 500 ms grid")
    if np.any(np.diff(ticks) != PERIOD_MS):
        raise ValueError("CASE ticks must be consecutive")
    if not np.isfinite([start_ms, end_ms, max_age_ms]).all() or start_ms >= end_ms or max_age_ms < 0:
        raise ValueError("Invalid acquisition interval or support age")

    grid = ticks[:, None] - np.arange(PERIOD_MS - 1, -1, -1)
    result = np.zeros((len(ticks), len(CHANNELS), PERIOD_MS), dtype=np.float64)
    valid = np.zeros(len(ticks), dtype=bool)
    latest = np.full(len(ticks), np.nan)
    lo, hi = np.searchsorted(times, [start_ms, end_ms])
    if lo == hi:
        return VideoFrames(result, valid, latest)

    # Work in blocks to bound temporary memory for high-rate data.
    video_times = times[lo:hi]
    video_values = values[lo:hi]
    for start in range(0, len(ticks), 128):
        stop = min(start + 128, len(ticks))
        wanted = grid[start:stop]
        indices = np.searchsorted(video_times, wanted, side="right") - 1
        acquired = indices >= 0
        support = np.full(wanted.shape, np.nan)
        samples = np.zeros((*wanted.shape, len(CHANNELS)))
        support[acquired] = video_times[indices[acquired]]
        samples[acquired] = video_values[indices[acquired]]
        ok = (
            acquired
            & (wanted >= start_ms)
            & (wanted < end_ms)
            & (wanted - support <= max_age_ms)
            & np.isfinite(samples).all(axis=-1)
        ).all(axis=1)
        valid[start:stop] = ok
        latest[start:stop] = np.where(ok, support[:, -1], np.nan)
        result[start:stop] = np.where(ok[:, None, None], samples.transpose(0, 2, 1), 0)
    return VideoFrames(result, valid, latest)


@dataclass(frozen=True)
class Moments:
    count: int
    mean: np.ndarray
    squared_deviation: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        mean = rows.mean(axis=0)
        return cls(len(rows), mean, np.square(rows - mean).sum(axis=0))

    def merge(self, other):
        count = self.count + other.count
        shift = other.mean - self.mean
        return Moments(
            count,
            self.mean + shift * (other.count / count),
            self.squared_deviation + other.squared_deviation
            + np.square(shift) * (self.count * other.count / count),
        )

    def sample_sd(self):
        return np.sqrt(self.squared_deviation / (self.count - 1))


@dataclass(frozen=True)
class FixedScaler:
    mean: tuple[float, ...]
    sd: tuple[float, ...]
    fitted_subjects: tuple[int, ...]
    count: int


def validate_split(train_subjects, validation_subjects):
    for group in (train_subjects, validation_subjects):
        if not isinstance(group, (list, tuple)) or not group:
            raise ValueError("Expected distinct, nonempty subject lists")
        if any(type(subject) is not int or not 1 <= subject <= 25 for subject in group):
            raise ValueError("Only CASE development subjects 1–25 are allowed")
        if len(set(group)) != len(group):
            raise ValueError("Expected distinct, nonempty subject lists")
    if set(train_subjects) & set(validation_subjects):
        raise ValueError("Training and validation subjects overlap")


def fit_training_scaler(train_subjects, validation_subjects, training_videos):
    """Fit 2 Hz moments on endpoints of complete frames from training only.

    The iterable yields (subject_id, VideoFrames). The exporter supplies only
    training files and this function rejects held-out rows if passed directly.
    """
    validate_split(train_subjects, validation_subjects)
    expected = set(train_subjects)
    seen = set()
    aggregate = None
    for subject, frames in training_videos:
        if subject not in expected:
            raise ValueError("Scaler received a non-training subject")
        endpoints = frames.values[frames.valid, :, -1]
        if len(endpoints):
            seen.add(subject)
            moments = Moments.from_rows(endpoints)
            aggregate = moments if aggregate is None else aggregate.merge(moments)
    if seen != expected or aggregate is None or aggregate.count < 2:
        raise ValueError("Insufficient supported training endpoints for the scaler")
    sd = aggregate.sample_sd()
    if not np.isfinite(aggregate.mean).all() or not np.isfinite(sd).all():
        raise ValueError("Nonfinite training scaler")
    return FixedScaler(tuple(aggregate.mean), tuple(sd), tuple(sorted(seen)), aggregate.count)


def normalize_frames(frames, scaler, *, method, epsilon, prefix_min_count):
    """Use frozen scaler or per-tick prefix statistics reset for each video."""
    if method not in {"train_fitted_fixed", "causal_prefix"}:
        raise ValueError("Unknown causal normalization method")
    if not np.isfinite(epsilon) or epsilon <= 0 or prefix_min_count < 2:
        raise ValueError("Invalid normalization settings")
    fixed_mean = np.asarray(scaler.mean, dtype=np.float64)
    fixed_sd = np.asarray(scaler.sd, dtype=np.float64)
    mean, sd = fixed_mean, fixed_sd
    output = np.zeros(frames.values.shape, dtype=np.float32)
    count = 0
    running_mean = np.zeros(len(CHANNELS))
    m2 = np.zeros(len(CHANNELS))
    for index in np.flatnonzero(frames.valid):
        frame = frames.values[index]
        if method == "causal_prefix":
            endpoint = frame[:, -1]
            count += 1
            delta = endpoint - running_mean
            running_mean += delta / count
            m2 += delta * (endpoint - running_mean)
            if count >= prefix_min_count:
                mean = running_mean
                sd = np.sqrt(np.maximum(m2, 0) / (count - 1))
        output[index] = (frame - mean[:, None]) / np.maximum(sd[:, None], epsilon)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite normalized CASE input")
    return output
