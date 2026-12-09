"""Gap-aware retrospective midpoint label reconstruction on frozen OMG keys."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class Reconstruction:
    values: np.ndarray
    anchor_end: np.ndarray


def reconstruct(times, utterances, values, *, valid, max_gap=.5, placement=.5, linear=False):
    """One source/monologue only. Invalid spans, large gaps and overlaps split support."""
    times = np.asarray(times)
    values = np.asarray(values, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    start, end = (np.array([u[k] for u in utterances], dtype=float) for k in ("start", "end"))
    groups = {(u["source_id"], u["sequence_id"]) for u in utterances}
    if (len(groups) != 1 or len(start) != len(valid) or values.shape != (len(start), 2)
            or not np.isfinite(np.r_[start, end]).all() or np.any(start < 0)
            or np.any(end <= start) or np.any(np.diff(start) < 0)
            or not 0 < placement < 1 or not np.isfinite(max_gap) or max_gap < 0):
        raise ValueError("Invalid source, intervals or reconstruction settings")
    if len({u["sample_id"] for u in utterances}) != len(utterances):
        raise ValueError("Duplicate annotation identities")
    if (not np.isfinite(values[valid]).all() or np.any(values[valid] < [-1, 0])
            or np.any(values[valid] > 1)):
        raise ValueError("Invalid VA anchors")
    gap = start[1:] - end[:-1]
    split = (gap > max_gap + 1e-9) | (gap < -1e-9) | ~valid[:-1] | ~valid[1:]
    out = np.full((*times.shape, 2), np.nan)
    support = np.full(times.shape, np.nan)
    for indices in np.split(np.arange(len(start)), np.flatnonzero(split)+1):
        if len(indices) < 2:
            continue
        anchors = start[indices] + placement*(end[indices]-start[indices])
        if np.any(np.diff(anchors) <= 1e-9):
            raise ValueError("Repeated interpolation anchor")
        mask = (times >= anchors[0]) & (times <= anchors[-1])
        q = times[mask]
        if np.any(np.isfinite(support[mask])):
            raise ValueError("Overlapping reconstruction support")
        y = values[indices]
        out[mask] = (np.stack([np.interp(q, anchors, y[:, j]) for j in range(2)], -1)
                     if linear else PchipInterpolator(anchors, y, axis=0, extrapolate=False)(q))
        # Cubic segment i uses its endpoint derivatives and at most i+2.
        # At exact anchors the polynomial value only needs that anchor.
        right = np.minimum(np.searchsorted(anchors, q), len(anchors)-1)
        exact = anchors[right] == q
        latest = np.minimum(right + (~exact & ~np.full(q.shape, linear)), len(anchors)-1)
        support[mask] = end[indices[latest]]
    if np.any(out < np.array([-1, 0])-1e-10) or np.any(out > 1+1e-10):
        raise ValueError("Interpolator exceeded VA domain")
    return Reconstruction(np.clip(out, [-1, 0], [1, 1]), support)


def subset(data, mask):
    return replace(data, keys=[k for k, keep in zip(data.keys, mask, strict=True) if keep],
                   source=data.source[mask], rec=data.rec[mask], future=data.future[mask],
                   owner=data.owner[mask], features={k: v[mask] for k, v in data.features.items()},
                   trend={k: v[mask] for k, v in data.trend.items()}, masks=data.masks[mask])


def with_reconstructed_targets(data, reconstruction):
    """Produce P on the same keys; reconstructed recognition labels remain supervision."""
    if reconstruction.shape != (len(data.keys), 20, 2):
        raise ValueError("Expected matched history/future target grid")
    mask = np.isfinite(reconstruction).all(axis=(1, 2))
    if not mask.any():
        raise ValueError("No common supported windows")
    native = subset(data, mask)
    return native, replace(native, rec=reconstruction[mask, 9], future=reconstruction[mask, 10:]), mask
