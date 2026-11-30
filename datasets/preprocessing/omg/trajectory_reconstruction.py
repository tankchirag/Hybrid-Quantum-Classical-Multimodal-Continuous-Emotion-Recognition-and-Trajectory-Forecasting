"""Offline OMG VA target reconstruction at 2 Hz, within (partition, sequence_id).

PCHIP-generated curves are synthetic supervised targets, NOT observed causal history.
Never feed these retrospectively reconstructed labels into an evaluation input history.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

REQUIRED = {"partition", "sequence_id", "source_id", "start_time", "end_time", "valence", "arousal", "sample_id"}
DEFAULT_FREQUENCY_HZ = 2.0


def _frequency_step(frequency_hz: float) -> float:
    frequency_hz = float(frequency_hz)
    if not math.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("frequency_hz must be finite and positive")
    return 1.0 / frequency_hz


def _frequency_label(frequency_hz: float) -> str:
    return f"{frequency_hz:g}".replace(".", "p")


def _rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if not REQUIRED.issubset(fields):
            raise ValueError(f"Missing canonical columns: {sorted(REQUIRED - fields)}")
        return list(reader)


def _parse(row, idx):
    try:
        vals = [float(row[k]) for k in ("start_time", "end_time", "valence", "arousal")]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric canonical row {idx}") from exc
    start, end, val, aro = vals
    if not all(map(math.isfinite, vals)) or start < 0 or end <= start or not (-1 <= val <= 1) or not (0 <= aro <= 1):
        raise ValueError(f"Invalid interval or VA range at canonical row {idx}")
    if not row["partition"].strip() or not row["sequence_id"].strip() or not row["sample_id"].strip():
        raise ValueError(f"Missing canonical identity at row {idx}")
    return (start + end) / 2, val, aro


def reconstruct(canonical_csv: Path, reports_dir: Path, *, frequency_hz: float = DEFAULT_FREQUENCY_HZ) -> dict:
    """Write one non-extrapolated trajectory per sequence with >=2 distinct anchor midpoints.

    Single-anchor sequences are not invented as trajectories; stored in skip report.
    Two-anchor sequences use linear interpolation, >=3 use PCHIP. No extrapolation.
    Time grid uses globally aligned 1/frequency_hz ticks inside anchor span.
    """
    dt = _frequency_step(frequency_hz)
    canonical = _rows(Path(canonical_csv))
    groups: dict[tuple[str, str], list[tuple[float, float, float, dict]]] = {}
    sources: dict[tuple[str, str], set[str]] = {}
    for idx, row in enumerate(canonical, start=2):
        t, v, a = _parse(row, idx)
        key = (row["partition"].strip(), row["sequence_id"].strip())
        groups.setdefault(key, []).append((t, v, a, row))
        sources.setdefault(key, set()).add(row["source_id"].strip())

    trajectory = []
    sequence_summary = []
    methods = Counter()
    for partition, sequence_id in sorted(groups):
        key = (partition, sequence_id)
        points = sorted(groups[key], key=lambda z: (z[0], z[3]["sample_id"]))
        if len(sources[key]) != 1:
            raise ValueError(f"Multiple source IDs within sequence {key}")
        times = np.array([p[0] for p in points], dtype=np.float64)
        vals = np.array([[p[1], p[2]] for p in points], dtype=np.float64)
        if len(times) > 1 and np.any(np.diff(times) <= 1e-9):
            raise ValueError(f"Duplicate/non-increasing anchor times in {key}")
        method = "single_anchor_skipped" if len(times) < 2 else ("linear_two_anchors" if len(times) == 2 else "pchip")
        methods[method] += 1
        # Ceil/floor with tiny tolerance for stable representation at half-second boundaries.
        start_tick = math.ceil((times[0] - 1e-9) / dt)
        stop_tick = math.floor((times[-1] + 1e-9) / dt)
        grid = dt * np.arange(start_tick, stop_tick + 1, dtype=np.float64) if len(times) >= 2 and stop_tick >= start_tick else np.empty(0)
        if method == "pchip" and len(grid):
            out = np.stack([PchipInterpolator(times, vals[:, i], extrapolate=False)(grid) for i in (0, 1)], axis=1)
        elif method == "linear_two_anchors" and len(grid):
            out = np.stack([np.interp(grid, times, vals[:, i]) for i in (0, 1)], axis=1)
        else:
            out = np.empty((0, 2))
        if len(out) and (not np.isfinite(out).all() or np.any(out[:, 0] < -1 - 1e-9) or np.any(out[:, 0] > 1 + 1e-9) or np.any(out[:, 1] < -1e-9) or np.any(out[:, 1] > 1 + 1e-9)):
            raise ValueError(f"Interpolation leaves valid VA domain: {key}")
        # Only suppress floating-point round-off, do not distort reconstructed values.
        out = np.column_stack((np.clip(out[:, 0], -1, 1), np.clip(out[:, 1], 0, 1))) if len(out) else out
        for tick, t, (v, a) in zip(range(start_tick, stop_tick + 1), grid, out):
            trajectory.append(dict(partition=partition, source_id=next(iter(sources[key])), sequence_id=sequence_id,
                                   frame_index=tick, time_seconds=f"{t:.3f}", valence=f"{v:.9f}", arousal=f"{a:.9f}",
                                   anchor_count=len(times), method=method, target_origin="retrospective_interpolation"))
        sequence_summary.append(dict(partition=partition, source_id=next(iter(sources[key])), sequence_id=sequence_id,
                                     utterance_count=len(points), anchor_count=len(times), method=method,
                                     first_anchor_seconds=float(times[0]), last_anchor_seconds=float(times[-1]),
                                     output_frame_count=len(grid)))

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    fields = ["partition", "source_id", "sequence_id", "frame_index", "time_seconds", "valence", "arousal", "anchor_count", "method", "target_origin"]
    with (reports_dir / f"omg_pchip_{_frequency_label(frequency_hz)}hz_targets.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(trajectory)
    sfields = ["partition", "source_id", "sequence_id", "utterance_count", "anchor_count", "method", "first_anchor_seconds", "last_anchor_seconds", "output_frame_count"]
    with (reports_dir / "omg_pchip_sequence_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sfields)
        writer.writeheader()
        writer.writerows(sequence_summary)
    summary = dict(schema_version="1.0", frequency_hz=float(frequency_hz), time_step_seconds=dt,
                   canonical_utterance_count=len(canonical), sequence_count=len(groups),
                   reconstructed_frame_count=len(trajectory), method_counts=dict(sorted(methods.items())),
                   partition_frame_counts=dict(sorted(Counter(r["partition"] for r in trajectory).items())),
                   notes=["Interpolated values are derived retrospectively from labels and are not ground-truth frame annotations.",
                          "No extrapolation beyond first/last utterance midpoint; singleton sequences skipped.",
                          "Train and validation sequences never share interpolation fits.",
                          "Do not use retrospectively reconstructed labels as causal forecasting inputs or treat grid samples as independent measurements."])
    (reports_dir / "omg_pchip_2hz_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
