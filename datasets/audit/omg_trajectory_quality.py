"""Read-only OMG target-support and window-feasibility diagnostic.

This audit is NOT a causal window builder and does not approve any T/H choice.
"""
from __future__ import annotations

import csv
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path


def load_csv(path: Path, fields: set[str]):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def _number(value, description):
    try:
        value = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {description}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {description}")
    return value


def _write_csv(path, records, fields):
    with path.open("w", encoding="utf-8", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def audit(canonical_csv: Path, targets_csv: Path, reports_dir: Path,
          *, frequency_hz: float, candidates: list[dict], gap_threshold_seconds: float) -> dict:
    frequency_hz = _number(frequency_hz, "frequency_hz")
    gap_threshold_seconds = _number(gap_threshold_seconds, "gap_threshold_seconds")
    if frequency_hz <= 0 or gap_threshold_seconds <= 0:
        raise ValueError("Frequency and threshold must be positive")
    if not candidates or any(not isinstance(c, dict) for c in candidates):
        raise ValueError("Provide diagnostic window candidates")
    for c in candidates:
        if set(c) != {"name", "observation_steps", "forecast_steps", "stride_steps"}:
            raise ValueError("Candidate must contain name, observation_steps, forecast_steps, stride_steps")
        if not c["name"] or any(type(c[k]) is not int or c[k] < 1 for k in ("observation_steps", "forecast_steps", "stride_steps")):
            raise ValueError("Candidate dimensions/stride must be positive integers")
    if len(set(c["name"] for c in candidates)) != len(candidates):
        raise ValueError("Duplicate candidate names")

    raw = load_csv(canonical_csv, {"partition", "sequence_id", "source_id", "sample_id", "start_time", "end_time"})
    target = load_csv(targets_csv, {"partition", "sequence_id", "source_id", "frame_index", "time_seconds", "valence", "arousal", "target_origin"})
    anchors = defaultdict(list)
    ids = defaultdict(set)
    for row in raw:
        key = (row["partition"], row["sequence_id"])
        start, end = (_number(row[x], x) for x in ("start_time", "end_time"))
        if start < 0 or end <= start:
            raise ValueError(f"Invalid utterance interval in {key}")
        anchors[key].append((start + end) / 2)
        ids[key].add(row["source_id"])
    frames = defaultdict(list)
    for row in target:
        key = (row["partition"], row["sequence_id"])
        idx = int(row["frame_index"])
        t = _number(row["time_seconds"], "time_seconds")
        for col in ("valence", "arousal"):
            _number(row[col], col)
        if row["target_origin"] != "retrospective_interpolation":
            raise ValueError(f"Unexpected target origin for {key}")
        frames[key].append((idx, t))
        ids[key].add(row["source_id"])

    missing_groups = set(frames) - set(anchors)
    if missing_groups:
        raise ValueError(f"Target sequences not present in canonical data: {list(missing_groups)[:3]}")
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    frame_rows = []
    sequence_rows = []
    candidate_counts = {c["name"]: {"complete_windows": 0, "strict_gap_windows": 0, "sequences_with_complete_windows": 0,
                                     "sequences_with_strict_gap_windows": 0, "train_complete": 0, "validation_complete": 0,
                                     "train_strict": 0, "validation_strict": 0} for c in candidates}
    gap_records = []

    for key in sorted(anchors):
        if len(ids[key]) != 1:
            raise ValueError(f"Source mismatch in sequence {key}: {ids[key]}")
        a = sorted(anchors[key])
        if len(a) < 2 or any((right - left) <= 1e-9 for left, right in zip(a, a[1:])):
            raise ValueError(f"Need >=2 distinct anchors for {key}")
        fs = sorted(frames.get(key, []))
        if any(j != i + 1 for (i, _), (j, _) in zip(fs, fs[1:])):
            raise ValueError(f"Discontinuous reconstructed frames in {key}")
        for idx, t in fs:
            if abs(t - idx / frequency_hz) > 1e-3 + 1e-8:
                raise ValueError(f"Frame clock mismatch in {key}")
            if t < a[0] - 1e-6 or t > a[-1] + 1e-6:
                raise ValueError(f"Extrapolated reconstructed frame in {key}")
        gaps = [right-left for left, right in zip(a, a[1:])]
        long_gaps = sum(g > gap_threshold_seconds for g in gaps)
        for g in gaps:
            gap_records.append(g)
        support = []
        for idx, t in fs:
            pos = bisect_left(a, t)
            if pos == 0:
                left, right = a[0], a[1]
            elif pos == len(a):
                left, right = a[-2], a[-1]
            elif abs(a[pos] - t) < 1e-8:
                left = right = a[pos]
            else:
                left, right = a[pos - 1], a[pos]
            bracket_gap = right - left
            nearest_anchor = min(abs(t - a[max(0, pos - 1)]), abs(t - a[min(pos, len(a)-1)]))
            gap_flag = bracket_gap > gap_threshold_seconds
            support.append(not gap_flag)
            frame_rows.append({"partition": key[0], "sequence_id": key[1], "source_id": next(iter(ids[key])),
                               "frame_index": idx, "time_seconds": f"{t:.3f}",
                               "nearest_anchor_seconds": f"{nearest_anchor:.6f}",
                               "bracketing_gap_seconds": f"{bracket_gap:.6f}",
                               "long_gap_flag": int(gap_flag)})
        sequence_rows.append({"partition": key[0], "sequence_id": key[1], "source_id": next(iter(ids[key])),
                              "anchor_count": len(a), "frame_count": len(fs),
                              "max_midpoint_gap_seconds": f"{max(gaps):.6f}",
                              "median_midpoint_gap_seconds": f"{sorted(gaps)[len(gaps)//2]:.6f}",
                              "long_midpoint_gap_count": long_gaps,
                              "long_gap_frames": sum(not x for x in support)})
        # CASE convention: stored K labels overlap observed T, not T+K+H.
        for c in candidates:
            t_steps, h_steps, stride = (c[x] for x in ("observation_steps", "forecast_steps", "stride_steps"))
            # These candidate windows cover T observation plus H future time steps.
            # A strict window requires all target steps not to span large anchor gaps.
            starts = range(0, max(0, len(fs) - t_steps - h_steps + 1), stride)
            complete = len(starts)
            strict = sum(all(support[start:start + t_steps + h_steps]) for start in starts)
            stats = candidate_counts[c["name"]]
            stats["complete_windows"] += complete
            stats["strict_gap_windows"] += strict
            stats["sequences_with_complete_windows"] += complete > 0
            stats["sequences_with_strict_gap_windows"] += strict > 0
            if key[0] in ("train", "validation"):
                stats[f"{key[0]}_complete"] += complete
                stats[f"{key[0]}_strict"] += strict

    _write_csv(reports_dir / "omg_trajectory_quality_sequences.csv", sequence_rows,
               ["partition", "sequence_id", "source_id", "anchor_count", "frame_count", "max_midpoint_gap_seconds",
                "median_midpoint_gap_seconds", "long_midpoint_gap_count", "long_gap_frames"])
    _write_csv(reports_dir / "omg_trajectory_quality_frames.csv", frame_rows,
               ["partition", "sequence_id", "source_id", "frame_index", "time_seconds", "nearest_anchor_seconds",
                "bracketing_gap_seconds", "long_gap_flag"])
    rows = [{"candidate": name, **stats} for name, stats in candidate_counts.items()]
    _write_csv(reports_dir / "omg_temporal_candidate_feasibility.csv", rows,
               ["candidate", "complete_windows", "strict_gap_windows", "sequences_with_complete_windows",
                "sequences_with_strict_gap_windows", "train_complete", "validation_complete", "train_strict", "validation_strict"])
    result = {"schema_version": "1.0", "frequency_hz": frequency_hz,
              "gap_threshold_seconds": gap_threshold_seconds, "canonical_utterances": len(raw),
              "sequence_count": len(sequence_rows), "reconstructed_frames": len(frame_rows),
              "long_gap_frame_count": sum(int(x["long_gap_flag"]) for x in frame_rows),
              "sequences_with_long_gaps": sum(int(x["long_midpoint_gap_count"]) > 0 for x in sequence_rows),
              "candidate_counts": candidate_counts,
              "limitations": ["Diagnostic only: candidates are not selected hyperparameters.",
                              "Long-gap threshold is a sensitivity assumption, not validated label uncertainty.",
                              "Anchor distances are not direct prediction ground truth uncertainty.",
                              "Candidate counts are upper bounds for multimodal training: media eligibility, audio/video alignment and train-validation source overlap are NOT applied.",
                              "Full-sequence PCHIP uses future annotation anchors and must not enter causal model history inputs."]}
    (reports_dir / "omg_trajectory_quality_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
