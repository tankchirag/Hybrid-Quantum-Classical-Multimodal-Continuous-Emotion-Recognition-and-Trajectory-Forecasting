"""Utterance-level OMG media eligibility from canonical annotations + source verification.

Basic eligibility is not proof of source/label temporal alignment or a valid split.
No media is copied, decoded or modified here.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

REQUIRED_CANONICAL = {"source_id", "sequence_id", "partition", "start_time", "end_time"}
REQUIRED_VERIFICATION = {"source_id", "status", "media_path", "duration_seconds", "has_video", "has_audio", "decode_first_seconds"}
TOLERANCE_SECONDS = 1e-3  # Matches verification.py


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        return headers, list(reader)


def _flag(value: str | bool | None) -> bool:
    return str(value).strip().lower() == "true"


def build_eligibility(canonical_csv: Path, verification_csv: Path, reports_dir: Path) -> dict:
    """Write ordered per-utterance eligibility and aggregate source-independent counts.

    Each canonical row is retained, including missing-media and duration-invalid rows.
    For source-level errors or no A/V decode, all its utterances are ineligible.
    The source-level 'annotation_out_of_duration' status is eligible per utterance
    if its individual interval is fully within the local file duration.
    """
    canonical_fields, canonical = _read_csv(canonical_csv)
    verification_fields, verification = _read_csv(verification_csv)
    missing_c = REQUIRED_CANONICAL - set(canonical_fields)
    missing_v = REQUIRED_VERIFICATION - set(verification_fields)
    if missing_c or missing_v:
        raise ValueError(f"Missing columns: canonical={sorted(missing_c)}, verification={sorted(missing_v)}")
    by_source = {}
    for media in verification:
        sid = media["source_id"].strip()
        if not sid or sid in by_source:
            raise ValueError(f"Missing or duplicate source ID in verification: {sid!r}")
        by_source[sid] = media

    out = []
    for idx, row in enumerate(canonical):
        sid = row["source_id"].strip()
        try:
            start = float(row["start_time"])
            end = float(row["end_time"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Non-numeric annotation interval at row {idx + 2}") from exc
        if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and end > start):
            raise ValueError(f"Invalid annotation interval at row {idx + 2} ({sid})")
        media = by_source.get(sid)
        if media is None:
            raise ValueError(f"Source {sid} missing from verification; rerun verification first")

        status = media["status"].strip()
        duration_text = media["duration_seconds"].strip()
        if duration_text:
            try:
                duration = float(duration_text)
            except ValueError as exc:
                raise ValueError(f"Invalid media duration for {sid}") from exc
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid media duration for {sid}")
        else:
            duration = None

        media_available = bool(media["media_path"].strip()) and status != "missing"
        streams_valid = _flag(media["has_video"]) and _flag(media["has_audio"])
        decoded = _flag(media["decode_first_seconds"])
        within_duration = duration is not None and end <= duration + TOLERANCE_SECONDS

        if status == "missing":
            reason = "missing_media"
        elif status == "ambiguous_files":
            reason = "ambiguous_media_files"
        elif status == "probe_failed":
            reason = "probe_failed"
        elif status == "missing_required_stream" or not streams_valid:
            reason = "missing_required_stream"
        elif status == "decode_failed" or not decoded:
            reason = "decode_failed"
        elif status not in {"basic_verified", "annotation_out_of_duration"}:
            reason = "unrecognized_verification_status"
        elif not within_duration:
            reason = "annotation_out_of_duration"
        else:
            reason = "eligible_basic"
        eligible = reason == "eligible_basic"
        result = dict(row)  # Preserve all canonical columns and original order
        result.update({
            "media_path": media["media_path"],
            "source_verification_status": status,
            "media_duration_seconds": media["duration_seconds"],
            "media_available": str(media_available).lower(),
            "streams_valid": str(streams_valid).lower(),
            "decode_first_seconds": str(decoded).lower(),
            "duration_covered": str(within_duration).lower(),
            "media_eligible_basic": str(eligible).lower(),
            "media_exclusion_reason": "" if eligible else reason,
            "temporal_alignment_verified": "false",  # deliberately never inferred from probe
        })
        out.append(result)

    reports_dir.mkdir(parents=True, exist_ok=True)
    output_csv = reports_dir / "omg_utterance_media_eligibility.csv"
    new_fields = ["media_path", "source_verification_status", "media_duration_seconds",
                  "media_available", "streams_valid", "decode_first_seconds",
                  "duration_covered", "media_eligible_basic", "media_exclusion_reason",
                  "temporal_alignment_verified"]
    overlaps = set(canonical_fields) & set(new_fields)
    if overlaps:
        raise ValueError(f"Canonical schema clashes with eligibility fields: {sorted(overlaps)}")
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=canonical_fields + new_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)

    reasons = Counter("eligible_basic" if row["media_eligible_basic"] == "true"
                      else row["media_exclusion_reason"] for row in out)
    by_partition = {}
    for partition in sorted({row["partition"] for row in out}):
        subset = [row for row in out if row["partition"] == partition]
        by_partition[partition] = {
            "rows": len(subset),
            "eligible_basic": sum(row["media_eligible_basic"] == "true" for row in subset),
        }
    eligible_sources = {row["source_id"] for row in out if row["media_eligible_basic"] == "true"}
    summary = {
        "schema_version": "1.0",
        "canonical_utterance_count": len(out),
        "eligible_basic_utterance_count": reasons.get("eligible_basic", 0),
        "ineligible_utterance_count": len(out) - reasons.get("eligible_basic", 0),
        "eligible_source_count": len(eligible_sources),
        "reason_counts": dict(sorted(reasons.items())),
        "partitions": by_partition,
        "notes": [
            "Eligibility checks source-level first-five-second decode and per-utterance time coverage only.",
            "Not proof of matching audiovisual content, full-file decode, or leakage-free partitions.",
            "No clips or media are modified; every canonical row is preserved.",
        ],
    }
    (reports_dir / "omg_utterance_media_eligibility_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
