"""Verify recovered OMG source files against canonical annotation time bounds.

Checks filename/source identity, ffprobe stream metadata, short actual A/V decode,
annotation interval coverage. Does NOT establish semantic timestamp alignment.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
from collections import defaultdict, Counter
from pathlib import Path

from .media_recovery import existing_media, read_sources


def annotation_ranges(path: Path) -> dict[str, dict]:
    """Return source-level annotation extrema; accept only finite valid intervals."""
    result: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = row["source_id"].strip()
            start, end = float(row["start_time"]), float(row["end_time"])
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
                raise ValueError(f"Invalid annotation interval for {sid}")
            record = result.setdefault(sid, {"max_annotation_end_seconds": 0.0,
                                             "min_annotation_start_seconds": math.inf,
                                             "utterance_count": 0, "sequence_ids": set()})
            record["max_annotation_end_seconds"] = max(record["max_annotation_end_seconds"], end)
            record["min_annotation_start_seconds"] = min(record["min_annotation_start_seconds"], start)
            record["utterance_count"] += 1
            record["sequence_ids"].add((row["partition"], row["sequence_id"]))
    return result


def probe(path: Path, ffprobe: str = "ffprobe") -> dict:
    cmd = [ffprobe, "-v", "error", "-show_entries",
           "format=duration:stream=index,codec_type,codec_name,width,height", "-of", "json", str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=60, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "reason": type(exc).__name__}
    if result.returncode:
        return {"ok": False, "reason": f"ffprobe_exit_{result.returncode}"}
    try:
        payload = json.loads(result.stdout)
        duration = float(payload.get("format", {}).get("duration", "nan"))
        streams = payload.get("streams", [])
    except (ValueError, TypeError, AttributeError):
        return {"ok": False, "reason": "malformed_probe_output"}
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    valid = math.isfinite(duration) and duration > 0
    return {"ok": valid, "reason": "ok" if valid else "invalid_duration",
            "duration_seconds": duration if valid else None,
            "has_video": has_video, "has_audio": has_audio,
            "video_codec": next((s.get("codec_name") for s in streams if s.get("codec_type") == "video"), ""),
            "audio_codec": next((s.get("codec_name") for s in streams if s.get("codec_type") == "audio"), "")}


def decode_sample(path: Path, ffmpeg: str = "ffmpeg", seconds: float = 5.0) -> bool:
    """Decode first N seconds of both streams; no output files written."""
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-xerror",
           "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-t", str(seconds),
           "-f", "null", "-"]
    try:
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=max(60, int(seconds * 20)), check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def verify(canonical_csv: Path, media_root: Path, reports_dir: Path,
           ffprobe: str = "ffprobe", ffmpeg: str = "ffmpeg", decode_seconds: float = 5.0) -> dict:
    if decode_seconds <= 0:
        raise ValueError("decode_seconds must be positive")
    sources = read_sources(canonical_csv)
    ranges = annotation_ranges(canonical_csv)
    results = []
    for src in sources:
        sid = src["source_id"]
        files = existing_media(media_root, sid)
        interval = ranges[sid]
        record = {"source_id": sid, "partitions": src["partitions"],
                  "utterance_count": interval["utterance_count"],
                  "sequence_count": len(interval["sequence_ids"]),
                  "file_count": len(files), "media_path": "",
                  "duration_seconds": "", "max_annotation_end_seconds": interval["max_annotation_end_seconds"],
                  "has_video": "", "has_audio": "", "video_codec": "", "audio_codec": "",
                  "decode_first_seconds": "", "duration_covers_annotations": "", "status": ""}
        if not files:
            record["status"] = "missing"
        elif len(files) > 1:
            record["status"] = "ambiguous_files"
        else:
            file = files[0]
            record["media_path"] = file.as_posix()
            info = probe(file, ffprobe)
            if not info["ok"]:
                record["status"] = "probe_failed"
            else:
                duration = info["duration_seconds"]
                record.update({"duration_seconds": duration,
                               "has_video": info["has_video"], "has_audio": info["has_audio"],
                               "video_codec": info["video_codec"], "audio_codec": info["audio_codec"],
                               "duration_covers_annotations": duration + 1e-3 >= interval["max_annotation_end_seconds"]})
                if not info["has_video"] or not info["has_audio"]:
                    record["status"] = "missing_required_stream"
                else:
                    decoded = decode_sample(file, ffmpeg, decode_seconds)
                    record["decode_first_seconds"] = decoded
                    if not decoded:
                        record["status"] = "decode_failed"
                    elif not record["duration_covers_annotations"]:
                        record["status"] = "annotation_out_of_duration"
                    else:
                        record["status"] = "basic_verified"
        results.append(record)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "omg_media_verification.csv"
    with report_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]) if results else ["source_id", "status"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    counts = dict(sorted(Counter(row["status"] for row in results).items()))
    payload = {"schema_version": "1.0", "source_count": len(results),
               "status_counts": counts, "basic_verified_count": counts.get("basic_verified", 0),
               "verified_utterance_count": sum(row["utterance_count"] for row in results if row["status"] == "basic_verified"),
               "decode_sample_seconds": decode_seconds,
               "notes": ["Basic verification means streams, first-seconds decoding and duration coverage only.",
                         "It does not prove source-video temporal alignment, full-file decodability, or leakage-free splits.",
                         "The two output files are deterministic for unchanged source files and tool versions except platform path representation."]}
    (reports_dir / "omg_media_verification_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
