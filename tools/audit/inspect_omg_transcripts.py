"""Audit OMG transcript joins and test-partition identities.

Read-only with respect to source data. Emits aggregate diagnostics only.
Usage:
    python -m tools.audit.inspect_omg_transcripts \
        --dataset-root D:/Datasets/OMG \
        --output reports/omg_transcript_alignment.json
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import pandas as pd


def normalize_source(url: str) -> str:
    parsed = urlparse(str(url).strip())
    host = (parsed.hostname or "").lower()
    if host in {"youtu.be", "www.youtu.be"}:
        return parsed.path.strip("/")
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return parse_qs(parsed.query).get("v", [""])[0]
    return ""


def identity_frame(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["source_id"] = result["link"].map(normalize_source)
    for column in ("video", "utterance"):
        result[column] = result[column].astype("string").str.strip()
    return result


def audit_partition(root: Path, partition: str,
                    annotation_file: str, transcript_file: str) -> dict:
    annotations = identity_frame(pd.read_csv(root / annotation_file))

    transcript_path = root / transcript_file
    # The nominal .tsv file may actually use CSV delimiters.
    with transcript_path.open(encoding="utf-8-sig", newline="") as handle:
        header = handle.readline()
    delimiter = "\t" if "\t" in header else ","

    transcripts = identity_frame(
        pd.read_csv(transcript_path, sep=delimiter)
    )

    keys = ["source_id", "video", "utterance"]
    required = set(keys + ["transcript"])
    if not required.issubset(transcripts.columns):
        raise ValueError(
            f"{transcript_file}: missing {sorted(required - set(transcripts.columns))}"
        )

    annotation_keys = annotations[keys].drop_duplicates()
    transcript_keys = transcripts[keys].drop_duplicates()

    missing = annotation_keys.merge(
        transcript_keys, on=keys, how="left", indicator=True
    )
    extra = transcript_keys.merge(
        annotation_keys, on=keys, how="left", indicator=True
    )

    missing_count = int((missing["_merge"] == "left_only").sum())
    extra_count = int((extra["_merge"] == "left_only").sum())

    text = transcripts["transcript"].fillna("").astype(str).str.strip()

    return {
        "partition": partition,
        "annotation_rows": len(annotations),
        "transcript_rows": len(transcripts),
        "detected_transcript_delimiter": (
            "tab" if delimiter == "\t" else "comma"
        ),
        "annotation_duplicate_keys": int(annotations.duplicated(keys).sum()),
        "transcript_duplicate_keys": int(transcripts.duplicated(keys).sum()),
        "annotation_keys_without_transcript": missing_count,
        "transcript_keys_without_annotation": extra_count,
        "matched_unique_keys": int(len(annotation_keys) - missing_count),
        "empty_transcript_rows": int((text == "").sum()),
        "annotation_sources": int(annotations["source_id"].nunique()),
        "annotation_sequence_ids": int(annotations["video"].nunique()),
        "missing_source_ids": int((annotations["source_id"] == "").sum()),
        "status": "review_required"
        if missing_count or extra_count
        or annotations.duplicated(keys).any()
        or transcripts.duplicated(keys).any()
        else "identity_join_ready",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    specs = [
        ("train", "omg_TrainVideos.csv", "omg_TrainTranscripts.csv"),
        ("validation", "omg_ValidationVideos.csv",
         "omg_ValidationTranscripts.csv"),
        ("test_labeled", "omg_TestVideos_WithLabels.csv",
         "omg_TestTranscripts.tsv"),
        ("test_unlabeled", "omg_TestVideos_WithoutLabels.csv",
         "omg_TestTranscripts.tsv"),
    ]

    results = [
        audit_partition(args.dataset_root, *spec)
        for spec in specs
    ]

    payload = {
        "schema_version": "1.0",
        "purpose": "Read-only transcript identity alignment",
        "partitions": results,
        "note": (
            "Test inventories are diagnostic only; no test data "
            "are approved here for training or model selection."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
