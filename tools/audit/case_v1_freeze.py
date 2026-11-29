
#!/usr/bin/env python3
"""Freeze CASE-V1 benchmark provenance without changing experiment code.

Purpose
-------
Create a timestamped, immutable-by-convention research evidence directory
containing:

1. Exact copies and SHA-256 hashes of benchmark source/config files.
2. Git branch, HEAD, working-tree status and source differences.
3. Python and key machine-learning package versions.
4. CASE-V1 processed NPZ file hashes and metadata.
5. Fold-manifest hash and existing B1/B2 protocol file hashes.
6. A machine-readable provenance manifest.

This is a read-only audit of existing project inputs. Only the new
provenance output directory is written.

Run from the repository root:
    python -m tools.audit.case_v1_freeze

Do not interpret this snapshot as proof of the historical source state
used by previously completed jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any


# Files required to reconstruct the current experiment implementation.
REQUIRED_SOURCES = (
    "training/train_case_four_method_cv.py",
    "training/train_case_b2_fixed_mse_safe.py",
    "training/train_case_b2_fixed_no_history.py",
    "training/base_training_script.py",
    "training/trainer.py",
    "training/metrics.py",
    "training/losses.py",
    "datasets/adapters/case_training_adapter.py",
    "datasets/wrappers/case_training_dataset.py",
    "datasets/preprocessing/temporal_contract.py",
    "models/wrappers/baseline_b1.py",
    "models/wrappers/baseline_b2.py",
    "models/wrappers/baseline_b3.py",
    "models/wrappers/qsal.py",
    "models/fusion/classical_fusion.py",
    "models/fusion/unified_concat_fusion.py",
    "models/fusion/pqc_fusion.py",
    "models/fusion/qsal_fusion.py",
    "quantum/unified_pqc.py",
    "configs/datasets/case.yaml",
    "configs/case_b1.yaml",
    "configs/case_b2.yaml",
    "configs/case_b3.yaml",
    "configs/case_qsal.yaml",
    "slurm/case_four_method_train.sbatch",
)

FOLD_MANIFEST = (
    "runs/case_b2_cv_folds/20261126/fold_manifest.json"
)

DATA_DIRECTORY = "datasets/case_processed/samples"

PACKAGE_NAMES = (
    "torch",
    "numpy",
    "pennylane",
    "pennylane-lightning",
    "scipy",
    "pandas",
    "pyyaml",
)


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 without loading it all into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def run_git(root: Path, *arguments: str) -> str:
    """Execute a read-only Git command and return its stdout."""
    result = subprocess.run(
        ["git", *arguments],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def get_environment() -> dict[str, Any]:
    """Record interpreter, operating system and installed package versions."""
    packages: dict[str, str | None] = {}

    for name in PACKAGE_NAMES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }


def snapshot_sources(
    root: Path,
    destination: Path,
) -> dict[str, str]:
    """Copy required sources and record their content hashes.

    Raises
    ------
    FileNotFoundError
        If any mandatory source is missing.
    """
    missing = [
        relative
        for relative in REQUIRED_SOURCES
        if not (root / relative).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required benchmark sources are missing:\n"
            + "\n".join(missing)
        )

    hashes: dict[str, str] = {}

    for relative in REQUIRED_SOURCES:
        source = root / relative
        target = destination / "source_snapshot" / relative

        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

        original_hash = sha256_file(source)
        copied_hash = sha256_file(target)

        if original_hash != copied_hash:
            raise RuntimeError(
                f"Source snapshot verification failed: {relative}"
            )

        hashes[relative] = original_hash

    return hashes


def inventory_npz(root: Path) -> dict[str, Any]:
    """Hash existing CASE-V1 samples without opening sealed test data.

    This records file bytes only. It does not load arrays, labels or
    subject-level measurements from participants 26-30.
    """
    directory = root / DATA_DIRECTORY

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Processed CASE directory not found: {directory}"
        )

    files = sorted(directory.glob("*.npz"))

    if not files:
        raise RuntimeError("No CASE-V1 NPZ samples found")

    hashes = {
        str(path.relative_to(root)): sha256_file(path)
        for path in files
    }

    combined = hashlib.sha256()

    for name, digest in hashes.items():
        combined.update(f"{name}\t{digest}\n".encode("utf-8"))

    return {
        "directory": DATA_DIRECTORY,
        "file_count": len(files),
        "combined_sha256": combined.hexdigest(),
        "files": hashes,
    }


def collect_existing_protocols(
    root: Path,
) -> dict[str, str]:
    """Record hashes of existing unified-run protocol JSON files."""
    run_root = root / "runs/case_four_method_cv"

    hashes: dict[str, str] = {}

    for method in ("b1", "b2", "b3", "qsal"):
        method_dir = run_root / method

        if not method_dir.is_dir():
            continue

        for path in sorted(method_dir.glob("fold_*/**/protocol.json")):
            hashes[str(path.relative_to(root))] = sha256_file(path)

    return hashes


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Write a deterministic, human-readable JSON document."""
    path.write_text(
        json.dumps(
            document,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )


def create_freeze(root: Path, output_base: Path) -> Path:
    """Create one unique provenance snapshot for the current repository."""
    root = root.resolve()

    if not (root / ".git").exists():
        # Git worktrees may use a .git file instead of a directory.
        if not (root / ".git").is_file():
            raise RuntimeError("Run from the Git repository root")

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    destination = output_base.resolve() / f"freeze_{timestamp}"

    # Fail rather than overwrite a previous experiment snapshot.
    destination.mkdir(parents=True, exist_ok=False)

    source_hashes = snapshot_sources(root, destination)

    git_info = {
        "head": run_git(root, "rev-parse", "HEAD"),
        "branch": run_git(root, "branch", "--show-current"),
        "status_porcelain": run_git(
            root, "status", "--porcelain=v1"
        ),
    }

    # Preserve the exact current tracked-file changes as evidence.
    git_diff = run_git(
        root, "diff", "--binary", "--", "."
    )

    (destination / "working_tree.patch").write_text(
        git_diff + "\n",
        encoding="utf-8",
    )

    manifest_path = root / FOLD_MANIFEST

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Fold manifest is missing: {manifest_path}"
        )

    result = {
        "schema_version": "1.0",
        "created_utc": timestamp,
        "research_protocol": "CASE-V1-retrospective",
        "research_status": "preliminary-fixed-budget",
        "historical_provenance_verified": False,
        "source_git": git_info,
        "source_sha256": source_hashes,
        "fold_manifest": {
            "path": FOLD_MANIFEST,
            "sha256": sha256_file(manifest_path),
        },
        "processed_dataset": inventory_npz(root),
        "existing_protocol_sha256": collect_existing_protocols(root),
        "environment": get_environment(),
        "study_constraints": {
            "methods": ["b1", "b2", "b3", "qsal"],
            "development_subjects": "1-25",
            "sealed_test_subjects": "26-30",
            "history_steps": 120,
            "forecast_steps": 20,
            "ground_truth_emotion_history_input": False,
            "epochs": 3,
            "batch_size": 8,
            "learning_rate": 0.0001,
            "weight_decay": 0.0001,
            "gradient_clip": 0.5,
            "seed": 42,
            "preprocessing": "CASE-V1-existing-retrospective",
        },
    }

    write_json(destination / "provenance.json", result)

    # Verify the snapshot manifest can be parsed.
    with (destination / "provenance.json").open(
        encoding="utf-8"
    ) as stream:
        json.load(stream)

    return destination


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Freeze CASE-V1 source and experiment provenance"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root (default: current directory)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "runs/case_four_method_cv/provenance"
        ),
        help="Base directory for timestamped audit snapshots",
    )
    args = parser.parse_args()

    output = args.output
    if not output.is_absolute():
        output = args.root / output

    destination = create_freeze(args.root, output)

    print("\nCASE-V1 provenance snapshot created successfully")
    print(f"Directory : {destination}")
    print(f"Manifest  : {destination / 'provenance.json'}")
    print(f"Source    : {destination / 'source_snapshot'}")
    print(f"Git diff  : {destination / 'working_tree.patch'}")
    print("\nNo training or dataset modification was performed.")


if __name__ == "__main__":
    main()
