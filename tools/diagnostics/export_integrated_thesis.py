"""Export and verify the tracked Markdown snapshot of an integration commit."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from thesis_documentation_export import SENSITIVE, tree


BRANCH = "integration/shared-framework"
MANIFEST = "EXPORT_MANIFEST.json"
REQUIRED = {
    "THESIS_DOCUMENTATION_INDEX.md",
    "docs/research/Original_Thesis_Expose_Text.md",
    *(
        f"docs/research/{name}_2026-12-10.md"
        for name in (
            "Repository_Worktree_Branch_Consolidation_Report",
            "Thesis_Generalization_Validation_Forecasting_Status",
            "Thesis_End_to_End_Implementation_Training_Evaluation_Status",
            "Thesis_Completion_Roadmap",
        )
    ),
    *(
        f"docs/research/{name}_v1.md"
        for name in (
            "Autonomous_Performance_Bottleneck_Investigation",
            "Recognition_First_Generalization_and_Forecasting_Research",
            "CASE_Recognition_Forecasting_and_Literature_Benchmark",
            "Autonomous_Generalization_Validation_and_Forecasting_Resolution",
        )
    ),
}


def git(*args):
    return subprocess.check_output(["git", *args])


def digest(body):
    return hashlib.sha256(body).hexdigest()


def encode(record):
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def export(revision, date, destination, archive_name=None, *, required=(), timestamp=None):
    commit = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    if git("rev-parse", f"refs/heads/{BRANCH}").decode().strip() != commit:
        raise ValueError(f"{commit} is not the local {BRANCH} tip")
    worktree = git("rev-parse", "--show-toplevel").decode().strip()
    files, excluded = {}, []
    for mode, oid, path in tree(commit):
        if not path.lower().endswith((".md", ".markdown")):
            continue
        parts = path.split("/")
        if any(part in {"", ".", ".."} for part in parts) or "\\" in path:
            raise ValueError(f"Unsafe archive path {path!r}")
        if mode not in {"100644", "100755"} or set(parts).intersection(
            {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
        ):
            excluded.append({"path": path, "reason": "non-regular file or dependency/cache"})
            continue
        body = git("cat-file", "blob", oid)
        if not body.strip() or SENSITIVE.search(body):
            raise ValueError(f"Unexpected empty or sensitive Markdown {path}")
        files[path] = body
    missing = (REQUIRED | set(required)) - files.keys()
    if missing:
        raise ValueError(f"Missing required documents: {sorted(missing)}")

    with TemporaryDirectory(dir=destination, prefix=".verify-thesis-") as directory:
        temporary = Path(directory)
        candidate = temporary / "export.zip"
        with ZipFile(candidate, "x") as package:
            for path, body in sorted(files.items()):
                package.writestr(ZipInfo(path), body, compress_type=ZIP_DEFLATED, compresslevel=7)
            rows = [
                {"path": entry.filename, "bytes": entry.file_size,
                 "compressed_bytes": entry.compress_size, "sha256": digest(files[entry.filename])}
                for entry in package.infolist()
            ]
            manifest = {
                "generation_date": date, "branch": BRANCH, "commit": commit,
                "source_worktree": worktree, "markdown_documents": len(rows),
                "markdown_bytes": sum(row["bytes"] for row in rows),
                "compressed_markdown_bytes": sum(row["compressed_bytes"] for row in rows),
                "excluded": excluded, "missing_required_documents": [],
                "scope": "Regular Markdown blobs at the exact commit, with original paths",
                "files": rows,
            }
            if timestamp is not None:
                manifest["generation_timestamp"] = timestamp
            package.writestr(ZipInfo(MANIFEST), encode(manifest), compress_type=ZIP_DEFLATED)
        with ZipFile(candidate) as package:
            expected = set(files) | {MANIFEST}
            if (set(package.namelist()) != expected or len(package.namelist()) != len(expected)
                    or package.testzip() is not None
                    or json.loads(package.read(MANIFEST)) != manifest):
                raise ValueError("Archive index, manifest or CRC validation failed")
            package.extractall(temporary / "extracted")
            for row in rows:
                extracted = temporary / "extracted" / PurePosixPath(row["path"])
                if digest(extracted.read_bytes()) != row["sha256"]:
                    raise ValueError(f"Extraction hash mismatch: {row['path']}")
        stem = archive_name or f"Thesis_Complete_Research_Documentation_{date}"
        version = 1
        while True:
            name = stem if version == 1 else f"{stem}_v{version}"
            output = destination / (name + ".zip")
            receipt = destination / (name + ".manifest.json")
            if not receipt.exists():
                try:
                    output.hardlink_to(candidate)
                except FileExistsError:
                    pass
                else:
                    break
            version += 1
        manifest.update(archive_path=str(output), archive_bytes=output.stat().st_size,
                        archive_sha256=digest(output.read_bytes()), archive_members=len(expected),
                        verification="passed: CRC, unique paths, required files, extraction, all file hashes")
        with receipt.open("xb") as stream:
            stream.write(encode(manifest))
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--name", help="Archive filename stem without .zip")
    parser.add_argument("--timestamp", help="Export generation timestamp with timezone")
    parser.add_argument("--require", action="append", default=[], help="Additional required Markdown path")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date):
        parser.error("--date must be YYYY-MM-DD")
    if args.name and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("--name must be a basename without an extension")
    export(args.commit, args.date, args.destination.resolve(), args.name,
           required=args.require, timestamp=args.timestamp)
