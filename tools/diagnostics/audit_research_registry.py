"""Audit whether pinned experimental code and evidence are recoverable from Git."""
import argparse
from importlib.metadata import distributions
import platform
import sys
from pathlib import Path
import subprocess

from tools.diagnostics.omg_expressive_information import json_out, read_json, sha


def git(root, *args):
    return subprocess.run(("git", *args), cwd=root, capture_output=True, text=True, check=False)


def weight_paths(value):
    """Extract evidence paths without inspecting checkpoint contents."""
    if isinstance(value, dict):
        for item in value.values():
            yield from weight_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from weight_paths(item)
    elif isinstance(value, str) and value.startswith("/") and value.endswith((".pt", ".pth", ".ckpt")):
        yield value


def audit(root, registry):
    result = []
    for entry in registry:
        status = {}
        ref = entry["commit"]
        if ref != "publication":
            commit = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}")
            if commit.returncode:
                raise ValueError(f"Unknown experiment commit {ref}")
            ref = commit.stdout.strip()
        for role, files in entry["artifacts"].items():
            status[role] = []
            for name in files:
                p = (root / name).resolve()
                if not p.is_relative_to(root):
                    raise ValueError("Artifact outside repository")
                tracked = not git(root, "ls-files", "--error-unmatch", "--", name).returncode
                at_ref = (not git(root, "cat-file", "-e", f"{ref}:{name}").returncode
                          if ref != "publication" else None)
                status[role].append({"path": name, "tracked": tracked, "at_recorded_commit": at_ref,
                                     "present": p.is_file()})
        candidates = set()
        for item in status.get("checkpoint", []):
            if item["present"]:
                candidates.update(weight_paths(read_json(root / item["path"])))
        commands = []
        for item in status.get("report", []):
            if item["present"]:
                for line in (root / item["path"]).read_text().splitlines():
                    if line.lstrip().startswith(("sbatch ", "python ", "python3 ", '"$PROJECT_PYTHON"', "srun ")):
                        commands.append(line.strip())
        result.append({**entry, "resolved_commit": ref, "status": status, "documented_command_first_lines": commands, "checkpoint_paths": {
            "absolute_records": len(candidates), "visible_paths": sum(Path(p).is_file() for p in candidates),
            "scope": "Presence only; historical bytes are not rehashed here"}})
    return result


def recover(root, config):
    recovered = {}
    for entry in config:
        rows = read_json(root / entry["manifest"])
        if "collection" in entry:
            rows = rows[entry["collection"]]
        base = Path(entry["root"]).resolve(strict=True)
        recovered[entry["id"]] = []
        for record in rows:
            path = (base / entry["template"].format(**record)).resolve(strict=True)
            if not path.is_relative_to(base):
                raise ValueError("Checkpoint outside configured run root")
            selected = record.get(entry.get("digest_container"), record)
            expected = selected["checkpoint_sha256"]
            if sha(path) != expected:
                raise ValueError(f"Historical weight hash mismatch: {path}")
            recovered[entry["id"]].append({"path": str(path), "sha256": expected,
                                          "epoch": selected["epoch"]})
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--registry", type=Path)
    mode.add_argument("--recover", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    if args.recover:
        env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
               "packages": sorted({d.metadata["Name"]: d.version for d in distributions()}.items())}
        json_out(args.out, {"checkpoints": recover(root, read_json(args.recover)), "environment": env,
                            "config_sha256": sha(args.recover), "code_sha256": sha(Path(__file__))})
    else:
        json_out(args.out, {"schema": 1, "experiments": audit(root, read_json(args.registry))})


if __name__ == "__main__":
    main()
