"""Export a selective, byte-verified thesis package from committed Git blobs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote, unquote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = "Thesis_AI_Research_Package"
FILENAME = "Thesis_Complete_AI_Research_and_Source_Code_Package_v1.zip"
BRANCH = "integration/shared-framework"
LIMIT = 4 * 1024 * 1024
ALLOWLIST = "tools/thesis_ai_package/sources.json"
TEMPLATES = "tools/thesis_ai_package/"
LANGUAGES = {".py":"python", ".yaml":"yaml", ".yml":"yaml", ".json":"json",
             ".toml":"toml", ".ini":"ini"}
REGULAR = {"100644","100755"}
EXCLUDED = {".git",".venv","venv","qenv","qenv310","__pycache__",".pytest_cache",".mypy_cache",
            ".ruff_cache",".ipynb_checkpoints","node_modules","dist","build","runs","logs",
            "checkpoints",".cache","tmp",".codex",".aws",".agents"}
RESEARCH_SUFFIX = {".md", ".markdown"}
SECRET = re.compile(
    rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|"
    rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|"
    rb"AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{15,}|"
    rb"hf_[A-Za-z0-9]{25,})|"
    rb"(?im:(?:password|api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"][^'\"\n]{8,}['\"])"
)
PRIVATE_PATH = re.compile(rb"/(?:hpc/(?:home|faststorage)|home)/[\w][\w.-]*")
LINK = re.compile(r"\]\(<([^>]+)>\)")
GUIDES = ("README.md","MASTER_INDEX.md","PROJECT_ARCHITECTURE.md",
          "IMPLEMENTATION_PIPELINE_GUIDE.md","SCIENTIFIC_STATUS_AND_LIMITATIONS.md",
          "implementation_guides/CASE_CAUSAL_AND_HISTORY.md",
          "implementation_guides/OMG_NATIVE_AND_RECONSTRUCTION.md")
CONVERGENCE = "docs/research/CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md"
REQUIRED = {
    "THESIS_DOCUMENTATION_INDEX.md", CONVERGENCE,
    "models/fusion/classical_fusion.py", "models/fusion/unified_concat_fusion.py",
    "models/fusion/pqc_fusion.py", "models/fusion/qsal_fusion.py",
    "models/heads/recognition_head.py", "models/heads/forecasting_head.py",
    "models/encoders/audio_encoder.py", "models/encoders/video_encoder.py",
    "models/encoders/text_encoder.py", "models/temporal/transformer_ed.py",
    "training/case_guarded_waveform.py", "training/case_v2_causal_h0_h2.py",
    "training/case_causal_convergence.py", "training/train_omg_full.py",
    "datasets/loaders/omg_native_va_window_dataset.py", "training/metrics.py",
}


def git(*args):
    return subprocess.check_output(["git",*args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe(path):
    if (any(part in {"",".",".."} for part in path.split("/")) or
            "\\" in path or ":" in path or any(ord(char)<32 for char in path)):
        raise ValueError(f"Unsafe archive path: {path!r}")
    return path


def blocked(path):
    parts = PurePosixPath(path).parts
    return (any(part.casefold() in EXCLUDED or part.startswith(".env") for part in parts)
            or parts[-1].casefold().startswith("project_dump."))


def tree(commit):
    entries = {}
    for item in git("ls-tree","-rz",commit).split(b"\0"):
        if item:
            info, raw = item.split(b"\t",1)
            mode, kind, oid = info.decode().split()
            path = raw.decode("utf-8")
            entries[path] = mode,kind,oid
    return entries


def load(entries,path):
    mode,kind,oid = entries[path]
    if mode not in REGULAR or kind!="blob" or blocked(safe(path)):
        raise ValueError(f"Unsafe or non-regular input: {path}")
    data = git("cat-file","blob",oid)
    if not data.strip() or b"\0" in data or SECRET.search(data):
        raise ValueError(f"Empty, binary, or potentially sensitive input: {path}")
    data.decode("utf-8")
    return data


def source_markdown(path, data, commit):
    language = LANGUAGES[PurePosixPath(path).suffix]
    text = data.decode("utf-8")
    fence = "`"*max(3, 1+max(map(len,re.findall(r"`+",text)),default=0))
    header = (
        f"# {'Source' if language=='python' else 'Configuration'}: {path}\n\n"
        f"- Original repository path: `{path}`\n- Language: {language}\n"
        f"- Git revision: `{commit}`\n- Original SHA-256: `{sha(data)}`\n\n"
        f"## Implementation\n\n{fence}{language}\n"
    ).encode()
    return header + data + (b"" if data.endswith(b"\n") else b"\n") + f"{fence}\n".encode(), len(header)


def read_previous(previous):
    with ZipFile(previous) as archive:
        manifest = json.loads(archive.read("EXPORT_MANIFEST.json"))
        expected = {row["path"]:row["sha256"] for row in manifest["files"]}
        names = archive.namelist()
        if (len(names)!=len(set(names)) or set(names)!=(set(expected)|{"EXPORT_MANIFEST.json"})
                or len(expected)!=manifest["markdown_documents"] or archive.testzip() is not None):
            raise ValueError("Invalid previous Markdown archive")
        for path,digest in expected.items():
            safe(path)
            if sha(archive.read(path))!=digest:
                raise ValueError(f"Prior archive hash failure: {path}")
    return expected,manifest["commit"]


def link(label, target):
    return f"[{label}](<{quote(target,safe='/._-')}>)"


def verify_links(files,generated):
    for path in generated:
        for encoded in LINK.findall(files[path].decode()):
            destination = posixpath.normpath(posixpath.join(posixpath.dirname(path),unquote(encoded)))
            if destination not in files:
                raise ValueError(f"Broken generated link in {path}: {destination}")


def directory_tree(entries,included):
    important = ("models","quantum","datasets","tools","training","evaluation","configs","tests","docs","reports")
    lines = ["# Project directory tree", "",
             "Relative paths from the committed Git tree. Bracketed counts give represented tracked files.", "", "```text"]
    for folder in important:
        scoped = [p for p in entries if p.startswith(folder+"/") and not blocked(p)]
        count = sum(p in included for p in scoped)
        parts = Counter()
        for p in scoped:
            if p in included:
                component = p.split("/")[1]
                if p.count("/")>1:
                    parts[component+"/"]+=1
        lines.append(f"{folder}/ [{count} represented]")
        lines.extend(f"  {p} [{n} represented]" for p,n in sorted(parts.items()))
        direct = [p for p in scoped if p in included and p.count("/")==1]
        lines.extend(f"  {PurePosixPath(p).name} [included]" for p in sorted(direct))
    lines.extend(["```","","Individual files are linked in the source and research indexes."])
    return "\n".join(lines)+"\n"


def construct(commit, entries, prior):
    groups = json.loads(load(entries,ALLOWLIST))
    selected = [path for paths in groups.values() for path in paths]
    if len(set(selected))!=len(selected):
        raise ValueError("Duplicate allowlist entry")
    files, originals, research, generated, omitted = {}, {}, {}, set(), defaultdict_lists()
    included = set()
    for path,(mode,kind,_) in sorted(entries.items()):
        ext = PurePosixPath(path).suffix.lower()
        if ext in RESEARCH_SUFFIX and not blocked(path) and mode in REGULAR and kind=="blob":
            body = load(entries,path)
            member = f"research_docs/{path}"
            files[member] = body
            research[path] = sha(body)
            included.add(path)
        elif path not in selected:
            category = ("unselected Python" if ext==".py" and not blocked(path) else
                        "unselected configuration" if path.startswith("configs/") and ext in LANGUAGES else
                        "non-document, generated, private, or unsupported")
            omitted[category].append(path)
    changed = sorted(path for path,digest in prior.items() if research.get(path)!=digest)
    if changed:
        raise ValueError(f"Prior research changed or missing; review explicitly: {changed}")
    missing = REQUIRED-(included|set(selected))
    if missing:
        raise ValueError(f"Missing required content: {sorted(missing)}")
    indexed = ["# Source code and configuration index","","Entries contain the complete tracked files.",""]
    for group, paths in groups.items():
        indexed.extend([f"## {group}",""])
        for path in paths:
            ext = PurePosixPath(path).suffix
            if ext not in LANGUAGES:
                raise ValueError(f"Unsupported allowlist type: {path}")
            body = load(entries,path)
            if PRIVATE_PATH.search(body):
                raise ValueError(f"User-specific absolute path in selected source: {path}")
            category = "source_code" if ext==".py" else "configurations"
            member = f"{category}/{path}.md"
            files[member], start = source_markdown(path,body,commit)
            originals[member] = {"path":path,"bytes":len(body),"sha256":sha(body),"offset":start}
            included.add(path)
            indexed.append(f"- {link(path,member)}")
        indexed.append("")
    def add(path,text):
        files[path] = text.rstrip().encode()+b"\n"
        generated.add(path)
    add("SOURCE_CODE_INDEX.md","\n".join(indexed))
    add("RESEARCH_DOCUMENT_INDEX.md", "# Research document index\n\n"
        +"\n".join(f"- {link(p,'research_docs/'+p)}" for p in sorted(research)))
    add("PROJECT_DIRECTORY_TREE.md",directory_tree(entries,included))
    for guide in GUIDES:
        add(guide,load(entries,TEMPLATES+guide+".in").decode())
    add("manifests/source_file_manifest.md","# Original tracked source checksums\n\n"
        + "\n".join(f"- {link(row['path'],'../'+path)} · `{row['sha256']}` · {row['bytes']} bytes"
                    for path,row in sorted(originals.items())))
    new = sorted(research.keys()-prior.keys())
    add("manifests/omitted_files_summary.md","# Omitted files\n\n"
        + "The archive excludes Git internals, untracked worktree files, generated dumps, environments, raw data, "
        "participant media, logs, SLURM scripts, binaries, checkpoints and generated tables or result payloads. "
        "The tracked tree was the sole source. The adjacent JSON receipt inventories omitted source paths and counts "
        "other excluded tracked entries. Historical Markdown is kept byte for byte; its original references to "
        "external artifacts may require the pinned repository or HPC access.\n\n"
        + "\n".join(f"- {k}: {len(v)} tracked entries" for k,v in omitted.items()))
    add("manifests/verification.md","# Verification contract\n\n"
        f"Source commit `{commit}`. All {len(prior)} prior Markdown checksums matched; {len(new)} current Markdown documents were added. "
        "The adjacent receipt records archive and member hashes. Code fences preserve original bytes, including line endings, "
        "and add a separator newline only where the original has no terminal LF. The verification checks all generated links, "
        "case-insensitive path uniqueness, CRC, extraction, byte equality and original source hashes.\n\n"
        + "\n".join(f"- {link(p,'../research_docs/'+p)}" for p in new))
    add("manifests/archive_contents.md","# Archive contents\n\n"
        + "\n".join(f"- {link(p,'../'+p)}" for p in sorted(set(files)|{"manifests/archive_contents.md"})))
    verify_links(files,generated)
    return files,originals,research,generated,omitted,new


def defaultdict_lists():
    return {name:[] for name in ("unselected Python","unselected configuration",
                                 "non-document, generated, private, or unsupported")}


FIGURE_ROOT = "reports/thesis_visualization_v39"
FIGURE_NAME = re.compile(r"(?:main|appendix|research)/[a-z][a-z0-9-]*\.(?:pdf|png|svg)")


def v39_assets(entries):
    """Include only locked, non-restricted assets from the V3.9 figure catalog."""
    figures = json.loads(load(entries, f"{FIGURE_ROOT}/FIGURE_PROVENANCE.json"))
    assets = {}
    for figure in figures:
        if figure["kind"].startswith("Restricted"):
            raise ValueError(f"Restricted figure in the portable catalog: {figure['id']}")
        for relative, expected in figure["outputs"].items():
            if not FIGURE_NAME.fullmatch(relative):
                raise ValueError(f"Invalid V3.9 figure path: {relative}")
            path = f"{FIGURE_ROOT}/{relative}"
            mode, kind, oid = entries[path]
            if mode not in REGULAR or kind != "blob" or blocked(safe(path)):
                raise ValueError(f"Invalid V3.9 figure source: {path}")
            data = git("cat-file", "blob", oid)
            if sha(data) != expected:
                raise ValueError(f"V3.9 figure SHA-256 mismatch: {path}")
            assets[f"research_docs/{path}"] = data
    catalog = f"{FIGURE_ROOT}/FIGURE_INDEX.md"
    contacts = sorted(path for path in entries if re.fullmatch(
        re.escape(FIGURE_ROOT)+r"/contact_[0-9]+\.png", path))
    for path in contacts:
        mode, kind, oid = entries[path]
        if mode not in REGULAR or kind != "blob":
            raise ValueError(f"Invalid contact sheet: {path}")
        assets[f"research_docs/{path}"] = git("cat-file", "blob", oid)
    gallery = f"{FIGURE_ROOT}/gallery.tex"
    provenance = f"{FIGURE_ROOT}/FIGURE_PROVENANCE.json"
    metric_tables = (
        "reports/guarded_width_v1/historical_seed_summary.csv",
        "reports/case_v2_causal_convergence_v1/train_validation_curves.csv",
        "reports/guarded_width_history_v2/aggregate.csv",
        "reports/guarded_width_history_v2/curves.csv",
        "reports/case_epic_four_method_v1/organizer_metrics.csv",
        "reports/omg_target_protocol_and_quantum_controls_v1/pooled.csv",
    )
    for path in (gallery, provenance, *metric_tables):
        assets[f"research_docs/{path}"] = load(entries, path)
    assets["VISUALIZATION_INDEX.md"] = ("# Thesis V3.9 visualization library\n\n"
        + "\n".join(f"- {link(PurePosixPath(path).name, 'research_docs/'+path)}"
                    for path in (catalog, provenance, gallery, *contacts, *metric_tables)) + "\n").encode()
    return assets



V391_ROOT = "reports/thesis_visualization_v391"


def v391_assets(entries):
    """Add the incremental audit figures and an explicit set of portable tables."""
    catalog = f"{V391_ROOT}/FIGURE_PROVENANCE.json"
    if catalog not in entries:
        return {}
    assets = {}
    for row in json.loads(load(entries,catalog)):
        if row["kind"].startswith("Restricted"):
            raise ValueError(f"Restricted V3.9.1 figure: {row['id']}")
        for relative, expected in row["outputs"].items():
            if not FIGURE_NAME.fullmatch(relative):
                raise ValueError(f"Invalid V3.9.1 figure path: {relative}")
            path = f"{V391_ROOT}/{relative}"
            mode, kind, oid = entries[safe(path)]
            if mode not in REGULAR or kind != "blob":
                raise ValueError(f"Invalid V3.9.1 blob: {path}")
            data = git("cat-file","blob",oid)
            if sha(data) != expected:
                raise ValueError(f"V3.9.1 figure SHA-256 mismatch: {path}")
            assets[f"research_docs/{path}"] = data
    text_files = ("FIGURE_PROVENANCE.json","NUMERIC_AUDIT.json","CASE_WAVEFORM_SUMMARY.csv",
                  "TRAINING_SELECTION_AUDIT.csv","DATASET_SELECTION_EVIDENCE_MATRIX.csv",
                  "DATASET_DECISION_TABLE.tex","gallery.tex")
    for name in text_files:
        path = f"{V391_ROOT}/{name}"
        assets[f"research_docs/{path}"] = load(entries,path)
    paths = sorted(path for path in entries if re.fullmatch(
        re.escape(V391_ROOT)+r"/(?:contact_[0-9]+\.png|insertion_proof\.pdf)", path))
    for path in paths:
        mode, kind, oid = entries[safe(path)]
        if mode not in REGULAR or kind != "blob":
            raise ValueError(f"Invalid V3.9.1 proof file: {path}")
        assets[f"research_docs/{path}"] = git("cat-file","blob",oid)
    guide = f"{V391_ROOT}/THESIS_V310_MANUSCRIPT_INTEGRATION_GUIDE.md"
    paths = [guide, f"{V391_ROOT}/FIGURE_INDEX.md", f"{V391_ROOT}/FIGURE_QUALITY_AUDIT.md", *paths]
    assets["VISUALIZATION_AUDIT_INDEX.md"] = ("# Thesis V3.10 writing handoff\n\n"
        + "\n".join(f"- {link(PurePosixPath(path).name,'research_docs/'+path)}" for path in paths)
        + "\n").encode()
    return assets



V311_ROOT = "reports/thesis_visualization_v311"


def v311_assets(entries):
    """Include the V3.11 additions while preserving both earlier catalogs."""
    catalog = f"{V311_ROOT}/FIGURE_PROVENANCE.json"
    if catalog not in entries:
        return {}
    assets = {}
    for row in json.loads(load(entries,catalog)):
        if row["kind"].startswith("Restricted"):
            raise ValueError(f"Restricted V3.11 figure: {row['id']}")
        for relative, expected in row["outputs"].items():
            if not FIGURE_NAME.fullmatch(relative):
                raise ValueError(f"Invalid V3.11 figure path: {relative}")
            path = f"{V311_ROOT}/{relative}"
            mode, kind, oid = entries[safe(path)]
            if mode not in REGULAR or kind != "blob":
                raise ValueError(f"Invalid V3.11 blob: {path}")
            data = git("cat-file","blob",oid)
            if sha(data) != expected:
                raise ValueError(f"V3.11 figure SHA-256 mismatch: {path}")
            assets[f"research_docs/{path}"] = data
    text_files = ("FIGURE_PROVENANCE.json","CAPACITY_TABLE.csv","SAME_CASE_ERRORS.csv",
                  "OMG_MATCHED_NEURAL.csv","gallery.tex")
    for name in text_files:
        path = f"{V311_ROOT}/{name}"
        assets[f"research_docs/{path}"] = load(entries,path)
    contacts = sorted(path for path in entries if re.fullmatch(
        re.escape(V311_ROOT)+r"/contact_[0-9]+\.png",path))
    for path in contacts:
        mode,kind,oid=entries[safe(path)]
        if mode not in REGULAR or kind!="blob":
            raise ValueError(f"Invalid V3.11 contact sheet: {path}")
        assets[f"research_docs/{path}"]=git("cat-file","blob",oid)
    guide=f"{V311_ROOT}/THESIS_V311_MANUSCRIPT_HANDOFF.md"
    paths=[guide,f"{V311_ROOT}/FIGURE_INDEX.md",*contacts]
    assets["V311_EVIDENCE_INDEX.md"]=("# V3.11 manuscript evidence\n\n"+
        "\n".join(f"- {link(PurePosixPath(path).name,'research_docs/'+path)}" for path in paths)+"\n").encode()
    return assets



def verify_archive(path, files, originals, approved_assets=()):
    with TemporaryDirectory(prefix="thesis-ai-verify-") as directory, ZipFile(path) as archive:
        names = archive.namelist()
        expected = {f"{ROOT}/{p}" for p in files}
        if (set(names)!=expected or len({n.casefold() for n in names})!=len(names)
                or archive.testzip() is not None):
            raise ValueError("Archive members, uniqueness, or CRC failed")
        for name in names:
            if blocked(safe(name)) or (PurePosixPath(name).suffix.lower() not in RESEARCH_SUFFIX
                                      and name.removeprefix(ROOT+"/") not in approved_assets):
                raise ValueError(f"Excluded archive member: {name}")
        archive.extractall(directory)
        for path,body in files.items():
            extracted = (Path(directory)/ROOT/path).read_bytes()
            if extracted!=body:
                raise ValueError(f"Extraction byte mismatch: {path}")
            if path in originals:
                row = originals[path]
                offset = row["offset"]
                raw = extracted[offset:offset+row["bytes"]]
                if sha(raw)!=row["sha256"]:
                    raise ValueError(f"Source content mismatch: {path}")
                expected_text,_ = source_markdown(row["path"],raw,body.split(b"Git revision: `",1)[1].split(b"`",1)[0].decode())
                if extracted!=expected_text:
                    raise ValueError(f"Source fence mismatch: {path}")


def export(revision, previous, destination, archive_name=FILENAME, include_v39=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*\.zip", archive_name):
        raise ValueError("Expected a safe .zip filename")
    commit = git("rev-parse","--verify",revision+"^{commit}").decode().strip()
    if commit!=git("rev-parse",f"refs/heads/{BRANCH}").decode().strip():
        raise ValueError(f"Expected frozen {BRANCH} tip")
    entries = tree(commit)
    prior, prior_commit = read_previous(previous)
    files, originals, research, generated, omitted, new = construct(commit,entries,prior)
    size = sum(map(len,files.values()))
    if size>LIMIT:
        raise ValueError(f"Archive text exceeds {LIMIT} bytes ({size})")
    assets = (v39_assets(entries) | v391_assets(entries) | v311_assets(entries)) if include_v39 else {}
    if assets:
        files.update(assets)
        index = "manifests/archive_contents.md"
        extra_links = "".join(f"- {link(name,'../'+name)}\n" for name in sorted(assets))
        files[index] += extra_links.encode()
        generated.update(name for name in assets if name in {"VISUALIZATION_INDEX.md","VISUALIZATION_AUDIT_INDEX.md","V311_EVIDENCE_INDEX.md"})
        verify_links(files, generated)
    target = destination/archive_name
    receipt = target.with_suffix(".manifest.json")
    if target.exists() or receipt.exists():
        raise FileExistsError(target)
    with NamedTemporaryFile(dir=destination,prefix=".thesis-ai-",suffix=".zip") as candidate:
        with ZipFile(candidate.name,"w") as archive:
            for path,body in sorted(files.items()):
                archive.writestr(ZipInfo(f"{ROOT}/{path}"),body,compress_type=ZIP_DEFLATED,compresslevel=7)
        verify_archive(candidate.name,files,originals,assets)
        archive_bytes = Path(candidate.name).read_bytes()
        manifest = dict(commit=commit,branch=BRANCH,previous_commit=prior_commit,
            previous_research_count=len(prior),new_research_documents=new,archive_path=str(target),
            research_markdown_count=len(research),python_count=sum(p.startswith("source_code/") for p in originals),
            configuration_count=sum(p.startswith("configurations/") for p in originals),
            generated_count=len(generated),archive_file_count=len(files),uncompressed_bytes=sum(map(len,files.values())),
            archive_bytes=len(archive_bytes),archive_sha256=sha(archive_bytes),
            verification="passed: prior preservation, paths and types, generated links, CRC, extraction and source bytes",
            members={f"{ROOT}/{path}":{"bytes":len(body),"sha256":sha(body)} for path,body in sorted(files.items())},
            source_originals=originals,research_original_sha256=research,
            omitted_counts={k:len(v) for k,v in omitted.items()},
            omitted_source_paths={k:v for k,v in omitted.items() if k.startswith("unselected")})
        with NamedTemporaryFile(dir=destination,prefix=".thesis-ai-",suffix=".json") as receipt_candidate:
            receipt_candidate.write((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
            receipt_candidate.flush()
            os.link(candidate.name,target)
            try:
                os.link(receipt_candidate.name,receipt)
            except OSError:
                target.unlink()
                raise
    print(json.dumps({key:value for key,value in manifest.items()
                      if key not in {"members","source_originals","research_original_sha256","omitted_source_paths"}},indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit",default="HEAD")
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--destination",type=Path,required=True)
    parser.add_argument("--archive-name", default=FILENAME)
    parser.add_argument("--include-v39-figures", action="store_true")
    args = parser.parse_args()
    export(args.commit,args.previous,args.destination.resolve(strict=True),args.archive_name,args.include_v39_figures)
