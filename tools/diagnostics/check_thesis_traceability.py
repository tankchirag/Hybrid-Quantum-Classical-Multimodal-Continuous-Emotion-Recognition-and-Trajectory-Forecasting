"""Validate the traceability registers against a Git checkout or exported ZIP."""
import argparse
from pathlib import Path
import posixpath
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


ROOT = "docs/research/traceability"
MASTER = "THESIS_RESEARCH_MASTER_INDEX.md"
REGISTRY = "EXPERIMENT_AND_RESULTS_REGISTRY.md"
FILES = (MASTER, REGISTRY, "DATASET_AND_PROTOCOL_REGISTRY.md",
         "IMPLEMENTATION_AND_ARTIFACT_PROVENANCE.md", "EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md")
LINK = re.compile(r"\]\(([^ )]+)\)")
EXPLICIT = re.compile(r'<a id="([^"]+)"></a>')


def anchors(content):
    result = set(EXPLICIT.findall(content))
    for title in re.findall(r"^#+ (.+)$", content, re.M):
        result.add(re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-"))
    return result


def verify(documents, read, exists, root, archive=False):
    registry = documents[REGISTRY]
    ids = re.findall(r"^### ([A-Z]+-\d{2}) · ", registry, re.M)
    if not ids or len(ids) != len(set(ids)) or not {i.lower() for i in ids} <= anchors(registry):
        raise ValueError("Experiment IDs must be unique and have explicit anchors")
    count = re.search(r"indexes (\d+) significant", documents[MASTER])
    if not count or int(count[1]) != len(ids):
        raise ValueError("Master index count differs from the records")
    failures = []
    checked = 0
    external_to_archive = 0
    for name, content in documents.items():
        for target in LINK.findall(content):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue
            path = unquote(parsed.path)
            resolved = posixpath.normpath(posixpath.join(root, path)) if path else f"{root}/{name}"
            if archive and not resolved.endswith(".md"):
                external_to_archive += 1
                continue
            if not exists(resolved):
                failures.append(f"{name}: {target} missing")
            elif parsed.fragment and resolved.endswith(".md") and unquote(parsed.fragment) not in anchors(read(resolved)):
                failures.append(f"{name}: {target} missing heading")
            checked += 1
    if failures:
        raise ValueError("\n".join(failures))
    return dict(experiment_ids=len(ids), registers=len(documents), checked_links=checked,
                live_only_asset_links=external_to_archive)


def checkout(repo):
    def read(path):
        return (repo / path).read_text()
    docs = {name: read(f"{ROOT}/{name}") for name in FILES}
    return verify(docs, read, lambda path: (repo / path).exists(), ROOT)


def package(path):
    with ZipFile(path) as archive:
        members = set(archive.namelist())
        prefix = "Thesis_AI_Research_Package"
        archive_root = f"{prefix}/research_docs/{ROOT}"
        def read(name):
            return archive.read(name).decode()
        doc = read(f"{prefix}/MASTER_INDEX.md")
        for name in FILES:
            if f"](<research_docs/{ROOT}/{name}>)" not in doc:
                raise ValueError(f"Archive master index does not link to {name}")
        docs = {name: read(f"{archive_root}/{name}") for name in FILES}
        return verify(docs, read, members.__contains__, archive_root, archive=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    print(package(args.archive) if args.archive else checkout(args.repo))
