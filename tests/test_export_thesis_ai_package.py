import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

import pytest

from tools import export_thesis_ai_package as package


@pytest.mark.parametrize("path",["../x.md","/x.md","a//x.md","a/./x.md","a\\x.md","C:/x.md"])
def test_unsafe_paths(path):
    with pytest.raises(ValueError,match="Unsafe"):
        package.safe(path)


def test_git_regular_file_and_secret_rules(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git","init","-q"],check=True)
    (tmp_path/"normal.py").write_text("print('hello')\n")
    (tmp_path/"hidden.py").write_text("password = 'example-credential'\n")
    os.symlink("/outside",(tmp_path/"alias.py"))
    subprocess.run(["git","add","."],check=True)
    tree = subprocess.check_output(["git","write-tree"],text=True).strip()
    entries=package.tree(tree)
    assert package.load(entries,"normal.py")==b"print('hello')\n"
    with pytest.raises(ValueError,match="sensitive"):
        package.load(entries,"hidden.py")
    with pytest.raises(ValueError,match="non-regular"):
        package.load(entries,"alias.py")


def test_complete_source_and_safe_fence():
    body=b'"""contains ```` fence"""\r\nprint(12)'
    wrapped,offset=package.source_markdown("a.py",body,"0"*40)
    assert wrapped[offset:offset+len(body)]==body
    assert b"\n`````python\n" in wrapped and wrapped.endswith(b"\n`````\n")
    assert package.sha(body).encode() in wrapped


def test_generated_links_and_manifest_navigation():
    files={"index.md":b"[name](<research_docs/space%20name.md>)\n",
           "research_docs/space name.md":b"# Name\n"}
    package.verify_links(files,{"index.md"})
    with pytest.raises(ValueError,match="Broken generated link"):
        package.verify_links({"index.md":files["index.md"]},{"index.md"})


def test_archive_checks_extraction_and_prohibited_types(tmp_path):
    body=b"print(12)\n"
    wrapped,offset=package.source_markdown("module.py",body,"0"*40)
    path="source_code/module.py.md"
    files={path:wrapped,"README.md":b"# README\n"}
    originals={path:{"offset":offset,"bytes":len(body),"sha256":package.sha(body),"path":"module.py"}}
    candidate=tmp_path/"test.zip"
    with ZipFile(candidate,"w") as archive:
        for name,data in files.items():
            archive.writestr(f"{package.ROOT}/{name}",data)
    package.verify_archive(candidate,files,originals)
    with ZipFile(candidate,"a") as archive:
        archive.writestr(f"{package.ROOT}/logs/job.log",b"data")
    files["logs/job.log"]=b"data"
    with pytest.raises(ValueError,match="Excluded"):
        package.verify_archive(candidate,files,originals)


def test_full_committed_inventory_if_requested():
    previous=os.environ.get("THESIS_AI_PREVIOUS_ARCHIVE")
    if previous is None:
        pytest.skip("Set THESIS_AI_PREVIOUS_ARCHIVE to verify the committed research snapshot")
    commit=package.git("rev-parse","HEAD").decode().strip()
    prior,_=package.read_previous(Path(previous))
    entries=package.tree(commit)
    files,originals,research,generated,_,_=package.construct(commit,entries,prior)
    assert package.REQUIRED <= set(research)|{row["path"] for row in originals.values()}
    assert all(research[path]==digest for path,digest in prior.items())
    assert sum(map(len,files.values()))<=package.LIMIT
    for row in originals.values():
        assert package.sha(package.load(entries,row["path"]))==row["sha256"]
    assert len({path.casefold() for path in files})==len(files)
    package.verify_links(files,generated)


def test_prior_archive_requires_every_original_hash(tmp_path):
    import json
    manifest={"commit":"a"*40,"markdown_documents":1,
              "files":[{"path":"README.md","sha256":package.sha(b"original\n")}]}
    path=tmp_path/"prior.zip"
    with ZipFile(path,"w") as archive:
        archive.writestr("EXPORT_MANIFEST.json",json.dumps(manifest))
        archive.writestr("README.md",b"different\n")
    with pytest.raises(ValueError,match="Prior archive hash failure"):
        package.read_previous(path)


def test_v39_rejects_restricted_figures(monkeypatch):
    record = [{"kind": "Restricted example from raw data", "id": "test"}]
    import json
    monkeypatch.setattr(package, "load", lambda entries, path: json.dumps(record).encode())
    with pytest.raises(ValueError, match="Restricted figure"):
        package.v39_assets({})


def test_v39_rejects_unscoped_asset_paths(monkeypatch):
    record = [{"kind": "Derived", "id": "test", "outputs": {"../x.pdf": "invalid"}}]
    import json
    monkeypatch.setattr(package, "load", lambda entries, path: json.dumps(record).encode())
    with pytest.raises(ValueError, match="Invalid V3.9 figure path"):
        package.v39_assets({})


def test_v391_rejects_restricted_figures(monkeypatch):
    import json
    catalog = f"{package.V391_ROOT}/FIGURE_PROVENANCE.json"
    rows = [{"kind": "Restricted example from raw data", "id": "test"}]
    monkeypatch.setattr(package, "load", lambda entries, path: json.dumps(rows).encode())
    with pytest.raises(ValueError, match="Restricted V3.9.1 figure"):
        package.v391_assets({catalog: None})


def test_v311_rejects_restricted_figures(monkeypatch):
    import json
    catalog = f"{package.V311_ROOT}/FIGURE_PROVENANCE.json"
    rows = [{"kind": "Restricted example from raw data", "id": "test"}]
    monkeypatch.setattr(package, "load", lambda entries, path: json.dumps(rows).encode())
    with pytest.raises(ValueError, match="Restricted V3.11 figure"):
        package.v311_assets({catalog: None})
