"""Verify every render, portable link and catalog entry."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from PIL import Image


def verify(root):
    records=json.loads((root/"FIGURE_PROVENANCE.json").read_text())
    ids=set()
    files=set()
    for r in records:
        if r["id"] in ids:
            raise ValueError(f"Duplicate figure ID {r['id']}")
        ids.add(r["id"])
        for name,expected in r["outputs"].items():
            file=root/name
            if file.resolve().parent.parent!=root.resolve():
                raise ValueError(f"Nonlocal figure path {name}")
            data=file.read_bytes()
            if hashlib.sha256(data).hexdigest()!=expected:
                raise ValueError(f"Hash mismatch {name}")
            if file.suffix==".png":
                with Image.open(file) as graphic:
                    graphic.verify()
            elif file.suffix==".svg":
                ET.parse(file)
            elif file.suffix==".pdf":
                assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF"),name
            files.add(name)
    links=set(re.findall(r"\]\(([^ )]+)\)",(root/"FIGURE_INDEX.md").read_text()))
    if files!=links:
        raise ValueError("Figure index and rendered files differ")
    return len(ids),len(files)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    print(verify(args.directory))
