"""Render V3.9 figures and generate the figure catalog from observed artifacts."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from tools.thesis_figures import datasets, results, design

BASELINE = "de49e59ad55937b90ac090da76568bf00f6b398d"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Library:
    def __init__(self, out):
        self.out = out
        self.records = []
        self.hashes = {}
        self.source = os.environ.get("THESIS_FIGURE_SOURCE_REVISION")
        if self.source is None:
            self.source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if not re.fullmatch(r"[a-f0-9]{40}", self.source):
            raise ValueError("Expected a complete plotting source revision")

    def save(self, figure, key, title, protocol, experiment, rq, placement, sources, caption,
             *, kind="Derived from real data"):
        if key in {row["id"] for row in self.records}:
            raise ValueError(f"Duplicate figure ID {key}")
        figure.suptitle(title, fontweight="bold")
        folder = self.out / placement
        folder.mkdir(exist_ok=True)
        files = {}
        for ext in ("pdf", "svg", "png"):
            path = folder / f"{key}.{ext}"
            figure.savefig(path, dpi=240, metadata={"Date":None} if ext=="svg"
                           else {"CreationDate":None,"ModDate":None} if ext=="pdf" else None)
            if ext == "svg":
                normalize_svg(path)
            files[str(path.relative_to(self.out))] = digest(path)
        self.records.append(dict(id=key, title=title, protocol=protocol, experiment=experiment,
            research_question=rq, placement=placement, kind=kind, source_revision=self.source,
            evidence_baseline=BASELINE, inputs={str(p):self.input_hash(p) for p in sources},
            outputs=files, inches=list(figure.get_size_inches()), caption=caption,
            reproduction="python -m tools.thesis_figures.library --out NEW --hpc HPC_ROOT"
            + (" --include-restricted" if kind.startswith("Restricted") else "")))
        plt.close(figure)

    def reuse(self, key, title, source, caption):
        """Preserve the audited EPiC graphics byte for byte."""
        folder = self.out / "main"
        folder.mkdir(exist_ok=True)
        files = {}
        inputs = {}
        for ext in (".pdf", ".png"):
            original = source.with_suffix(ext)
            target = folder / (key+ext)
            target.write_bytes(original.read_bytes())
            inputs[str(original)] = self.input_hash(original)
            files[str(target.relative_to(self.out))] = digest(target)
        with Image.open(folder/(key+".png")) as png:
            dpi = png.info["dpi"]
            inches = [round(size / resolution,2) for size,resolution in zip(png.size,dpi,strict=True)]
        self.records.append(dict(id=key,title=title,protocol="EPiC Scenario 2",experiment="EPC-06",
            research_question="RQ2",placement="main",kind="Reused verified figure",
            source_revision=self.source,evidence_baseline=BASELINE,inputs=inputs,outputs=files,
            inches=inches,caption=caption,
            reproduction="python -m tools.thesis_figures.library --out NEW --hpc HPC_ROOT"))

    def input_hash(self, path):
        if path not in self.hashes:
            self.hashes[path] = digest(Path(path))
        return self.hashes[path]

    def catalog(self):
        rows = self.records
        (self.out/"FIGURE_PROVENANCE.json").write_text(json.dumps(rows,indent=2)+"\n")
        index = ["# V3.9 figure library", "",
                 "| ID / title | Evidence | Placement | Files |", "|---|---|---|---|"]
        captions = ["# V3.9 placement and captions", "", "Use full text width for multi-panel figures. Placement is provisional until the manuscript is available.", ""]
        gallery = [r"\documentclass{article}",r"\usepackage{graphicx}",r"\begin{document}"]
        for r in rows:
            key,title,place = (r[x] for x in ("id","title","placement"))
            links = " · ".join(f"[{Path(name).suffix[1:].upper()}]({name})" for name in r["outputs"])
            index.append(f"| {key} {title} | {r['experiment']} · {r['kind']} | {place} | {links} |")
            captions += [f"## {key} · {title}", "", f"{place.capitalize()} · {r['research_question']} · {r['protocol']}", "",
                         r["caption"], "", "```latex", r"\caption{"+tex(r["caption"])+"}",
                         r"\label{fig:"+key+"}", "```", ""]
            if place=="main":
                gallery += [r"\begin{figure}[p]",r"\centering",
                            r"\includegraphics[width=\linewidth]{main/"+key+".pdf}",
                            r"\caption{"+tex(r["caption"])+"}",r"\end{figure}"]
        (self.out/"FIGURE_INDEX.md").write_text("\n".join(index)+"\n")
        (self.out/"FIGURE_PLACEMENT_AND_CAPTIONS.md").write_text("\n".join(captions).rstrip()+"\n")
        (self.out/"gallery.tex").write_text("\n".join(gallery+[r"\end{document}"])+"\n")
        for offset in range(0,len(rows),9):
            page = Image.new("RGB",(1500,1050),"#eef1f4")
            draw = ImageDraw.Draw(page)
            for i,r in enumerate(rows[offset:offset+9]):
                name = next(k for k in r["outputs"] if k.endswith(".png"))
                with Image.open(self.out/name) as image:
                    image.thumbnail((480,310))
                    x,y = (i%3)*500,(i//3)*350
                    page.paste(image,(x+(500-image.width)//2,y+7))
                    draw.text((x+12,y+322),r["id"]+"  "+r["placement"],fill="black")
            page.save(self.out/f"contact_{offset//9+1}.png")


def normalize_svg(path):
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")


def tex(text):
    pairs = {"&":r"\&","%":r"\%","_":r"\_","#":r"\#","−":"-","×":r"$\times$","–":"--","±":r"$\pm$","μ":r"$\mu$"}
    return "".join(pairs.get(char,char) for char in text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpc", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--include-restricted", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
        "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"thesis-v39",
        "figure.constrained_layout.use":True})
    lib = Library(args.out)
    datasets.render(lib,args.hpc,args.include_restricted)
    design.render(lib)
    results.render(lib,args.hpc)
    lib.reuse("epic-official","EPiC official recognition and external submissions",
        Path("reports/case_epic_thesis_synthesis_v1/scenario2_rmse"),
        "Previously verified official file-macro RMSE. The original EPiC synthesis establishes organizer score parity and source restrictions.")
    lib.catalog()


if __name__=="__main__":
    main()
