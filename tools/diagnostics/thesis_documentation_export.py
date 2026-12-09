"""Export versioned thesis evidence and check every archive member."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

SECTIONS=(
    "01_Thesis_Proposal_and_Roadmap","02_Background_and_Literature","03_Framework_and_Architectures",
    "04_CASE_Dataset_and_Preprocessing","05_OMG_Dataset_and_Preprocessing","06_Training_and_Evaluation",
    "07_Experiments_and_Results","08_Quantum_and_Runtime","09_Limitations_and_Future_Work",
    "10_Appendices_and_Reproducibility")
CHAPTERS={1:"1, 3, 9",2:"2",3:"5",4:"4, 5",5:"4, 5",6:"5, 6",7:"6, 7, 8",
          8:"5, 6, 7",9:"8, 9",10:"10"}
CORE=("final_multiseed_comparison_v1","convergence_remediation_v1","case_causal_information_v1",
      "generalization_forecasting_remediation_v1","focused_generalization_forecasting_v1",
      "omg_target_protocol_and_quantum_controls_v1","omg_expressive_information_v1")
SENSITIVE=re.compile(rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}")
REQUIRED=(
    "Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md",
    "Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md",
    "Focused_Generalization_and_Forecasting_Improvement_v1.md",
    "End_to_End_Training_Convergence_and_Generalization_Remediation_v1.md",
    "encoder_framework.md","training.md","fusion_framework_qsal.md",
    "CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md",
    "OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md")


def git(*args,cwd=None):
    return subprocess.check_output(["git",*args],cwd=cwd)


def tree(rev):
    for line in git("ls-tree","-rz",rev).split(b"\0"):
        if line:
            meta,rawpath=line.split(b"\t",1)
            mode,kind,oid=meta.decode().split()
            if kind=="blob":
                yield mode,oid,rawpath.decode()


def repository_docs(rev):
    return [(mode,oid,path) for mode,oid,path in tree(rev) if path.lower().endswith((".md",".bib"))]


def sha(body):
    return hashlib.sha256(body).hexdigest()


def chapter(path):
    name=path.lower()
    if any(w in name for w in ("roadmap","exposé","expose","proposal")):
        return 1
    if any(w in name for w in ("literature","related_work","bibliograph",".bib")):
        return 2
    if any(w in name for w in ("runtime","quantum","pqc","qsal")) and "comparison" not in name:
        return 8
    if any(w in name for w in ("preprocess","dataset","signal_contract","alignment","annotation","temporal_resolution")):
        return 5 if "omg" in name else 4
    if any(w in name for w in ("framework","wrapper","tokenizer","architecture")):
        return 3
    if any(w in name for w in ("comparison","evaluation","experiment","convergence","remediation","forecast","generaliz","result")):
        return 7
    if any(w in name for w in ("training","metric")):
        return 6
    if any(w in name for w in ("limitation","research_status","future_work")):
        return 9
    return 10


def eligible(path):
    if path == ".github/instructions/case-phase1.instructions.md":
        # The historical versions contain CASE protocol decisions.
        return True
    parts=PurePosixPath(path).parts
    return not any(p in {".git",".agents",".codex",".aws",".github",".venv","node_modules","__pycache__"}
                   for p in parts) and PurePosixPath(path).name not in {"AGENTS.md"}


def title(body,path):
    for line in body.decode("utf-8",errors="replace").splitlines():
        if line.startswith("# ") and line[2:].strip():
            return line[2:].strip()
    return Path(path).stem


def export(args):
    inventory=json.loads(args.inventory.read_text())
    head=git("rev-parse","HEAD").decode().strip()
    entries=[]
    files={}
    by_digest={}
    blobs={}
    seen=set()
    def blob(oid):
        if oid not in blobs:
            blobs[oid]=git("cat-file","blob",oid)
        return blobs[oid]
    def include(branch,rev,path,kind,body=None,mode=None,oid=None):
        row={"branch":branch,"commit":rev,"origin_path":path,"snapshot":kind}
        entries.append(row)
        if not eligible(path) or mode=="120000":
            row.update(disposition="excluded",reason="operational/private path or symbolic link")
            return
        if body is None:
            body=blob(oid)
        if SENSITIVE.search(body):
            row.update(disposition="excluded",reason="credential pattern")
            return
        digest=sha(body)
        status={"integration":"current","tip":"reference","history":"historical",
                "worktree":"uncommitted evidence","expose":"reference"}.get(kind,kind)
        name=path.lower()
        if kind=="integration" and status=="current":
            if "framework" in name or name in {"readme.md","docs/training.md"}:
                status="framework reference"
            elif any(s in name for s in ("phase_1","phase2","2026_12_04","2026-12-04","202611")):
                status="historical published record"
        if any(s in name for s in ("focused_generalization","decoder_depth","trajectory_loss_ablation")):
            status="negative or mixed-result ablation" if kind!="history" else "historical ablation"
        ch=chapter(path)
        row.update(sha256=digest,bytes=len(body),chapter=ch,title=title(body,path),status=status)
        if digest in by_digest:
            row.update(disposition="identical alias",member=by_digest[digest])
            return
        branch_name=re.sub(r"[^A-Za-z0-9._-]+","_",branch)
        member=f"{SECTIONS[ch-1]}/{branch_name}/{rev[:12]}/{path}"
        if member in files:
            member=f"{SECTIONS[ch-1]}/{branch_name}/{rev[:12]}-{digest[:12]}/{path}"
        files[member]=body
        by_digest[digest]=member
        row.update(disposition="included",member=member)

    refs=[("integration/shared-framework",head,"integration")]
    for item in inventory["branches"]:
        refs.append((item["branch"],item["commit"],"tip"))
        if item["remote_same_name"] and item["remote_same_name"]!=item["commit"]:
            refs.append(("origin/"+item["branch"],item["remote_same_name"],"tip"))
    for branch,rev,kind in refs:
        for mode,oid,path in repository_docs(rev):
            include(branch,rev,path,kind,mode=mode,oid=oid)
            seen.add((path,oid))
    for worktree in inventory["worktrees"]:
        directory=Path(worktree["path"])
        if worktree["inspection_error"]:
            continue
        paths=git("ls-files","-z","--modified","--others","--exclude-standard","--","*.md","*.bib",cwd=directory)
        for raw in sorted(set(paths.split(b"\0"))-{b""}):
            path=raw.decode()
            item=directory/path
            if item.is_file() and not item.is_symlink() and eligible(path):
                include(worktree["branch"],worktree["head"],path,"worktree",body=item.read_bytes())
            else:
                entries.append({"branch":worktree["branch"],"commit":worktree["head"],"origin_path":path,
                                "snapshot":"worktree","disposition":"excluded","reason":"missing, restricted or symbolic link"})
    # Preserve distinct earlier versions reachable from historical and backup refs.
    history=git("log","--all","--full-history","--format=%H","--","*.md","*.bib").decode().splitlines()
    for rev in dict.fromkeys(history):
        uncommon=[(mode,oid,path) for mode,oid,path in repository_docs(rev) if (path,oid) not in seen]
        if uncommon:
            containing=git("for-each-ref","--contains",rev,"--format=%(refname:short)","refs/heads","refs/remotes").decode().splitlines()
            for mode,oid,path in uncommon:
                include("git-history",rev,path,"history",mode=mode,oid=oid)
                entries[-1]["reachable_from"]=containing
                seen.add((path,oid))
    from PyPDF2 import PdfReader
    pdf=git("show",f"{head}:thesis_expose_detailed.pdf")
    pages=PdfReader(BytesIO(pdf)).pages
    text="# Original thesis exposé\n\nText extraction from the tracked PDF. For page layout, consult the source PDF.\n\n"
    text+="\n\n".join(f"## Page {i}\n\n"+(page.extract_text() or "") for i,page in enumerate(pages,1))
    include("integration/shared-framework",head,"Thesis_Expose_Text.md","expose",body=text.encode())
    for _,oid,path in tree(head):
        if not any(path.startswith(f"reports/{name}/") for name in CORE):
            continue
        if not path.endswith((".json",".csv",".svg",".psv")):
            continue
        body=blob(oid)
        if len(body)<=3_000_000 and not SENSITIVE.search(body):
            files[f"07_Experiments_and_Results/metric_tables/{path}"]=body
    for extra in args.extra:
        body=extra.read_bytes()
        if sha(body) not in by_digest:
            files[f"00_README_AND_INDEX/{extra.name}"]=body
    missing=[name for name in REQUIRED if not any(row.get("member") and Path(row["origin_path"]).name==name for row in entries)]
    if missing:
        raise ValueError(f"Missing mandatory documents: {missing}")
    index=["# Thesis documentation index","",
           "Use the current reports for conclusions and retain historical and negative evidence in its original protocol. Exact aliases share one archived member. The provenance manifest lists every eligible snapshot and its disposition.","",
           "| Thesis chapters | Content |",
           "|---|---|",
           "| 1. Introduction and motivation | Original exposé and roadmap |",
           "| 2. Background and related work | Literature and protocol evidence |",
           "| 3. Research questions and hypotheses | Exposé and research protocols |",
           "| 4. Datasets and preprocessing | CASE and OMG definitions and timing safeguards |",
           "| 5. System architecture and methodology | Encoders, fusion, quantum, temporal and heads |",
           "| 6. Experimental design and evaluation | Training protocols and metrics |",
           "| 7. Results | Verified experiments, baselines and resource studies |",
           "| 8. Discussion and limitations | Negative results, caveats and comparative reports |",
           "| 9. Conclusions and future work | Current decision reports and roadmap |",
           "| 10. Appendices and reproducibility | Provenance, audits and repository specifications |",""]
    for i,section in enumerate(SECTIONS,1):
        index.extend([f"## {section.replace('_',' ')}","",
                      "| Document and purpose | Branch and revision | Status | Thesis chapters | Numerical evidence |",
                      "|---|---|---|---|---|"])
        for row in entries:
            if row.get("chapter")!=i or row["disposition"]!="included":
                continue
            label=row["title"].replace("|","/")
            branch=row["branch"].replace("|","/")
            body=files[row["member"]]
            numeric="yes" if re.search(rb"(?i)(MSE|CCC|RMSE|runtime|accuracy)",body) and re.search(rb"\d\.\d{2,}",body) else "check report"
            index.append(f"| {label} · `{row['origin_path']}` | {branch} `{row['commit'][:12]}` | {row['status']} | {CHAPTERS[i]} | {numeric} |")
        index.append("")
    index.extend(["## How conclusions evolved","",
                  "- The full multiseed CASE study supersedes the bounded pilot ranking for full Fold-1 level performance. Both remain documented.",
                  "- The raw CASE root-cause report supersedes earlier raw-data unavailability findings. Independent playback event timing remains unresolved.",
                  "- The focused decoder experiment preserves the negative one-block result. The production reference uses four blocks.",
                  "- Native OMG label support and the PCHIP sensitivity are separate protocols. Neither is evidence for independently observed within-utterance trajectories.",
                  "- Retrospective CASE-V1 and V2 results retain their original normalization and do not establish prospective causality.",""])
    index_body="\n".join(index).encode()
    args.index.write_bytes(index_body)
    files["00_README_AND_INDEX/THESIS_DOCUMENTATION_INDEX.md"]=index_body
    readme=("# Thesis evidence bundle\n\nStart with the index and original exposé. Consult the current controlled multiseed, root-cause and focused-intervention reports, then read the applicable dataset and framework contracts.\n\n"
            "When using ChatGPT or Copilot, cite the source path, branch and commit. Preserve experimental units, splits, metric scales and information cutoffs. Treat historical, negative, reconstructed and uncommitted evidence in its documented context. Mark unavailable findings explicitly. Any historical repository instructions are included as evidence of decisions at the time. Do not equate window counts with independent subjects or compare published recognition CCC to trajectory MSE.\n\n"
            "The Git repository remains the code and history reference. This bundle contains documentation and selected aggregate tables. Raw data, model weights, Git objects and credentials are excluded.\n")
    files["README.md"]=readme.encode()
    manifest={"integration_snapshot":head,"scope":"reachable Git Markdown/bibliography and eligible worktree Markdown",
              "unavailable_worktrees":[w for w in inventory["worktrees"] if w["inspection_error"]],
              "markdown_documents":sum(f.lower().endswith(".md") for f in files),
              "documents":entries,
              "archive_members":len(files)+2,
              "members":{name:{"sha256":sha(body),"bytes":len(body)} for name,body in sorted(files.items())}}
    encoded=(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n").encode()
    args.manifest.write_bytes(encoded)
    files["manifest.json"]=encoded
    files["SHA256SUMS.txt"]="".join(f"{sha(body)}  {name}\n" for name,body in sorted(files.items())).encode()
    with ZipFile(args.zip,"x",compression=ZIP_DEFLATED,compresslevel=7) as package:
        for name,body in sorted(files.items()):
            package.writestr(name,body)
    with ZipFile(args.zip) as package:
        assert package.testzip() is None
        assert set(package.namelist())==set(files) and len(package.namelist())==manifest["archive_members"]
        for name,body in files.items():
            assert package.read(name)==body
        expected={name:sha(body) for name,body in files.items() if name!="SHA256SUMS.txt"}
        actual={name:digest for digest,name in
                (line.split("  ",1) for line in package.read("SHA256SUMS.txt").decode().splitlines())}
        assert expected==actual
    print(json.dumps({"markdown_documents":manifest["markdown_documents"],"members":len(files),
                      "bytes":args.zip.stat().st_size,"sha256":sha(args.zip.read_bytes()),
                      "document_occurrences":len(entries)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("inventory","index","manifest","zip"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--extra",action="append",type=Path,default=[])
    export(parser.parse_args())


if __name__=="__main__":
    main()
