#!/usr/bin/env bash
# Run from the authorized research worktree on the submission host after CASE completes.
set -euo pipefail
umask 077
python="${1:?project Python}"
private="${2:?private experiment root}"
expected="${3:?expected reviewed branch revision}"
case_job="${4:?CASE job}"
assembly_job="${5:?assembly job}"
branch=research/omg-expressive-information-v1
root=reports/final_multiseed_comparison_v1
report=docs/research/Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md

test "$(git branch --show-current)" = "$branch"
test "$(git rev-parse HEAD)" = "$expected"
test -z "$(git status --porcelain --untracked-files=no)"
test -z "$(git status --porcelain -- "$root" "$report")"
test ! -e "$root/case"
test "$(git ls-remote --heads origin "refs/heads/$branch" | cut -f1)" = "$expected"
test "$(sacct -j "$case_job" -X -nP -o State | cut -d'|' -f1)" = COMPLETED
test "$(sacct -j "$assembly_job" -X -nP -o State | cut -d'|' -f1)" = COMPLETED

staging=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -- "$staging/case"
ln -s -- "$PWD/$root/omg" "$staging/omg"
for artifact in aggregate.csv aggregate.json checkpoint_manifest.json horizon_displacement.svg horizons.csv inputs.json learning_curves.csv optimization.json paired_group_uncertainty.csv recognition_forecast_curves.svg references.json selected_metrics.csv; do
    cp -- "$private/case_summary/$artifact" "$staging/case/"
done
sacct -j "$case_job" -P -o JobID,State,Elapsed,AllocTRES,TotalCPU,MaxRSS,ConsumedEnergy,TRESUsageInMax > "$staging/case/resources.psv"
"$python" -B - "$staging" "$private" "$report" <<'PY'
import csv
import hashlib
import json
from pathlib import Path
import sys

stage,private,report=map(Path,sys.argv[1:])
case=stage/"case"
status=json.loads((private/"case/complete.json").read_text())
if status!={"runs":12}:
    raise ValueError("Incomplete CASE training marker")
checkpoints=json.loads((case/"checkpoint_manifest.json").read_text())
methods=("b1","b2","b3","qsal")
seeds=(42,43,44)
if {(r["method"],r["seed"]) for r in checkpoints}!={(m,s) for m in methods for s in seeds}:
    raise ValueError("Incomplete matched CASE matrix")
expected=dict(zip(methods,(8117956,8215876,7930592,7979089),strict=True))
for arm in checkpoints:
    path=private/"case"/arm["private_run_identity"]/"best.pt"
    with path.open("rb") as source:
        hasher=hashlib.sha256()
        for chunk in iter(lambda:source.read(1024*1024),b""):
            hasher.update(chunk)
        digest=hasher.hexdigest()
    if digest!=arm["checkpoint_sha256"] or arm["parameter_count"]!=expected[arm["method"]]:
        raise ValueError(f"{path.parent.name}: checkpoint or parameter identity mismatch")
    if not arm["optimizer_registration"]["complete"]:
        raise ValueError(f"{path.parent.name}: optimizer coverage incomplete")
identities=json.loads((case/"inputs.json").read_text())["identities"]
if [identities[s]["windows"] for s in ("train","held")]!=[28560,7140] or [
        identities[s]["independent_groups"] for s in ("train","held")]!=[20,5]:
    raise ValueError("Unexpected CASE Fold 1 population")
with (case/"learning_curves.csv").open(newline="") as stream:
    if sum(1 for _ in csv.DictReader(stream))!=960:
        raise ValueError("CASE metric rows are incomplete")
source=report.read_text().split("\n\n## Native OMG\n",1)[0].rstrip()
source=source.replace("## Native OMG findings and CASE status","## Native OMG findings")
source=source.split("\n\nThe full Fold-1 retrospective CASE allocation has started",1)[0]
figures=(case/"recognition_forecast_curves.svg",case/"horizon_displacement.svg")
if any(not p.is_file() for p in figures):
    raise ValueError("CASE figures are incomplete")
(stage/"intro.md").write_text(source+"\n")
(stage/"execution_status.json").write_text(json.dumps({
    "test_count":194,"stage_A":"verified","stage_B":{"status":"completed","job":12806,"runs":12},
    "stage_C":{"status":"completed","job":12807,"fold":1,"runs":12,"metric_rows":960}
},indent=2)+"\n")
PY
"$python" -B -m tools.diagnostics.render_final_multiseed --results "$staging" --intro "$staging/intro.md" --out "$staging/report.md"
test "$(git rev-parse HEAD)" = "$expected"
test -z "$(git status --porcelain --untracked-files=no)"
mkdir -- "$root/case"
cp -- "$staging/case/"* "$root/case/"
cp -- "$staging/execution_status.json" "$root/"
cp -- "$staging/case/resources.psv" "$private/case_summary/resource_accounting_verified.psv"
cp -- "$staging/report.md" "$report"
git add -- "$root/case" "$root/execution_status.json" "$report"
git add -f -- "$root"/case/*.csv
git diff --cached --check
git commit -m 'Publish verified full-window three-seed CASE Fold 1 comparison'
git push origin HEAD:"refs/heads/$branch"
git rev-parse HEAD
