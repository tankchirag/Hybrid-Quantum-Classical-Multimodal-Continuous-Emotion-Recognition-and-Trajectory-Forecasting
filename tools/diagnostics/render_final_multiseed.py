"""Render a table-complete milestone report from verified public aggregates."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from tools.diagnostics.omg_expressive_information import read_json

METHODS=("b1","b2","b3","qsal")
CHANNELS=("valence","arousal")
TASKS=("recognition","forecast")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def joint(rows,key,split,epoch):
    return sum(float(row[key]) for row in rows
               if row["split"]==split and int(row["epoch"])==epoch and row["task"] in TASKS)


def number(x):
    return f"{x:.5f}"


def section(path,domain):
    native=domain=="omg"
    title="Native OMG" if native else "Historical CASE-V1 Fold 1"
    if not path.exists():
        return f"## {title}\n\nResults are pending in the private execution workspace.\n"
    manifest=read_json(path/"checkpoint_manifest.json")
    rows=csv_rows(path/"learning_curves.csv")
    selected=csv_rows(path/"selected_metrics.csv")
    contrasts=csv_rows(path/"paired_group_uncertainty.csv")
    info=read_json(path/"inputs.json")
    field="group_macro_mse" if native else "mse"
    aggregate=read_json(path/"aggregate.json")
    cohort=info["identities"]
    refs=read_json(path/"references.json")
    text=[
        f"## {title}", "",
        f"{len(manifest)} of 12 runs report selected checkpoints. "
        f"The fit and held sets contain {cohort['train']['windows']:,} and {cohort['held']['windows']:,} windows "
        f"from {cohort['train']['independent_groups']} and {cohort['held']['independent_groups']} groups.",
        "",
        "| Model | Seed | Fit joint MSE initial → final | Held joint MSE initial → selected → final | Selected epoch | Checkpoint SHA-256 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in manifest:
        m,seed,e=item["method"],item["seed"],item["epoch"]
        trial=[r for r in rows if r["method"]==m and int(r["seed"])==seed]
        tail=max(int(r["epoch"]) for r in trial)
        pair=[number(joint(trial,field,"train",epoch)) for epoch in (0,tail)]
        held=[number(joint(trial,field,"held",epoch)) for epoch in (0,e,tail)]
        text.append(f"| {m.upper()} | {seed} | {' → '.join(pair)} | {' → '.join(held)} | {e} | `{item['checkpoint_sha256']}` |")
    text += ["",
             "| Estimator | Joint selected MSE, mean over seeds | Between-seed SD |",
             "|---|---:|---:|"]
    for row in aggregate:
        sd=row["joint_mse_seed_sd"]
        text.append(f"| {row['method'].upper()} | {number(row['joint_mse_mean'])} | {number(sd) if sd is not None else '—'} |")
    for name in ("mean","ridge"):
        stats=refs[name]
        value=sum(stats[t][c][field] for t in TASKS for c in CHANNELS)
        text.append(f"| Train-only {name} | {number(value)} | — |")
    text += ["",
             "| Model | Forecast minus own hold V/A | Current-anchor skill V/A | First-future skill V/A |",
             "|---|---:|---:|---:|"]
    for method in METHODS:
        held=[r for r in selected if r["method"]==method and r["split"]=="held"]
        if not held:
            continue
        def pair(task,key):
            result=[]
            for c in CHANNELS:
                values=[float(r[key]) for r in held if r["task"]==task and r["channel"]==c and r.get(key)]
                result.append(number(mean(values)) if values else "—")
            return "/".join(result)
        text.append(f"| {method.upper()} | {pair('forecast','mse_minus_recognition_hold')} | "
                    f"{pair('anchored_displacement','skill_vs_zero')} | {pair('first_future_displacement','skill_vs_zero')} |")
    text += ["",
             "The following paired effects are selected source- or subject-macro MSE differences against ridge. "
             "Negative values favor the model.",
             "",
             "| Method / task | Valence estimate [95% interval] | Arousal estimate [95% interval] |",
             "|---|---:|---:|"]
    summary={(r["method"],r["task"],r["channel"]):r for r in contrasts
             if r["seed"]=="mean" and r["reference"]=="ridge"}
    for m in METHODS:
        for t in TASKS:
            if (m,t,"valence") in summary:
                cells=[]
                for c in CHANNELS:
                    r=summary[m,t,c]
                    cells.append(f"{float(r['mean_mse_delta']):+.5f} [{float(r['lower95']):+.5f}, {float(r['upper95']):+.5f}]")
                text.append(f"| {m.upper()} {t} | {' | '.join(cells)} |")
    text += ["",
             f"![Recognition and forecast curves](../../reports/final_multiseed_comparison_v1/{domain}/recognition_forecast_curves.svg)",
             "",
             f"![Horizon and displacement diagnostics](../../reports/final_multiseed_comparison_v1/{domain}/horizon_displacement.svg)",
             ""]
    return "\n".join(text)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--intro",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    sections=[args.intro.read_text().rstrip()]
    sections.extend(section(args.results/domain,domain) for domain in ("omg","case"))
    sections.append("""## Inference limits and next experiment

Seed replicates share the same held groups. Paired bootstrap resampling uses groups as the independent unit and averages seed-specific contrasts inside each group. The resulting intervals are conditional on this split and its checkpoint selection. The examined outer OMG development split played no role in model or hyperparameter choice. The archived CASE-V2 B2 waveform and the reconstructed OMG PCHIP endpoint remain separate studies.

Architecture rankings include changes in parameterization and fusion. The circuit attribution experiment requires active, frozen, nonentangling and parameter-matched classical maps within the same B3 and QSAL topologies, with matched inputs, initializations, budgets and paired held groups. The remaining CASE folds require explicit authorization. Prospective CASE remains gated on original DAQ and acquisition timing metadata.
""")
    with args.out.open("x") as stream:
        stream.write("\n\n".join(sections).rstrip()+"\n")


if __name__=="__main__":
    main()
