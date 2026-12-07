"""Render a table-complete milestone report from verified public aggregates."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from tools.diagnostics.omg_expressive_information import read_json

METHODS=("b1","b2","b3","qsal")
CHANNELS=("valence","arousal")
TASKS=("recognition","forecast")

INTRO = """# Controlled multi-seed B1/B2/B3/QSAL training and generalization

7 December 2026 · Technische Hochschule Ingolstadt

The four production methods were compared on the frozen direct joint MSE objective. B1 uses classical attention, B2 uses projected concatenation, B3 uses a parameterized quantum circuit fusion map, and QSAL uses separate quantum query, key and value transforms before Gaussian attention. Each domain uses its original modality and temporal contracts. The comparison measures overall fusion performance, held-group recognition and forecast level and change skill.

## Protocol

Native OMG uses the original training sources only, with a seed-42 split held fixed across seeds 42, 43 and 44. Cached audio, text and video use ten history and ten future steps at 2 Hz. All methods use the frozen cap of 128 windows per source, batch size eight, 12 epochs, AdamW at 0.0003, clip 1.0, and the original wrapper-specific weight decay. Selection is the earliest minimum of four equal-source VA MSE terms on the complete fixed inner split.

CASE-V1 uses all 28,560 fit and 7,140 held historical scalar windows of Fold 1, corresponding to 20 and five disjoint participants. Eight physiology channels and a 120/20 history/forecast contract are preserved at 2 Hz. Each method uses the same three epochs, batch size eight, AdamW learning rate and weight decay 0.0001, and clipping at 0.5. Selection minimizes the four-term pooled validation MSE, with subject-macro scores shown separately. All CASE results are retrospective under legacy full-record normalization.

Both predictors receive history observations only. Ground-truth current VA is supervision and evaluation data. Model recognition hold repeats predicted current VA and zero change is the displacement baseline. Ridge uses fit-only group weighting and standardization, with pre-cutoff modality pooling. Training mean, ridge, recognition hold and zero change are available on the exact held keys. CCC and Pearson use whole-split scores. Epoch-zero measures initialization. Selected weights are retained using the predeclared criterion. Variance ratios, worst-group MSE, both displacement anchors and horizon-specific metrics are in the machine-readable files."""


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
             "| Model | Recognition MSE V/A | Forecast MSE V/A | Forecast minus own hold V/A | Current-anchor skill V/A | First-future skill V/A |",
             "|---|---:|---:|---:|---:|---:|"]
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
        text.append(f"| {method.upper()} | {pair('recognition',field)} | {pair('forecast',field)} | "
                    f"{pair('forecast','mse_minus_recognition_hold')} | "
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
    if aggregate:
        ranked=sorted(aggregate,key=lambda v:v["joint_mse_mean"])
        reference_values={name:sum(refs[name][t][c][field] for t in TASKS for c in CHANNELS)
                          for name in ("mean","ridge")}
        text += ["",f"{ranked[0]['method'].upper()} had the lowest mean selected joint MSE among "
                 "the available runs for this domain."]
        for name,threshold in reference_values.items():
            winners=[row["method"].upper() for row in ranked if row["joint_mse_mean"]<threshold]
            if winners:
                text.append(f"{', '.join(winners)} scored below the fitted {name} point estimate.")
            else:
                text.append(f"The fitted {name} had the lowest point estimate in that comparison.")
        if len(manifest)==12:
            by_seed={seed:{} for seed in info["protocol"]["seeds"]}
            for item in manifest:
                by_seed[item["seed"]][item["method"]]=item["criterion"]
            wins=sum(scores["qsal"]<min(v for k,v in scores.items() if k!="qsal") for scores in by_seed.values())
            text.append(f"QSAL ranked first on the selection metric in {wins} of three seeds.")
    resource=path/"resources.psv"
    if resource.exists():
        with resource.open(newline="") as stream:
            accounting=list(csv.DictReader(stream,delimiter="|"))
        batch=next((record for record in accounting if record["JobID"].endswith(".batch")),None)
        if batch:
            text += ["",f"SLURM job {batch['JobID'].split('.')[0]} used {info['gpu']}. Its "
                     f"batch state was {batch['State']}, walltime {batch['Elapsed']}, "
                     f"total CPU time {batch['TotalCPU']}, and peak host RSS {batch['MaxRSS']}."]
    text += ["", "The variance of these metrics across seeds and per-group effects against model hold, "
                   "zero-change forecasts and the other original fusion approaches are saved in the tables."]
    text += ["",
             f"![Recognition and forecast curves](../../reports/final_multiseed_comparison_v1/{domain}/recognition_forecast_curves.svg)",
             "",
             f"![Horizon and displacement diagnostics](../../reports/final_multiseed_comparison_v1/{domain}/horizon_displacement.svg)",
             ""]
    return "\n".join(text)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--intro",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    sections=[args.intro.read_text().rstrip() if args.intro else INTRO]
    sections.extend(section(args.results/domain,domain) for domain in ("omg","case"))
    sections.append("""## Inference limits and next experiment

Seed replicates share the same held groups. Paired bootstrap resampling uses groups as the independent unit and averages seed-specific contrasts inside each group. The resulting intervals are conditional on this split and its checkpoint selection. The examined outer OMG development split played no role in model or hyperparameter choice. The archived CASE-V2 B2 waveform and the reconstructed OMG PCHIP endpoint remain separate studies.

Architecture rankings include changes in parameterization and fusion. The circuit attribution experiment requires active, frozen, nonentangling and parameter-matched classical maps within the same B3 and QSAL topologies, with matched inputs, initializations, budgets and paired held groups. The remaining CASE folds require explicit authorization. Prospective CASE remains gated on original DAQ and acquisition timing metadata.
""")
    with args.out.open("x") as stream:
        stream.write("\n\n".join(sections).rstrip()+"\n")


if __name__=="__main__":
    main()
