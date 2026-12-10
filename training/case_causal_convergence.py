"""Full, shuffled traversals of the guarded CASE-V2 B2 training pool."""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.diagnostics.omg_expressive_information import json_out, sha
from training import case_v2_causal_h0_h2 as matched
from training import convergence_pilot as pilot
from training.case_full_coverage import IndexedWaveforms, score_checkpoint
from training.final_multiseed import detailed_metrics


def dataset(directory, config):
    provenance = json.loads((directory/"provenance.json").read_text())
    for name,key in (("provenance.json","prepared_sha256"),("index.json","index_sha256"),
                     ("labels.npz","label_sha256")):
        expected = config[key] if key=="prepared_sha256" else provenance[key]
        if sha(directory/name)!=expected:
            raise ValueError(f"Prepared CASE provenance mismatch: {name}")
    rows = json.loads((directory/"index.json").read_text())
    groups = np.array([row[0] for row in rows])
    old = np.array([row[-2] for row in rows])
    broad = np.array([row[-1] for row in rows])
    cohort = provenance["splits"]
    if cohort != config["splits"] or set(groups)!=set(range(1,26)):
        raise ValueError("Unexpected CASE development cohorts")
    parts = {split:np.flatnonzero(np.isin(groups,ids)&(broad if split=="fit" else old))
             for split,ids in cohort.items()}
    for split,count in config["windows"].items():
        if len(parts[split])!=count:
            raise ValueError(f"Incorrect number of {split} keys")
    fit_anchor = np.flatnonzero(np.isin(groups,cohort["fit"])&old)
    with np.load(directory/"labels.npz",allow_pickle=False) as reader:
        supervision = dict(reader)
    view = matched.View(IndexedWaveforms(directory,rows),supervision,provenance["frozen_scale"],False)
    return rows, groups, parts, fit_anchor, view


def policies(curves):
    """Select solely from inner validation and predeclared traversal counts."""
    eligible = [row for row in curves if row["epoch"]>0]
    if len(eligible)<2:
        raise ValueError("Complete at least two traversals before selecting")
    best = min(eligible,key=lambda row:(row["criterion"],row["epoch"]))
    return {"selected": best["epoch"], "first_traversal":eligible[0]["epoch"],
            "fixed_two":eligible[1]["epoch"], "final":eligible[-1]["epoch"]}


def training(args, config, groups, parts, fit_anchor, view):
    seed = args.seed
    if not torch.cuda.is_available():
        raise RuntimeError("Single GPU allocation required")
    total = config["traversals"]
    pool = parts["fit"]
    # The trainer shuffles the complete pool once in each epoch using seed + epoch.
    # Fit curves reuse the old, fixed scoring anchors and never change their population.
    json_out(args.out/"run.json",dict(source_commit=matched.revision(),
        preparation_sha256=config["prepared_sha256"],python=__import__("sys").version,
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        seed=seed,config=config,fit_scoring_anchors=len(fit_anchor)))
    arm = args.out/"fit"
    pilot.fit("case","b2","direct",view,view,fit_anchor,parts["inner"],groups[fit_anchor],
              groups[parts["inner"]],total,arm,seed=seed,deadline=time.monotonic()+args.minutes*60,
              model_optimizer_fn=partial(matched.build,seed),metric_fn=detailed_metrics,
              archive_epoch_weights=True,fit_rows_for_epoch=lambda epoch:pool,
              validation_field="group_macro_mse")
    curves = read_curves(arm)
    updates = (len(pool)+7)//8
    if len(curves)!=total+1 or any(len(row["steps"])!=updates for row in curves[1:]):
        raise ValueError("Unexpected optimizer exposure")
    chosen = policies(curves)
    selection = json.loads((arm/"selection.json").read_text())
    if selection["epoch"]!=chosen["selected"]:
        raise ValueError("Selected checkpoint disagrees with locked policy")
    snapshots = {name:{"epoch":epoch,"updates":updates*epoch,"distinct_fit_windows":len(pool),
                       "path":str(arm/f"model_{epoch:02d}.pt"),
                       "sha256":sha(arm/f"model_{epoch:02d}.pt")} for name,epoch in chosen.items()}
    json_out(args.out/"locked_selection.json",dict(seed=seed,selection=selection,snapshots=snapshots))


def read_curves(directory):
    return [json.loads(path.read_text()) for path in sorted(directory.glob("epoch_*.json"))]


def evaluate(args, config, rows, groups, parts, view):
    pilot.DEVICE = torch.device("cpu")
    locks = [json.loads((args.runs/f"seed_{seed}"/"locked_selection.json").read_text())
             for seed in config["seeds"]]
    for lock in locks:
        cache = {}
        for tag, record in lock["snapshots"].items():
            path = Path(record["path"])
            epoch = record["epoch"]
            if epoch not in cache:
                if sha(path)!=record["sha256"]:
                    raise ValueError(f"Checkpoint hash mismatch: {path}")
                cache[epoch] = score_checkpoint(path,view,rows,parts,groups,"b2",lock["seed"])
            json_out(args.out/f"{lock['seed']}_{tag}.json",cache[epoch])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","evaluate"))
    for name in ("config","prepared","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--runs",type=Path)
    parser.add_argument("--minutes",type=float,default=10)
    args = parser.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    rows,groups,parts,anchor,view = dataset(args.prepared,cfg)
    if args.stage=="train":
        if args.seed not in cfg["seeds"]:
            parser.error("--seed must be one of the locked seeds")
        training(args,cfg,groups,parts,anchor,view)
    else:
        evaluate(args,cfg,rows,groups,parts,view)


if __name__=="__main__":
    main()
