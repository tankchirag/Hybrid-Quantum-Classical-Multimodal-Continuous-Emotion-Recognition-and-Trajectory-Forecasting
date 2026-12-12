"""Verify and summarize fixed four-method results on matched EPiC keys."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from training.case_epic_official import VA, mean_fold_rmse, metric, read, save, sha


METHODS=("b1","b2","b3","qsal")
BASELINES=("mean","eda_ridge","all_ridge")


def table(path,rows):
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def participant_bootstrap(data):
    data=np.asarray(data)
    rng=np.random.default_rng(42)
    boot=rng.choice(data,size=(10000,len(data))).mean(1)
    return dict(n=len(data),mean=float(data.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())


def summarize(run,out):
    out.mkdir()
    raw_scores,truth,people,outputs,checkpoints,curves,manifest_info=[],[],[],defaultdict(list),[],[],[]
    seen=set()
    by_model=defaultdict(dict)
    for fold in range(5):
        prep=run/f"prepared_f{fold}"/"manifest.json"
        declared=read(prep)
        train=set(declared["folds"][str(fold)]["train"]["participants"])
        held=set(declared["folds"][str(fold)]["test"]["participants"])
        fit={r["participant"] for r in declared["pilot"] if r["role"]=="fit"}
        inner={r["participant"] for r in declared["pilot"] if r["role"]=="inner"}
        if fit&inner or (fit|inner)!=train or train&held or held&seen:
            raise ValueError(f"Incorrect group partition in fold {fold}")
        seen |= held
        manifest_info.append(dict(fold=fold,sha256=sha(prep),fit=sorted(fit),inner=sorted(inner),test=sorted(held),
            counts={role:sum(r["windows"] for r in declared["pilot"] if r["role"]==role)
                    for role in ("fit","inner","test")}))
        baseline={}
        reference_truth=reference_people=reference_keys=reference_hash=None
        for method in METHODS:
            source=run/f"train_f{fold}_{method}"
            evaluated=run/f"evaluate_f{fold}_{method}"
            lock=read(source/"lock.json")
            receipt=read(evaluated/"receipt.json")
            weights=source/f"epoch_{lock['epoch']}.pt"
            if (sha(weights)!=lock["selected_sha256"] or lock["selected_sha256"]!=receipt["selected_sha256"]
                    or lock["preparation_manifest_sha256"]!=sha(prep)
                    or lock["config"]["method"]!=method or lock["config"]["fold"]!=fold
                    or lock["config"]["seed"]!=42 or receipt["official_keys"]!=28848):
                raise ValueError(f"Checkpoint or scoring provenance mismatch: {fold}, {method}")
            checkpoints.append(dict(fold=fold,method=method,checkpoint_path=str(weights),**lock))
            for epoch,row in lock["curves"].items():
                curves.append(dict(fold=fold,method=method,epoch=int(epoch),selected=int(epoch)==lock["epoch"],
                                   train_normalized_mse=row["train_loss"],inner_macro_joint_mse=row["selection"],
                                   steps=row["steps"],fit=lock["fit_windows"],inner=lock["inner_windows"]))
            measures=read(evaluated/"metrics.json")
            by_model[method][fold]=measures[method]
            with np.load(evaluated/"predictions_private.npz",allow_pickle=False) as data:
                if method==METHODS[0]:
                    reference_hash=receipt["key_hash"]
                    reference_truth=data["truth"]
                    reference_people=data["participants"]
                    reference_keys=data["keys"]
                    if set(reference_people)!=held or len(set(map(tuple,reference_keys)))!=28848:
                        raise ValueError("Incomplete official key coverage")
                    truth.append(reference_truth)
                    people.append(reference_people)
                    for baseline_name in BASELINES:
                        baseline[baseline_name]=data[baseline_name]
                        outputs[baseline_name].append(data[baseline_name])
                        by_model[baseline_name][fold]=measures[baseline_name]
                else:
                    if receipt["key_hash"]!=reference_hash:
                        raise ValueError("Nonidentical test key hash")
                    for key,expected in (("truth",reference_truth),("participants",reference_people),("keys",reference_keys)):
                        np.testing.assert_array_equal(data[key],expected)
                    for key,expected in baseline.items():
                        np.testing.assert_allclose(data[key],expected,atol=1e-10)
                outputs[method].append(data[method])
            for name in (method,*BASELINES) if method==METHODS[0] else (method,):
                for channel in VA:
                    scores=measures[name][channel]
                    raw_scores.append(dict(fold=fold,method=name,channel=channel,**scores["pooled"],
                                           person_macro_rmse=scores["participant_macro_rmse"]))
    if seen!=set(range(1,31)):
        raise ValueError("Official held participants do not partition 1–30")
    metrics=[]
    comparisons=[]
    for subset,start in (("all_five",0),("exclude_previously_seen_fold_0",1)):
        target=np.concatenate(truth[start:])
        subject=np.concatenate(people[start:])
        predictions={name:np.concatenate(folds[start:]) for name,folds in outputs.items()}
        for name,pred in predictions.items():
            headline=mean_fold_rmse(by_model[name]) if start==0 else {
                c:np.mean([by_model[name][i][c]["pooled"]["rmse"] for i in range(start,5)]) for c in VA}
            for k,c in enumerate(VA):
                pooled=metric(pred[:,k],target[:,k])
                individual=[metric(pred[subject==p,k],target[subject==p,k])["rmse"] for p in np.unique(subject)]
                expected=[by_model[name][f][c]["pooled"]["rmse"] for f in range(start,5)]
                independent_rmse=np.sqrt(np.mean((pred[:,k]-target[:,k])**2))
                np.testing.assert_allclose(pooled["rmse"],independent_rmse,atol=1e-10)
                metrics.append(dict(subset=subset,method=name,channel=c,mean_fold_rmse=float(headline[c]),
                                    fold_rmse_sd=float(np.std(expected,ddof=1)),
                                    mean_person_rmse=float(np.mean(individual)),pooled_rmse=pooled["rmse"],
                                    mean_fold_ccc=float(np.mean([by_model[name][f][c]["pooled"]["ccc"] for f in range(start,5)])),
                                    mae=pooled["mae"],mse=pooled["mse"]))
        for name in METHODS:
            for ref in ("b2","all_ridge"):
                if name==ref:
                    continue
                ds=(predictions[name]-target)**2-(predictions[ref]-target)**2
                for k,c in enumerate(VA):
                    comparison=participant_bootstrap([ds[subject==p,k].mean() for p in np.unique(subject)])
                    comparisons.append(dict(subset=subset,method=name,comparator=ref,channel=c,**comparison))
    table(out/"fold_metrics.csv",raw_scores)
    table(out/"aggregate_metrics.csv",metrics)
    table(out/"training_curves.csv",curves)
    save(out/"participant_comparisons.json",comparisons)
    save(out/"checkpoint_manifest.json",checkpoints)
    save(out/"fold_manifest_provenance.json",manifest_info)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.run,args.out)
