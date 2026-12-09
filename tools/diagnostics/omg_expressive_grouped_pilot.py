"""Train-source-only selection of a reproducible small OMG recognition/forecast pilot."""
import argparse
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import MODS, load_data, ridge, score, csv_out, json_out


def group_folds(groups, seed=42, folds=3):
    sources = np.unique(groups)
    if len(sources) < folds or folds < 2:
        raise ValueError("Too few sources for grouped CV")
    order = np.random.default_rng(seed).permutation(sources)
    return [np.isin(groups, held) for held in np.array_split(order, folds)]


def tune(train):
    splits = group_folds(train.source)
    result = []
    for name in (*MODS, "all"):
        x = train.features[name] if name != "all" else np.column_stack([train.features[m] for m in MODS])
        for alpha in (30, 100, 300, 1000):
            errors = {"recognition": [], "forecast": []}
            for test in splits:
                # A single solve for the recognition and horizon targets.
                target = np.concatenate([train.rec[:, None], train.future], axis=1)
                pred = ridge(x[~test], target[~test], x[test], train.source[~test], alpha=alpha)
                for source in np.unique(train.source[test]):
                    selected = train.source[test] == source
                    loss = (pred[selected] - target[test][selected])**2
                    errors["recognition"].append(float(loss[:, 0].mean()))
                    errors["forecast"].append(float(loss[:, 1:].mean()))
            result.append({"design": name, "alpha": alpha, **{task: float(np.mean(values))
                          for task, values in errors.items()}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "window-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data, provenance = load_data(args.dataset_root, args.window_dir)
    train, val = data["train"], data["validation"]
    candidates = tune(train)
    selection = {t: min(candidates, key=lambda row: row[t]) for t in ("recognition", "forecast")}
    pred = []
    for task, y in (("recognition", train.rec), ("forecast", train.future)):
        name, alpha = (selection[task][k] for k in ("design", "alpha"))
        def features(d):
            return d.features[name] if name != "all" else np.column_stack([d.features[m] for m in MODS])
        pred.append(ridge(features(train), y, features(val), train.source, alpha=alpha))
    rows, horizons, _, strata = score(val, {"train_group_cv_ridge": tuple(pred)})
    args.out.mkdir(parents=True, exist_ok=False)
    json_out(args.out/"selection.json", {"protocol": "3 train-source-exclusive folds; source-macro MSE; seed 42",
             "selection": selection, "validation_used_for_selection": False,
             "window_manifest_sha256": provenance["window_manifest_sha256"]})
    csv_out(args.out/"train_group_cv.csv", candidates)
    csv_out(args.out/"selected_validation.csv", rows)
    csv_out(args.out/"selected_horizons.csv", horizons)
    csv_out(args.out/"selected_strata.csv", strata)


if __name__ == "__main__":
    main()
