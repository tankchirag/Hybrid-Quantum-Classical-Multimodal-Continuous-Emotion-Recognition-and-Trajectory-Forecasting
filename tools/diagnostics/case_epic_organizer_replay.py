"""Reconcile official Scenario 2 truth and replay the organizer scoring function."""
import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

import numpy as np


METHODS = ("b1", "b2", "b3", "qsal", "mean", "eda_ridge", "all_ridge")
CHANNELS = ("valence", "arousal")


def scorer(repo):
    spec = importlib.util.spec_from_file_location("epic_original_scorer", repo / "utils/scoring_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score_submission


def arrays(data):
    return np.loadtxt(data, delimiter=",", skiprows=1, usecols=(0, 1, 2))


def replay_vsl(repo, truth, score, output):
    archive, = repo.glob("storage/scored_submissions/final/*/EPiC23_VSL_Attempt_3.zip")
    expected, = repo.glob("storage/detailed_scores/final/*/EPiC23_VSL_Attempt_3.json")
    original_scores = json.loads(expected.read_text())
    with tempfile.TemporaryDirectory() as work, ZipFile(archive) as package:
        predictions = Path(work)
        for actual in sorted((truth / "scenario_2").rglob("*.csv")):
            relative = actual.relative_to(truth)
            payload = package.read(f"results/{relative.as_posix()}")
            np.testing.assert_array_equal(arrays(actual)[:, 0], arrays(io.BytesIO(payload))[:, 0])
            dest = predictions / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
        results = score(predictions, truth)
    for channel in CHANNELS:
        np.testing.assert_allclose(results["scenarios_level", "scenario_2", channel],
                                   original_scores["scenarios_level"]["scenario_2"][channel], atol=1e-12, rtol=0)
        for fold in range(5):
            f = f"fold_{fold}"
            np.testing.assert_allclose(results["folds_level", "scenario_2", f, channel],
                                       original_scores["folds_level"]["scenario_2"][f][channel], atol=1e-12, rtol=0)
    reported = {}
    for p in repo.glob("storage/detailed_scores/final/*/*.json"):
        reported[p.stem] = json.loads(p.read_text())["scenarios_level"]["scenario_2"]
    with output.open("x") as stream:
        json.dump({"replayed_vsl": dict(results["scenarios_level", "scenario_2"]),
                   "archived_final_scenario_2": reported}, stream, indent=2, sort_keys=True)


def replay_benchmark(run, mapping, truth, score, output):
    id_map = json.loads(mapping.read_text())["scenario_2"]["subjects"]
    rows = []
    for method in METHODS:
        independent = []
        with tempfile.TemporaryDirectory() as work:
            submission = Path(work)
            for fold in range(5):
                source = method if method in METHODS[:4] else "b1"
                pred_path = run / f"evaluate_f{fold}_{source}/predictions_private.npz"
                fold_scores = []
                paths = set()
                with np.load(pred_path, allow_pickle=False) as data:
                    clips, times = data["keys"].T
                    for key in np.unique(clips):
                        role, person, video = key.split("_")
                        if role != "test":
                            raise ValueError(f"Non-test key in scoring record {key}")
                        relative = Path(f"scenario_2/fold_{fold}/test/annotations/sub_{id_map[person]}_vid_{video}.csv")
                        paths.add(truth / relative)
                        selected = clips == key
                        t = times[selected].astype(int)
                        organizer = arrays(truth / relative)
                        np.testing.assert_array_equal(t, organizer[:, 0])
                        np.testing.assert_array_equal(data["truth"][selected], organizer[:, 1:])
                        prediction = data[method][selected]
                        fold_scores.append(np.sqrt(np.mean((prediction - organizer[:, 1:]) ** 2, axis=0)))
                        target = submission / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        np.savetxt(target, np.column_stack((t, prediction)), delimiter=",", header="time,valence,arousal",
                                   comments="", fmt=("%d", "%.17g", "%.17g"))
                if paths != set((truth / "scenario_2" / f"fold_{fold}").rglob("*.csv")) or len(paths) != 48:
                    raise ValueError(f"Incomplete organizer clip coverage for fold {fold}")
                independent.append(np.mean(fold_scores, axis=0))
            results = score(submission, truth)
        for k, channel in enumerate(CHANNELS):
            for fold in range(5):
                rmse = results["folds_level", "scenario_2", f"fold_{fold}", channel]
                np.testing.assert_allclose(rmse, independent[fold][k], atol=1e-12, rtol=0)
                rows.append(dict(method=method, channel=channel, fold=str(fold), file_macro_rmse=rmse))
            for subset, start in (("all_five", 0), ("exclude_previously_seen_fold_0", 1)):
                rmse = np.mean(np.asarray(independent)[start:, k])
                if start == 0:
                    np.testing.assert_allclose(rmse, results["scenarios_level", "scenario_2", channel], atol=1e-12, rtol=0)
                rows.append(dict(method=method, channel=channel, fold=subset, file_macro_rmse=rmse))
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--organizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--mapping", type=Path)
    args = parser.parse_args()
    if (args.run is None) != (args.mapping is None):
        parser.error("--run and --mapping must be supplied together")
    args.out.mkdir()
    with tempfile.TemporaryDirectory() as work:
        truth = Path(work)
        shutil.copytree(args.organizer / "storage/test_sets/final_test_set/scenario_2", truth / "scenario_2")
        score = scorer(args.organizer)
        replay_vsl(args.organizer, truth, score, args.out / "organizer_reference.json")
        if args.run is not None:
            replay_benchmark(args.run, args.mapping, truth, score, args.out / "organizer_metrics.csv")


if __name__ == "__main__":
    main()
