"""Reproduce the consolidated per-run and per-channel evidence table."""
import csv
import json
from pathlib import Path


ROOT = Path("reports")
DESTINATION = ROOT / "consolidation_2026-12-10"
FULL = ROOT / "final_multiseed_comparison_v1"
GUARDED = ROOT / "case_recognition_forecasting_benchmark_v1"
RESOLUTION = ROOT / "autonomous_generalization_resolution_v1"


def load(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def full_rows():
    recovered = load(RESOLUTION / "recovered_checkpoint_manifest.json")
    for dataset, protocol in (
        ("case", "CASE-V1 retrospective Fold 1"),
        ("omg", "OMG native source-exclusive development"),
    ):
        directory = FULL / dataset
        weights = {row["sha256"]: row["path"] for row in recovered[f"{dataset}_full"]}
        selected = {
            (row["method"], str(row["seed"])): row
            for row in load(directory / "checkpoint_manifest.json")
        }
        source = directory / "selected_metrics.csv"
        for row in read_rows(source):
            run = selected[(row["method"], row["seed"])]
            sha = run["checkpoint_sha256"]
            yield normalize(row, source, protocol, "direct", {
                "checkpoint_path": weights[sha], "checkpoint_sha256": sha,
                "selection_criterion": run["criterion"],
                "training_status": "full development run",
                "fold": "1" if dataset == "case" else "native source-exclusive",
                "independent_groups": {"case": {"train": 20, "held": 5},
                                       "omg": {"train": 33, "held": 17}}[dataset][row["split"]],
                "comparator_source": directory / "references.json",
            })


def normalize(row, source, protocol, arm, provenance):
    return {
        "protocol": protocol, "method": row.get("method", "b2"), "arm": arm,
        "seed": row["seed"], "epoch": row.get("epoch") or "Not verified",
        "split": row["split"], "task": row["task"], "channel": row["channel"],
        **{key: row.get(key) or "Not measured" for key in (
            "n", "mse", "rmse", "ccc", "group_macro_mse", "skill_vs_zero",
            "mse_minus_recognition_hold", "prediction_slope_mean_abs",
        )},
        "source": source, **provenance,
    }


def guarded_rows():
    for source, weights_file in (
        (GUARDED / "group_metrics.csv", GUARDED / "checkpoint_manifest.json"),
        (GUARDED / "wrapper_screen_group_metrics.csv", GUARDED / "wrapper_screen.json"),
        (RESOLUTION / "subject_metrics.csv", RESOLUTION / "checkpoint_manifest.json"),
    ):
        for row in read_rows(source):
            if row["group"] == "all" and row.get("regime", "selected") == "selected":
                yield normalize(row, source, "CASE guarded capped development",
                                row["arm"], {
                                    "checkpoint_record": weights_file,
                                    "training_status": "bounded development run",
                                    "fold": "guarded stimulus-familiar split",
                                    "independent_groups": {"fit": 15, "inner": 5, "confirmation": 5}[row["split"]],
                                    "comparator_source": (
                                        GUARDED / "matched_references.json" if source.parent == GUARDED
                                        else RESOLUTION / "controls.json"
                                    ),
                                })


def main():
    rows = [*full_rows(), *guarded_rows()]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (DESTINATION / "model_performance.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", restval="Not verified")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
