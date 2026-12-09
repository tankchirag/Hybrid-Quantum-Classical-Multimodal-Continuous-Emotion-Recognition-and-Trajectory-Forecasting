"""Publish the conditional cross-wrapper screen, including only completed cells."""
import argparse
from pathlib import Path

from tools.diagnostics.assemble_case_multitask_benchmark import valid_metrics
from tools.diagnostics.assemble_training_quantum_attribution import effects, flatten, interval, write_csv
from tools.diagnostics.omg_expressive_information import json_out, read_json, sha
from training.case_multitask_benchmark import TASKS, task_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    p = Path("configs/case_multitask_extension_v1.json")
    plan = read_json(p)
    complete = read_json(args.private / "complete.json")
    if complete["plan_sha256"] != sha(p):
        raise ValueError("Conditional screen plan changed")
    results, rows, horizons, comparison_rows = {}, [], [], []
    for method in plan["methods"]:
        results[method] = {}
        for arm in plan["objectives"]:
            d = args.private / f"{method}_{arm}"
            record = read_json(d / "confirmation.json")
            actual = Path(record["path"])
            if sha(actual) != record["sha256"]:
                raise ValueError("Wrapper screen checkpoint changed")
            epochs = [read_json(p) for p in sorted(d.glob("epoch_*.json"))]
            tasks = TASKS[arm]
            results[method][arm] = {
                "path": str(actual), "sha256": record["sha256"],
                "epochs": [{"epoch": v["epoch"], "steps": len(v["steps"]), "seconds": v["seconds"],
                            "fit": {t: task_error(v["evaluation"]["train"], t) for t in tasks},
                            "inner": {t: task_error(v["evaluation"]["held"], t) for t in tasks}} for v in epochs],
                "gpu_peak_bytes": read_json(d / "selection.json")["gpu_peak_bytes"],
                "parameter_count": read_json(d / "selection.json")["parameter_count"],
                "metrics": {"inner": valid_metrics(epochs[-1]["evaluation"]["held"], tasks),
                            "confirmation": valid_metrics(record["metrics"], tasks)},
            }
            for split, stats in results[method][arm]["metrics"].items():
                flatten(stats, {"method": method, "arm": arm, "seed": plan["seed"], "split": split}, rows, horizons)
        for split in ("inner", "confirmation"):
            a, b = [results[method][arm]["metrics"][split] for arm in ("forecast_only", "direct")]
            x = interval(effects(a, b, ("forecast",)))
            comparison_rows.append({"method": method, "seed": plan["seed"], "split": split,
                                    "joint_forecast_mse": task_error(b, "forecast"),
                                    "forecast_only_mse": task_error(a, "forecast"),
                                    "difference": x["mean"], "lower": x["interval"][0], "upper": x["interval"][1]})
    json_out(args.out/"wrapper_screen.json", {"completion": complete, "plan": plan, "runs": results})
    write_csv(args.out/"wrapper_screen_comparison.csv", comparison_rows)
    write_csv(args.out/"wrapper_screen_group_metrics.csv", rows)
    write_csv(args.out/"wrapper_screen_horizon_metrics.csv", horizons)


if __name__ == "__main__":
    main()
