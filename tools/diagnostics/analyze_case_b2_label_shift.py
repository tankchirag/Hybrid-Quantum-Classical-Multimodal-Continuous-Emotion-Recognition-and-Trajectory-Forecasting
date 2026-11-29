#!/usr/bin/env python3
"""Read-only joint analysis of CASE label-distribution audit and B2 subject evaluation.

Consumes existing JSON only: does not load NPZ, model or test split.
Writes a CSV, JSON and Markdown report in a new output directory (never overwrites).
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["split", "subject_id", "label", "label_mean", "label_std", "train_label_mean", "train_label_std", "mean_offset_vs_train", "forecast_ccc", "forecast_rmse", "forecast_mae", "forecast_bias", "forecast_pred_std", "recognition_ccc", "recognition_rmse", "hold_rmse", "forecast_minus_hold_rmse", "forecast_minus_hold_mse"]

def weighted_moments(data, label):
    total = sum(int(d["samples"]) for d in data.values())
    if not total:
        raise ValueError("No subject-label samples")
    mu = sum(int(d["samples"]) * float(d[label]["mean"]) for d in data.values()) / total
    second = sum(int(d["samples"]) * (float(d[label]["std"])**2 + float(d[label]["mean"])**2) for d in data.values()) / total
    return mu, math.sqrt(max(0.0, second - mu**2))

def load(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)

def compute(audit, evaluation):
    checks = audit.get("checks", {})
    for check in ("subject_disjoint", "file_disjoint", "all_files_window_alignment_and_finite", "same_video_set_for_all_analyzed_subjects"):
        if checks.get(check) is not True:
            raise ValueError(f"Dataset audit did not pass: {check}")
    if evaluation.get("no_ground_truth_label_history_input") is not True:
        raise ValueError("Only no-history B2 checkpoint evaluation is supported")
    out = []
    for split in ("train", "val"):
        a_split = "validation" if split == "val" else "train"
        labels_by_id = audit["by_subject"][a_split]
        metrics_by_id = evaluation["splits"][split]["per_subject"]
        if evaluation["splits"][split].get("partial"):
            raise ValueError(f"Partial evaluation in {split} is insufficient")
        if set(labels_by_id) != set(metrics_by_id):
            raise ValueError(f"Participant IDs do not match for {split}: audit={sorted(labels_by_id)} eval={sorted(metrics_by_id)}")
        for sid in sorted(labels_by_id, key=int):
            d = labels_by_id[sid]
            result = metrics_by_id[sid]
            for label in ("valence", "arousal"):
                ref_mu, ref_sd = weighted_moments(audit["by_subject"]["train"], label)
                f = result["forecasting"][label]
                r = result["recognition"][label]
                h = result["recognition_hold"][label]
                out.append({
                    "split": a_split, "subject_id": int(sid), "label": label,
                    "label_mean": d[label]["mean"], "label_std": d[label]["std"],
                    "train_label_mean": ref_mu, "train_label_std": ref_sd,
                    "mean_offset_vs_train": d[label]["mean"] - ref_mu,
                    "forecast_ccc": f["ccc"], "forecast_rmse": f["rmse"], "forecast_mae": f["mae"],
                    "forecast_bias": f["prediction_mean"] - f["target_mean"],
                    "forecast_pred_std": f["prediction_std"],
                    "recognition_ccc": r["ccc"], "recognition_rmse": r["rmse"],
                    "hold_rmse": h["rmse"],
                    "forecast_minus_hold_rmse": f["rmse"] - h["rmse"],
                    "forecast_minus_hold_mse": f["mse"] - h["mse"],
                })
    return out

def report_md(rows, audit, evaluation, audit_path, eval_path):
    val = [r for r in rows if r["split"] == "validation"]
    lines = [
        "# CASE-B2: Validation-subject label distribution vs prediction error", "",
        f"**Created (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        f"**Label audit:** `{audit_path}`  ", f"**Checkpoint evaluation:** `{eval_path}`  ",
        f"**Checkpoint:** `{evaluation.get('checkpoint', 'unknown')}`", "",
        "## Research question", "",
        "Does subject-wise valence/arousal distribution variability coincide with poor B2 generalization?",
        "This is a descriptive comparison, not a causal explanation.", "",
        "## Verified protocol", "",
        f"- Subject/file disjointness: {audit['checks']['subject_disjoint']}/{audit['checks']['file_disjoint']}",
        f"- Shared stimulus video sets across analyzed subjects: {audit['checks']['same_video_set_for_all_analyzed_subjects']}",
        "- Validation participants remain unseen during model training; test participants are not inspected.",
        "- All subjects' labels are reconstructed as unique timestamps by the separate CASE audit.", "",
        "## Same-checkpoint inference loss", "",
        f"- Train combined MSE: {evaluation['splits']['train']['checkpoint_objective_mse']:.6f}",
        f"- Validation combined MSE: {evaluation['splits']['val']['checkpoint_objective_mse']:.6f}",
        f"- Validation/train ratio: {evaluation['gap']['validation_to_training_mse_ratio']:.3f}", "",
        "## Five validation participants", "",
        "Positive forecast-minus-hold RMSE means the decoder is worse than holding its own current recognition estimate.", "",
        "| ID | Label | Ground-truth mean | Label SD | Forecast CCC | Forecast RMSE | Prediction bias | Hold RMSE | Δ RMSE vs hold |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(val, key=lambda r: (r["subject_id"], r["label"])):
        lines.append(f"| {r['subject_id']} | {r['label']} | {r['label_mean']:+.3f} | {r['label_std']:.3f} | {r['forecast_ccc']:.3f} | {r['forecast_rmse']:.3f} | {r['forecast_bias']:+.3f} | {r['hold_rmse']:.3f} | {r['forecast_minus_hold_rmse']:+.3f} |")
    lines += ["", "## Descriptive findings", ""]
    for label in ("valence", "arousal"):
        subset = [r for r in val if r["label"] == label]
        smallest_sd = min(subset, key=lambda r: r["label_std"])
        worst_rmse = max(subset, key=lambda r: r["forecast_rmse"])
        worse_hold = sum(r["forecast_minus_hold_mse"] > 0 for r in subset)
        lines.append(f"- **{label.title()}:** Lowest validation label SD: subject {smallest_sd['subject_id']} ({smallest_sd['label_std']:.3f}); highest forecast RMSE: subject {worst_rmse['subject_id']} ({worst_rmse['forecast_rmse']:.3f}); forecast MSE is worse than recognition-hold for {worse_hold}/5 validation subjects.")
    lines += ["", "## Interpretation and limits", "",
        "- A narrow ground-truth label range can depress or destabilize CCC despite moderate absolute error; judge CCC together with RMSE and prediction bias.",
        "- Mean or variance differences are *descriptive*. They cannot prove that emotion-label shift causes validation failure.",
        "- Physiological input distributions, participant calibration, true future-change behavior, and video-level prediction errors are not included in these two source reports.",
        "- The five validation people (not tens of thousands of overlapping windows) form the main independent units for participant-level conclusions.",
        "- Because model choice used this validation split, do not present it as an untouched test set.",
        "- Do not interpret aggregate training/validation means as evidence of universal label-support overlap.",
        "", "## Reproduction", "", "```bash",
        "python tools/diagnostics/analyze_case_b2_label_shift.py \\",
        "  --audit runs/case_dataset_audit/20261125/case_split_label_audit.json \\",
        "  --evaluation runs/case_b2_fixed_mse_stability/20261122_224553_104391/subject_generalization_full.json \\",
        "  --output-dir runs/case_b2_label_shift_analysis/20261126", "```", "",
    ]
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--evaluation", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()
    audit = load(args.audit)
    evaluation = load(args.evaluation)
    rows = compute(audit, evaluation)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    targets = {"json": output/"case_b2_label_shift_vs_errors.json", "csv": output/"case_b2_label_shift_vs_errors.csv", "md": output/"case_b2_label_shift_vs_errors.md"}
    for path in targets.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    targets["json"].write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).isoformat(), "audit_source": str(args.audit), "evaluation_source": str(args.evaluation), "participant_label_rows": rows}, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    with targets["csv"].open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    targets["md"].write_text(report_md(rows, audit, evaluation, args.audit, args.evaluation), encoding="utf-8")
    print(f"PASS: matched {len(rows)//2} participants across train/validation, each with valence/arousal")
    print(f"Saved: {', '.join(str(v) for v in targets.values())}")
    for r in rows:
        if r["split"] == "validation":
            print(f"subject={r['subject_id']} {r['label']} label_sd={r['label_std']:.3f} forecast_CCC={r['forecast_ccc']:.3f} forecast_RMSE={r['forecast_rmse']:.3f} versus_hold_ΔMSE={r['forecast_minus_hold_mse']:+.4f}")

if __name__ == "__main__":
    main()
