"""Read-only CASE-V2 normalization and resampling source-contract audit.

Uses repository source and synthetic signals only.
Does not read sealed subjects, modify data, or train models.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

FILES = {
    "exporter": "tools/case_v2/build.py",
    "interpolator": "datasets/preprocessing/case_interpolator.py",
    "harmonizer": "datasets/preprocessing/case_harmonizer.py",
    "normalizer": "datasets/preprocessing/subject_normalizer.py",
}

FILTER_NAMES = {
    "resample_poly", "decimate", "filtfilt", "sosfilt",
    "sosfiltfilt", "lfilter", "firwin",
    "butter", "cheby1", "cheby2", "ellip",
}

def source_contract(root):
    evidence = {}
    source = {}

    for name, relative in FILES.items():
        path = root / relative
        raw = path.read_bytes()
        src = raw.decode("utf-8-sig")
        ast.parse(src, filename=str(path))
        source[name] = src
        evidence[name] = {
            "file": relative,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    exporter = source["exporter"]
    harmonizer = source["harmonizer"]
    interpolator = source["interpolator"]
    normalizer = source["normalizer"]

    checks = {
        "full_subject_normalization": all(x in exporter for x in (
            "harmonized[CHANNELS].mean()",
            "harmonized[CHANNELS].std()",
            "means) / (stds + eps)",
        )),
        "causal_waveform_frames": all(x in exporter for x in (
            "SAMPLES_PER_FRAME = 500",
            "frame_start = t - (SAMPLES_PER_FRAME - 1)",
            "np.searchsorted(high_t, frame_start",
            "np.searchsorted(high_t, t, side=\"right\")",
        )),
        "v1_target_equivalence": all(x in exporter for x in (
            'archive["label_history"]',
            'archive["y"]',
            "assert_allclose(contract.label_history, v1_history",
            "assert_allclose(contract.y, v1_future",
        )),
        "physiology_np_interp": "np.interp(" in harmonizer,
        "annotations_np_interp": "result[\"valence\"] = np.interp(" in harmonizer
            and "result[\"arousal\"] = np.interp(" in harmonizer,
        "annotation_50ms_grid": "50," in interpolator,
        "normalization_uses_full_dataframe": all(
            x in normalizer for x in (
                "df[column].mean()",
                "df[column].std()",
            )
        ),
    }

    # Inspect actual function bodies, not the entire repository.
    tree = ast.parse(harmonizer)
    method_names = {"resample_physiology", "resample_annotations"}
    filter_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in method_names:
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                func = child.func
                name = (func.attr if isinstance(func, ast.Attribute)
                        else func.id if isinstance(func, ast.Name) else "")
                if name in FILTER_NAMES:
                    filter_calls.append({
                        "method": node.name, "function": name,
                        "line": child.lineno,
                    })

    return {
        "files": evidence,
        "checks": checks,
        "harmonizer_explicit_filter_calls": filter_calls,
        "scope": (
            "Source-contract review only; upstream author preprocessing, "
            "sensor acquisition filtering, and CNN spectral response "
            "are not established by this check."
        ),
    }


def aliasing_demonstration():
    """Synthetic illustration, NOT measured CASE data."""
    fs = 20.0
    target_fs = 2.0
    t = np.arange(0, 20, 1 / fs)

    results = {}
    for frequency in (0.6, 1.4):
        signal = np.sin(2 * np.pi * frequency * t)

        # Mirrors selection of timestamps on the low-rate grid.
        direct = np.interp(
            np.arange(0, 20, 1 / target_fs), t, signal
        )

        # A simple 500-ms bin average for illustration only:
        # not a replacement for a designed anti-alias FIR filter.
        averaged = signal.reshape(-1, 10).mean(axis=1)
        results[str(frequency)] = {
            "frequency_hz": frequency,
            "direct_2hz_rms": float(np.sqrt(np.mean(direct**2))),
            "boxcar_2hz_rms": float(np.sqrt(np.mean(averaged**2))),
        }

    # 1.4 Hz aliases to 0.6 Hz at a 2 Hz sampling rate.
    time_low = np.arange(0, 20, 0.5)
    x1 = np.sin(2 * np.pi * 0.6 * time_low)
    x2 = np.sin(2 * np.pi * 1.4 * time_low)
    return {
        "synthetic_only": True,
        "new_nyquist_hz": 1.0,
        "frequency_comparison": results,
        "alias_frequency_hz": 0.6,
        "aliased_pair_absolute_correlation": float(
            abs(np.corrcoef(x1, x2)[0, 1])
        ),
        "caution": (
            "The boxcar is illustrative, not a validated anti-alias "
            "filter and not the original proposed annotation implementation."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error("Output directory exists; refusing overwrite")

    contract = source_contract(args.repo)
    if not all(contract["checks"].values()):
        raise RuntimeError(
            "Source contract changed: " +
            str({k: v for k, v in contract["checks"].items() if not v})
        )

    demonstration = aliasing_demonstration()
    report = {
        "status": "PASS",
        "source_contract": contract,
        "synthetic_aliasing_demonstration": demonstration,
        "conclusions": {
            "waveform_preservation": "Implemented in exporter",
            "full_recording_normalization": "Implemented; noncausal",
            "harmonizer_explicit_antialias": (
                "No recognized filtering calls in resampling methods"
                if not contract["harmonizer_explicit_filter_calls"]
                else "Filtering calls detected; manually inspect"
            ),
            "annotation_2hz": "Linear interpolation",
            "raw_signal_fidelity": "NOT_TESTED",
            "annotation_delay_accuracy": "NOT_TESTED",
            "matched_v1_v2_performance": "NOT_TESTED",
        },
        "sealed_test_accessed": False,
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )

    lines = [
        "# CASE-V2 — Signal preprocessing source-contract audit",
        "",
        "## Source checks",
        "",
        "| Contract | Verified |",
        "|---|---|",
    ]
    for name, ok in contract["checks"].items():
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} |")

    lines += [
        "",
        "## Conclusions",
        "",
        "- CASE-V2 waveform construction is verified at source level.",
        "- Full-recording normalization is noncausal.",
        "- No recognized explicit anti-alias filter is called by the",
        "  reviewed CASE harmonizer resampling methods.",
        "- The 2 Hz annotations are obtained via linear interpolation.",
        "- Synthetic 1.4 Hz signals alias on a 2 Hz sampled grid.",
        "- The synthetic illustration is not an empirical CASE measurement.",
        "",
        "## Remaining verification",
        "",
        "- Upstream author-pipeline acquisition and filtering",
        "- Raw physiological signal spectral fidelity",
        "- Original annotation timing and physiological response delays",
        "- Causal/train-only normalization alternatives",
        "- Matched CASE-V1 versus CASE-V2 experiment",
        "",
    ]

    (args.output_dir / "audit.md").write_text("\n".join(lines))
    print("SOURCE CONTRACT PASS")
    print(json.dumps(report["conclusions"], indent=2))
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
