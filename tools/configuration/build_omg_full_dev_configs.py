"""Generate full OMG development configurations from the four CASE YAMLs.

Preserves method-specific architecture and optimization controls.
Does not authorize benchmark training or change CASE configurations.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml


METHODS = ("b1", "b2", "b3", "qsal")

DATA_ROOT = Path(
    "/hpc/faststorage/chandrayan/"
    "thesis_omg_phase2/datasets"
)

WINDOW_DIR = DATA_ROOT / "omg_native_va_windows_full_dev_candidate_v2"

DIMS = {"video": 512, "audio": 768, "text": 384}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section(config, name):
    value = config.setdefault(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def build(method, root):
    source = root / "configs" / f"case_{method}.yaml"
    destination = root / "configs" / f"omg_{method}_full_dev.yaml"

    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing configuration: {destination}"
        )

    original = yaml.safe_load(source.read_text(encoding="utf-8"))

    if not isinstance(original, dict):
        raise ValueError(f"Invalid CASE configuration: {source}")

    cfg = copy.deepcopy(original)

    # Experiment identity.
    exp = section(cfg, "experiment")
    exp["name"] = f"omg_{method}_full_dev"
    exp["description"] = (
        "OMG-Emotion source-disjoint development configuration. "
        "Frozen pretrained multimodal features, retrospective native "
        "utterance VA targets, T=10, H=10, K_input=0. "
        "Training and benchmark approval pending integration checks."
    )

    # Dataset: no original held-out local-test access.
    dataset = section(cfg, "dataset")
    dataset.update({
        "name": "omg_emotion",
        "type": "cached_native_va_windows",
        "root_dir": str(WINDOW_DIR),
        "train_split": "train",
        "val_split": "validation",
        "test_split": None,
        "config_path": None,
        "discrete_cardinalities": {},
        "source_split_policy":
            "candidate_source_disjoint_development_only",
        "target_policy":
            "retrospective_utterance_span_assignment_no_PCHIP",
    })

    # Exactly three OMG modalities.
    cfg["modalities"] = {
        "video": True,
        "audio": True,
        "text": True,
    }

    cfg["continuous_labels"] = ["valence", "arousal"]
    cfg["discrete_labels"] = []

    # Force cached feature input and explicit missingness.
    model = section(cfg, "model")
    model.update({
        "feature_input_mode": "pretrained_cached",
        "cached_feature_dims": dict(DIMS),
        "missing_observation_encoding": "learned",
    })

    # Native VA forecast: 5 seconds at 2 Hz.
    forecasting = section(cfg, "forecasting")
    forecasting["enabled"] = True
    forecasting["horizon"] = 10
    forecasting["forecast_horizon"] = 10
    forecasting["allow_target_prefix_slicing"] = False

    recognition = section(cfg, "recognition")
    recognition["enabled"] = True

    # No retrospective ground-truth VA predictor history.
    history = section(cfg, "history")
    history["enabled"] = False
    history["history_length"] = 0
    history["use_continuous_history"] = False
    history["use_discrete_history"] = False
    history["source"] = "disabled"

    history_encoder = section(cfg, "history_encoder")
    history_encoder["enabled"] = False

    # Preserve all method-specific training and quantum settings.
    # Run outputs are isolated from CASE and from other OMG methods.
    logging = section(cfg, "logging")
    logging["run_dir"] = f"runs/omg_phase2/{method}"

    runtime = section(cfg, "runtime")
    runtime["seed"] = 2026

    # Additional provenance fields. A future OMG runner must
    # explicitly validate these before permitting training.
    cfg["omg_development"] = {
        "stage": "configuration_only",
        "benchmark_approved": False,
        "window_dir": str(WINDOW_DIR),
        "T": 10,
        "H": 10,
        "K_input": 0,
        "sampling_hz": 2.0,
        "stride_steps": 1,
        "minimum_valid_history_steps_per_modality": 5,
        "observation_mask_policy": "learned_projector_encoding",
        "downstream_mask_contract_verified": False,
        "input_policy":
            "history_features_and_masks_only_no_VA_history_no_future_features",
        "local_test_access": False,
        "base_case_config": str(source.relative_to(root)),
        "base_case_config_sha256": digest(source),
    }

    # Validate the non-negotiable OMG constraints.
    assert cfg["modalities"] == {
        "video": True, "audio": True, "text": True
    }
    assert cfg["model"]["cached_feature_dims"] == DIMS
    assert cfg["history"]["enabled"] is False
    assert cfg["history_encoder"]["enabled"] is False
    assert cfg["forecasting"]["horizon"] == 10
    assert cfg["dataset"]["test_split"] is None
    assert cfg["omg_development"]["K_input"] == 0

    # Ensure full CASE control sections were retained.
    for name in (
        "model", "training", "optimizer", "scheduler",
        "loss", "runtime", "logging"
    ):
        if name not in original or name not in cfg:
            raise ValueError(f"{method}: missing control section {name}")

    destination.write_text(
        "# OMG Phase 2 — Full-development configuration\n"
        "# Generated from the corresponding CASE architecture.\n"
        "# NOT YET APPROVED FOR BENCHMARK TRAINING.\n\n"
        + yaml.safe_dump(
            cfg,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        ),
        encoding="utf-8",
    )

    loaded = yaml.safe_load(destination.read_text(encoding="utf-8"))
    if loaded != cfg:
        raise AssertionError("YAML round-trip mismatch")

    return {
        "method": method,
        "source": str(source.relative_to(root)),
        "source_sha256": digest(source),
        "output": str(destination.relative_to(root)),
        "output_sha256": digest(destination),
        "status": "CONFIGURATION_VALIDATED",
        "benchmark_approved": False,
        "inherited_controls": [
            key for key in original
            if key not in (
                "experiment", "dataset", "modalities",
                "continuous_labels", "discrete_labels",
                "forecasting", "recognition", "history",
                "history_encoder", "logging", "runtime",
                "model"
            )
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()

    root = args.repo_root.resolve(strict=True)

    if not (WINDOW_DIR / "effective_config.json").is_file():
        raise FileNotFoundError(
            f"Verified OMG V2 window provenance not found: {WINDOW_DIR}"
        )

    for method in METHODS:
        path = root / "configs" / f"omg_{method}_full_dev.yaml"
        if path.exists():
            raise FileExistsError(
                f"Output exists: {path}. No files were generated."
            )

    results = [build(method, root) for method in METHODS]

    report = {
        "audit": "omg_full_development_configuration_generation",
        "status": "PASS",
        "training_approved": False,
        "dataset": str(WINDOW_DIR),
        "methods": results,
        "open_checks": [
            "End-to-end observation-mask behavior",
            "B2 lazy optimizer parameter registration",
            "B1/B2/B3/QSAL forward and loss compatibility",
            "Quantum-specific runtime and gradient integration",
            "Full development training runner",
            "Pretrained encoder checkpoint provenance",
        ],
    }

    output = root / "reports" / "omg_full_dev_config_generation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
