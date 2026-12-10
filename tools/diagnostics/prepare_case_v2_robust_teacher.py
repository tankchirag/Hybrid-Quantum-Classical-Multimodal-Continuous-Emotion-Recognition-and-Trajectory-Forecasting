"""Generate fit-only winsorized teacher histories on the unchanged waveform keys."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.diagnostics.omg_expressive_information import json_out, sha
from training.case_v2_causal_h0_h2 import crossfit, revision, waveform_features


def prepare(source, destination):
    destination.mkdir()
    provenance = json.loads((source / "provenance.json").read_text())
    waveforms = np.load(source / "waveforms.npy", mmap_mode="r", allow_pickle=False)
    features = np.stack([waveform_features(wave, 10) for wave in waveforms])
    with np.load(source / "supervision.npz", allow_pickle=False) as reader:
        supervision = dict(reader)
    histories, current, ids, models = crossfit(features, supervision["now"], supervision["groups"],
                                              provenance["config"], clip_quantiles=(.01, .99))
    np.testing.assert_array_equal(ids, supervision["teacher_ids"])
    supervision.update(predicted=histories, teacher_current=current)
    np.savez(destination / "supervision.npz", **supervision)
    (destination / "waveforms.npy").hardlink_to(source / "waveforms.npy")
    json_out(destination / "teacher_models.json", models)
    json_out(destination / "provenance.json", {
        **provenance, "commit": revision(), "teacher_variant": "fit_only_1_99_winsorized_waveform_ridge",
        "original_preparation_sha256": sha(source / "provenance.json"),
        "supervision_sha256": sha(destination / "supervision.npz"),
        "teacher_sha256": sha(destination / "teacher_models.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.out)
