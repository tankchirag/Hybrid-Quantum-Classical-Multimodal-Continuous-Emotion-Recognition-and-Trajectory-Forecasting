"""Regression for training-only dense preparation and exact anchor nesting."""
import json
from zipfile import ZipFile

import numpy as np

from training import case_epic_adequacy
from training.case_epic_official import read, sha


def test_preparation_reads_training_streams_and_nests_legacy_anchors(tmp_path, monkeypatch):
    prior = tmp_path / "prior"
    prior.mkdir()
    raw = tmp_path / "release.zip"
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"scenario_2": {"subjects": {"1": 11, "2": 22, "3": 33}}}))
    with ZipFile(raw, "w") as archive:
        for released_id, split in [(11, "train"), (22, "train"), (33, "test")]:
            for kind in ("physiology","annotations"):
                archive.writestr(f"scenario_2/fold_1/{split}/{kind}/sub_{released_id}_vid_0.csv", "fixture")
    wave = np.zeros((2000, 8), dtype=np.float32)
    count = 201
    annotation = np.column_stack((np.arange(count)*50, np.ones((count,2))))
    old_keys = np.arange(0,count,100)
    pilot = []
    calls = []

    for person, role in [(1,"fit"), (2,"inner"), (3,"test")]:
        name = f"{role}_{person}_0"
        np.save(prior / f"{name}.npy", wave, allow_pickle=False)
        np.savez(prior / f"{name}.npz", time=annotation[old_keys,0], target=annotation[old_keys,1:])
        pilot.append(dict(participant=person, clip=0, role=role, name=name,
                          waveform_sha256=sha(prior / f"{name}.npy")))

    (prior / "manifest.json").write_text(json.dumps({
        "materialized_fold": 1, "id_map_sha256": sha(mapping), "release_sha256": sha(raw), "pilot": pilot,
    }))

    def inspect(_, members):
        assert len(members) == 2 and all('/train/' in info.filename for info in members.values())
        calls.append(members)
        return wave, annotation, np.arange(count), np.ones(count,dtype=bool), 0

    monkeypatch.setattr(case_epic_adequacy, "inspect_clip", inspect)
    out = tmp_path / "dense"
    case_epic_adequacy.prepare(raw, mapping, prior, out)
    assert len(calls) == 2
    assert {row["role"] for row in read(out / "manifest.json")["pilot"]} == {"fit", "inner"}
    assert not list(out.glob("test_*"))
    with np.load(out / "fit_1_0.npz", allow_pickle=False) as dense:
        np.testing.assert_array_equal(dense["time"], annotation[::20,0])
        np.testing.assert_array_equal(dense["time"][::5], annotation[old_keys,0])
