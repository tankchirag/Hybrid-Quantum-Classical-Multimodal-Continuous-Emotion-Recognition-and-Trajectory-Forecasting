"""CASE-V2 read-only-source pilot: subject 1, stimulus video 1 only.

Run from the Thesis-CASE-V2 repository root. Uses existing CASE-V1 processing
components; never writes to the V1 dataset or the Git repository.

Output: D:/Datasets/CASE/processed_v2/pilot_sub01_vid01_causal/{report.json,sequence.npz}
No participant beyond 1 is opened; no model training is performed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from datasets.preprocessing.case_metadata import CaseMetadataManager
from datasets.preprocessing.case_label_generator import CaseLabelGenerator
from datasets.preprocessing.case_author_pipeline import CaseAuthorPipeline
from datasets.preprocessing.case_interpolator import CaseInterpolator
from datasets.preprocessing.case_harmonizer import CaseHarmonizer
from datasets.preprocessing.subject_normalizer import SubjectNormalizer
from datasets.preprocessing.label_scaler import LabelScaler
from datasets.preprocessing.temporal_contract import TemporalContract

SOURCE = Path(r"D:\Datasets\CASE")
OUTPUT = SOURCE / "processed_v2" / "pilot_sub01_vid01_causal"
SUBJECT, VIDEO = 1, 1
CHANNELS = ["ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap"]
EXPECTED_STEP_MS, SAMPLES_PER_FRAME = 500, 500


def main():
    physiological_path = SOURCE / "data" / "raw" / "physiological" / "sub1_DAQ.txt"
    annotation_path = SOURCE / "data" / "raw" / "annotations" / "sub1_joystick.txt"
    v1_path = SOURCE / "processed" / "samples" / "sub_01_vid_01.npz"
    for path in (physiological_path, annotation_path, v1_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    report = {"subject_id": SUBJECT, "video_id": VIDEO,
              "purpose": "V2 waveform input with exactly V1 labels/windows",
              "source_physiology": str(physiological_path),
              "source_annotations": str(annotation_path),
              "existing_v1": str(v1_path),
              "frame_convention": "[V1 2-Hz timestamp-499ms, timestamp] (500 samples, includes current)",
              "notes": ["First-pass waveform pilot; no changes to V1", 
                        "Uses V1 full-subject 2-Hz statistics for matched retrospective normalization",
                        "Recorded EMG underwent analog RMS at acquisition"]}

    metadata = CaseMetadataManager(SOURCE / "metadata")
    metadata.load()
    pipeline = CaseAuthorPipeline(metadata, CaseLabelGenerator(metadata))
    print("Reading and calibrating participant 1 (existing Python path)...", flush=True)
    converted = pipeline.process_subject(physiological_path, annotation_path, SUBJECT)
    interpolator = CaseInterpolator()
    print("Interpolating to V1 1-ms / 50-ms grids...", flush=True)
    interpolated = interpolator.process(converted.physiology, converted.annotations)
    print("Building exact V1 2-Hz reference and normalization...", flush=True)
    harmonized = CaseHarmonizer().process_subject(interpolated.physiology,
                                                  interpolated.annotations, SUBJECT).dataframe
    norm = SubjectNormalizer()
    # Match the actual SubjectNormalizer logic in V1: pandas sample std, epsilon in denominator.
    means = harmonized[CHANNELS].mean()
    stds = harmonized[CHANNELS].std()
    eps = float(norm.epsilon)
    normalized = norm.process_subject(harmonized).dataframe
    scaled = LabelScaler().process_subject(normalized).dataframe
    video_df = scaled[scaled["video"] == VIDEO].copy().reset_index(drop=True)
    if video_df.empty:
        raise AssertionError("No valid V1 rows for requested stimulus")
    contract = TemporalContract().process_subject(video_df)
    n_frames = len(video_df)
    n_windows = int(contract.X.shape[0])
    with np.load(v1_path, allow_pickle=False) as archive:
        v1_x = archive["X"]
        v1_history = archive["label_history"]
        v1_future = archive["y"]
    if tuple(v1_x.shape) != tuple(contract.X.shape):
        raise AssertionError(f"V1 X shape mismatch: stored={v1_x.shape}, regenerated={contract.X.shape}")
    np.testing.assert_allclose(contract.X, v1_x, atol=1e-5, rtol=1e-5,
                               err_msg="V1 physiology mismatch: check original pipeline/config version")
    np.testing.assert_allclose(contract.label_history, v1_history, atol=1e-6, rtol=1e-6,
                               err_msg="V1 VA history mismatch")
    np.testing.assert_allclose(contract.y, v1_future, atol=1e-6, rtol=1e-6,
                               err_msg="V1 future VA mismatch")
    # Check the precise eligible subset will use the same stored target arrays.
    np.testing.assert_array_equal(contract.y[1:], v1_future[1:])
    np.testing.assert_array_equal(contract.label_history[1:, -1, :], v1_history[1:, -1, :])
    report["v1_targets_reproduced"] = True
    report["v1_windows"] = n_windows
    report["v1_X_shape"] = list(v1_x.shape)
    report["v1_history_shape"] = list(v1_history.shape)
    report["v1_y_shape"] = list(v1_future.shape)

    # Build only the 2-Hz frames needed to constitute observation windows.
    # The final H=20 target-only frames do not require physiology for this pilot.
    required_frames = n_frames - int(contract.forecast_steps)
    times = video_df["time_ms"].to_numpy(dtype=np.float64)
    if not np.all(np.diff(times) == EXPECTED_STEP_MS):
        raise AssertionError("V1 video timestamp grid not contiguous at 500-ms intervals")
    high_t = interpolated.physiology.iloc[:, 0].to_numpy(dtype=np.float64)
    high_x = interpolated.physiology.iloc[:, 1:9].to_numpy(dtype=np.float32)
    # Video is interpolated as numeric by V1 pipeline. Reject any frame that
    # crosses categorical boundaries, including mixed/rounded IDs.
    high_vid = interpolated.physiology.iloc[:, 9].to_numpy(dtype=np.float64)
    if len(high_t) == 0 or np.any(np.diff(high_t) <= 0):
        raise AssertionError("Non-monotonic 1-ms physiology timestamps")
    # Frame 0 has no full lookback within this video: exclude V1 window start 0.
    if n_windows < 2:
        raise AssertionError("Not enough windows for causal framing after dropping first start")
    selected_times = times[1:required_frames]
    frames = np.empty((len(selected_times), len(CHANNELS), SAMPLES_PER_FRAME), dtype=np.float32)
    bad = []
    for i, t in enumerate(selected_times):
        # Causal frame: 500 1-ms samples ending at the observed model timestamp t.
        frame_start = t - (SAMPLES_PER_FRAME - 1)
        lo = int(np.searchsorted(high_t, frame_start, side="left"))
        hi = int(np.searchsorted(high_t, t, side="right"))
        if hi - lo != SAMPLES_PER_FRAME:
            bad.append({"frame": i + 1, "end_ms": float(t), "count": int(hi-lo)})
            continue
        actual = high_t[lo:hi]
        if not np.allclose(actual, frame_start + np.arange(SAMPLES_PER_FRAME), rtol=0, atol=1e-7):
            bad.append({"frame": i + 1, "end_ms": float(t), "problem": "irregular 1ms timestamps"})
            continue
        if not np.all(np.rint(high_vid[lo:hi]).astype(int) == VIDEO):
            bad.append({"frame": i + 1, "end_ms": float(t), "problem": "video boundary / interpolated categorical ID"})
            continue
        # Convert with V1-derived subject-wide 2-Hz z-score statistics.
        values = (high_x[lo:hi].astype(np.float64) - means.to_numpy()) / (stds.to_numpy() + eps)
        frames[i] = values.T.astype(np.float32)
    report["waveform_frames_requested"] = int(len(selected_times))
    report["v1_window_start_offset"] = 1
    report["eligible_v1_window_start_indices"] = [1, n_windows - 1]
    report["eligible_window_count"] = n_windows - 1
    report["invalid_frames"] = bad[:30]
    report["invalid_frame_count"] = len(bad)
    if bad:
        raise AssertionError(f"{len(bad)} frames failed alignment. First: {bad[:3]}")
    if not np.all(np.isfinite(frames)):
        raise AssertionError("NaN/Inf detected in waveform sequence")
    # The last sample of every trailing frame should reproduce the V1 current-time point.
    sampled = frames[:, :, -1]
    expected = video_df[CHANNELS].to_numpy(dtype=np.float32)[1:required_frames]
    np.testing.assert_allclose(sampled, expected, atol=3e-4, rtol=3e-4,
                               err_msg="Frame-start physiology differs from V1 samples")
    report["frame_end_v1_scalars_match"] = True
    report["sequence_shape"] = list(frames.shape)
    report["logical_observation_shape"] = [int(contract.history_steps), len(CHANNELS), SAMPLES_PER_FRAME]
    report["normalization"] = "V1 statistics (2-Hz full-subject, sample std ddof=1) applied to 1-kHz waveforms"
    # Ensure physical storage supplies exactly T frames for each remaining V1 window.
    assert len(frames) - int(contract.history_steps) + 1 == n_windows - 1
    report["status"] = "PASS"

    # Only V1 starts 1..n_windows-1 are eligible. For original V1 start s >= 1,
    # slice frames[s-1:s-1+120] and targets v1_history[s], v1_future[s].
    # Do not store duplicated overlapping waveform windows.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUTPUT / "sequence.npz", physiology=frames,
             timestamps_ms=selected_times.astype(np.int64),
             v1_frame_index_offset=np.int32(1),
             subject_id=np.int32(SUBJECT), video_id=np.int32(VIDEO),
             channel_names=np.asarray(CHANNELS, dtype="U20"))
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS — original CASE-V1 inputs and targets reproduced")
    print("V2 sequence:", frames.shape, "logical window:", report["logical_observation_shape"])
    print("Output:", OUTPUT)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("PILOT STOPPED WITHOUT GENERATING V2 DATA. Reason:", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
