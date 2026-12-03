"""CASE-V2 waveform exporter built from the validated causal pilot.

Usage from Thesis-CASE-V2 repository root:
    python case_v2_build.py --subject 1
    python case_v2_build.py --subjects 1-25   # only after pilot validation

Only subjects 1-25 (development cohort) are permitted. Existing CASE-V1 data
are read solely for exact input/target equivalence checks. Raw recordings are
processed once per subject; per-video waveforms are stored once, not as windows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np

REPO = Path(__file__).resolve().parents[2]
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
OUTPUT = SOURCE / "processed_v2" / "sequences"
CHANNELS = ["ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap"]
SAMPLES_PER_FRAME = 500


def export_subject(subject: int, videos: list[int], metadata: CaseMetadataManager, overwrite: bool = False) -> dict:
    if not (1 <= subject <= 25):
        raise ValueError(f"Subject {subject} outside development cohort 1..25")
    physiological_path = SOURCE / "data" / "raw" / "physiological" / f"sub{subject}_DAQ.txt"
    annotation_path = SOURCE / "data" / "raw" / "annotations" / f"sub{subject}_joystick.txt"
    for path in (physiological_path, annotation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    # The expensive author-calibration and 1-ms / 50-ms interpolation execute ONCE per subject.
    print(f"Subject {subject:02d}: source calibration...", flush=True)
    converted = CaseAuthorPipeline(metadata, CaseLabelGenerator(metadata)).process_subject(
        physiological_path, annotation_path, subject
    )
    print(f"Subject {subject:02d}: timestamp interpolation...", flush=True)
    interpolated = CaseInterpolator().process(converted.physiology, converted.annotations)
    harmonized = CaseHarmonizer().process_subject(
        interpolated.physiology, interpolated.annotations, subject
    ).dataframe

    normalizer = SubjectNormalizer()
    means = harmonized[CHANNELS].mean().to_numpy(dtype=np.float64)
    stds = harmonized[CHANNELS].std().to_numpy(dtype=np.float64)
    eps = float(normalizer.epsilon)
    scaled = LabelScaler().process_subject(normalizer.process_subject(harmonized).dataframe).dataframe

    high_t = interpolated.physiology.iloc[:, 0].to_numpy(dtype=np.float64)
    high_x = interpolated.physiology.iloc[:, 1:9].to_numpy(dtype=np.float32)
    high_vid = interpolated.physiology.iloc[:, 9].to_numpy(dtype=np.float64)
    if high_x.shape[1] != len(CHANNELS):
        raise AssertionError(f"Unexpected channel count: {high_x.shape}")
    if len(high_t) == 0 or np.any(np.diff(high_t) <= 0):
        raise AssertionError("Non-monotonic 1-ms physiology timestamps")

    results = {}
    for video in videos:
        v1_path = SOURCE / "processed" / "samples" / f"sub_{subject:02d}_vid_{video:02d}.npz"
        dest = OUTPUT / f"sub_{subject:02d}_vid_{video:02d}.npz"
        report_path = OUTPUT.parent / "reports" / f"sub_{subject:02d}_vid_{video:02d}.json"
        if not v1_path.is_file():
            raise FileNotFoundError(f"V1 target source missing: {v1_path}")
        if dest.exists() and not overwrite:
            print(f"  Video {video:02d}: SKIP (exists, --overwrite not specified)", flush=True)
            results[str(video)] = "SKIP_EXISTS"
            continue

        video_df = scaled[scaled["video"] == video].copy().reset_index(drop=True)
        if video_df.empty:
            raise AssertionError(f"Subject {subject} video {video}: no aligned 2-Hz rows")
        contract = TemporalContract().process_subject(video_df)
        with np.load(v1_path, allow_pickle=False) as archive:
            v1_x = archive["X"]
            v1_history = archive["label_history"]
            v1_future = archive["y"]
        if contract.X.shape != v1_x.shape:
            raise AssertionError(f"V1 shape mismatch sub={subject} video={video}: {contract.X.shape} != {v1_x.shape}")
        np.testing.assert_allclose(contract.X, v1_x, atol=1e-5, rtol=1e-5,
                                   err_msg=f"V1 physiology mismatch sub={subject} video={video}")
        np.testing.assert_allclose(contract.label_history, v1_history, atol=1e-6, rtol=1e-6,
                                   err_msg=f"V1 history mismatch sub={subject} video={video}")
        np.testing.assert_allclose(contract.y, v1_future, atol=1e-6, rtol=1e-6,
                                   err_msg=f"V1 future mismatch sub={subject} video={video}")

        n_windows = int(contract.X.shape[0])
        if n_windows < 2:
            raise AssertionError(f"Subject {subject} video {video}: insufficient causal windows")
        required_frames = len(video_df) - int(contract.forecast_steps)
        times = video_df["time_ms"].to_numpy(dtype=np.float64)
        if not np.all(np.diff(times) == 500):
            raise AssertionError(f"Non-contiguous 500-ms V1 grid sub={subject} video={video}")
        selected_times = times[1:required_frames]
        frames = np.empty((len(selected_times), len(CHANNELS), SAMPLES_PER_FRAME), dtype=np.float32)
        for i, t in enumerate(selected_times):
            frame_start = t - (SAMPLES_PER_FRAME - 1)
            lo = int(np.searchsorted(high_t, frame_start, side="left"))
            hi = int(np.searchsorted(high_t, t, side="right"))
            if hi - lo != SAMPLES_PER_FRAME:
                raise AssertionError(f"Wrong sample count sub={subject} vid={video} frame={i+1}: {hi-lo}")
            actual = high_t[lo:hi]
            if not np.allclose(actual, frame_start + np.arange(SAMPLES_PER_FRAME), atol=1e-7, rtol=0):
                raise AssertionError(f"Irregular timestamps sub={subject} vid={video} frame={i+1}")
            if not np.all(np.rint(high_vid[lo:hi]).astype(int) == video):
                raise AssertionError(f"Crossed video boundary sub={subject} vid={video} frame={i+1}")
            frames[i] = ((high_x[lo:hi].astype(np.float64) - means) / (stds + eps)).T.astype(np.float32)

        if not np.isfinite(frames).all():
            raise AssertionError(f"Nonfinite values sub={subject} vid={video}")
        expected = video_df[CHANNELS].to_numpy(dtype=np.float32)[1:required_frames]
        np.testing.assert_allclose(frames[:, :, -1], expected, atol=3e-4, rtol=3e-4,
                                   err_msg=f"Waveform endpoint != V1 sub={subject} vid={video}")
        assert len(frames) - int(contract.history_steps) + 1 == n_windows - 1

        # Original V1 logical start s>=1 maps to physical frames[s-1:s-1+T].
        # Labels remain sourced from *unchanged* V1 NPZ at [s].
        report = {
            "status": "PASS", "subject_id": subject, "video_id": video,
            "physiology_shape": list(frames.shape),
            "logical_observation_shape": [int(contract.history_steps), len(CHANNELS), SAMPLES_PER_FRAME],
            "v1_windows": n_windows, "eligible_v1_window_start_indices": [1, n_windows - 1],
            "eligible_window_count": n_windows - 1,
            "v1_npz": str(v1_path),
            "normalization": "V1 2-Hz full-subject mean/std (ddof=1) applied to 1-kHz waveforms",
            "frame_convention": "[t-499ms,t] including current 2-Hz timestamp",
            "channel_names": CHANNELS,
            "target_equivalence": True,
            "v1_waveform_endpoint_equivalence": True,
            "note": "V1 recognition=last observed VA; forecast=next 20 steps; no model training",
        }
        dest.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        # Temp files in the same directory: safe publication only after successful validation.
        tmp = dest.with_suffix(".tmp.npz")
        try:
            np.savez(tmp, physiology=frames,
                     timestamps_ms=selected_times.astype(np.int64),
                     v1_frame_index_offset=np.int32(1),
                     subject_id=np.int32(subject), video_id=np.int32(video),
                     channel_names=np.asarray(CHANNELS, dtype="U20"))
            tmp.replace(dest)
        finally:
            if tmp.exists():
                tmp.unlink()
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        results[str(video)] = "PASS"
        print(f"  Video {video:02d}: PASS | {frames.shape} | matched V1 windows {n_windows-1}", flush=True)
    return results


def parse_subjects(text: str) -> list[int]:
    if "-" in text:
        a, b = (int(x) for x in text.split("-", 1))
        subjects = list(range(a, b + 1))
    else:
        subjects = [int(x) for x in text.split(",")]
    if not subjects or any(s < 1 or s > 25 for s in subjects):
        raise argparse.ArgumentTypeError("Only development participants 1-25 permitted")
    return subjects


def main():
    parser = argparse.ArgumentParser(description="Reuse original CASE pipeline to export causal V2 waveform sequences")
    parser.add_argument("--subjects", type=parse_subjects, help="e.g. 1 or 1-25; only development cohort")
    parser.add_argument("--subject", type=int, help="single development participant, e.g. 1")
    parser.add_argument("--videos", type=int, nargs="+", default=list(range(1, 9)), help="emotional video IDs, default 1..8")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace previously exported V2 sequences")
    args = parser.parse_args()
    if (args.subject is None) == (args.subjects is None):
        parser.error("Set exactly one of --subject or --subjects")
    subjects = [args.subject] if args.subject is not None else args.subjects
    if any(s < 1 or s > 25 for s in subjects):
        parser.error("Never process sealed subjects 26..30")
    if not args.videos or any(v < 1 or v > 8 for v in args.videos):
        parser.error("Only emotional videos 1..8 permitted")

    metadata = CaseMetadataManager(SOURCE / "metadata")
    metadata.load()
    for subject in subjects:
        export_subject(subject, args.videos, metadata, args.overwrite)
    print("\nPASS: requested V2 development sequence exports completed. V1 untouched.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("V2 EXPORT STOPPED; investigate before expanding cohort.", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
