# CASE causal preprocessing implementation and validation

6 December 2026 · THI master's thesis · `research/case-causal-normalization-persistent-v1` from `a3a696e`

## Root cause and implemented boundary

Historical CASE-V1 and V2 use the participant's complete harmonized 2 Hz record to standardize physiology. V2 applies those same moments to 1 kHz waveforms. The preceding prefix audit changed only synthetic post-cutoff ECG and measured a maximum difference of 0.518718 normalized units in both versions. Two-sided interpolation also allows a raw sample after the cutoff to influence a nominally current value when the raw timestamps straddle the cutoff. These are input information violations for prospective forecasting. Effects on validation error remain unmeasured.

This implementation is opt-in. The historical offline course of execution remains `scripts/generate_case_dataset.py` → `CaseProcessor.process_video` → `SubjectNormalizer` for scalar inputs, and `tools/case_v2/build.py` for the waveform export. Existing configs and loaders retain that behavior. The historical generator includes all participants and was not executed here. The new exporter and loader restrict the cohort to participants 1–25.

| Component | Behavior |
|---|---|
| `datasets/preprocessing/case_causal.py:29` | Selects the latest raw support at or before each 1 ms grid point within a trusted half-open acquisition interval. Rejects duplicate/nonmonotonic timestamps. A frame ends at its 2 Hz tick and is eligible only when all 500 points, across all eight modalities, have finite in-video support within the configured maximum age. No observation borrows a point from the previous or next video. |
| `datasets/preprocessing/case_causal.py:125` | Fits a frozen per-channel mean and sample SD on 2 Hz endpoints of valid training frames only, weighted by endpoint count. Uses float64 moment calculations and records the fitted cohort and endpoint count. The builder's fit pass opens only the training subjects' source files. |
| `datasets/preprocessing/case_causal.py:151` | Applies either train-fitted fixed moments or strictly prefix-only moments through each frame endpoint. Prefix state resets per video. The training scaler supplies cold-start statistics until the configured count of valid endpoints. Both policies use `max(SD, epsilon)`, and waveform values are cast to float32 after normalization. |
| `tools/case_causal/build.py:51,92,129` | Builds versioned artifacts by reading the DAQ physiology, acquisition intervals, legacy V2 timestamps and legacy V1 labels. Reuses CASE's pointwise calibration. Binds targets to the original V1 logical start, with physical waveform index start−1. Exports complete supported histories only. |
| `datasets/wrappers/case_causal_dataset.py:19,85,137` | Validates split, scaler provenance, channel order, artifact digest and timing bounds. Returns the existing CASE modality and supervision interface, with scalar V1 drawn from the final sample of each V2 frame. Returns no predictor VA history. |
| `configs/datasets/case_causal_normalization_v1.yaml` | Sets Fold 1, the prospective fixed-scaler policy, 10 ms maximum data age, 20 valid endpoints for prefix cold start, and a 1e-6 SD floor. |

The recommended first prospective comparison uses **train-fitted fixed** normalization. Statistics from completed historical training sessions are fitted and frozen before any held-out subject inference. This gives subject-independent calibration and makes the same raw prefix reproducible in batch and prospective use. Prefix adaptation is a separate hypothesis about reducing session shift. Its moments at tick t use only endpoints available through t. Implementations serving one tick at a time must retain that video's earlier endpoint state or recompute from its prefix. Full-record participant normalization is appropriate when the whole record is deliberately available under an offline protocol.

The acquisition clock and video boundary decisions are inputs to this contract. The exporter requires boundaries known by the time the corresponding observations are issued. It does not derive predictor boundaries using offline nearest-endpoint snapping or raw data after the cutoff. A trusted boundary manifest must be established before real export. A 10 ms maximum sample age is a conservative trial configuration and its actual coverage cost is unmeasured. Unsupported windows are dropped by observation support. Legacy target availability defines the comparison's candidate keys separately.

## Usage and provenance

Run from the isolated worktree. The exporter uses an explicit acquisition JSON array with one record per requested subject/video, each containing integer `subject_id`, integer `video_id`, and `start_ms` and `end_ms` in the DAQ clock. For example, a single record has the shape `{"subject_id":6,"video_id":1,"start_ms":0,"end_ms":61001}`. This is a synthetic interval illustrating schema only. All configured training and validation subjects must appear, videos for the same subject must be disjoint, and the baseline Fold 1 YAML expects training subjects 6–25 and validation subjects 1–5.

```bash
python -m tools.case_causal.build \
  --config configs/datasets/case_causal_normalization_v1.yaml \
  --acquisition /approved/development/acquisition.json \
  --raw-root /approved/development/data/raw \
  --legacy-root /approved/development/case-root \
  --output-root /separate/new-run-directory
```

The raw input layout is `physiological/subN_DAQ.txt` under the raw root. The legacy root supplies `processed/samples/sub_NN_vid_VV.npz` for V1 target arrays and `processed_v2/sequences/sub_NN_vid_VV.npz` for the V2 endpoint timestamps and identity fields. Legacy waveform values and V1 feature values are not used in the causal export. The legacy target/timestamp pair is a trusted matched input with verified IDs, index convention, tick spacing and array cardinality. The build hashes it, but cannot independently infer that an incorrect timestamp with a correctly shaped target has the right semantic alignment. Record the known-good legacy input pair when preparing the acquisition manifest.

Output is `<output-root>/case-causal-normalization-v1`. Build refuses an existing version directory and does not write into the raw or legacy roots. The manifest is published last, so a failed run leaves an incomplete directory with no loadable manifest. A retry can use a fresh output root. The manifest records effective config, exact config/acquisition digests, Git HEAD and exact source file digests (including new uncommitted code), input file identities, scaler policy and fitted subjects, per-training-sequence endpoint counts, candidate and retained window counts and output array digests. The reader exposes the SHA-256 of `manifest.json`. Pin it via `expected_manifest_sha256` for a matched run. Sequence files carry cutoff timestamps and latest raw support times. Full per-sample age and same-video checks run at construction.

Instantiate `CaseCausalDataset(output, "train", "v1")` or `CaseCausalDataset(output, "train", "v2")` and pass samples through `datasets.loaders.collate.collate` to the corresponding existing B2 model. Validation uses `"validation"` and the same artifact root and scaler. The historical train commands still select their historical loaders. The prospective rerun should explicitly select this dataset and pin the manifest. For an inference-only pipeline without retrospective targets use `past_only_frames` and `normalize_frames` with the frozen scaler fields and live video boundary/support information.

## CPU verification

The persistent worktree matched all seven restored files against the original temporary worktree byte for byte before finalization. Final source validation now rejects malformed configuration and acquisition records explicitly, rejects nonfinite scaler metadata at load time, and binds config/acquisition hashes to the bytes actually parsed. Timing and label artifact hashes are computed on the same open files used to load their arrays.

| CPU selection | Passed | Failed | Exit code | Elapsed |
|---|---:|---:|---:|---:|
| Causal module plus ten focused CASE compatibility modules | 50 | 0 | 0 | 18.26 s |
| CASE-V2, OMG, pretrained encoder integration selection | 155 | 0 | 0 | 4.00 s |

The focused selection contains 28 causal cases and 22 existing compatibility cases. The earlier total of 35 consisted of 13 causal cases and the same 22 compatibility cases. The final focused and broad selections overlap and should be reported separately. The broad regression selection also passed 155 tests before finalization. The original project virtual environment used Python 3.13.5, pytest 9.2.0, NumPy 2.5.4, pandas 3.1.1 and Torch 2.15.0+cu132. CUDA availability was false with devices hidden. The older data-dependent CASE scripts under `tests/case` were not executed. Synthetic tests exercised temporal, preprocessing and split contracts without requiring CASE data. The versioned machine-readable record is `CASE_Causal_Preprocessing_CPU_Verification_v1.json`.

The new tests cover:

- A raw gap straddling cutoff, suffix modification, truncation, cross-video isolation, unsupported frame rejection and timestamp support.
- Train-only moments, overlap rejection, fixed-state immutability during inference and prefix-only statistics with fixed-state cold start.
- Both policies through raw synthetic DAQ → export → verified loader. Scalar/waveform endpoints are exactly equal, target indexing is unchanged, and the first held-out observation is invariant when only its raw suffix changes. Training scaler metadata is identical across those builds.
- Existing no-history CASE-V1 and CASE-V2 B2 models consume the new inputs in actual CPU inference and return finite recognition `[1]` and forecast `[1,20]` tensors per VA channel.
- Rejection of each sealed ID before reading CASE sources, manifest/payload mismatch detection, overlapping video interval rejection, output overwrite prevention, and explicit reproduction of the legacy full-record normalizer.

Run both selections from the persistent worktree with the existing project virtual environment active.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m pytest -q -p no:cacheprovider \
  tests/test_case_causal_preprocessing.py \
  tests/test_case_v2_loader_encoder.py tests/test_case_v2_artifact_contract.py \
  tests/test_case_v2_b2_integration.py tests/test_case_v2_preprocessing_audit.py \
  tests/test_case_v2_signal_contract.py \
  tests/test_case_v1_v2_controlled_preflight.py \
  tests/test_case_v1_v2_controlled_trainer.py \
  tests/test_case_v1_v2_controlled_evaluation.py \
  tests/test_case_training_adapter.py tests/test_case_training_dataset.py
python -B -m pytest -q -p no:cacheprovider \
  tests/test_case_v2_*.py tests/test_omg_*.py tests/test_pretrained_encoders_compatibility.py
```

## Input distribution measurement with identical observations

To isolate normalization, I compared the first 120 frames for each simulated participant on a dense exactly supported physiology timeline. For millisecond index `t=0..75000`, channel index `k=1..8`, and synthetic subject ID `s`, the signal was `t*k/75000 + 0.1*sin(t*k/900) + s*cos(k)/10 + (t>70000)*k/6`. Historical moments were fit on the full participant's `t=0,500,...,75000` samples and applied to the same waveform points. The fixed scaler used subject 6's endpoints at 500 through 60,500 ms. The two held-out fixtures were subjects 1 and 2. Prefix used a 20-endpoint cold start with the fixed fit. The selected history was 500 through 60,000 ms. No target arrays or window alignments change in this comparison.

Each table cell is the mean absolute V1 endpoint difference from historical normalization in normalized units.

| Synthetic subject | Policy | ECG | BVP | GSR | RSP | SKT | EMG-ZYGO | EMG-CORU | EMG-TRAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 held out | Fixed | 0.7906 | 0.7678 | 1.0330 | 0.6802 | 0.2651 | 0.2128 | 0.2254 | 0.3743 |
| 1 held out | Prefix | 1.4978 | 1.5252 | 1.6095 | 1.5688 | 1.5456 | 1.5846 | 1.5714 | 1.5365 |
| 2 held out | Fixed | 0.5674 | 0.6798 | 0.8925 | 0.6104 | 0.2776 | 0.2165 | 0.2389 | 0.3677 |
| 2 held out | Prefix | 1.4625 | 1.5112 | 1.5872 | 1.5578 | 1.5418 | 1.5738 | 1.5641 | 1.5363 |
| 6 training | Fixed | 0.3359 | 0.3385 | 0.3407 | 0.3423 | 0.3419 | 0.3412 | 0.3420 | 0.3424 |
| 6 training | Prefix | 1.3306 | 1.4660 | 1.5087 | 1.5246 | 1.5288 | 1.5326 | 1.5368 | 1.5373 |

In modality order as above, mean absolute differences over all 60,000 V2 waveform samples were:

| Synthetic subject | Policy | ECG | BVP | GSR | RSP | SKT | EMG-ZYGO | EMG-CORU | EMG-TRAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 held out | Fixed | 0.7936 | 0.7641 | 1.0297 | 0.6767 | 0.2632 | 0.2129 | 0.2245 | 0.3712 |
| 1 held out | Prefix | 1.4786 | 1.5104 | 1.5943 | 1.5500 | 1.5302 | 1.5707 | 1.5542 | 1.5190 |
| 2 held out | Fixed | 0.5703 | 0.6762 | 0.8891 | 0.6069 | 0.2756 | 0.2161 | 0.2375 | 0.3646 |
| 2 held out | Prefix | 1.4432 | 1.4965 | 1.5720 | 1.5389 | 1.5264 | 1.5599 | 1.5469 | 1.5190 |
| 6 training | Fixed | 0.3334 | 0.3355 | 0.3381 | 0.3395 | 0.3389 | 0.3386 | 0.3391 | 0.3396 |
| 6 training | Prefix | 1.3113 | 1.4518 | 1.4942 | 1.5064 | 1.5129 | 1.5183 | 1.5194 | 1.5202 |

For example, the fixed scaler shifted subject 1's mean ECG level by −0.7906 and increased its endpoint SD to 1.3149 times the historical SD. These are deliberately generated differences, not estimates of real cohort effects. The fixed versus historical comparison here changes fitting scope, fitting support, and denominator floor convention. The latter is inactive at these synthetic SDs apart from the legacy additive epsilon. Dense exact support isolates this from the interpolation change. Real recordings can also lose observations around boundaries, jitter, nonfinite channels or stale support.

## Next matched experiment and interpretation

1. Obtain trusted development acquisition intervals and confirm their clock against the paired legacy timestamp/target artifacts. With explicit authorization to generate new real-data artifacts, measure coverage, stale-frame counts, and per-subject/channel changes from both resampling and normalization. Compare each component independently on the common retained keys and show losses in eligibility by video.
2. Freeze the causal build identity before model selection. Compare the historical offline pipeline and fixed train-fitted causal pipeline on the same eligible subject/video/window keys. Refit each fold's scaler using its own training cohort only. Keep labels, horizons, model family, training budget, seeds and checkpoint criteria matched. Track modality amplitude shifts and coverages so shifts due to normalization can be distinguished from supported-sample attrition.
3. Retrain both representations with the authorized budget. Analyze recognition and forecasting separately, using subject-level uncertainty, per-horizon error, recognition hold and displacement skill. Run prefix adaptation as its own paired comparison if the fixed scaler leaves strong subject-level offsets. A historical checkpoint can be used to measure input sensitivity under the new transform, but its predictions are out-of-distribution evidence and cannot replace retraining.
4. Approval is required before training or submitting jobs. Real raw data export and cohort-wide shift quantification were deferred in this implementation. The verification used synthetic fixtures only. It supports the input validity contract for RQ2 and RQ3. It establishes no forecast accuracy, generalization improvement, or quantum contribution.

## Preserved files

- `configs/datasets/case_causal_normalization_v1.yaml`
- `datasets/preprocessing/case_causal.py`
- `datasets/wrappers/case_causal_dataset.py`
- `tools/case_causal/__init__.py`
- `tools/case_causal/build.py`
- `tests/test_case_causal_preprocessing.py`
- `docs/research/ai_audits/CASE_Causal_Preprocessing_Implementation_and_Validation.md`
- `docs/research/ai_audits/CASE_Causal_Preprocessing_CPU_Verification_v1.json`

All changes reside in the isolated persistent worktree. The protected checkout files, historical worktrees, CASE data, and checkpoints were not edited. No CASE recordings, sealed or otherwise, were opened. No training or SLURM jobs were run.
