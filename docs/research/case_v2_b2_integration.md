# CASE-V2 → existing B2 integration (guarded)

## Provenance
Based on the uploaded current 146-source-file worktree review. No existing source files are overwritten or edited by this patch. Import `FixedNoHistoryB2` from `training.train_case_b2_fixed_no_history`; its registered concatenation projection correction is retained. The new `CaseV2B2` subclass only replaces the eight scalar encoders with registered `WaveformFrameEncoder` instances. The original fusion, tokenization, Transformer, recognition head, forecasting head and MSE loss are reused.

## Inputs and comparison
`CaseV2IndexedDataset` reads V2 sequence waveforms from `processed_v2/sequences/` and V1 targets from `processed/samples/` using existing `fold1_train.csv` and `fold1_validation.csv`. The strict causal window convention excludes the first V1 start in each of 200 development videos. The valid V2 totals are train=28400 and validation=7100; **they are NOT the V1 original window counts**. For a fair eventual matched V1 comparison, evaluate V1 on the same eligible starts.

## Commands from repository root (Windows PowerShell)

```powershell
$oldPython = 'D:\Study\master\THI AIAS\sem5\Thesis\Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting\.venv\Scripts\python.exe'
& $oldPython -m unittest discover -s tests -p test_case_v2_b2_integration.py -v
& $oldPython -m tools.case_v2.b2_integration --check-only --root 'D:\Datasets\CASE'
& $oldPython -m tools.case_v2.b2_integration --smoke --root 'D:\Datasets\CASE' --device cpu
```

The `--smoke` executes **one real B2 forward, existing MSE loss, backward** but makes no optimizer step and writes no artifacts. CPU speed may vary. All eight encoders and full forecasting heads execute; do not use full-batch default. `--check-only` loads only the manifest CSVs and no torch model.

## Safety gates
* Do not launch an HPC training campaign before this smoke passes.
* Do not merge V2 into OMG or alter existing CASE-V1 checkpoints.
* Do not claim forecasting improves from a mere gradient pass. Proper evaluation still required.
* Existing `train_case_four_method_cv.py` expects V1 dataset sizes (28560/7140) and **must not** be reused unchanged for V2.
* This patch does not add a full V2 training runner or claim to replicate all HPC optimizer/scheduler settings. That is the next stage after a successful full B2 smoke.
