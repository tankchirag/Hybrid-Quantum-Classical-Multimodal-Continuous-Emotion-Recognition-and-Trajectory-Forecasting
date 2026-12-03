# CASE-V2 B2 Fold 1 — training handover

## Scope

Additive runner; no replacement of CASE-V1 training, dataset or model. Runs only development participants 1–25, train 6–25, validation 1–5, excluding the first causal-incomplete V1 window per video. Training uses original V1 `label_history` and `y`, no privileged VA history. The `GlobalMSETrainer` and `MSEMultiTaskLoss` are reused from the existing repository. Full validation metrics include channel-wise level CCC, MSE, RMSE, target/prediction variance. Forecast *change* and horizon-wise baselines require subsequent diagnostics, and improvement is **not established** by level MSE alone.

## Windows (PowerShell, from CASE-V2 Git worktree)

1. Extract the ZIP into repository root, only if destination files do not already exist. Do not copy data into Git.
2. Use original thesis interpreter because CASE-V2 `.venv` lacks PyTorch:

```powershell
$oldPython = 'D:\Study\master\THI AIAS\sem5\Thesis\Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting\.venv\Scripts\python.exe'
& $oldPython -m unittest discover -s tests -p test_case_v2_b2_fold1_runner.py -v
& $oldPython -m training.train_case_v2_b2_fold1 --root 'D:\Datasets\CASE'
& $oldPython -m training.train_case_v2_b2_fold1 --root 'D:\Datasets\CASE' --smoke --device cuda --batch-size 2
```

3. Optional scientific run **only once you have decided the V1-matched comparison protocol and GPU capacity**:

```powershell
& $oldPython -m training.train_case_v2_b2_fold1 --root 'D:\Datasets\CASE' --train --device cuda --batch-size 2 --epochs 3
```

Use a new per-run directory under `runs/case_v2_b2_fold1`. Do not repeat full runs needlessly. `--smoke` writes no checkpoint. `--train` writes best.pt, last.pt, history.json, metrics.csv, protocol.json, summary.json.

## HPC handoff prerequisites

- Commit and push only CASE-V2 Python code, tests, config/protocol docs. All untracked CASE-V2 files are new; check `git status` carefully before committing. Do not merge the dirty existing HPC worktree.
- Transfer `processed_v2/sequences/` and `processed_v2/manifests/`, plus the already existing V1 `processed/samples/` targets, preserving the expected local layout below a **single CASE root**. The loader resolves files by name so Windows absolute paths in CSV do not need rewriting.
- Verify exactly 200 development sequences and 28,400 train / 7,100 validation windows on HPC. Leave participants 26–30 sealed.
- Run a GPU smoke then submit a bounded SLURM job. Select GPU partition/resources based on HPC `sinfo`/`scontrol` and real memory consumption, not assumed names.
- The comparison is representation+encoder, not pure preprocessing. V1 reference must be evaluated using precisely the same *eligible* window indices and fold, as V2 excludes one initial window per video.

## Runtime consideration

`CaseV2IndexedDataset` stores 500-sample waveform frames in compressed per-video NPZ. The grouped training batch sampler keeps each minibatch within a subject-video to reduce repeated decompression and cache thrashing, but chunks are shuffled each epoch. With 200 sequences it may still be I/O-sensitive. Check actual GPU utilization and epoch duration before a long run. Validation is sequential. `num_workers=0` is chosen for Windows portability and low memory; this may need profiling on HPC.

## Data/research limitations

Current retrospective full-subject normalizer is not a causal deployment scaler. The first per-video frame is intentionally dropped. Only Fold 1 has been materialized; the runner refuses other folds. Validation losses from 1–2 batches are not scientific results. Forecast level metrics alone do not measure predicted dynamics.
