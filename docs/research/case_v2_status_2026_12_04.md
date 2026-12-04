# CASE-V2 physiological waveform pipeline — verified HPC status

**Evidence cutoff:** 2026-12-04, after SLURM job **12127**.  
**Scope:** CASE-V2 development-only B2 waveform experiment, not CASE-V1/OMG changes.  
**HPC worktree:** `/hpc/home/chandrayan/projects/Thesis-CASE-V2` (`research/case-v2-hpc`), clean at `3358b78`; its upstream is `origin/research/case-v2-waveforms`.  
**Windows worktree:** `Thesis-CASE-V2`, `research/case-v2-waveforms` (pushed through `3358b78`).

## Evidence-qualified status

| Gate | State and evidence |
|---|---|
| Causal 1-kHz waveform preprocessing | PASS: 25 development participants × 8 videos = 200 sequences; 8 channels; 500-point causal waveform frame per 2-Hz timestamp. |
| No-cross-video and label/target contract | PASS in earlier pilots/audits; exclude first eligible CASE-V1 window of every video; no privileged ground-truth VA history. |
| Fold 1 indexed dataset | PASS: 28,400 train windows (subjects 6–25); 7,100 validation windows (subjects 1–5); 26–30 sealed. |
| Archive creation/transport | PASS: 0.889 GiB; 403 data/report/manifest artifacts + 1 embedded transfer manifest; ZIP CRC and per-artifact SHA-256 verified locally; SCP uploaded successfully. |
| End-to-end transfer integrity | PASS: HPC `sha256sum` matched Windows archive digest `d9444b76b74056539c72a9b7bc68e8f0c35404f8911790663cba2a665afc4f86`; ZIP CRC PASS; unpacked 200 NPZ sequences, 200 JSON reports, 3 Fold 1 manifest files. |
| V1 supervision availability | PASS: linked `dataset/processed/samples` to existing V1 NPZ files in the isolated HPC CASE-V2 worktree. No re-export or duplicate transfer. |
| Real training/validation item load | PASS: `CaseV2IndexedDataset` returned 28,400/7,100 samples; actual first train/validation records each contained eight `(120,500)` modality tensors and V1 targets. |
| HPC unit tests | PASS: 20/20 `test_case_v2_*.py` tests in existing HPC Python environment. |
| Read-only trainer preflight | PASS: correct Fold 1 cohort, manifest SHA-256, 20-step forecast, no privileged history, causal window exclusion, sealed subjects untouched. |
| CUDA end-to-end train/validation smoke | PASS: SLURM job `12127` on NVIDIA A100-PCIE-40GB; `SMOKE_PASS`, `no_checkpoints=true`, `not_scientific_evaluation=true`. |
| Full CASE-V2 B2 Fold 1 training / checkpoint | **NOT STARTED / NOT VERIFIED** as of this cutoff. |
| CASE-V2 generalization improvement over CASE-V1 | **NOT DETERMINED**: requires full training and same eligible windows; no claim yet. |
| CASE-V2 10-s future-change skill | **NOT DETERMINED**: smoke metrics cannot establish it. |

## Actual paths and separation contract

- Source repository: `/hpc/home/chandrayan/projects/Thesis-CASE-V2` (CASE-V2-only; do not train from the original thesis checkout).
- Dataset root: `/hpc/faststorage/chandrayan/thesis_case_v2/dataset`.
- V2 sequences: `dataset/processed_v2/sequences/` (200 files); audits `processed_v2/reports/`; manifests `processed_v2/manifests/`.
- Existing V1 supervision: `/hpc/home/chandrayan/projects/Thesis-CASE-V2/datasets/case_processed/samples/`.
- V1 link created: `dataset/processed/samples -> /hpc/home/chandrayan/projects/Thesis-CASE-V2/datasets/case_processed/samples`.
- Existing standalone smoke launcher and logs **historically created outside repo** at `/hpc/faststorage/chandrayan/thesis_case_v2/jobs/case_v2_b2_smoke.sbatch` and `jobs/logs/smoke_12127.{out,err}`. **Do not move or overwrite this evidence without archiving it.** Future scripts go into this worktree's `slurm/`, generated results under its `runs/`.
- The original HPC worktree (`.../Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting`) stays on `research/b2-generalisation` at `a105fc6`. Existing B1, B3/QSAL and integration worktrees remain untouched.

## GPU job 12127 (2026-12-04)

- SLURM partition `debug`, requested one GPU; assigned NVIDIA A100-PCIE-40GB. Code SHA `3358b78`; CUDA visible device 0.
- Runtime Python environment used: original HPC thesis `.venv` (`Python 3.13.5`, `PyTorch 2.15.0+cu132`, `NumPy 2.5.4`, `Pandas 3.1.1`, `SciPy 1.18.1`). A shared interpreter does **not** make this the original Git worktree.
- TRAIN SMOKE: combined loss **1.58145595**, recognition component **1.23113680**, forecasting component **0.35031918**.
- VALIDATION SMOKE: `n=2` validation windows, combined loss **1.59849116**, recognition component **0.37955449**, forecasting component **1.21893666**; forecasting channel metrics internally pool 40 time points for two windows.
- These numbers are **initialization/smoke diagnostics, not generalization, epoch validation, model ranking or forecasting results**. The `n=2` recognition PCC of 1.0 is especially uninformative.
- Two **known** warnings were emitted: nondeterministic memory-efficient attention backward, and `adaptive_avg_pool2d_backward_cuda` lacking deterministic implementation with `warn_only=True`. Do not claim bitwise-repeatable CUDA training from this run.
- Actual stdout includes `"status": "SMOKE_PASS"`, `"no_checkpoints": true`, `"not_scientific_evaluation": true`. Execution was successful and produced no final training checkpoint.

## Next scientific gates, in order

1. Record this deployment evidence and issue ledger in `docs/research/`; preserve smoke stdout/stderr and source hash as immutable artifacts (do not track NPZs or models in Git).
2. Inspect `training/train_case_v2_b2_fold1.py` CLI (`--help` and source): confirm train/full validation mode, epoch/seed/optimizer, outputs, checkpoint/selection and resume support **before** constructing a long SLURM launcher. Do not invent flags.
3. Submit an initial **bounded** training experiment via `slurm/case_v2_b2_fold1.sbatch` in the CASE-V2 HPC worktree, with run artifacts exclusively under `runs/case_v2_b2/fold_01/<run_id>/`. Generate logs in `slurm/` (or `slurm/logs/`, with directories created before `sbatch`). Keep a strict output directory per experiment.
4. Full-participant development evaluation: full held-out Fold 1 validation, per-participant CCC/MSE, recognition and 20-step forecast, horizon-wise errors, predicted-change SD/CCC, recognition-hold and oracle-only diagnostic explicitly distinguished; train/validation loss curves and best checkpoint chosen using full validation.
5. **Matched comparison requirement:** CASE-V1 historical Fold 1 had 28,560 train/7,140 validation windows; CASE-V2 has 28,400/7,100. Re-evaluate or re-train the V1 comparator on exactly V2 eligible window indices (exclude first window per video) before claiming improvement. Prefer matched splits, labels, objective, budget, seed and metrics. Keep waveform-specific capacity/runtime differences explicit.
6. Repeat grouped development folds after Fold 1 and preserve sealed participants 26–30 for final protocol-frozen evaluation. Continue the separate source-level physiology↔annotation timing audit rather than silently shifting timestamps.

## Evidence pointers and provenance

- Observed CLI console runs: HPC 20-test output, real loader load, preflight JSON, and job `12127` stdout/stderr supplied in the 2026-12-04 conversation.
- Existing CASE-V1 retrospective master record: `CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md` (30-Nov dated amendment §15). The CASE-V1 numbers in the companion issue ledger come from that distinct experiment, **not** from CASE-V2.
- Pre-existing CASE-V2 transfer documentation: `docs/research/case_v2_hpc_transfer.md` and `docs/research/case_v2_hpc_recovery.md`; retain as historical instructions, with this status document superseding their obsolete pending-transfer claims.
