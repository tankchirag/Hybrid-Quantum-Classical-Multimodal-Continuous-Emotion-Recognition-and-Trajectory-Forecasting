# CASE–EPiC HPC execution and resumption status

12 December 2026. Research branch `research/case-epic-causal-recognition-v1` began at integration `ad7afc9df36e80e75f317d0f010aa4edf53d9cb5`. The unmodified original plan was first pushed at `5a27f32f8b3141e1771d128a49045f3a252a09da`. The research worktree is `/hpc/home/chandrayan/projects/Thesis-CASE-EPiC-Recognition-V1`.

| Stage | Status | Evidence or blocker |
|---|---|---|
| A, source and protocol audit | Complete for the decision | Both metadata-only GitHub clones succeeded. Identified all five folds by metadata, pinned both repos, found the VSL paper and authors’ source, and verified the overlap with 26–30. Official reproduction is NO-GO under current data restrictions. Verifying exact scorer and VSL run parity remains open. |
| B, infrastructure | Partial, synthetic CPU preflight passed | Eight new cases plus related regressions passed in job 14488 at `8b43d456843354c85bd17091173adcdf54bba63a`. Real recognition-only development key/latency audit, official scorer parity and production pilot wiring remain open. |
| C, baseline and B2 pilot | Deferred | The recognition-only manifest and pilot configuration need validation on real development keys. A synthetic pass alone is insufficient. |
| D, matched four-method evaluation | Deferred | Requires Stage C results and approved scope. |
| E, thesis synthesis | Protocol and literature audit available | No new training outcome or leaderboard comparison. |

The CPU preflight ran on Slurm using the original thesis Python virtual environment with CUDA hidden and one OMP/MKL thread. Exact test command follows. The job output is `/hpc/faststorage/chandrayan/experiments/case_epic_readiness_v1.PebbjoDd/preflight_14488.log`. It recorded **18 passed** and one existing QSAL test warning about converting a gradient-bearing tensor to a scalar.

```bash
python -m pytest -q -p no:cacheprovider tests/test_case_epic_recognition.py \
  tests/test_case_guarded_waveform.py tests/test_case_v2_causal_h0_h2.py tests/test_qsal_gradients.py
```

## Attempts that failed or were limited

- Moving the original research worktree from /tmp to the shared filesystem failed with Git error `Invalid cross-device link`. The clean temporary worktree was detached and the branch attached to a new persistent linked worktree. No branch or worktree was deleted.
- GitHub repository clones succeeded. The release page failed to render its asset list; REST metadata and byte ranges recovered its public fold index instead. A top-level OSF storage listing returned zero entries despite HTTP 200, and web access failed. Springer exposed the abstract only. These external gaps and their follow-up are itemized in the audit.
- VSL third-party dependencies and published weights were not executed. Exact scorer and source-run parity remain unverified. No B2 or four-method model was trained, no GPU job was submitted, and no data from participants 26–30 were accessed beyond public identifiers.
- See the adjacent persistent `execution_receipt.json` in the run directory for final integration, regression job, and archive verification outcomes. The receipt is written after publication to avoid a self-referential Git SHA.

## Resume after disconnection

The CPU preflight completed; no training jobs are queued by this milestone. The durable Git branch, pinned clones and Slurm logs support resumption. After reconnecting, inspect the run receipt, recover the frozen sources, then implement the real recognition-only eligibility audit on participants 1–25. Only after a clean manifest and comparison design should a limited B2 pilot be submitted. No interactive Codex work is assumed to persist after disconnect. [External audit](CASE_EPIC_External_Protocol_and_VSL_Reproducibility_Audit_v1.md) · [Experiment design](CASE_EPIC_Four_Method_Recognition_Experiment_Design_v1.md)

## 12 December 2026 official protocol amendment

The user released participants 26–30 for official Scenario 2 recognition and reproducible preparation only. The text above records the earlier restriction and historical state. [Scope and implications](CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md)

## 12 December 2026 official execution and troubleshooting ledger

Official milestone worktree `/hpc/home/chandrayan/projects/Thesis-CASE-EPiC-Official-V1`. Persistent run directory `/hpc/faststorage/chandrayan/experiments/case_epic_official_v1.nFohrqh7`. Private recordings, predictions and weights stay in that directory. Prep/train/score implementation `2a73d62a8c782dfac4db3df9caf5eb75ea389ea1`; causal audit `b0e9eff`. The persistent execution receipt gives final remote heads and archive details. [Slurm accounting](../../reports/case_epic_official_v1/slurm_accounting.psv)

| Worker or operation | Result and recovery |
|---|---|
| 14490 release download and 14491 schema inspection | Completed. Downloaded the authorized ZIP once and the released ID map. Confirmed nine physiology columns including time and three annotation columns. |
| 14492 first preparation | Failed with `Missing official test support at (0, 'test', 5, 0): (50001, 601, 601, 0, 10000.0, 40000.0)`. The first assertion expected 50,000 physiology and 600 annotation rows. Released clocks include both endpoints. Corrected the assertion and reran to a new directory. |
| 14493 CPU compatibility and regression | Completed, 16 passed, one pre-existing QSAL scalar-conversion warning. Synthetic short-context checks covered all four genuine fusions and the scorer fixtures. |
| 14494 first gated GPU train | Cancelled before allocation because its preparation dependency failed. |
| 14495 corrected preparation | Completed. Verified all five sets of released clocks and participant-disjoint folds. |
| 14496 B2 fold 0 training | Completed, three epochs. Epoch 3 checkpoint hash was verified before scoring submission. |
| 14497 causal eligibility audit | Completed, participants 1–25 only. |
| 14498 B2/ridge test scoring | Completed once with 28,848 exact official keys. Independent metric recomputation passed. |
| Initial Git staging | The shell glob expanded in the integration directory and staged four existing records without the standalone amendment. Added the standalone path explicitly and pushed it before model execution. |
| Report generation | System `python3 closeout.py` raised `ModuleNotFoundError: No module named 'numpy'`. Reran with the thesis virtual environment. |
| Organizer scorer / VSL executable reproduction | Exact scorer parity remains unresolved. No VSL setup, weights or third-party runner executed. Stage D stayed gated. |

Run these commands from the worktree using the thesis environment on compute workers. Use a fresh output directory, and check the training lock, inner criterion and hash before submitting the separate evaluate job. Training and scoring each use one GPU. Benchmark parameters are fixed in the tracked JSON.

```bash
python -m training.case_epic_official prepare \
  --archive "$RUN/scenario_2_with_test.zip" --mapping "$RUN/id_map.json" \
  --metadata reports/case_epic_recognition_v1/official_fold_metadata.json --out "$NEW/prepared"
python -m training.case_epic_official train --prepared "$NEW/prepared" \
  --config configs/case_epic_official_v1.json --out "$NEW/b2_train"
python -m training.case_epic_official evaluate --prepared "$NEW/prepared" \
  --config configs/case_epic_official_v1.json --trained "$NEW/b2_train" --out "$NEW/b2_score"
python -m tools.diagnostics.case_epic_causal_manifest --raw "$CASE_RAW" --out "$NEW/causal"
```

All training and score jobs for this milestone completed before closeout. No research process depends on an SSH session. No four-method jobs remain queued.
