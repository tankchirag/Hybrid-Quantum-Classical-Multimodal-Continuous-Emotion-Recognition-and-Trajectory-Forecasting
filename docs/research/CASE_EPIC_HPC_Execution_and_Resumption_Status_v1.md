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
