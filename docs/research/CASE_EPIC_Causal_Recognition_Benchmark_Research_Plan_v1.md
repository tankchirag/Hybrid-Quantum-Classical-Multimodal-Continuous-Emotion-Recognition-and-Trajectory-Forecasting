# CASE–EPiC Causal Recognition Benchmark — Research Plan v1

**Master's thesis:** Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting  
**Date:** 12 December 2026  
**Proposed repository location:** `docs/research/CASE_EPIC_Causal_Recognition_Benchmark_Research_Plan_v1.md`  
**Status:** Approved direction; protocol and external-code feasibility still require verification.  
**Starting integrated commit (last verified):** `ad7afc9df36e80e75f317d0f010aa4edf53d9cb5`; check the current remote tip.

## 1. Research decision

Choose **EPiC 2023 Scenario 2 (Across Subjects)** as the intended standardized CASE benchmark and the **VSL Multi-scale Transformer** as a conditional published external reference. Our principal scientific comparison is among our original four fusion architectures:

- **B1:** classical attention fusion
- **B2:** projected concatenation fusion
- **B3:** parameterized quantum circuit fusion
- **QSAL:** quantum self-attention

This is a new, *recognition-only* scientific experiment. It does not replace existing recognition-plus-forecasting studies, CASE-V1/V2/causal results, OMG results, H0/H1/H2 experiments, or checkpoints.

Distinguish two claims:

1. **Internal fusion comparison:** B1/B2/B3/QSAL share all feasible pipeline components (data, physiologic signals, feature extractor, tokenizer, temporal module, recognition head, training/selection/scoring) and differ principally by fusion.
2. **External whole-system comparison:** published VSL/EPiC systems may use different feature encoders or context; matching their benchmark does *not* isolate the effect of fusion across systems. Do not equate paper scores with our metrics until actual protocol and scale are verified.

## 2. Scientific requirements: realism, causality and fairness

The preferred primary condition is **realistic H0 past-only recognition at timestamp t**, using physiology available at or before t. Absolutely no future emotion labels, unavailable historical VA labels, future physiology, test-dependent/full-record normalization statistics, two-sided interpolation that crosses the cutoff, leakage across participants, or hindsight stimulus alignment.

Implement verified train-only or appropriate causal per-window normalization; test prefix invariance. Account for delays inherent in filtering, feature extraction and interpolation. Keep all eight physiological channels (ECG, BVP, GSR, RSP, SKT, three EMGs) where available for every architecture, with identical modality masks.

**Do not silently conflate official offline EPiC scoring with causality.** If the official scoring protocol permits future physiological context, it may differ from a realistic online recognizer. Maintain a distinct, clearly labeled offline-compatible secondary analysis if necessary and justified. Never call it causal. If exact external comparability conflicts with causal constraints, explicitly report that limitation instead of weakening the primary condition.

## 3. Preserve existing work and choose source representation carefully

- **Historical CASE-V1:** eight scalar signals at 2 Hz; 120-step/60-second observation and 20-step/10-second forecast in major experiments; full-subject statistics/two-sided preprocessing make retrospective rather than strictly causal claims valid.
- **Historical CASE-V2:** learned 1 kHz waveforms represented in 500 ms frames, but earlier full-record normalization does not satisfy strict prospective use.
- **Guarded causal CASE-V2:** preferred causal starting point, with eight waveform modalities and a nominal 5-second stimulus guard. Prefix tests support past-only data use, but real playback event timing is not independently verified. Audit alignment carefully before recognition benchmarking.
- **H0:** no VA label-history input. Primary protocol.
- **H1:** oracle historical VA; not deployable and not valid for this primary external comparison.
- **H2:** predicted VA histories; optional previous research, not primary experiment.
- **Original joint recognition and future forecasting:** preserve outputs, code and evaluations. Recognition-only adaptation must not destroy forecasting heads or rewrite historical results.
- **Sealed participants 26–30:** do not load, inspect, train on, score, or calculate statistics from their data unless explicitly authorized under a frozen final test protocol. Public metadata that reveals official participant fold IDs can be inspected. If official five-fold EPiC evaluation would use these participants, stop before scoring and describe a 25-person developmental study as **EPiC-inspired**, not official replication.

## 4. Authoritative public reference audit

- Official EPiC: https://github.com/Emognition/EPiC-2023-competition
- Competition page: https://epic-collab.github.io/competition/
- VSL: verify original publication, DOI, actual architecture, official code availability, license, fold definitions, channels, preprocessing, temporal context, label scaling, scoring and reported metrics from original sources. Do not assume publicly runnable VSL code or copy unverified scores.

Clone **verified relevant public repositories** to a *separate read-only external reference directory* on persistent HPC storage. Record URLs, commit SHAs, licenses, and the precise code examined. Do not merge an external repository into ours or execute untrusted installer scripts without review.

## 5. Frozen fair experiment

For the primary comparison, align:
- CASE split/fold grouping by participant, eight-channel information, preprocessing and signal alignment.
- Encoders, input window policy, modality tokenization, temporal backbone, recognition head and target semantics.
- Optimizer and training opportunity, deterministic seeds, inner-only selection, model-scoring script and target scale.
- Genuine B1/B2/B3/QSAL fusion implementations, with quantum circuits intact (do not replace circuits with classical surrogates).
- State parameter counts, capacity differences, gradient correctness, quantum backend and runtime.

Use recognition-only objective with **future forecast loss off** and H0 history. Retain the original joint model unchanged. Native CASE annotations are at 20 Hz and internal historical models run at 2 Hz; do not assume upsampling model outputs makes all tasks equivalent. Explicitly document timing and output reconstruction, and always score against legitimate original native target timestamps where official comparability is claimed.

Use official *original-scale* valence/arousal RMSE when possible; supplement with MAE, CCC, participant-level summaries and confidence intervals. Use simple shared-input train-only mean/ridge/EDA reference for interpretation while keeping the main research focus on our four fusion methods.

## 6. Staged execution and gates

**Stage A — Audit (do this first; no full GPU campaign):** Verify the official EPiC Scenario 2 folds, supplied physiological data, label scales/timestamps, context allowance, scorer, released baselines, VSL reference and availability. Verify overlap with sealed 26–30, choice of causal versus official offline setting, and how our causal CASE-V2 pipeline adapts. Deliver a documented **GO / CONDITIONAL GO / NO-GO** decision. Do not invent missing information.

**Stage B — Infrastructure:** Create an isolated, versioned experiment implementation; preserve all production modules. Add tests for source equivalence, participant isolation, temporal indexing, prefix causality, train-only normalization, output inverse scaling, EPiC scorer compatibility and four genuine fusion forward/backward paths. Freeze protocol and manifests.

**Stage C — Pilot:** Only if preflight passes, run a small baseline and **B2 pilot on permitted development participants**. Check exact recognition target alignment and metrics, overfitting, comparable exposure and compute usage. Do not chase favorable numbers by repeatedly modifying the protocol.

**Stage D — Four-method evaluation:** Only after successful pilot and an approved scope, run B1/B2/B3/QSAL with common frozen protocol and prespecified multi-seed design where feasible. Treat participants, not overlapping windows, as independent units. No sealed test usage without authorization.

**Stage E — Thesis synthesis:** Produce a clean four-model comparison plus properly qualified VSL/EPiC literature comparison. Keep task differences (joint forecasting vs recognition, causal vs retrospective, 2 Hz vs native 20 Hz, cross-person vs cross-stimulus) explicit. Interpret negative results fairly.

## 7. HPC without staying connected

Codex in VS Code is **not guaranteed** to continue reasoning, committing, or generating reports after the user's SSH/VS Code connection closes. However, successfully submitted **noninteractive SLURM `sbatch` jobs normally continue after SSH disconnects** subject to cluster policy, time limit and storage availability.

Prepare all scripts/configs/artifact paths **before** submission. Use pinned source revision, persistent checkpoint/output/log directories, bounded GPU allocations and independent compute-node jobs. Save a status file and commit completed research work; record actual `sbatch` job IDs. Do not claim completion at submission. After reconnect, inspect `squeue`, `sacct`, logs, metrics and hashes. No expensive training on login nodes. No speculative execution of all four models during Stage A.

## 8. Git, preservation and AI-readable documentation ZIP

Use a separate worktree based on verified latest `origin/integration/shared-framework`; suggested research branch `research/case-epic-causal-recognition-v1`. Do not modify previous experimental outputs or overwrite other worktrees. Commit and push verified audit, plan and tests to research branch. Integrate only reviewed, passing changes to `integration/shared-framework` with safe Git operations (no force-push), run relevant regression tests, then push and verify.

Regenerate the AI-readable thesis research-and-source archive using the existing exporter **from the final integrated commit**, using a new versioned filename. Preserve previous ZIPs. Include curated research MD, converted relevant Python/YAML-as-MD, manifests and navigation docs, excluding raw datasets, checkpoints, SLURM logs, temporary JSON result dumps, binaries and Git internals. Verify source hashes, extraction, ZIP SHA-256, file counts and exact HPC path.

## 9. Required reporting and research integrity

Codex must report:
- Actual steps completed vs merely proposed.
- Exact publications, repositories and commit/license details.
- Protocol table: ours versus official EPiC versus VSL, and whether comparison is valid.
- Sealed participant treatment.
- Verification tests passed, any SLURM job IDs and job statuses.
- Evidence of genuine B1/B2/B3/QSAL modules and identical shared pipeline.
- Model/metric results **only if actually run and verified**.
- Git research/integration SHAs and verified archive output.

A valid negative or partially comparable result is still scientific evidence. No claimed quantum advantage, deployed forecasting skill, realistic real-time recognition or official benchmark superiority without direct support.

## 12 December 2026 clarification

Stage A established that all five official Scenario 2 training folds include sealed CASE participants and that three testing folds include them. Official replication is blocked under the unchanged sealed boundary. The primary condition may proceed as a separately named guarded development benchmark after its own preflight. The authentic VSL code and preprint were located. Their published scores remain an external offline literature reference. See the [external protocol audit](CASE_EPIC_External_Protocol_and_VSL_Reproducibility_Audit_v1.md) for the fold evidence, model-code caveats and reproducibility details.

## 12 December 2026 official protocol amendment

The user released participants 26–30 for official Scenario 2 recognition and reproducible preparation only. The text above records the earlier restriction and historical state. [Scope and implications](CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md)
