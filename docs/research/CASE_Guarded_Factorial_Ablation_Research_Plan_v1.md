# Guarded CASE-V2: Evidence-Efficient Quantum, History and Forecast-Horizon Ablation Plan (v1)

**Date:** 2026-12-15  
**Proposed repository location:** `docs/research/CASE_Guarded_Factorial_Ablation_Research_Plan_v1.md`  
**Status:** Proposed execution contract; source, checkpoint and split verification required before training.  
**Authoritative branch:** `integration/shared-framework`; last reported integrated SHA `a3f4443d69974a19dc0b0f633683c73a1f78ec0f` (verify live remote).

## 1. Purpose and relationship to thesis

The three exposé research questions concern **fusion (RQ1), continuous valence/arousal recognition (RQ2), and multi-step forecasting (RQ3)**. The detailed exposé also specifies horizon variation, quantum width/depth/entanglement, cross-model capacity controls (parameters and FLOPs), multi-seed robustness, trajectories and model efficiency. The original RECOLA/SEWA synchronous modality study was not executed: CASE physiology, OMG expressive cues and an official EPiC recognition benchmark represent disclosed scope changes. Seek supervisor agreement for materially revised scope, rather than describing CASE/OMG as an exact implementation of RECOLA/SEWA.

This new project asks three specific **conditional** questions, without re-running all previous experiments:
1. Holding data, model family and training policy fixed, does **QSAL circuit width 4 / 6 / 8 qubits** change recognition, forecasting level, or displacement skill?
2. Holding qubits and future target fixed, does the `history_ratio` setting **1:2 / 1:4 / 1:8** change these outcomes? First establish what this setting actually changes in executed code (latent dimension, temporal length, decoder context, or other). Do not equate it with VA-history H0/H1/H2 or physical history seconds without proof.
3. What is the forecast error/CCC degradation at **+0.5 to +2.5 / +5 / +10 seconds**, and is any **separately trained F5/F10 head** better than slicing an otherwise identical F20 forecast? At 2 Hz, F5/F10/F20 denote **5/10/20 steps**, not 5/10/20 seconds.

Time estimation and `tests/test_benchmark_matrix.py` prove preflight compatibility, **not training or emotion-performance evidence**. The pre-existing 10-row runtime matrix is a *candidate design*, not a verified ten-model evaluation.

## 2. Source-first nonduplication gate (mandatory)

Read `docs/research/traceability/THESIS_RESEARCH_MASTER_INDEX.md`, its four linked registers, executable `benchmark_all_models.py`, `tests/test_benchmark_matrix.py`, relevant YAML, and true historical worker revisions. Search all worktrees, configuration locks, receipts, Slurm outputs and persistent checkpoints **read-only**. Produce an evidence table for each of the ten named rows: `defined`, `preflight verified`, `trained on real CASE`, `checkpoint verified`, `evaluated on identical keys`, `result location`. Note historical CASE-V1/V2, guarded CASE-V2, OMG and EPiC cannot be mixed into one metric leaderboard.

If an identical run already exists and is trustworthy, **reuse it**. If config exists but no lock/checkpoint exists, mark it untrained instead of inferring completion. Do not copy synthetic/runtime timing outputs into scientific performance results.

## 3. Preferred realism and dataset contract

Use **CASE-V2-GUARD** as the preferred primary representation (eight calibrated physiology channels, 1 kHz, 500 ms frames, 2 Hz prediction cutoffs, up to 60 s *past* signal history, forecast through +10 s), after source verification. Reason: it supports recognition and forecasting, true waveform information, and tested prefix-only input handling. Do not use CASE-V1/V2 retrospective whole-record subject normalization in a condition claimed to be causal.

- **No future sensor samples, target labels, oracle H1, test-fitted scalers, noncausal filtering, or interpolation across the inference cutoff.** H0 physiology-only is preferred for the primary study. A trained H2 predicted-history study is a separate factor, not a surrogate for `history_ratio`.
- Freeze time units, acquisition/annotation support, maximum age of samples, nominal 5 s stimulus guard, missingness policy, label scaling and preprocessing hashes. Physical synchronization and real-world end-to-end latency have **not** been independently verified: label the result *guarded nominally causal replay*, not a demonstrated deployed real-time system.
- The historical guarded 11–25 fit / 6–10 inner / 1–5 confirmation cohort was **already inspected**. No rebranding it as pristine independent testing. Official EPiC release of participants 26–30 was **for official recognition**, not blanket authorization for an additional causal forecasting test. Any new cohort use must respect actual permissions. If no untouched authorized group exists, execute a **clearly exploratory participant-disjoint development study**, with frozen evaluation/inner-selection rules and explicit reuse disclosure.
- If a one-video/one-clip demonstration is desired, CASE is **physiology-plus-stimulus recording**, not verified facial video with synced prediction labels. Plot actual valence/arousal ground truth and model trajectories for an approved CASE clip; do not imply CASE contains face video. OMG media can only be used in a separate expressive-domain demonstration with different contracts.

## 4. Minimal informative design

**Key principle: separate the existence of a trained model from the ability to evaluate new horizons using an existing model.** Start by scoring existing verified F20 checkpoints on **shared held/development keys** and slicing predictions at F5 and F10 to obtain horizon curves. This often answers the horizon question at **zero training cost**, but is **not** the same as testing whether training for short horizons helps.

Candidate **single-factor contrast matrix** (do not launch all rows blindly):

| Role | Config name | Model | Qubits | History ratio | Output steps |
|---|---|---|---:|---|---:|
| Classical reference | B1_DEFAULT | B1 | — | 1:4 | 20 |
| Classical reference | B2_DEFAULT | B2 | — | 1:4 | 20 |
| PQC reference | B3_4Q_DEFAULT | B3 | 4 | 1:4 | 20 |
| Central anchor | QSAL_4Q_R4_F20 | QSAL | 4 | 1:4 | 20 |
| Width factor | QSAL_6Q_R4_F20 | QSAL | 6 | 1:4 | 20 |
| Width factor | QSAL_8Q_R4_F20 | QSAL | 8 | 1:4 | 20 |
| History factor | QSAL_4Q_R2_F20 | QSAL | 4 | 1:2 | 20 |
| History factor | QSAL_4Q_R8_F20 | QSAL | 4 | 1:8 | 20 |
| Optional train-horizon factor | QSAL_4Q_R4_F10 | QSAL | 4 | 1:4 | 10 |
| Optional train-horizon factor | QSAL_4Q_R4_F5 | QSAL | 4 | 1:4 | 5 |

**Decision strategy:**
1. Reuse verified anchor and classical/PQC reference checkpoints **only where preprocessing, splits, architecture, provenance, metric scale, selection and eval keys match exactly**. Otherwise fit the minimal comparable anchors; don't compare unlike protocols.
2. Run CPU unit and real-data causality tests, then minimal GPU forward/backward smoke checks for newly invoked 6Q/8Q and history-ratio variants. Inspect whether 6Q/8Q are genuine circuit-width changes; do not assume configuration alone ensures actual qubit count.
3. Train *at most one controlled pilot contrast* first (e.g. 4Q versus 6Q on the same fit/inner set). Use fit/inner evidence and measured cost to decide whether 8Q and history contrasts are worthwhile.
4. If the experiment remains scientifically interpretable and affordable, complete the four missing **F20 QSAL factor cells** (6Q, 8Q, R2, R8), reusing or fitting a matched 4Q-R4 anchor. Add classical/PQC anchors as required for comparisons; do not save compute by invalidating controls.
5. **Do not automatically train F5/F10.** First present F20 checkpoint's matched +2.5/+5/+10 s horizon curves. Train a dedicated shorter-head arm only if the question is explicitly whether *training horizon* (not *evaluation horizon*) matters, and resources/independent evidence justify it. Evaluate short-head and F20 on identical prefixes and time points.
6. Use a staged, declared seed strategy: one seed for coding feasibility and development exploration; a small independent-seed replication for retained critical effects if budget allows (e.g. 42/43/44), with matched seeds and deterministic metadata. Do not claim robustness from one seed. Consider paired participant uncertainty and effect size, not only mean MSE.

This is **one-factor-at-a-time sensitivity**, not a full factorial interaction study. Do not claim main effects generalize across all combinations or imply interaction effects were measured. Avoid tuning on an already-exposed confirmation cohort.

## 5. Frozen fair scientific controls

Within a matched comparison fix participant partition, eligible sample identities, 8-channel input support, H0 status, input history duration, feature-encoder architecture, temporal encoder–decoder, recognition/forecast objectives, loss scaling, batch/exposure, optimizer, seed policy, early checkpoint selection **from inner validation only**, target units and metrics. Quantum width and history ratio are the intentional intervention and may necessarily alter dimension/capacity; disclose all secondary changes.

**Capacity and efficiency (exposé compliance):** Compute and tabulate whole-model trainable parameters, per-block parameters (encoders / fusion / temporal / heads), model input/output dimensions and initialization checks. Quantify classical FLOPs/MACs with fixed batch/sequence length. Quantum statevector simulation **cannot generally be compared fairly using ordinary classical FLOPs alone**: report qubits, depth, gates, entangling count, simulation backend, precision, shots/analytic expectation, memory estimate, measured inference latency, training time and device; if defensible, state an explicit quantum-simulator operation estimate separately. Parameter-matched *classical* control and frozen/nonentangling ablations are needed for strong mechanism claims; reuse X-02/EPC-05 evidence first and add matched controls only when they materially answer a gap. Never state ±5% matched FLOPs or capacity unless measured.

**Primary outcomes:** recognition valence/arousal CCC and RMSE; forecast **per-lead** CCC and RMSE plus aggregate original-scale and normalized metrics with explicit units; delta/displacement skill versus **the identical model's predicted-current persistence** and a fit-only EDA ridge-persistence reference. Include Pearson/MAE where meaningful. Separate forecast-level and motion accuracy, joint vs recognition-only training, and train-vs-validation curves. Use participant-macro paired uncertainty, never treat overlapping windows as independent people. Preserve a clear distinction between model current prediction and privileged true current-label oracle.

## 6. Evaluation and visualization

Create a frozen sample-ID/clip manifest before inspection of qualitative plots. Where consent/data permits, make a **single representative valence and arousal trace** with ground truth; four base models and newly trained QSAL variants; own-predicted-current persistence. Display actual prediction cutoff, input history, zero-future-input boundary, and F5/F10/F20 horizons. Every plotted line must come from a verified checkpoint/config on the **same eligible evaluation keys**; otherwise hide it and declare why. Use a legible two-panel figure with toggles/selection or separate panels rather than a misleading 11-line tangle. Add an optional video only if scientifically and technically supported; never equate a CASE stimulus video with a synchronized facial recording. Expose both representative and failure cases, do not cherry-pick the best trajectory.

## 7. Sequential gates and stop policy

- **A — Evidence gate:** recover earlier exact tests/checkpoints, resolve what history_ratio changes, identify real-data train/test legality and whether no-training lead-time scoring suffices.
- **B — Correctness gate:** prefix-invariance, leakage, dataset/split hashes, forecast target alignment/label latency, optimizer parameter registration, quantum-gradient reality, scoring fixtures, capacity/cost report. Stop training if these fail.
- **C — Small pilot:** only genuine missing contrast, with predeclared budget. Assess train/inner learning, runtime and parameter effects. No test-guided tuning.
- **D — Selected controlled ablations:** only scientifically justified missing arms, matched training and paired evaluation. If 8Q is infeasible, record compute/technical limit honestly; avoid excessive GPU sweeps.
- **E — Synthesis:** interpret effect sizes, instability, negative evidence and limits; update RQ1/RQ2/RQ3 status and thesis materials. Explicitly classify outcomes as retrospective / development exploratory / independent evaluation.

Codex may adjust the sequence intelligently based on observed evidence, but must log decisions before using evaluation outcomes and preserve the original question. Keep computational allocations bounded and submit long jobs as independent noninteractive SLURM jobs; record job IDs. Codex's interactive VS Code session is not guaranteed to continue after disconnection.

## 8. Research products, Git and archival provenance

Proposed new docs: `docs/research/CASE_Guarded_Factorial_Ablation_Research_Plan_v1.md`, a versioned protocol/decision log, a run-results table with exact evidence and a final scientific interpretation if experiments complete. Make minimal versioned code/config/tests and Slurm wrappers. Create stable IDs in `docs/research/traceability/EXPERIMENT_AND_RESULTS_REGISTRY.md`, update `DATASET_AND_PROTOCOL_REGISTRY.md`, `IMPLEMENTATION_AND_ARTIFACT_PROVENANCE.md`, `EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md`, `THESIS_RESEARCH_MASTER_INDEX.md`. Include honest status for all ten candidate rows: planned versus actual trained/verified.

Work in a new branch/worktree from verified latest remote `integration/shared-framework`; do not overwrite existing historical artifacts or prune worktrees. Commit and push verified stages; integrate only tested work (no force-push), report branch SHAs and unresolved failures. Regenerate a **new versioned AI-readable ZIP** using the existing source/document exporter from the last verified integration commit; preserve previous `Thesis_Complete_AI_Research_and_Source_Code_Package_Traceability_v1.zip`, all earlier docs/source listings and report counts/hashes. Raw CASE/OMG files, checkpoints, private videos and large logs stay outside the ZIP; include paths/manifests/digests where verified. Verify ZIP member hashes, extraction, relative links and SHA-256.

**Required final Codex report:** (i) what was reused vs newly trained; (ii) exact ten-row status and source/config/checkpoint mapping; (iii) data/split and causal evidence; (iv) recognition and per-horizon forecasting values with comparison caveats; (v) parameter/FLOPs/quantum simulation/runtime accounting; (vi) seed stability, uncertainty and visualization; (vii) failures/recoveries/blocks; (viii) registry updates and thesis RQ answers; (ix) Git/SLURM/export receipts; (x) next decision only if still scientifically necessary.

**Outcome priority:** truthful, low-compute evidence regarding quantum width, history ratio and forecasting horizon, not completion of ten nominal training rows or favorable leaderboards.
