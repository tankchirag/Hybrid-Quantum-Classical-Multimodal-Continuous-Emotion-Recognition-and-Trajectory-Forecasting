# Guarded CASE-V2 training coverage, generalization and forecasting

This development study asks whether broader causal waveform exposure improves continuous valence/arousal recognition and direct forecasting at the same optimization budget. It follows the original RQ1 on fusion, RQ2 on recognition and RQ3 on trajectory forecasting. The study distinguishes sensor causality from verified playback alignment and separates absolute future levels from genuine future change.

## Causal eligibility and data contract

The audit found **31,436 distinct eligible cutoff keys** across 25 development participants and eight stimulus identities. These are overlapping windows, not independent samples. Fit, inner and confirmation had 18,890, 6,296 and 6,250 eligible cutoffs. The broad feasible fit grid used **2,505** unique keys, **5.22×** the original 480, with 15 independent fit participants in both. The inner and confirmation comparisons retained the historical 160 keys apiece, from five disjoint participants per group. No sealed participants were accessed. Of 59,286 guarded grid ticks, 27,800 lacked the required history or forecast at the guard edge, 44 lacked annotation support, and 6 lacked valid waveform support under priority classification.

The old builder starts at index 124 and strides ten 2 Hz frames. It requires 125 valid waveform frames and annotation support from cutoff through the following 20 steps. It then selects four evenly spaced **candidate positions** across each clip. The model sees only the last 120 frames. We recovered all 800 historical keys and matched raw waveform arrays and both target tensors bitwise. Exact historical timestamps are flagged in the eligibility CSV. The mean clip phase in the guarded region was 0.6715 for the previous anchors and 0.6725 over the dense eligible cutoffs (equal weight per participant/clip). Mean absolute 10 s endpoint change was 0.05448 at the anchors and 0.05807 over dense cutoffs. Early playback is structurally unavailable with a 60 s history. These summaries identify some change-coverage difference without proving a systematic exclusion of transitions. The broad grid starts at the first 120-frame-eligible tick, steps five seconds, and retains the historical anchors and final cutoff. [Selection comparison](../../reports/case_v2_causal_full_coverage_v1/window_selection_comparison.json) · [Window eligibility](../../reports/case_v2_causal_full_coverage_v1/causal_window_eligibility.csv) · [Participant and clip coverage](../../reports/case_v2_causal_full_coverage_v1/participant_video_coverage.csv)

The physiology contract retains the original calibrated eight-channel 1 kHz frames. For every 1 ms tick, the most recent source sample must belong to that 500 ms frame and have age at most 10 ms. At 48 real windows from participants 1, 10 and 25, removing **all** raw physiological samples after the cutoff left the full waveform arrays unchanged, including near the first and last eligible cutoffs for each clip. Input scaling is frozen from the former 480 fit anchors, reconstructed independently against the indexed endpoints. Waveforms are stored once per clip and sliced into overlapping views. Target values are used to supervise and score. Only label availability, with a 250 ms maximum age at each target tick, enters eligibility. Targets are divided by 26,225. Phase, channels, cutoff and selected target times are reproducible from the indexed contract and checksums. [Waveform checks](../../reports/case_v2_causal_full_coverage_v1/causal_checks.json) · [Scale parity](../../reports/case_v2_causal_full_coverage_v1/normalization_parity.json)

Reinspection of the CASE author metadata inventory, duration and order files, and `f_labelData.m` found cumulative nominal schedule reconstruction and no independent playback start/stop events on the acquisition clocks. The five-second margins on the intersection of nominal physiology and annotation spans remain. The protocol is past-only on the DAQ clock conditional on those boundary assumptions. Historical CASE-V2 full-record scaling was retrospective. [Author audit](../../reports/case_recognition_forecasting_benchmark_v1/author_archive_audit.json) · [Legacy prefix audit](ai_audits/CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md)

## Coverage comparison

The B2 H0 intervention cycles a random permutation of the 2,505 broader fit keys in 480-row blocks. The old and broad conditions share architecture, initialization seed, fit participants, AdamW and validation selection, scale, targets and held keys. Each broad fit uses nine epochs, 60 updates per epoch and 540 updates total. Every broader key is presented before any repeats across the first pass through the pool. Training order and which windows repeat change with the treatment. Epoch curves score the fixed 480 fit anchors and 160 inner keys. Historical selected checkpoints are reloaded and scored on exactly the same arrays. The fit does not estimate a dense 18,890-window optimization regime or a new population of subjects. [Costed protocol](../../reports/case_v2_causal_full_coverage_v1/costed_protocol.md) · [Curves](../../reports/case_v2_causal_full_coverage_v1/training_validation_curves.csv)

| Seed | Inner recognition | Inner future level | Confirmation recognition | Confirmation future level | Broad inner joint, selected → final |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.33498 → 0.37630 | 0.34620 → 0.34553 | 0.51392 → 0.49663 | 0.54450 → 0.53701 | 0.72183 → 0.74787 |
| 43 | 0.38076 → 0.33106 | 0.38543 → 0.35694 | 0.59486 → 0.59075 | 0.61091 → 0.66187 | 0.68800 → 0.77831 |
| 44 | 0.32866 → 0.33190 | 0.34953 → 0.34712 | 0.51906 → 0.53080 | 0.54573 → 0.55027 | 0.67903 → 0.82550 |

Arrows show historical → broad, except in the final column. Values are summed VA participant-macro MSE, except in the final column, which uses the pooled joint checkpoint-selection score.

Mean confirmation recognition MSE was **0.54262 → 0.53939**, and mean future-level MSE was **0.56705 → 0.58305**. Causal broad-fit EDA ridge scored **0.43791** for recognition; its persistence scored **0.44576** for future levels. The robust waveform ridge and its persistence scored 0.47859 and 0.48856. The training mean scored 0.50970 and 0.52337.

| Confirmation task | Channel | Broad minus historical MSE | 95% participant interval | Broad RMSE / CCC |
|---|---|---:|---:|---:|
| forecast | arousal | -0.00099 | [-0.01111, +0.00647] | 0.51625 / 0.03892 |
| forecast | valence | +0.01699 | [-0.02450, +0.06678] | 0.55865 / 0.01401 |
| recognition | arousal | -0.00688 | [-0.02382, +0.00828] | 0.49579 / 0.11591 |
| recognition | valence | +0.00366 | [-0.02902, +0.03634] | 0.53778 / 0.02741 |

Direct forecasts versus the same model's current-state persistence gave participant-macro confirmation differences of arousal +0.01691 [+0.00934, +0.02418], valence +0.01300 [-0.00241, +0.02566]. 0 of the 4 confirmation first-future or terminal channel comparisons had an interval wholly below zero-change. These descriptive comparisons do not license a stable motion claim. Full horizon and bias/variance details are in the CSV outputs.

The broader exposure did not clear the EDA reference or establish a matched advantage across tasks and held cohorts. Late inner rebound persisted, even as the fixed fit-anchor error generally fell. The fixed-exposure follow-up below records confirmation scores at full traversal and at the final epoch. The coverage intervention adds windows from the same people and clips, so sample diversification alone is insufficient to explain or resolve the remaining generalization problems. **B1, B3 and QSAL broad training was not launched after the B2 gate.** Their earlier guarded H0/H2 results remain the available four-method evidence and cannot rank broad-coverage architectures. RQ1 quantum attribution remains open under this protocol; RQ2 supports the causal EDA reference and a bounded B2 assessment; RQ3 supports level forecasting comparisons with no established motion benefit.

### Fixed-exposure checkpoints

The selected epochs were **1, 5 and 1** for seeds 42–44 (480, 2,400 and 480 distinct windows by selection). All three completed the nine-epoch schedule, but none of the validation-selected checkpoints had seen all 2,505 keys. A repeat with the same configuration archived epochs six and nine in a fresh HPC directory. Every broad key was seen by epoch six. The maximum difference from the primary selected confirmation and inner VA macro MSE was 0.0187 absolute error.

| Fixed checkpoint | Updates | Inner recognition | Inner future level | Confirmation recognition | Confirmation future level |
|---|---:|---:|---:|---:|---:|
| Epoch 6 | 360 | 0.41143 | 0.43945 | 0.57902 | 0.60469 |
| Epoch 9 | 540 | 0.37557 | 0.40520 | 0.48654 | 0.49255 |

These are post hoc fixed-exposure diagnostics. At full traversal and at the final epoch the model still trailed broad-fit EDA on summed confirmation recognition and future levels. 0 of 8 fixed-exposure confirmation first-future or terminal channel intervals were wholly below zero-change. The checkpoints therefore do not support neural promotion. [Fixed-exposure metrics](../../reports/case_v2_causal_full_coverage_v1/fixed_exposure_metrics.csv) · [Checkpoint hashes](../../reports/case_v2_causal_full_coverage_v1/fixed_exposure_checkpoints.json)

## Interpreting levels, motion and generalization

The comparison uses familiar video identities across people. The crossed classical test excludes the scored video from all fit people and scores it on confirmation people. This yields eight bounded crossed probes. Across the eight equally weighted clip probes, crossed EDA recognition MSE was 0.52862 and its persistence MSE was 0.53614. It does not provide an unseen-stimulus result for the neural model, nor does eight clips provide a precise population estimate. All participants had been studied previously. Group intervals resample people, after averaging each participant’s paired effects across seeds, and are descriptive with only five people per held cohort. Full tables record participant and clip errors, per-channel MSE/RMSE/CCC/Pearson, variance and bias, horizon-level error, direct versus predicted-current persistence, displacement, adjacent differences and zero-change skill. [Paired uncertainty](../../reports/case_v2_causal_full_coverage_v1/paired_uncertainty.json) · [Crossed classical results](../../reports/case_v2_causal_full_coverage_v1/crossed_baselines.json)

## H2 decision

The clipped five-second EDA recognition teacher scored summed participant-macro MSE **0.31342 inner** and **0.44769 confirmation**.
The clipped five-second all-channel recognition teacher scored summed participant-macro MSE **0.64534 inner** and **0.47859 confirmation**.
The short EDA teacher improved on the prior untrimmed waveform teacher, but the longer-context broad EDA reference had lower error on both held splits. The short all-channel teacher’s issued values varied more at adjacent ticks, with higher recognition error. Here adjacent variability measures predictions at two successive causal times, not agreement with true target motion. In light of the prior matched H2 result and the stronger EDA baseline, we measured teacher quality but did not train another H2 student. [Teacher-quality record](../../reports/case_v2_causal_full_coverage_v1/teacher_quality.json)

## Reproduction and limits

Use the [recorded plan](../../configs/case_full_coverage_v1.json), the [indexed builder and training entry point](../../training/case_full_coverage.py), the [SLURM launcher](../../slurm/full_case.sbatch), and the [results publisher](../../tools/diagnostics/case_full_coverage_results.py). The reproduction manifest records fit/held groups, waveform and target index hashes, scaler, source data provenance, and the original held preparation. The checkpoint manifest provides file paths, SHA-256, epochs, and optimizer counts. All raw waveforms, labels, and weights remain in persistent HPC storage. See the [reproduction commands](../../reports/case_v2_causal_full_coverage_v1/reproduction.md) and [resource record](../../reports/case_v2_causal_full_coverage_v1/resource_usage.json).

The independent final evaluation remains sealed. Freeze input, timing, checkpoint and scoring policies and obtain explicit authorization before opening it. Report the guarded development findings by task and retain negative results in the thesis. Crossed neural folds and a larger dense-traversal exposure remain separate hypotheses. Their value should be judged against the strong EDA reference and the number of independent groups, with any further comparisons prespecified.
