# Thesis implementation, training and evaluation status

> **CASE-V2 full-traversal addendum.** The three-seed B2 H0 study used five complete passes and inner-only checkpoint selection. Held-person gains were insufficient to displace causal EDA or justify four-method expansion. [Convergence study](CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md)

> **Broader CASE-V2 development addendum.** The 5.22× B2 H0 coverage comparison kept optimizer exposure fixed. EDA remained stronger, so the four-method broad retraining gate was not met. [Coverage study](CASE_V2_Causal_Full_Coverage_Generalization_and_Forecasting_v1.md)

> **Subsequent CASE-V2 study.** The matched guarded waveform H0/H2 matrix is complete for all four wrappers across three seeds. No neural arm cleared the EDA reference or promotion gate. The original status below describes the earlier consolidation snapshot. [Causal CASE-V2 addendum](CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md)

10 December 2026. B1, B2, B3 and QSAL are implemented and have each been trained end to end using the shared encoder/tokenizer, temporal Transformer encoder–decoder, recognition and forecast heads, and training/evaluation framework. The controlled experiments provide backward/optimizer and checkpoint reload evidence for all four via completed fits, optimizer coverage and restored selected predictions. Current CPU verification covers imports, adapters, forward and gradient contracts, including active QSAL and finite differences for circuit controls. Production architectures were preserved during integration.

| Method | Production fusion | Historical reference coverage | Attribution |
|---|---|---|---|
| B1 | Classical self-attention | Three CASE-V1 and three native OMG full development fits | Classical attention comparator |
| B2 | Projected concatenation | Same six full fits; additional controlled waveform and guarded development studies | Classical concatenation comparator |
| B3 | Parameterized quantum circuit fusion | Same six full fits | Active circuit did not beat matched classical or frozen maps in three-seed mean confirmation |
| QSAL | Quantum Q/K/V with Gaussian self-attention | Same six full fits | Active–frozen difference was small and reversed in one seed; matched classical won all confirmation seeds |

[Architecture comparison](../architecture_comparison.md) · [Wrapper contract](../wrappers_framework.md) · [Training and checkpoints](../training.md) · [Controlled experiment](Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md)

## Primary full development results

Seeds 42, 43 and 44 in each row. CASE-V1 uses retrospective scalar Fold 1, 20 fit and five held people (28,560/7,140 windows). OMG uses native VA and disjoint sources inside the training portion of the dataset, 33 fit and 17 held groups (954/539 windows). Joint MSE is the source selection metric averaged over seeds. The three-value cells display arithmetic means across seed and channel of the recorded held MSE, RMSE and CCC for that task. RMSE is averaged at the channel level and does not equal the square root of the displayed mean MSE. First-future displacement skill is the mean across seed and channels against zero change, rounded to five decimals. It does not imply per-group superiority.

| Protocol | Method | Held joint MSE | Recognition MSE / RMSE / CCC | Future level MSE / RMSE / CCC | First-future motion skill |
|---|---|---:|---|---|---:|
| CASE-V1 | B1 | 0.75515 | 0.18764 / 0.43127 / 0.49614 | 0.18993 / 0.43441 / 0.50955 | +0.00136 |
| CASE-V1 | B2 | 0.73861 | 0.17753 / 0.42059 / 0.52367 | 0.19178 / 0.43702 / 0.50983 | −0.00094 |
| CASE-V1 | B3 | 0.74700 | 0.18340 / 0.42704 / 0.52140 | 0.19010 / 0.43490 / 0.50173 | +0.00086 |
| CASE-V1 | QSAL | 0.80562 | 0.19908 / 0.44541 / 0.44627 | 0.20373 / 0.45068 / 0.43247 | +0.00007 |
| Native OMG | B1 | 0.36807 | 0.06618 / 0.25351 / 0.09481 | 0.06571 / 0.25238 / 0.09058 | −0.00014 |
| Native OMG | B2 | 0.36937 | 0.07934 / 0.27188 / 0.22928 | 0.08291 / 0.27487 / 0.21795 | +0.00017 |
| Native OMG | B3 | 0.34701 | 0.06484 / 0.25189 / 0.14192 | 0.06500 / 0.25151 / 0.14989 | ≈0.00000 |
| Native OMG | QSAL | 0.38707 | 0.06539 / 0.25329 / 0.15349 | 0.06213 / 0.24594 / 0.15494 | +0.00077 |

The historical ridge joint MSE was 0.90436 for CASE and 0.38204 for OMG. Native OMG per-task pooled means above answer a different question from the source-macro joint criterion. CASE B2 led joint and mean recognition MSE; B1 had the lowest mean future-level MSE by a small margin. B3 led native OMG macro joint MSE by point estimate, QSAL its pooled future-level MSE and B2 its mean recognition CCC. These separate summaries cannot establish a single winning architecture. [CASE artifacts](../../reports/final_multiseed_comparison_v1/case/aggregate.csv) · [OMG artifacts](../../reports/final_multiseed_comparison_v1/omg/aggregate.csv)

The [per-run, per-split and per-channel evidence table](../../reports/consolidation_2026-12-10/model_performance.csv) preserves selected epochs and criterion, fit and held task losses, per-channel recognition/future CCC, baseline source links, and historical checkpoint paths and SHA-256 values. Complete run curves and comparator sets remain in the original [CASE](../../reports/final_multiseed_comparison_v1/case/learning_curves.csv) and [OMG](../../reports/final_multiseed_comparison_v1/omg/learning_curves.csv) records. The [recovery manifest](../../reports/autonomous_generalization_resolution_v1/recovered_checkpoint_manifest.json) records 24 full checkpoint verifications plus the separate waveform and depth checkpoints. Guarded rows point to their own checkpoint records. Weight binaries remain in HPC storage. Missing metric and provenance fields are marked explicitly.

## Phase and protocol completion

| Protocol | Processing and training evidence | Evaluation boundary |
|---|---|---|
| CASE-V1 | Historical scalar preprocessing available; four methods by three seeds, full Fold 1 | Retrospective full-subject statistics and interpolation. Five held development subjects; no final sealed evaluation. |
| CASE-V2 | Raw waveform loader, encoder, B2 integration and matched ablations available; selected checkpoint comparisons and diagnostics | Full four-method coverage unverified. In the historical matched Fold 1 B2 task comparison, recognition-only MSE 0.32178 versus joint 0.36998 and forecast-only 0.33891 versus joint 0.37094. Applies to that retrospective protocol. |
| Guarded CASE | Causal physiology transformations and matched development programs available; B2 task and optimization interventions, capped B1/B3/QSAL wrapper screen | Uses nominal playback guard. Full, repeated, matched training of all four wrappers and independent onset validation remain open. |
| Native OMG | Audio/video/text offline features, availability masks, source-exclusive splits, utterance VA support and shared adapters; four methods by three seeds and subsequent matched diagnostic runs | Development evaluation complete for the defined split. Official independent evaluation and broad within-utterance recognition/forecasting claims remain open. |
| OMG PCHIP | Reconstructed VA and matched secondary sensitivity studies available | Synthetic temporal variation between utterance anchors. No independent continuous target or basis for pooling with native results. |

[CASE-V2 ablations](CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md) · [Guarded CASE](CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md) · [Native OMG preflight](../audits/OMG_Four_Method_Training_Readiness_Preflight.md) · [Temporal sensitivity](OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md)

Both thesis phases reached end-to-end implementation and development evaluation. The degree of completion varies by protocol. The controlled development results, including the negative results, support a defensible thesis. A final independent performance claim requires a separate protocol and evidence.
