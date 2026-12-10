# Thesis documentation index

**Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting**

This thesis evaluates classical attention (B1), projected concatenation (B2), parameterized quantum circuit fusion (B3), and quantum Q/K/V with Gaussian self-attention (QSAL). All four use a common temporal architecture to estimate current valence/arousal and forecast future levels. The scientific question is whether multimodal and quantum fusion improve those outcomes under matched conditions. Treat level prediction and prediction of trajectory changes separately.

## Start here for thesis writing

1. Read the [original exposé](docs/research/Original_Thesis_Expose_Text.md) and [technical roadmap](docs/roadmap/thesis_roadmap_plan.md) for hypotheses and the transition to CASE and OMG.
2. Use the [implementation and training status](docs/research/Thesis_End_to_End_Implementation_Training_Evaluation_Status_2026-12-10.md) and [controlled multiseed comparison](docs/research/Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) for the architecture table, complete four-method development runs, and primary results. Use the [generalization and forecasting status](docs/research/Thesis_Generalization_Validation_Forecasting_Status_2026-12-10.md) for supported claims and limitations.
3. Ground methods in [architecture](docs/architecture_comparison.md), [encoders](docs/encoder_framework.md), [tokenization](docs/tokenizer_framework.md), [wrappers](docs/wrappers_framework.md), [temporal contract](docs/research/temporal_framework_contract.md), [heads](docs/heads_framework.md), and [training](docs/training.md).
4. Write discussion and limitations from the [completion roadmap](docs/research/Thesis_Completion_Roadmap_2026-12-10.md), then reproduce tables using the [consolidation report](docs/research/Repository_Worktree_Branch_Consolidation_Report_2026-12-10.md) and its linked machine-readable artifacts. Markdown links to code, metrics and PDF resolve in the exact Git checkout.

## Protocols and chronology

| Evidence | What it establishes | Preferred source |
|---|---|---|
| Phase 1 historical CASE | Subject-disjoint development comparisons on scalar CASE-V1 and B2 waveform CASE-V2. Full-record physiology operations make these retrospective. | [Dataset specification](docs/datasets/case_dataset_spec.md), [prefix audit](docs/research/ai_audits/CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md), [V2 B2 investigation](docs/research/CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md) |
| Phase 2 native OMG | Source-exclusive development and audio/video/text availability with utterance VA. PCHIP is a separate sensitivity protocol with reconstructed targets. | [Phase 2](docs/phases/phase2_omg.md), [convergence and reconstruction](docs/research/OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md) |
| Optimization and full comparison | Globally scored selection, optimizer registration, and three seeds × four methods per historical CASE-V1 and native OMG protocol. Rebound remains. | [Convergence](docs/research/End_to_End_Training_Convergence_and_Generalization_Remediation_v1.md), [multiseed results](docs/research/Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) |
| Guarded CASE and stronger controls | Prefix-safe physiology and nominal timing guard; simple EDA references remain strong. Guarded runs are protocol-specific and bounded. | [Guarded causal study](docs/research/CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md), [recognition and forecasting benchmark](docs/research/CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md), [late validation study](docs/research/Autonomous_Generalization_Validation_and_Forecasting_Resolution_v1.md) |
| Quantum and runtime | Matched native controls did not establish repeatable active circuit advantage; simulator runtime optimizations are independently documented. | [Attribution](docs/research/Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md), [runtime](docs/B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md) |
| Recent bottleneck and recognition-first studies | Modality support and group coverage matter. Narrow future-level and recognition gains coexist with a lack of repeatable motion. | [Bottleneck investigation](docs/research/Autonomous_Performance_Bottleneck_Investigation_v1.md), [recognition-first](docs/research/Recognition_First_Generalization_and_Forecasting_Research_v1.md), [expressive information](docs/research/OMG_Expressive_Information_Recognition_and_Forecasting_v1.md) |

Keep the independent-group unit, channel, seed, timing and comparator with every number. CASE subjects 26–30 and official independent OMG evaluation are outside the evidence summarized here. The archived reports preserve the questions and results of their own experiments, including early interpretations and unsuccessful interventions.

## CASE-V2 causal waveform addendum

The complete guarded development matrix compares H0 and cross-fitted H2 for all four models and three seeds. Past-only waveforms and annotation-free replay passed. Neither condition beat EDA persistence on summed confirmation level error. Read this addendum alongside the December 10 historical status documents. [Causal CASE-V2 study](docs/research/CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md)

## Guarded CASE-V2 broader coverage

The new development audit counts 31,436 valid cutoffs and compares B2 H0 on 2,505 versus 480 fit windows at matched update count. Broader coverage did not clear the EDA reference. The small-coverage four-method H0/H2 findings remain separate. [Coverage study](docs/research/CASE_V2_Causal_Full_Coverage_Generalization_and_Forecasting_v1.md)

## Guarded CASE-V2 complete-traversal B2

Three seeds completed five true passes through the broader causal pool. The report separates checkpoint-selection effects, group shift, level accuracy and genuine motion. The prior full-coverage and H0/H2 studies remain protocol-specific. [Convergence and selection study](docs/research/CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md)

## Complete Markdown path inventory

### Repository root

- [README.md](<README.md>)

### datasets

- [README.md](<datasets/README.md>)

### datasets/evaluation

- [validation_findings.md](<datasets/evaluation/validation_findings.md>)

### docs

- [architecture_comparison.md](<docs/architecture_comparison.md>)
- [B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md](<docs/B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md>)
- [B3_QSAL_Runtime_Optimisation_Technical_Record.md](<docs/B3_QSAL_Runtime_Optimisation_Technical_Record.md>)
- [encoder_framework.md](<docs/encoder_framework.md>)
- [environment_setup.md](<docs/environment_setup.md>)
- [fusion_framework_classical.md](<docs/fusion_framework_classical.md>)
- [fusion_framework_concat.md](<docs/fusion_framework_concat.md>)
- [fusion_framework_pqc.md](<docs/fusion_framework_pqc.md>)
- [fusion_framework_qsal.md](<docs/fusion_framework_qsal.md>)
- [heads_framework.md](<docs/heads_framework.md>)
- [history_framework.md](<docs/history_framework.md>)
- [quantum_framework.md](<docs/quantum_framework.md>)
- [state_history.md](<docs/state_history.md>)
- [synthetic_data_framework.md](<docs/synthetic_data_framework.md>)
- [tokenizer_framework.md](<docs/tokenizer_framework.md>)
- [training.md](<docs/training.md>)
- [wrappers_framework.md](<docs/wrappers_framework.md>)

### docs/audits

- [CASE_Phase1_Temporal_and_Preprocessing_Audit_2026-11-28.md](<docs/audits/CASE_Phase1_Temporal_and_Preprocessing_Audit_2026-11-28.md>)
- [CASE_Physiological_Preprocessing_Investigation_2026-11-28.md](<docs/audits/CASE_Physiological_Preprocessing_Investigation_2026-11-28.md>)
- [CASE_V1_Four_Method_Benchmark_Readiness_2026-11-28.md](<docs/audits/CASE_V1_Four_Method_Benchmark_Readiness_2026-11-28.md>)
- [OMG_B2_Optimizer_Registration.md](<docs/audits/OMG_B2_Optimizer_Registration.md>)
- [OMG_Cached_Projector_Mask_Audit_V2.md](<docs/audits/OMG_Cached_Projector_Mask_Audit_V2.md>)
- [OMG_CASE_Temporal_Window_Selection_Methodology_2026-12-03.md](<docs/audits/OMG_CASE_Temporal_Window_Selection_Methodology_2026-12-03.md>)
- [OMG_Four_Method_Training_Readiness_Preflight.md](<docs/audits/OMG_Four_Method_Training_Readiness_Preflight.md>)
- [OMG_Full_Cache_Integrity_Audit_2026-12-04.md](<docs/audits/OMG_Full_Cache_Integrity_Audit_2026-12-04.md>)
- [OMG_Full_Duration_Extraction_Closeout_2026-12-04.md](<docs/audits/OMG_Full_Duration_Extraction_Closeout_2026-12-04.md>)
- [OMG_HPC_Native_VA_Window_Generation_2026-12-04.md](<docs/audits/OMG_HPC_Native_VA_Window_Generation_2026-12-04.md>)
- [OMG_Training_Batch_Contract_V2.md](<docs/audits/OMG_Training_Batch_Contract_V2.md>)
- [OMG_Training_Input_Audit_V2.md](<docs/audits/OMG_Training_Input_Audit_V2.md>)
- [phase2_omg_audit_report.md](<docs/audits/phase2_omg_audit_report.md>)
- [phase2b2_asset_inventory_protocol.md](<docs/audits/phase2b2_asset_inventory_protocol.md>)
- [phase2b2_media_eligibility_protocol.md](<docs/audits/phase2b2_media_eligibility_protocol.md>)
- [phase2b2_media_recovery_protocol.md](<docs/audits/phase2b2_media_recovery_protocol.md>)
- [phase2b2_media_verification_protocol.md](<docs/audits/phase2b2_media_verification_protocol.md>)
- [phase2b2_transcript_join_protocol.md](<docs/audits/phase2b2_transcript_join_protocol.md>)
- [phase2b3_pchip_2hz_protocol.md](<docs/audits/phase2b3_pchip_2hz_protocol.md>)
- [phase2b4_trajectory_quality_protocol.md](<docs/audits/phase2b4_trajectory_quality_protocol.md>)
- [phase2b5_source_media_policy_protocol.md](<docs/audits/phase2b5_source_media_policy_protocol.md>)
- [phase2b6_multimodal_coverage_protocol.md](<docs/audits/phase2b6_multimodal_coverage_protocol.md>)
- [phase2b7_media_temporal_integrity_protocol.md](<docs/audits/phase2b7_media_temporal_integrity_protocol.md>)
- [phase2b8_content_alignment_review_protocol.md](<docs/audits/phase2b8_content_alignment_review_protocol.md>)
- [phase2c0_encoder_alignment_correction.md](<docs/audits/phase2c0_encoder_alignment_correction.md>)
- [phase2c_audio_text_pilot_scope.md](<docs/audits/phase2c_audio_text_pilot_scope.md>)
- [phase2c_offline_feature_cache_pilot.md](<docs/audits/phase2c_offline_feature_cache_pilot.md>)

### docs/datasets

- [case_dataset_spec.md](<docs/datasets/case_dataset_spec.md>)

### docs/experiments

- [OMG_Four_Method_Full_Development_Configuration.md](<docs/experiments/OMG_Four_Method_Full_Development_Configuration.md>)

### docs/phases

- [phase1_case.md](<docs/phases/phase1_case.md>)
- [phase1_case_completion_report.md](<docs/phases/phase1_case_completion_report.md>)
- [phase2_omg.md](<docs/phases/phase2_omg.md>)

### docs/research

- [CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md](<docs/research/CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md>)
- [CASE_V2_Causal_Full_Coverage_Generalization_and_Forecasting_v1.md](<docs/research/CASE_V2_Causal_Full_Coverage_Generalization_and_Forecasting_v1.md>)
- [CASE_V2_Causal_H0_H2_Decision_Record_v1.md](<docs/research/CASE_V2_Causal_H0_H2_Decision_Record_v1.md>)
- [CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md](<docs/research/CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md>)
- [Autonomous_Generalization_Validation_and_Forecasting_Resolution_v1.md](<docs/research/Autonomous_Generalization_Validation_and_Forecasting_Resolution_v1.md>)
- [Autonomous_Performance_Bottleneck_Investigation_v1.md](<docs/research/Autonomous_Performance_Bottleneck_Investigation_v1.md>)
- [CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md](<docs/research/CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md>)
- [case_b2_generalisation_research_status_20261128.md](<docs/research/case_b2_generalisation_research_status_20261128.md>)
- [CASE_B2_H1_Evaluation_Protocol.md](<docs/research/CASE_B2_H1_Evaluation_Protocol.md>)
- [CASE_B2_H2_Predicted_History_Protocol.md](<docs/research/CASE_B2_H2_Predicted_History_Protocol.md>)
- [CASE_B2_scientific_audit_2026-11-25.md](<docs/research/CASE_B2_scientific_audit_2026-11-25.md>)
- [CASE_B2_V1_Historical_Recovery_2026-12-06.md](<docs/research/CASE_B2_V1_Historical_Recovery_2026-12-06.md>)
- [CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md](<docs/research/CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md>)
- [CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_2026-11-28.md](<docs/research/CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_2026-11-28.md>)
- [CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md](<docs/research/CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md>)
- [CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md](<docs/research/CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md>)
- [case_v1_v2_controlled_b2_protocol.md](<docs/research/case_v1_v2_controlled_b2_protocol.md>)
- [case_v1_v2_controlled_evaluation.md](<docs/research/case_v1_v2_controlled_evaluation.md>)
- [case_v1_v2_matched_comparison.md](<docs/research/case_v1_v2_matched_comparison.md>)
- [case_v1_v2_subject_paired_analysis.md](<docs/research/case_v1_v2_subject_paired_analysis.md>)
- [case_v2_b2_controlled_ablations_20261206.md](<docs/research/case_v2_b2_controlled_ablations_20261206.md>)
- [case_v2_b2_delta_evaluation.md](<docs/research/case_v2_b2_delta_evaluation.md>)
- [case_v2_b2_fold1_runner.md](<docs/research/case_v2_b2_fold1_runner.md>)
- [case_v2_b2_integration.md](<docs/research/case_v2_b2_integration.md>)
- [case_v2_b2_interface_review.md](<docs/research/case_v2_b2_interface_review.md>)
- [case_v2_b2_trajectory_loss_ablation.md](<docs/research/case_v2_b2_trajectory_loss_ablation.md>)
- [case_v2_checkpoint_diagnostic_plan_2026_12_04.md](<docs/research/case_v2_checkpoint_diagnostic_plan_2026_12_04.md>)
- [case_v2_cuda_determinism_fix.md](<docs/research/case_v2_cuda_determinism_fix.md>)
- [case_v2_generalisation_validation_forecasting_status_2026_12_04.md](<docs/research/case_v2_generalisation_validation_forecasting_status_2026_12_04.md>)
- [case_v2_hpc_layout_contract.md](<docs/research/case_v2_hpc_layout_contract.md>)
- [case_v2_hpc_recovery.md](<docs/research/case_v2_hpc_recovery.md>)
- [case_v2_hpc_transfer.md](<docs/research/case_v2_hpc_transfer.md>)
- [case_v2_loader_encoder_patch.md](<docs/research/case_v2_loader_encoder_patch.md>)
- [case_v2_local_training_gate.md](<docs/research/case_v2_local_training_gate.md>)
- [case_v2_patch_readme.md](<docs/research/case_v2_patch_readme.md>)
- [case_v2_preprocessing_conformance_audit_plan_2026_12_04.md](<docs/research/case_v2_preprocessing_conformance_audit_plan_2026_12_04.md>)
- [case_v2_reusable_diagnostic_summary_2026_12_04.md](<docs/research/case_v2_reusable_diagnostic_summary_2026_12_04.md>)
- [case_v2_signal_contract_audit_plan.md](<docs/research/case_v2_signal_contract_audit_plan.md>)
- [case_v2_status_2026_12_04.md](<docs/research/case_v2_status_2026_12_04.md>)
- [case_v2_status_2026_12_04_omg_historical_snapshot.md](<docs/research/case_v2_status_2026_12_04_omg_historical_snapshot.md>)
- [case_v2_subject_shift_audit_plan.md](<docs/research/case_v2_subject_shift_audit_plan.md>)
- [Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md](<docs/research/Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md>)
- [emotion_temporal_resolution.md](<docs/research/emotion_temporal_resolution.md>)
- [End_to_End_Training_Convergence_and_Generalization_Remediation_v1.md](<docs/research/End_to_End_Training_Convergence_and_Generalization_Remediation_v1.md>)
- [Final_Generalization_Verification_and_Training_Readiness_v1.md](<docs/research/Final_Generalization_Verification_and_Training_Readiness_v1.md>)
- [Focused_Generalization_and_Forecasting_Improvement_v1.md](<docs/research/Focused_Generalization_and_Forecasting_Improvement_v1.md>)
- [Forecasting_and_Generalization_Resolution_v1.md](<docs/research/Forecasting_and_Generalization_Resolution_v1.md>)
- [Generalization_and_Forecasting_Integrated_Remediation_Program_v1.md](<docs/research/Generalization_and_Forecasting_Integrated_Remediation_Program_v1.md>)
- [Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md](<docs/research/Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md>)
- [OMG_Expressive_Information_Recognition_and_Forecasting_v1.md](<docs/research/OMG_Expressive_Information_Recognition_and_Forecasting_v1.md>)
- [OMG_Optimization_Generalization_and_Forecasting_Remediation_v1.md](<docs/research/OMG_Optimization_Generalization_and_Forecasting_Remediation_v1.md>)
- [omg_phase2_four_model_results.md](<docs/research/omg_phase2_four_model_results.md>)
- [OMG_Phase2_Implementation_Status_2026-12-04.md](<docs/research/OMG_Phase2_Implementation_Status_2026-12-04.md>)
- [OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md](<docs/research/OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md>)
- [Original_Thesis_Expose_Text.md](<docs/research/Original_Thesis_Expose_Text.md>)
- [Recognition_First_Generalization_and_Forecasting_Research_v1.md](<docs/research/Recognition_First_Generalization_and_Forecasting_Research_v1.md>)
- [Repository_Worktree_Branch_Consolidation_Report_2026-12-10.md](<docs/research/Repository_Worktree_Branch_Consolidation_Report_2026-12-10.md>)
- [Research_Methodology_and_Limits.md](<docs/research/Research_Methodology_and_Limits.md>)
- [temporal_framework_contract.md](<docs/research/temporal_framework_contract.md>)
- [Thesis_Branch_and_Worktree_Inventory_v1.md](<docs/research/Thesis_Branch_and_Worktree_Inventory_v1.md>)
- [Thesis_Completion_Roadmap_2026-12-10.md](<docs/research/Thesis_Completion_Roadmap_2026-12-10.md>)
- [THESIS_DOCUMENTATION_INDEX.md](<docs/research/THESIS_DOCUMENTATION_INDEX.md>)
- [Thesis_End_to_End_Implementation_Training_Evaluation_Status_2026-12-10.md](<docs/research/Thesis_End_to_End_Implementation_Training_Evaluation_Status_2026-12-10.md>)
- [Thesis_Generalization_Validation_Forecasting_Status_2026-12-10.md](<docs/research/Thesis_Generalization_Validation_Forecasting_Status_2026-12-10.md>)
- [Thesis_Integration_and_Documentation_Export_Report_v1.md](<docs/research/Thesis_Integration_and_Documentation_Export_Report_v1.md>)
- [Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md](<docs/research/Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md>)

### docs/research/ai_audits

- [CASE_Causal_Preprocessing_Implementation_and_Validation.md](<docs/research/ai_audits/CASE_Causal_Preprocessing_Implementation_and_Validation.md>)
- [CASE_OMG_Scientific_Root_Cause_Investigation_Codex_2026-12-06.md](<docs/research/ai_audits/CASE_OMG_Scientific_Root_Cause_Investigation_Codex_2026-12-06.md>)
- [CASE_OMG_Scientific_Root_Cause_Investigation_Copilot_2026-12-06.md](<docs/research/ai_audits/CASE_OMG_Scientific_Root_Cause_Investigation_Copilot_2026-12-06.md>)
- [CASE_OMG_Validation_Generalization_Forecasting_Independent_Verification_2026-12-06.md](<docs/research/ai_audits/CASE_OMG_Validation_Generalization_Forecasting_Independent_Verification_2026-12-06.md>)
- [CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md](<docs/research/ai_audits/CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md>)

### docs/roadmap

- [thesis_roadmap_plan.md](<docs/roadmap/thesis_roadmap_plan.md>)

### reports/model_comparison

- [complexity_report.md](<reports/model_comparison/complexity_report.md>)
- [runtime_comparison.md](<reports/model_comparison/runtime_comparison.md>)

### tools/runtime_profiling

- [README.md](<tools/runtime_profiling/README.md>)

### trace_reports

- [all_techniques_assessment.md](<trace_reports/all_techniques_assessment.md>)
- [b1_explanation.md](<trace_reports/b1_explanation.md>)
- [b2_explanation.md](<trace_reports/b2_explanation.md>)
- [b3_improvement_suggetion.md](<trace_reports/b3_improvement_suggetion.md>)
- [b3_vs_qsal.md](<trace_reports/b3_vs_qsal.md>)

### trace_reports/b1

- [baselineb1.md](<trace_reports/b1/baselineb1.md>)
- [baselineb1_mermaid.md](<trace_reports/b1/baselineb1_mermaid.md>)
- [baselineb1_theory.md](<trace_reports/b1/baselineb1_theory.md>)

### trace_reports/b2

- [baselineb2.md](<trace_reports/b2/baselineb2.md>)
- [baselineb2_mermaid.md](<trace_reports/b2/baselineb2_mermaid.md>)
- [baselineb2_theory.md](<trace_reports/b2/baselineb2_theory.md>)

### trace_reports/b3

- [baselineb3.md](<trace_reports/b3/baselineb3.md>)
- [baselineb3_mermaid.md](<trace_reports/b3/baselineb3_mermaid.md>)
- [baselineb3_theory.md](<trace_reports/b3/baselineb3_theory.md>)

### trace_reports/comparison

- [architecture_comparison.md](<trace_reports/comparison/architecture_comparison.md>)

### trace_reports/qsal

- [qsal.md](<trace_reports/qsal/qsal.md>)
- [qsal_mermaid.md](<trace_reports/qsal/qsal_mermaid.md>)
- [qsal_runtime_mermaid.md](<trace_reports/qsal/qsal_runtime_mermaid.md>)
- [qsal_theory.md](<trace_reports/qsal/qsal_theory.md>)

### reports/case_v2_causal_h0_h2_v1

- [Reproduction and resources](<reports/case_v2_causal_h0_h2_v1/reproduction_and_resources.md>)

### reports/case_v2_causal_full_coverage_v1

- [Costed protocol](reports/case_v2_causal_full_coverage_v1/costed_protocol.md)
- [Reproduction](reports/case_v2_causal_full_coverage_v1/reproduction.md)

### reports/case_v2_causal_convergence_v1

- [Convergence decision](reports/case_v2_causal_convergence_v1/decision.md)
- [Reproduction](reports/case_v2_causal_convergence_v1/reproduction.md)
