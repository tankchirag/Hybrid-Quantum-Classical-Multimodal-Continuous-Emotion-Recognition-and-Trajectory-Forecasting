# Experiment and results registry

Each entry is a significant experimental family or controlled comparison. The count excludes individual fits, epochs, checkpoint files and planned follow-ups. A status describes the evidence reached by the cited arms. “Held development” means a group held out of fit within a development study and may have been repeatedly inspected. “Official held” applies to the released EPiC keys. Missing per-run details are not inferred from current defaults. Follow the first link for the original protocol, tables and reproduction paths. [Evidence hierarchy and lineage](IMPLEMENTATION_AND_ARTIFACT_PROVENANCE.md)

- [Discovery and foundations](#discovery-and-foundations) (3)
- [Historical CASE](#historical-case) (10)
- [OMG expressive emotion](#omg-expressive-emotion) (10)
- [Cross-domain methodology](#cross-domain-methodology) (4)
- [Guarded CASE-V2](#guarded-case-v2) (13)
- [Official EPiC](#official-epic) (6)

## Discovery and foundations

<a id="fnd-01"></a>

### FND-01 · RECOLA and SEWA feasibility

**Evidence status** · Implemented entry points, empirical run unverified.

Original synchronized RECOLA training and SEWA recognition transfer plan; archived scripts support implementation lineage; no located selected checkpoints or outcomes authorize claiming execution. The requester reports supervisor approval of substituting CASE and OMG for inaccessible RECOLA and SEWA. Approval date and documentary corroboration are unavailable.

[Original Thesis Expose Text](../Original_Thesis_Expose_Text.md) · [train_recola_qsal.sh @ 0149e96816e8](https://github.com/tankchirag/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/blob/0149e96816e86a44dafb303afd8e704bc3c73918/scripts/train_recola_qsal.sh) · [train_sewa_qsal.sh @ 0149e96816e8](https://github.com/tankchirag/Hybrid-Quantum-Classical-Multimodal-Continuous-Emotion-Recognition-and-Trajectory-Forecasting/blob/0149e96816e86a44dafb303afd8e704bc3c73918/scripts/train_sewa_qsal.sh)

<a id="fnd-02"></a>

### FND-02 · Synthetic multimodal harness and ULM-TSST generation

**Evidence status** · Synthetic validation, not real-person evidence.

Population and representative physiological signal checks were documented for generated ULM-TSST; old B1 real-mode path was tested on dummy signals. Git f8c121c and a489606 preserve source milestones. Synthetic behavior cannot establish CASE or OMG generalization.

[validation findings](../../../datasets/evaluation/validation_findings.md) · [synthetic data framework](../../synthetic_data_framework.md)

<a id="fnd-03"></a>

### FND-03 · Simulator runtime and numerical comparability

**Evidence status** · Executed benchmark and equivalence checks.

Compare selected backend implementations and matched timing; preserve backend, device, batch size and shot assumptions when citing. Software speedup gives no physical quantum speed claim; runtime branch tip 6225beb is a lineage pointer, not a universal execution SHA.

[B3 QSAL Runtime Optimisation Results and Thesis Report](../../B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md) · [B3 QSAL Runtime Optimisation Technical Record](../../B3_QSAL_Runtime_Optimisation_Technical_Record.md) · [benchmark_b3_optimized_comparable.sbatch](../../../benchmark_b3_optimized_comparable.sbatch) · [benchmark_qsal_optimized_comparable.sbatch](../../../benchmark_qsal_optimized_comparable.sbatch)


## Historical CASE

<a id="cas-01"></a>

### CAS-01 · Scalar CASE-V1 and early B2 recovery

**Evidence status** · Trained on CASE, retrospectively evaluated.

Early grouped development revealed strong fit–validation gaps; archival checkpoint diagnostics and revisions precede the four-method matrix. Recovered code branch 9b522e0 does not identify all historical jobs. Full-record physiology operations constrain claims.

[CASE B2 V1 Historical Recovery 2026-12-06](../CASE_B2_V1_Historical_Recovery_2026-12-06.md) · [CASE Phase1 B2 Generalisation Validation Forecasting Technical Record UPDATED 2026-11-30](../CASE_Phase1_B2_Generalisation_Validation_Forecasting_Technical_Record_UPDATED_2026-11-30.md) · [train_case_b2_grouped_cv.py](../../../training/train_case_b2_grouped_cv.py)

<a id="cas-02"></a>

### CAS-02 · Matched scalar V1 versus waveform V2

**Evidence status** · Trained and held development, retrospective.

Matched B2 protocol tests representation; waveform improved some level results without an established change advantage. 1ff5a69 marks controlled trainer introduction, 90ef8b9 its evaluation implementation; use the run locks for source. Waveforms inherited historical preprocessing restrictions.

[case v1 v2 controlled evaluation](../case_v1_v2_controlled_evaluation.md) · [case v1 v2 controlled b2 protocol](../case_v1_v2_controlled_b2_protocol.md) · [case v1 v2 subject paired analysis](../case_v1_v2_subject_paired_analysis.md) · [train_case_v1_v2_controlled_b2.py](../../../training/train_case_v1_v2_controlled_b2.py)

<a id="cas-03"></a>

### CAS-03 · V2 waveform integration and generalization audit

**Evidence status** · Real data, trained and diagnosed, retrospective.

Early V2 portable artifacts and held-person diagnostics establish functioning high-frequency inputs and rebound, not robust change forecasts. For controlled V2 joint Fold 1, normalized joint validation MSE 0.713192 at epoch 1 rose to 0.912922 by epoch 3 while fit loss fell 0.4401 to 0.1232.

[CASE B2 Generalisation Investigation End to End 2026-12-06](../CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md) · [case v2 b2 integration](../case_v2_b2_integration.md) · [case v2 hpc recovery](../case_v2_hpc_recovery.md) · [train_case_v2_b2_fold1.py](../../../training/train_case_v2_b2_fold1.py)

<a id="cas-04"></a>

### CAS-04 · V2 future-delta objectives and displacement skill

**Evidence status** · Trained and held development, retrospective.

Future-level loss can reward near-constant output. Delta weighting and matched displacement diagnostics tested that explanation; improvements in levels do not establish skill against zero change. Recover exact checkpoint and weights from the linked record.

[case v2 b2 delta evaluation](../case_v2_b2_delta_evaluation.md) · [case v2 b2 trajectory loss ablation](../case_v2_b2_trajectory_loss_ablation.md) · [train_case_v2_b2_delta_ablation.py](../../../training/train_case_v2_b2_delta_ablation.py)

<a id="cas-05"></a>

### CAS-05 · V2 four versus two decoder blocks

**Evidence status** · Trained and held development, retrospective.

Reduced depth was a controlled capacity intervention after decoder-layer output variation diagnostics; some level improvements did not resolve trajectory change. Introduction 240ae98 and comparison 904b7dd are distinct commits.

[case v2 b2 controlled ablations 20261206](../case_v2_b2_controlled_ablations_20261206.md) · [CASE B2 Generalisation Investigation End to End 2026-12-06](../CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md) · [train_case_v2_b2_decoder_depth.py](../../../training/train_case_v2_b2_decoder_depth.py)

<a id="cas-06"></a>

### CAS-06 · V2 recognition-only, forecast-only and joint B2

**Evidence status** · Trained and held development, retrospective.

Task isolation already ran. Fold-1 per-objective validation MSE at epoch 1 was 0.321780 recognition-only and 0.338908 forecast-only; both worsened by epoch 3. Their losses use different targets and cannot be ranked against summed joint loss. Later guarded and OMG isolation are separate.

[CASE B2 Generalisation Investigation End to End 2026-12-06](../CASE_B2_Generalisation_Investigation_End_to_End_2026-12-06.md) · [train_case_v2_recognition_only.py](../../../training/train_case_v2_recognition_only.py) · [train_case_v2_forecast_only.py](../../../training/train_case_v2_forecast_only.py)

<a id="cas-07"></a>

### CAS-07 · H1 observed and H2 predicted historical VA

**Evidence status** · Mixed implementation, evaluation and historical replay.

H1 can use privileged observed label information and is not physiology-only deployment evidence. Historical predicted histories do not inherit later guarded prefix guarantees. Compare history conditions only when valid keys and information match.

[CASE B2 H2 Predicted History Protocol](../CASE_B2_H2_Predicted_History_Protocol.md) · [CASE B2 H1 Evaluation Protocol](../CASE_B2_H1_Evaluation_Protocol.md) · [evaluate_case_b2_h1.py](../../../training/evaluate_case_b2_h1.py) · [train_case_b2_h2_cv.py](../../../training/train_case_b2_h2_cv.py)

<a id="cas-08"></a>

### CAS-08 · Prefix causality and normalization counterfactual

**Evidence status** · CPU verified, legacy prospective claim superseded.

Changing post-cutoff physiology changes historical prefix inputs through full-subject statistics; legacy interpolation is another issue to trace separately. The audit establishes future-information use, without measuring leaderboard inflation. Keep retrospective results and version the replacement.

[CASE Prefix Causality Normalization Verification 2026-12-06](../ai_audits/CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md) · [CASE Causal Preprocessing Implementation and Validation](../ai_audits/CASE_Causal_Preprocessing_Implementation_and_Validation.md)

<a id="cas-09"></a>

### CAS-09 · CASE-V1 controlled multiseed four-method matrix

**Evidence status** · Trained and selected on grouped development.

Four methods and seeds 42–44 on historical scalar CASE; report task/channel levels and change versus own hold separately. Fits demonstrate real data execution, with retrospectivity and development-only selection intact.

[Controlled Multiseed B1 B2 B3 QSAL Comparison v1](../Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) · [final_multiseed.py](../../../training/final_multiseed.py) · [final_multiseed_comparison_v1 artifacts](../../../reports/final_multiseed_comparison_v1)

<a id="cas-10"></a>

### CAS-10 · Signal conformance and participant distribution shift

**Evidence status** · Executed CPU diagnostics and replay.

Pin inputs and splits before comparing normalization and error strata. Participant variation and signal conformance checks do not isolate the cause of validation rebound. Plan documents remain distinct from the reusable summary.

[case v2 reusable diagnostic summary 2026 12 04](../case_v2_reusable_diagnostic_summary_2026_12_04.md) · [case v2 subject shift audit plan](../case_v2_subject_shift_audit_plan.md) · [case v2 preprocessing conformance audit plan 2026 12 04](../case_v2_preprocessing_conformance_audit_plan_2026_12_04.md) · [case v2 cuda determinism fix](../case_v2_cuda_determinism_fix.md)


## OMG expressive emotion

<a id="om-01"></a>

### OM-01 · Canonical labels, source recovery and eligibility

**Evidence status** · Implemented, audited on actual data.

Native utterance labels, transcripts and media completeness determine eligibility. Source grouping prevents overlapping clips from the same content family crossing experimental groups; checkpoint and representation-specific coverage differ.

[OMG Phase2 Implementation Status 2026-12-04](../OMG_Phase2_Implementation_Status_2026-12-04.md) · [phase2 omg](../../phases/phase2_omg.md) · [phase2 omg audit report](../../audits/phase2_omg_audit_report.md) · [omg_media_timing_summary.json](../../../reports/omg_media_timing_summary.json)

<a id="om-02"></a>

### OM-02 · Native versus 2 Hz PCHIP target construction

**Evidence status** · Implemented and evaluated as separate targets.

PCHIP produces much smoother targets. Adjacent arousal autocorrelation 0.9955 versus native 0.8876 on the cited comparison. Interpolation does not create independent measured VA and cannot be scored as native labels.

[OMG Target Reconstruction PCHIP and Quantum Controlled Experiments v1](../OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md) · [phase2b3 pchip 2hz protocol](../../audits/phase2b3_pchip_2hz_protocol.md) · [omg_protocol_cpu_pilot.py](../../../training/omg_protocol_cpu_pilot.py)

<a id="om-03"></a>

### OM-03 · Four-method native training and later multiseed replay

**Evidence status** · Real cached features, trained and source-held development.

Keep initial native four-model training distinct from the later matched seeds 42–44. In the later native matrix B3 mean joint selected MSE 0.34701 versus fit-only ridge 0.38204 under that protocol. Native forecast changes showed no consistent own-hold gain.

[Controlled Multiseed B1 B2 B3 QSAL Comparison v1](../Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) · [omg phase2 four model results](../omg_phase2_four_model_results.md) · [train_omg_full.py](../../../training/train_omg_full.py) · [final_multiseed.py](../../../training/final_multiseed.py)

<a id="om-04"></a>

### OM-04 · Expressive modalities, missingness and grouped probes

**Evidence status** · CPU probes and archived checkpoint replay.

Modality support, true boundaries and audio/video/text information were checked using source-macro metrics and matched eligible keys. Lower level error and stronger coverage did not validate dynamics or an official held benchmark.

[OMG Expressive Information Recognition and Forecasting v1](../OMG_Expressive_Information_Recognition_and_Forecasting_v1.md) · [omg_expressive_information_v1 artifacts](../../../reports/omg_expressive_information_v1)

<a id="om-05"></a>

### OM-05 · Optimizer/materialization and source-held production remediation

**Evidence status** · Trained on real cached development features.

Verified actual B3/QSAL gradients and parameter changes. Historical B2 lazy projection was already materialized before AdamW on the audited path. Joint levels and change metrics separate; PCHIP coverage sensitivity did not determine native selection.

[OMG Optimization Generalization and Forecasting Remediation v1](../OMG_Optimization_Generalization_and_Forecasting_Remediation_v1.md) · [omg_production_remediation.py](../../../training/omg_production_remediation.py) · [omg_production_remediation_review_v1.sbatch](../../../slurm/omg_production_remediation_review_v1.sbatch)

<a id="om-06"></a>

### OM-06 · Native/PCHIP matched recognition and joint target interventions

**Evidence status** · Matched development fits.

Native recognition-only arousal MSE 0.04755 versus native joint-level 0.05445 on the specified inner subset; joint changes improved some displacement errors relative to joint levels, still distinct from mean/zero-change controls. No official evaluation.

[OMG Target Reconstruction PCHIP and Quantum Controlled Experiments v1](../OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md) · [omg_target_protocol_and_quantum_controls_v1 artifacts](../../../reports/omg_target_protocol_and_quantum_controls_v1) · [omg_protocol_cpu_pilot.py](../../../training/omg_protocol_cpu_pilot.py)

<a id="om-07"></a>

### OM-07 · Final readiness and broader coverage checks

**Evidence status** · Development executed, independent release gated.

Distinguish engineering readiness, actual B2 executed checks, and proposed later matrix in this status snapshot. Source-held results are repeatedly inspected.

[Final Generalization Verification and Training Readiness v1](../Final_Generalization_Verification_and_Training_Readiness_v1.md) · [omg_final_generalization_gate.py](../../../training/omg_final_generalization_gate.py) · [final_domain_training_review_v1.sbatch](../../../slurm/final_domain_training_review_v1.sbatch)

<a id="om-08"></a>

### OM-08 · Recognition-first, ridge, blends and forecast shape

**Evidence status** · Matched real development and separated oracle.

Confirmation summed level MSE 0.16566 for pooled ridge hold and 0.16095 for one static blend; observed-current oracle 0.01707 measures unavailable information. B2 benefits were seed-dependent and motion did not survive controls.

[Recognition First Generalization and Forecasting Research v1](../Recognition_First_Generalization_and_Forecasting_Research_v1.md) · [recognition_first_generalization_v1 artifacts](../../../reports/recognition_first_generalization_v1)

<a id="om-09"></a>

### OM-09 · Decoder depth reduction

**Evidence status** · Controlled held-source development.

Tested altered temporal capacity with existing modalities and matched keys rather than assuming decoder depth explains flat forecasts. Use paired source comparisons in the report; no transport to guarded CASE implied.

[Focused Generalization and Forecasting Improvement v1](../Focused_Generalization_and_Forecasting_Improvement_v1.md) · [omg_decoder_depth.py](../../../training/omg_decoder_depth.py) · [focused_generalization_forecasting_v1.sbatch](../../../slurm/focused_generalization_forecasting_v1.sbatch)

<a id="om-10"></a>

### OM-10 · Source breadth and temporal order controls

**Evidence status** · Executed diagnostic development.

At fixed window count, breadth changed point estimates. Native order did not improve both held cohorts. More overlapping windows do not increase independent sources.

[Autonomous Performance Bottleneck Investigation v1](../Autonomous_Performance_Bottleneck_Investigation_v1.md) · [autonomous_omg_breadth.sbatch](../../../slurm/autonomous_omg_breadth.sbatch) · [autonomous_performance_investigation_v1 artifacts](../../../reports/autonomous_performance_investigation_v1)


## Cross-domain methodology

<a id="x-01"></a>

### X-01 · End-to-end optimization, convergence and loader throughput

**Evidence status** · Executed sustained fits and diagnostics.

Consistent evaluation mode, pooled/global validation and optimizer registration addressed engineering defects. Held-group rebound remained after throughput fixes; identify exact task/domain arm before quoting curves.

[End to End Training Convergence and Generalization Remediation v1](../End_to_End_Training_Convergence_and_Generalization_Remediation_v1.md) · [convergence_remediation_v1.sbatch](../../../slurm/convergence_remediation_v1.sbatch) · [convergence_remediation_v1 artifacts](../../../reports/convergence_remediation_v1)

<a id="x-02"></a>

### X-02 · B3/QSAL active, frozen, nonentangling and classical controls

**Evidence status** · Executed synthetic and native OMG comparisons.

Source-held mean joint error B3 active/frozen 0.43676/0.43661; QSAL active/classical 0.43437/0.41864. Simultaneous intervals and matched controls do not establish a repeatable advantage. Synthetic equal-count results do not transfer empirically to real CASE.

[Training Generalization Forecasting and Quantum Attribution v1](../Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md) · [OMG Target Reconstruction PCHIP and Quantum Controlled Experiments v1](../OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md) · [training_generalization_quantum_attribution_v1 artifacts](../../../reports/training_generalization_quantum_attribution_v1)

<a id="x-03"></a>

### X-03 · Dropout and later-horizon training weights

**Evidence status** · Matched real development arms.

OMG dropout 0.30 produced mixed held effects across seeds 42/43. Guarded CASE later-horizon weighting scored confirmation 1.21211/1.20168 versus direct 1.21099/1.19576, summed normalized joint error; no promotion.

[Training Generalization Forecasting and Quantum Attribution v1](../Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md) · [training_generalization_quantum_attribution_v1 artifacts](../../../reports/training_generalization_quantum_attribution_v1)

<a id="x-04"></a>

### X-04 · Root-cause remediation with scalar/waveform, prior and GRU probes

**Evidence status** · Executed matched development probes.

In specified CASE fold 2, stimulus and phase forecast MSE V/A 0.06934/0.05905; centered scalar plus waveform estimates 4.12737/0.20905. Native OMG GRU and history-trend did not beat zero change. Existing baselines and source definitions control the comparison.

[Generalization Overfitting and Forecasting Root Cause Remediation v1](../Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md) · [generalization_forecasting_remediation_v1 artifacts](../../../reports/generalization_forecasting_remediation_v1)


## Guarded CASE-V2

<a id="gca-01"></a>

### GCA-01 · Fit-only causal scalar probes and timing baselines

**Evidence status** · CPU validated and held development.

Guarded information regimes distinguish waveform/scalar, blocked rotation, stimulus/time and privileged true current. Physiology ridge hold forecast MSE V/A 0.22398/0.16008; true-current oracle 0.00537/0.01082 is nondeployable. No pooled forecast leaderboard with legacy inputs.

[CASE Causal Validation Forecasting Information and Generalization v1](../CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md) · [case_causal_information_v1 artifacts](../../../reports/case_causal_information_v1) · [case_causal_matched_b2.py](../../../training/case_causal_matched_b2.py)

<a id="gca-02"></a>

### GCA-02 · Realistic waveform versus repeated endpoint

**Evidence status** · Matched waveform development training.

Matched B2 replacement isolates within-frame waveform access at fixed endpoints, keys and availability. Near-zero selected joint gain and mixed motion motivated studying signal and conditioning rather than assuming richer samples help.

[Forecasting and Generalization Resolution v1](../Forecasting_and_Generalization_Resolution_v1.md) · [case_guarded_waveform.py](../../../training/case_guarded_waveform.py) · [guarded_case_waveform.sbatch](../../../slurm/guarded_case_waveform.sbatch)

<a id="gca-03"></a>

### GCA-03 · EDA, subject shift and held-clip motion follow-up

**Evidence status** · Executed diagnostics and development.

Strong EDA/hold and extrapolation checks qualify physiology gains. Held-clip transition follow-up asks a different question from held-person results. Preserve recovery logs and artifact provenance in the original report.

[Autonomous Generalization Validation and Forecasting Resolution v1](../Autonomous_Generalization_Validation_and_Forecasting_Resolution_v1.md) · [autonomous_case_resolution.py](../../../training/autonomous_case_resolution.py) · [case_eda_motion_transfer.sbatch](../../../slurm/case_eda_motion_transfer.sbatch) · [autonomous_generalization_resolution_v1 artifacts](../../../reports/autonomous_generalization_resolution_v1)

<a id="gca-04"></a>

### GCA-04 · Objective isolation and gate-triggered neural screen

**Evidence status** · Development trained, conditional extension.

Tests recognition-only/forecast-only/joint under guarded contracts. Prior retrospective task isolation was not sufficient. Retain the report’s exact executed extension versus planned arms and comparisons to EDA/persistence.

[CASE Recognition Forecasting and Literature Benchmark v1](../CASE_Recognition_Forecasting_and_Literature_Benchmark_v1.md) · [case_multitask_benchmark.py](../../../training/case_multitask_benchmark.py) · [case_multitask_extension.py](../../../training/case_multitask_extension.py) · [case_multitask_benchmark.sbatch](../../../slurm/case_multitask_benchmark.sbatch)

<a id="gca-05"></a>

### GCA-05 · Integrated level/change and generalization interventions

**Evidence status** · Executed gated development stages.

Separates executed B–D from conditional later stages and tests strategy against matched baselines. Do not treat proposals or source-held OMG attribution checks as full CASE training campaigns.

[Generalization and Forecasting Integrated Remediation Program v1](../Generalization_and_Forecasting_Integrated_Remediation_Program_v1.md) · [case_integrated_program.py](../../../training/case_integrated_program.py) · [case_integrated_program.sbatch](../../../slurm/case_integrated_program.sbatch) · [generalization_forecasting_integrated_program_v1 artifacts](../../../reports/generalization_forecasting_integrated_program_v1)

<a id="gca-06"></a>

### GCA-06 · Four-method H0 versus cross-fitted H2

**Evidence status** · Trained 24 matched fits, held development.

Four architectures × two conditions × seeds 42–44. Fit 11–25, inner 6–10 and confirmation 1–5. H2 uses delayed cross-fitted predicted VA and no true history. No arm beat the summed confirmation EDA reference; no stable motion gain.

[CASE V2 Causal H0 H2 Four Method Recognition Forecasting v1](../CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md) · [CASE V2 Causal H0 H2 Decision Record v1](../CASE_V2_Causal_H0_H2_Decision_Record_v1.md) · [case_v2_causal_h0_h2.py](../../../training/case_v2_causal_h0_h2.py) · [case_v2_causal_h0_h2_v1 artifacts](../../../reports/case_v2_causal_h0_h2_v1)

<a id="gca-07"></a>

### GCA-07 · Broader B2 H0 exposure and fixed-checkpoint follow-up

**Evidence status** · Trained, matched-update and fixed-exposure evaluations.

Counts 31,436 valid cutoffs and contrasts 2,505 versus 480 fit windows at matched update count. Separate fixed checkpoint follow-up from inner-selected results. Broader coverage did not clear the EDA reference.

[CASE V2 Causal Full Coverage Generalization and Forecasting v1](../CASE_V2_Causal_Full_Coverage_Generalization_and_Forecasting_v1.md) · [case_full_coverage.py](../../../training/case_full_coverage.py) · [fixed_exposure_comparison.json](../../../reports/case_v2_causal_full_coverage_v1/fixed_exposure_comparison.json)

<a id="gca-08"></a>

### GCA-08 · Five true full traversals and checkpoint transfer

**Evidence status** · Trained, replayed and held development.

Seeds 42–44, 2,505 fit keys, 1,570 updates each. Selected confirmation recognition/future summed macro MSE 0.51490/0.54063, EDA 0.43791/0.44576. Forecast minus own hold +0.01292 V and +0.00245 A with intervals spanning zero.

[CASE V2 Causal Training Convergence and Checkpoint Selection v1](../CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md) · [case_causal_convergence.py](../../../training/case_causal_convergence.py) · [case_v2_causal_convergence_v1 artifacts](../../../reports/case_v2_causal_convergence_v1)

<a id="gca-09"></a>

### GCA-09 · Crossed participant and stimulus and extrapolation controls

**Evidence status** · Held development CPU diagnostics.

Largest cited crossed conditional physiology error 11.85102 was reduced by bounded readout, while the schedule-only reference remained competitive. Scope is diagnostic crossed development, not new independent confirmation.

[Autonomous Performance Bottleneck Investigation v1](../Autonomous_Performance_Bottleneck_Investigation_v1.md) · [autonomous_case_extrapolation.sbatch](../../../slurm/autonomous_case_extrapolation.sbatch) · [autonomous_performance_investigation_v1 artifacts](../../../reports/autonomous_performance_investigation_v1)


<a id="gca-10"></a>

### GCA-10 · Guarded H0 quantum width and lead-time sensitivity

Single-seed fixed-exposure width pilot, three-seed historical baseline summaries and same-key evaluation. Archived BENCHMARK_MATRIX row labels require separate scientific verification. [Guarded width and horizon results](../CASE_Guarded_Ablation_Results_v1.md)

<a id="gca-11"></a>

### GCA-11 · Paired extended 4Q, 6Q and 8Q training

Three seeds, fixed three-traversal budget, cloned compatible initialization, held-development checkpoint selection. [Width and causal history replication](../CASE_Guarded_Width_History_Results_v2.md)

<a id="gca-12"></a>

### GCA-12 · Cross-fitted B2 and ridge teachers with recurrent history

Two paired student seeds, two teacher sources at R4, three ridge latent widths and H0 controls. [Width and causal history replication](../CASE_Guarded_Width_History_Results_v2.md)

<a id="gca-13"></a>

### GCA-13 · Guarded H0 evaluation videos

Four real model checkpoints, 30 same-key evaluation cutoffs and eight plot-only videos on exposed inner participants. [Advancing replay and retrospective videos](../CASE_Guarded_Evaluation_Videos_v2.md)

## Official EPiC

<a id="epc-01"></a>

### EPC-01 · Discovery, data verification and guarded feasibility

**Evidence status** · Implemented, CPU verified, proposed work distinguished.

Official and guarded contracts differ. Five official partitions verified; guarded eligibility/preflight does not create new trained guarded models. Initial external scorer recovery was unresolved here.

[CASE EPIC Recognition Data and Manifest Verification v1](../CASE_EPIC_Recognition_Data_and_Manifest_Verification_v1.md) · [CASE EPIC External Protocol and VSL Reproducibility Audit v1](../CASE_EPIC_External_Protocol_and_VSL_Reproducibility_Audit_v1.md) · [CASE EPIC Causal Recognition Benchmark Research Plan v1](../CASE_EPIC_Causal_Recognition_Benchmark_Research_Plan_v1.md) · [case_epic_recognition.py](../../../training/case_epic_recognition.py)

<a id="epc-02"></a>

### EPC-02 · Native official fold-0 B2 and ridge pilot

**Evidence status** · Trained, evaluated on official held participants.

Seed 42, three epochs, 28,848 keys. Local B2 1.68505/1.96361 versus eight-channel ridge 1.58578/1.88163 RMSE. The pilot pooling formula is distinct from the recovered per-clip organizer scorer. Fold 0 was previously exposed in the five-fold matrix.

[CASE EPIC Official Fold0 B2 Ridge Pilot v1](../CASE_EPIC_Official_Fold0_B2_Ridge_Pilot_v1.md) · [CASE EPIC HPC Execution and Resumption Status v1](../CASE_EPIC_HPC_Execution_and_Resumption_Status_v1.md) · [CASE EPIC Official Reproduction and Scorer Verification v1](../CASE_EPIC_Official_Reproduction_and_Scorer_Verification_v1.md) · [case_epic_official.py](../../../training/case_epic_official.py)

<a id="epc-03"></a>

### EPC-03 · Fixed five-fold four-method benchmark

**Evidence status** · Trained, official held, independently replayed.

20 fits, seed 42, 360 steps per fit, 144,240 native keys. Neural leaders QSAL 1.2999 V and B1 1.3073 A organizer RMSE. Mean/EDA led overall. Executed source b51c46068a07b0909a617005e028eecb1572ed9e; see each lock.

[CASE EPIC Five Fold Four Method Recognition v1](../CASE_EPIC_Five_Fold_Four_Method_Recognition_v1.md) · [case_epic_four_method.sbatch](../../../slurm/case_epic_four_method.sbatch) · [case_epic_four_method_v1.json](../../../configs/case_epic_four_method_v1.json) · [case_epic_four_method_v1 artifacts](../../../reports/case_epic_four_method_v1)

<a id="epc-04"></a>

### EPC-04 · Organizer recovery and archived external scoring

**Evidence status** · Independently reproduced archived predictions.

Original scorer Git bundle identified. VSL replay 1.345390/1.335920; archived LinyingJi 0.873499/0.872101. Same task and metric support system comparison. VSL training remains unreproduced.

[CASE EPIC Five Fold Four Method Recognition v1](../CASE_EPIC_Five_Fold_Four_Method_Recognition_v1.md) · [case_epic_organizer_replay.py](../../../tools/diagnostics/case_epic_organizer_replay.py) · [organizer_reference.json](../../../reports/case_epic_four_method_v1/organizer_reference.json)

<a id="epc-05"></a>

### EPC-05 · Authenticity, adequacy, frozen circuits and timing

**Evidence status** · Historical inference replayed; 14 exploratory fits.

60 epoch files audited, 20 prediction arrays exact. Development fold 1 used sparse/dense and seeds 42/43 where appropriate; seven of eight dense selected before epoch 3. Trainable versus frozen selected MSE difference −1.753 B3, +0.025 QSAL. No new official held checkpoint selection.

[CASE EPIC Training Authenticity Adequacy Dynamics v1](../CASE_EPIC_Training_Authenticity_Adequacy_Dynamics_v1.md) · [case_epic_adequacy.py](../../../training/case_epic_adequacy.py) · [case_epic_adequacy_v1.json](../../../configs/case_epic_adequacy_v1.json) · [case_epic_training_adequacy_v1 artifacts](../../../reports/case_epic_training_adequacy_v1)

<a id="epc-06"></a>

### EPC-06 · Thesis synthesis and organizer-scale uncertainty

**Evidence status** · Read-only statistical reproduction, thesis-ready.

98 verified point estimates, conditional paired participant bootstrap. QSAL minus fit mean valence +0.014 [−0.005,+0.033]. B3 led descriptive within-clip tracking, B2 neural CCC. No new GPU runs; Overleaf inclusion not verified.

[CASE EPIC Thesis Scientific Synthesis v1](../CASE_EPIC_Thesis_Scientific_Synthesis_v1.md) · [case_epic_synthesis.py](../../../tools/diagnostics/case_epic_synthesis.py) · [paired_organizer_rmse.json](../../../reports/case_epic_thesis_synthesis_v1/paired_organizer_rmse.json)

## Scientific visualization

<a id="viz-01"></a>

### VIZ-01 · V3.9 scientific figure library

CPU-only visualization and derived-data audit of existing RQ1–3 evidence. [V3.9 scientific figure library](../../../reports/thesis_visualization_v39/FIGURE_INDEX.md)

VIZ-01 now includes a figure QA audit and manuscript handoff. This update adds no experimental family. [V3.9.1 quality audit](../../../reports/thesis_visualization_v391/FIGURE_QUALITY_AUDIT.md)

VIZ-01 V3.11 reuses prior training and adds read-only visualization and documentary evidence. OM-02/OM-06 identify the matched target studies; OM-10 is a separate breadth/order study. [V3.11 handoff](../../../reports/thesis_visualization_v311/THESIS_V311_MANUSCRIPT_HANDOFF.md)
