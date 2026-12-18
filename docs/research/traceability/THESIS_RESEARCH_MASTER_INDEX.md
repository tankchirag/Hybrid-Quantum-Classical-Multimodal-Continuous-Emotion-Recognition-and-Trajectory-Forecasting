# Thesis Research Master Index

**Hybrid Quantum–Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting**
Evidence reviewed through the integrated baseline of 13 December 2026.

- [Dataset and protocol registry](DATASET_AND_PROTOCOL_REGISTRY.md) gives input, target, grouping, timing and authorization contracts.
- [Experiment and results registry](EXPERIMENT_AND_RESULTS_REGISTRY.md) indexes 47 significant families or controlled comparisons by stable ID. A family can contain multiple arms and runs.
- [Implementation and artifact provenance](IMPLEMENTATION_AND_ARTIFACT_PROVENANCE.md) maps architecture, Git lineage, execution sources, HPC evidence and verification status.
- [Exposé and thesis gap matrix](EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md) maps original commitments to achieved evidence, negative results, scope changes and submission decisions.

## Research chronology and decisions

1. **Feasibility and substitution.** The exposés proposed RECOLA with synchronized audiovisual and physiology and SEWA recognition transfer. An archive branch has launchers, and synthetic work checked signals and interfaces. The active program used separate CASE physiology and OMG expressive modalities. These choices enabled real grouped studies and changed the population, modality and transfer hypotheses. The requester reports supervisor approval of substituting CASE and OMG for inaccessible RECOLA and SEWA. Approval date and documentary corroboration are unavailable. [FND-01](EXPERIMENT_AND_RESULTS_REGISTRY.md#fnd-01) · [FND-02](EXPERIMENT_AND_RESULTS_REGISTRY.md#fnd-02)
2. **Scalar to waveform.** CASE-V1 sampled scalar physiology at decision times. V2 retained high-frequency waveform structure and enabled matched B2 tests for representation, objectives and decoder depth. Several level improvements coexisted with flat forecast changes and validation rebound. [CAS-02](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-02) · [CAS-04](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-04) · [CAS-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-06)
3. **Retrospective to guarded.** Post-cutoff physiology altered legacy prefix inputs through full-record scaling. The guarded branch introduced past-only sample selection, fit-only statistics and a nominal timing guard. This yields a different protocol and preserves the usefulness of historical retrospective comparisons. H2 tests a deployable predicted-history alternative to annotation-conditioned H1. [CAS-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-08) · [GCA-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-06)
4. **Level versus change.** Achieving lower MSE for forecast levels did not establish skill over predicted-current persistence. This motivated controlled delta, residual, horizon, decoder, coverage and true traversal studies. The strong EDA reference, stimulus priors, group shift and unstable selection still matter. [GCA-03](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-03) · [GCA-07](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-07) · [GCA-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-08)
5. **Expressive target choice.** Native OMG labels attach to utterances and frequently remain constant across a forecast. PCHIP changes the target's smoothness. Separate matched comparisons and temporal controls were required before attributing an apparent improvement to learning dynamics. [OM-02](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-02) · [OM-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-06) · [OM-10](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-10)
6. **Circuit attribution and external recognition.** Observing B3/QSAL gradients does not identify a quantum mechanism. Frozen, nonentangling and classical replacements addressed attribution in native OMG. EPiC used official held folds and a recovered organizer scorer to add external system-level context. Replay verified the trained checkpoints, and a separate training-side study tested adequacy without selecting on exposed test outcomes. [X-02](EXPERIMENT_AND_RESULTS_REGISTRY.md#x-02) · [EPC-03](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-03) · [EPC-05](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-05)

## Before repeating an experiment

| Question | Existing evidence and exact boundary |
|---|---|
| Recognition-only versus joint? Forecast-only versus joint? | [CAS-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-06) retrospective B2, [GCA-04](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-04) guarded CASE and [OM-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-06) native/reconstructed objective comparisons. The OMG row addresses recognition/joint and target choice. |
| Forecast against the same model's predicted-current persistence? | [GCA-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-08) and [OM-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-08). The guarded comparison did not establish a robust reduction. Independently locked confirmation remains a different experiment. |
| History conditions? | [CAS-07](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-07) historical H1/H2 and [GCA-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-06) matched causal H0/H2 across four methods. Guarded H2 excludes true history. |
| More optimizer steps, more anchors or longer training? | [X-01](EXPERIMENT_AND_RESULTS_REGISTRY.md#x-01), [GCA-07](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-07), [GCA-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-08), [EPC-05](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-05). Exposure and checkpoint policies vary. |
| Active versus frozen, entangling and matched classical? | [X-02](EXPERIMENT_AND_RESULTS_REGISTRY.md#x-02) includes synthetic/native OMG controls. [EPC-05](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-05) compares active/frozen on one official training-side split. A common initialization, capacity/compute matched external EPiC study remains absent. |
| Native versus interpolated targets? | [OM-02](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-02) and [OM-06](EXPERIMENT_AND_RESULTS_REGISTRY.md#om-06). They are different targets and do not form one leaderboard. |
| External recognition, participant-disjoint validation and authenticity? | [EPC-03](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-03), [EPC-04](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-04), [EPC-05](EXPERIMENT_AND_RESULTS_REGISTRY.md#epc-05). EPiC replay is exact for 20 locked models. VSL training remains unreproduced. Guarded and native OMG groups separately use development splits. |

## Lookup examples

- **What produced 0.54063?** [GCA-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-08), selected B2 future-level summed participant-macro MSE on historical guarded confirmation, averaged across seeds 42–44. Its companion [paired values](../../../reports/case_v2_causal_convergence_v1/paired_comparisons.json) answer the different own-persistence question.
- **What changed between CASE-V1 and guarded V2?** Compare CASE-V1-RETRO and CASE-V2-GUARD in the [protocol table](DATASET_AND_PROTOCOL_REGISTRY.md), then read [the normalization audit](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-08) and [the matched waveform study](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-02).
- **What evidence answers RQ3?** See the [gap matrix](EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md) and [GCA-08](EXPERIMENT_AND_RESULTS_REGISTRY.md#gca-08). Forecast experiments were executed; reliable incremental motion beyond causal persistence remains unsupported.
- **What is left before submission?** Verify the actual draft, cite frozen protocol-specific tables, disclose independent-cohort and matching limitations, and decide with supervisors whether the independent causal milestone is required. [Submission decisions](EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md)

## Maintenance

Start here before writing code or submitting jobs. Search stable IDs, read the controlling protocol and check the recorded execution receipt. For a new family, assign the next unused phase ID and add one record with the motivation, data and architecture contract, actual execution state, results with estimand and the links to locked sources and artifacts. Add a child record only when it answers a distinct question. Preserve earlier rows and link explicit supersession. Update the comparison guide, count and RQ matrix when interpretation changes. Record missing and failed artifacts with the attempted recovery. Run the linked checker from the Git checkout and verify the exported archive after integration. [Checker](../../../tools/diagnostics/check_thesis_traceability.py) · [Historical Markdown inventory](../../../THESIS_DOCUMENTATION_INDEX.md)

## Guarded width and lead sensitivity

GCA-10 adds an early-training width comparison and reuses the four-family F20 checkpoints. [Guarded width and horizon results](../CASE_Guarded_Ablation_Results_v1.md)

## Guarded width and history replication

GCA-11 and GCA-12 extend GCA-10 with matched extended training, enabled history, teacher provenance and developmental uncertainty. [Width and causal history replication](../CASE_Guarded_Width_History_Results_v2.md)

## Guarded CASE evaluation visualization

The GCA-10 replay artifacts are visualized as a plot-only retrospective
evaluation, using verified seed-42 H0 predictions and no stimulus-media
synchronization claim. [CASE guarded evaluation videos](../CASE_Guarded_Evaluation_Videos_v1.md)

GCA-13 verifies four H0 checkpoints on successive causal cutoffs for plot-only demonstrations. [Advancing replay and retrospective videos](../CASE_Guarded_Evaluation_Videos_v2.md)

## V3.9 figure library

VIZ-01 adds source-locked architecture, empirical figures and the portable visualization evidence package. [V3.9 scientific figure library](../../../reports/thesis_visualization_v39/FIGURE_INDEX.md)

The V3.9.1 audit preserves the 30 existing figures and adds guarded CASE training selection and aggregate physiology. [V3.9.1 quality audit](../../../reports/thesis_visualization_v391/FIGURE_QUALITY_AUDIT.md)

VIZ-01 now includes the V3.11 original-exposé evidence mapping and focused figure additions. [V3.11 handoff](../../../reports/thesis_visualization_v311/THESIS_V311_MANUSCRIPT_HANDOFF.md)
