# Thesis V3.10 manuscript integration guide

Start with the audited figure catalog, the dataset decision table and the training summary. Use this package as the evidence source for writing. The V3.9.1 work verified historical artifacts and added two figures from existing data. The thesis manuscript remains with the writing conversation.

| Chapter | Recommended visual | Claim and interpretation |
|---|---|---|
| Data | CASE waveform summary, guarded label distributions and OMG annotation coverage | CASE provides physiological waveforms and continuous joystick VA. OMG provides expressive inputs and utterance labels. EPiC Scenario 2 is a CASE recognition protocol. |
| Methods / RQ1 | Existing master architecture and optional fusion/circuit appendix | CASE and OMG use dataset-specific inputs and target windows. B3 uses a shared pooled quantum circuit. QSAL simulates Q/K/V circuits followed by classical Gaussian attention. |
| Recognition / RQ2 | Official EPiC score comparison. CASE and OMG recognition plots as protocol-specific support. | Official organizer file-macro RMSE differs from local CCC and trajectory metrics. The comparisons include simple baselines and external references. |
| Forecasting / RQ3 | 20-lead curves, four retrospective examples and paired persistence contrasts. | Strong prediction-level agreement is insufficient to establish future-change skill. Compare with EDA and each model's own predicted-current persistence. Report exposed inner cohorts and their limited participant count. |
| Ablations and complexity | Paired width/history contrasts and the new selected-checkpoint training plot in the appendix. | None of the wider settings clearly improves over 4Q on development participants. Matched B2 teacher and H2 findings are conditional on the tested folds and seeds. Classical MAC estimates cover selected layers; simulation state and device measurements have separate units. |

## Figure and evidence navigation

- Use the existing architecture as the single master overview and the existing four-panel fusion figure in the appendix. The source-derived circuit panel supersedes redundant earlier layouts. Preserve those earlier files as historical evidence. [V3.9 library](../thesis_visualization_v39/FIGURE_INDEX.md)
- Use the compact decision table in the Data chapter and the evidence matrix in the appendix. The V3.9 categorical heatmap remains exploratory. [Dataset evidence](DATASET_SELECTION_EVIDENCE_MATRIX.md)
- Use the 19-run selection audit and interpretation when discussing GCA-11/12. The GCA-08 full-traversal and OMG component curves have their own objective definitions. [Training summary](TRAINING_VALIDATION_EVIDENCE_SUMMARY.md)
- Read the original reports for exact numeric results. These are portable Markdown documents. [Guarded convergence](../../docs/research/CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md) · [Width and history](../../docs/research/CASE_Guarded_Width_History_Results_v2.md) · [EPiC](../../docs/research/CASE_EPIC_Thesis_Scientific_Synthesis_v1.md)
- Use the shared cutoff and target timing in GCA-13 when writing qualitative examples. The complete ground truth in the illustrative plots is retrospective. The advancing videos reveal labels at their recorded ticks. [Prediction and replay evidence](../../docs/research/CASE_Guarded_Evaluation_Videos_v2.md)
- The package includes the stable figure labels and provisional placement map. Final insertion geometry requires the actual Overleaf source. [New captions](FIGURE_PLACEMENT_AND_CAPTIONS.md) · [Existing captions](../thesis_visualization_v39/FIGURE_PLACEMENT_AND_CAPTIONS.md)

Retrospective CASE-V1/V2 uses different preprocessing from the guarded CASE analyses. GCA-06 through GCA-13 use development participants previously exposed to the research process. Official EPiC scenarios retain their organizer-held assignments and official scoring, with historical exposure disclosed. Native OMG uses utterance support and source-held splits. PCHIP reconstructs targets and supplies no independent measurement between annotations.

The verified evidence leaves independent prospective generalization, timing under live deployment, broad teacher portability, and hardware quantum advantage open. The expected V3.10 discussion should distinguish those open questions from completed bounded experiments. [Research gap matrix](../../docs/research/traceability/EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md)
