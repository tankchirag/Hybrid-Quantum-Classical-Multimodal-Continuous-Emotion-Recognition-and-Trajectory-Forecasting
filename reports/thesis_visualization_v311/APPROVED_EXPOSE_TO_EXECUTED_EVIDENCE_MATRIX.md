# Approved exposé to executed evidence matrix

The documentary authority is the original 23-page PDF at commit 8a4eac3 (blob 3574359f1e942d4e1685a8b328e9fa7390177f4f) and the detailed 29-page PDF at the integrated baseline (SHA-256 6f0dfe94131fcf69162814edf90585e80b27594e9a1b61d5895f47b0da5e78bf). The earlier audit established agreement on the research questions and RECOLA/SEWA plan. The exact wording below follows the detailed PDF, pages 4–5, 8–12 and its capacity-matching section, with PDF line-wrap hyphens and collapsed spaces restored. Approval status is student-reported. The repository has no signed change authorization. [Full source transcription](../../docs/research/Original_Thesis_Expose_Text.md) · [Exposé provenance](../../docs/research/traceability/EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md)

## Original research questions and hypotheses (copy verbatim)

**RQ1 (Quantum Fusion).** Does quantum self-attention over audio, video, ECG, and EDA modality tokens improve multimodal fusion compared to classical fusion mechanisms?

**RQ2 (Recognition Performance).** Does a quantum-inspired fusion mechanism lead to better continuous valence–arousal recognition at time t compared to classical baselines under capacity-matched conditions?

**RQ3 (Forecasting Performance).** Does combining quantum fusion with a classical Transformer encoder–decoder improve multi-step valence–arousal trajectory forecasting compared to purely classical temporal models?

**H1 (Fusion Quality):** Quantum self-attention produces richer cross-modal representations than classical fusion, leading to improved multimodal fusion quality.

**H2 (Recognition):** The hybrid quantum–classical model achieves higher concordance correlation coefficient (CCC) for continuous VA recognition than classical baselines.

**H3 (Forecasting):** The quantum-inspired structural prior may influence temporal modeling and improve short-term forecasting performance compared to classical fusion mechanisms.

Scientific hypotheses H1–H3 refer to the above research predictions. Information conditions H0/H1/H2 designate physiology-only, oracle-history and predicted-history model inputs in later studies.

## Original motivation, problem and objectives

The source transcript preserves complete sections 1–3, including the following original statements.

> Affective computing has become increasingly important as modern human–machine systems move toward more adaptive, personalised, and anticipatory interaction.

> This creates a clear research gap: how to design a hybrid quantum–classical architecture that improves multimodal fusion and enables continuous emotion trajectory forecasting.

**Primary Objective (verbatim)**

> Design, implement, and evaluate a hybrid quantum–classical architecture that improves multimodal fusion for continuous valence–arousal (VA) modeling and multi-step trajectory forecasting on the RECOLA dataset, and assess its generalisation through external validation on SEWA.

**Secondary Objectives (verbatim)**

- Develop a Quantum Self-Attention Layer (QSAL), implemented as a small variational quantum circuit acting as a quantum-inspired structural prior, to model nonlinear cross-modal interactions across audio, video, ECG, and EDA modality tokens (RQ1).
- Integrate the QSAL fusion layer with a classical Transformer encoder–decoder to capture long-range temporal dependencies required for continuous VA recognition and multi-step forecasting (RQ2–RQ3).
- Implement three capacity-matched comparative baselines to isolate the contribution of the quantum-inspired fusion mechanism:
  - Classical self-attention fusion + Transformer (Baseline B1),
  - Single unified Transformer (Baseline B2),
  - Multimodal entangled PQC baseline (Baseline B3).
- Evaluate all models on continuous VA recognition and forecasting using CCC, RMSE, Pearson correlation, and multi-step degradation curves, ensuring fair and controlled comparisons under matched parameter budgets (RQ1–RQ3).
- Validate cross-dataset generalisation by evaluating the best classical baseline and QSAL on the SEWA dataset for recognition-only experiments, addressing the limited size of RECOLA and assessing whether the quantum-inspired structural prior generalises beyond a single dataset (RQ1–RQ2).

## Original-to-executed mapping

| Approved research item (quoted) | Planned experiment | Executed experiment and ID | Finding / status | Remaining limitation and source |
|---|---|---|---|---|
| RQ1 and H1 quoted above | Four simultaneously available modalities | CASE physiology and separate OMG expressive fusion. X-02, EPC-05, GCA-11 | Partial. Verified trainable circuits and controlled perturbations. General benefit unsupported. | Original simultaneous modalities untested. [Registry](../../docs/research/traceability/EXPERIMENT_AND_RESULTS_REGISTRY.md#x-02) |
| RQ2 and H2 quoted above | Capacity-matched recognition | CAS-09, OM-03, EPC-03 | Partial. Neural rankings vary by metric and protocol. Official mean/EDA references strong. | Exact capacity-and-compute isolation incomplete. [EPiC](../../docs/research/CASE_EPIC_Thesis_Scientific_Synthesis_v1.md) |
| RQ3 and H3 quoted above | Quantum fusion plus temporal ED | GCA-08/10/11/12/13; OM-08/10 | Partial. Joint heads and horizon results verified. Robust displacement benefit unsupported. | Independent prospective generalization unresolved. [Guarded convergence](../../docs/research/CASE_V2_Causal_Training_Convergence_and_Checkpoint_Selection_v1.md) |
| Primary objective above | RECOLA primary, SEWA transfer | FND-01, CASE/OMG substitution | Original corpora not tested. Student-reported supervisory approval of scope change. | No written approval or actual cross-domain transfer checkpoint recovered. |
| Baseline objective above | B1/B2/B3 capacity match | Executed four wrappers | Implemented with changes. B2 became projected concatenation. | Treat baseline descriptions as executed code, with deviations reported. |
| “FLOPs per forward pass are reported for transparency” / “and FLOPs differ by at most ±5%.” | Comparable B1/QSAL capacity and arithmetic | GCA-10, GCA-11 partial MACs, parameters, simulator costs | Partial. Near matched whole-model parameter totals. Full FLOP equivalence unverified. | [Compute audit](CAPACITY_AND_COMPUTE_FAIRNESS_AUDIT.md) |
| “Early stopping based on validation CCC” and “3–5 random seeds to assess robustness” | Matched optimizer, schedule, batch and selection | GCA-06/11/12, EPiC | Partial. Several three-seed studies, two H2 seeds, selection generally joint MSE. | Original CCC checkpoint selection was changed. [Training evidence](TRAINING_VALIDATION_GENERALISATION_SUMMARY.md) |
| “Degradation curves (CCC vs. horizon length) are plotted, and paired statistical tests are applied where appropriate.” | Horizon and paired analysis | GCA-08/10/11/12, EPC-06 | Achieved for bounded protocols. | Small, repeatedly inspected cohorts. |
| “Classical and quantum attention patterns are inspected to gain insight into modality contributions and temporal dynamics” | Attention inspection | No comparable recovered tensors | Not tested. | Mechanism attribution constrained. |
| “PQC components simulated on GPU/CPU backends with fixed precision settings.” | Simulator control | GCA-10/11 and X-02 | Partial. Device parity verified, analytic simulation. | Mixed hardware and backend regimes across history. |

For the writing conversation restore the verbatim RQs and hypotheses, retain the original primary objective, then describe the later CASE/OMG implementation and student-reported approved scope substitution. Report the original capacity and validation commitments separately from the actually tested protocols. Avoid rewriting the primary objective as a successful CASE/OMG outcome.
