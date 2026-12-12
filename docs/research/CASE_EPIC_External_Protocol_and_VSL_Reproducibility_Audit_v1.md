# CASE–EPiC external protocol and VSL reproducibility audit

12 December 2026. **Stage A complete for the decision. Conditional GO for a separate, EPiC-inspired guarded CASE development comparison. NO-GO for official Scenario 2 replication under the existing sealed boundary.** Both code clones succeeded. Released folds and data access are different questions.

## Sources and inspected artifacts

| Reference | Pinned Git commit | Persistent checkout root | Licensing and inspected files |
|---|---|---|---|
| EPiC competition | `52831a56df3dfd0871339246389f2bd081b0af3d` | `/hpc/faststorage/chandrayan/external_references/Emognition_EPiC-2023-competition` | Inspected README, data README and tracked tree. No top-level LICENSE at this pin. Competition submission instructions specify CC BY for submissions. That instruction does not establish a separate blanket license for every artifact. |
| VSL team | `59d899372c8d82afe1bdaa961eb30badfc6f8bb1` | `/hpc/faststorage/chandrayan/external_references/CPR3search_EPiC-2023-ACII` | CC BY 4.0 in LICENSE. Inspected README, base config, requirements, three run scripts, main, dataset, models and utilities. |

The two clones were shallow, blob-filtered and unpopulated worktrees. Only source and README blobs were requested. The VSL repository includes source for training, prediction export and model variants, plus links to additional completed artifacts. Released weights, attempt ZIPs, external setup and training were outside this audit. [EPiC commit](https://github.com/Emognition/EPiC-2023-competition/tree/52831a56df3dfd0871339246389f2bd081b0af3d) · [VSL commit](https://github.com/CPR3search/EPiC-2023-ACII/tree/59d899372c8d82afe1bdaa961eb30badfc6f8bb1)

## Exact Scenario 2 folds from public metadata

The latest unencrypted release supersedes the older password description in the README. A range request read only the 22-byte ZIP end record and 324,848-byte central directory for `scenario_2_with_test.zip`, plus the separately released ID map. The 1,382,296,194-byte archive was never downloaded in full. Matching physiology and annotation filenames revealed 192 train and 48 test participant/video pairs per fold, with eight videos per participant. The public map establishes original CASE identities. Training is the complement of the listed test set over IDs 1–30. No physiological or annotation file member was opened. [Release and public map](https://github.com/Emognition/EPiC-2023-competition/releases/tag/data-no-password)

| Fold | Original CASE test IDs | Sealed IDs in training | Sealed IDs in testing |
|---:|---|---|---|
| 0 | 5, 8, 13, 15, 21, 28 | 26, 27, 29, 30 | 28 |
| 1 | 3, 6, 11, 16, 20, 22 | 26, 27, 28, 29, 30 | none |
| 2 | 1, 4, 7, 9, 23, 25 | 26, 27, 28, 29, 30 | none |
| 3 | 2, 10, 12, 19, 24, 27 | 26, 28, 29, 30 | 27 |
| 4 | 14, 17, 18, 26, 29, 30 | 27, 28 | 26, 29, 30 |

The test cohorts partition all 30 participants, and training and test cohorts are disjoint in each fold. Every official training fold includes sealed IDs. Removing them changes the official task even for folds 1 and 2. Official scoring requires separate authorization under a frozen protocol, or a separately named development subset.

## Protocol comparison

| Axis | Official EPiC Scenario 2 | Released VSL implementation and publication | Proposed thesis development protocol |
|---|---|---|---|
| Inputs | CASE ECG, BVP, GSR, RSP, SKT, corrugator, trapezius, zygomaticus at nominal 1 kHz | Reader uses nine columns including time and drops time before the model | Identical eight calibrated channels and order across wrappers. Existing guarded extraction selects one 500-sample frame every 500 ms. |
| Timing | Native joystick targets nominally 20 Hz. Prediction submission covers provided timestamps. Organizers describe a 30 s scored segment with 10 s of surrounding physiology on each side. | 50-sample stride. With a 2,048-sample test window, first rows are 7,953–10,000 (zero-based after header) by arithmetic in the reader, consistent with nominal trailing context **if** input clocks align as described. Exact CSV timestamp join and run-specific alignment unverified. | Latest available physiology at or before each 1 ms frame tick, 60 s warm-up, nominal five-second stimulus guard, primary 2 Hz recognition cutoffs. No claims of native official timestamp coverage or verified playback. |
| Preparation | Shared release packaging. Exact release transforms and missing-data behavior beyond documentation remain unverified. | CSV default fills empty numeric fields with zero. Pairs windows and labels positionally; the released reader shows no fitted standardization. Historical scripts use 2,000 or 2,048 samples across variants. | Reuse existing author coefficients and fit-only endpoint scale. Reject unsupported frames and unobserved, over-age current labels. No future target availability requirement. |
| Label units | VSL and CASE paper describe interface scale 0.5–9.5. Official source files were not opened to cross-check the released values. | Optimizes MSE directly on loaded VA. No inverse normalization in inspected output path. Test export uses supplied timestamp. | Internally raw joystick units divided by 26,225; report raw units and a separately named CASE interface scale via the author mapping. Affine unit conversion cannot fix protocol differences. |
| Model, optimization and selection | Organizers permit architecture, signals and context choices within the data contract. | TensorFlow multiscale temporal stages, learned convolutions and attention, Gaussian random feature variants, joint VA regression; source contains Adam and AdamW choices. Base config and three scripts differ from each other. Main saves last weights; exact release artifact producing paper values remains unverified. | B1/B2/B3/QSAL with common waveform encoders, cutoff, recognition-only loss and participant-macro inner selection. H0. |
| Outcomes | README describes RMSE averaged across folds, with VA kept separate before overall aggregation. Exact within-fold weighting, scorer fingerprint, NaN and missing-file handling not established from checked source. | Preprint Table I Across Subjects reports **arousal RMSE 1.336 (SD 0.2276)** and **valence RMSE 1.345 (SD 0.0576)**. Overall 1.45 is across scenarios and dimensions. Run not replicated. | Per-channel RMSE, MAE, CCC and participant-paired uncertainty at matched development keys. A separately implemented official scorer parity would still be needed for official comparability. |

[Competition instructions](https://github.com/Emognition/EPiC-2023-competition/blob/52831a56df3dfd0871339246389f2bd081b0af3d/README.md) · [2025 organizer synthesis](https://pmc.ncbi.nlm.nih.gov/articles/PMC12187420/) · [Original CASE dataset paper](https://doi.org/10.1038/s41597-019-0209-0) · [VSL reader](https://github.com/CPR3search/EPiC-2023-ACII/blob/59d899372c8d82afe1bdaa961eb30badfc6f8bb1/core/dataset.py) · [VSL runner](https://github.com/CPR3search/EPiC-2023-ACII/blob/59d899372c8d82afe1bdaa961eb30badfc6f8bb1/main.py) · [VSL preprint Table I](https://arxiv.org/pdf/2305.00769)

## Publication identity and competing results

The competition preprint is *Multi-scale Transformer-based Network for Emotion Recognition from Multi Physiological Signals* by Tu Vu, Van Thong Huynh and Soo-Hyung Kim, 2023, arXiv:2305.00769. The team repository links the related published ACPR chapter *Multiscale Transformer-Based for Multimodal Affective States Estimation from Physiological Signals*, Ngoc Tu Vu, Van Thong Huynh, Hyung-Jeong Yang and Soo-Hyung Kim, 2023, pp. 113–122, DOI 10.1007/978-3-031-47665-5_10. The accessible Springer abstract reports 1.45. Exact Scenario 2 values here are attributed to the public preprint, rather than to an unseen chapter table. [Preprint](https://arxiv.org/abs/2305.00769) · [Published chapter](https://doi.org/10.1007/978-3-031-47665-5_10)

The organizer synthesis used an absolute-error mixed-effects comparison rather than the challenge’s advertised RMSE ranking. Seven of twelve teams beat the training mean in across-subject validation by that analysis. The separate *Multimodal Temporal Modeling of Emotion using Physiological Signals* paper reports an across-subject single-fold experiment, which does not provide a five-fold comparator. These observations do not yield a protocol-matched ranking against our causal benchmark. [Organizer results](https://pmc.ncbi.nlm.nih.gov/articles/PMC12187420/#sec3) · [Single-fold competing report](https://d197for5662m48.cloudfront.net/documents/publicationstatus/170591/preprint_pdf/e3469a1f0ac3fdcd38f7ae27027a8cab.pdf)

## Gaps and troubleshooting

- The GitHub clones and pinned source reads succeeded. The GitHub HTML release page showed an asset-loader error; the REST release metadata and HTTP range method succeeded.
- Web access to the OSF page and API failed. An HPC request to the top-level OSF storage API returned HTTP 200 with an empty listing. This does not prove the project lacks nested components or an official scorer. A future scorer audit should locate the specific code or supplement, pin its revision and test it using synthetic or authorized metadata-only fixtures.
- Springer returned a subscription preview. The author preprint and team code were available and examined independently.
- No dependency installation, VSL inference, metric reproduction, scorer parity test, official participant payload access or external artifact authentication beyond the sources listed was performed.

## 12 December 2026 official protocol amendment

The user released participants 26–30 for official Scenario 2 recognition and reproducible preparation only. The text above records the earlier restriction and historical state. [Scope and implications](CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md)
