# Dataset-selection evidence for V3.10

## Main-text decision table

| Dataset or protocol | Documented thesis role | Representation | Scientific reason for its role |
|---|---|---|---|
| RECOLA | Original primary plan. Thesis acquisition unavailable by researcher report. | Participant audio, face, ECG and EDA. Observer VA. | The planned design paired expressive and physiological streams under continuous labels. |
| SEWA | Original external recognition plan. Thesis acquisition unavailable by researcher report. | Participant audiovisual reactions and dyadic interaction. Continuous VA and liking. | The planned evaluation targeted recognition across populations and recording settings. |
| CASE | Executed physiological recognition and forecasting. | Eight streams sampled at 1 kHz. Joystick VA logged at 20 Hz. Guarded decisions at 2 Hz. | Continuous participant-reported targets support same-key recognition, future level and displacement evaluation. |
| OMG-Emotion | Executed separate expressive recognition and forecasting. | Audio, video and cached text. VA is rated at utterance level. | Complements CASE with expressive inputs and source-held evaluation. PCHIP is a separate reconstructed-target sensitivity analysis. |
| EPiC Scenario 2 | Executed official external recognition protocol on CASE. | Official organizer keys and file-macro RMSE. | Benchmark replication uses CASE participants and a distinct information and scoring contract. |

The researcher reports supervisor approval of the CASE/OMG substitution. A signed approval, historical weighting scheme and original access-request correspondence were unavailable.

## Appendix evidence matrix

The [editable appendix CSV](../thesis_visualization_v391/DATASET_SELECTION_EVIDENCE_MATRIX.csv) separates documentary history from a retrospective task-fit assessment. Unknown rates, release rights and exact split contracts remain explicit. Dataset availability describes the identified release and project records. EPiC is a protocol row and contributes zero additional independent datasets.

| Entry | History | Target timing and compatibility | Scope and modality caveat | Evidence |
|---|---|---|---|---|
| RECOLA | Original planned primary | Continuous observer VA. 40 ms reference grids in reported use. | 46 participants in dyads, first five minutes annotated. Audiovisual and physiology coverage differ. | [Dataset team](https://recola.human-ist.ch/) · [EULA](https://recola.human-ist.ch/data/eula_recola_database.pdf) |
| SEWA | Original planned external recognition | Continuous VA and liking. Exact release rate unknown here. | 398 people in 199 sessions. Participant audiovisual, with viewed adverts as stimuli. | [Original descriptor](https://jeankossaifi.com/static/pdfs/sewa.pdf) |
| CASE | Executed dataset | Joystick 50 ms logging, author VA [0.5, 9.5], normalized guarded target convention separately documented. | 30-person released corpus. Eight DAQ sensor channels. The viewed films are stimuli. | [Descriptor](https://www.nature.com/articles/s41597-019-0209-0) · [CC0 data record](https://springernature.figshare.com/articles/dataset/CASE_Dataset-full/8869157) |
| OMG-Emotion | Executed dataset | Utterance VA. V [−1,1], A [0,1]. No fixed native sampling rate. | Publication describes 567 source videos averaging about a minute. Executed local subset and availability differ. | [Original challenge paper](https://www2.informatik.uni-hamburg.de/wtm/publications/2018/BCLSSW18/Barros_OMG.pdf) |
| MuSe-Stress / Ulm-TSST | Later feasibility and synthetic work | Continuous external VA in stress task. Exact local rate and coverage unknown. | Participant multimodal stress study. Real acquisition not established for this project. | [Challenge overview](https://oulurepo.oulu.fi/handle/10024/32742) |
| K-EmoCon | Retrospective | VA every five seconds. Sparse for 2 Hz forecasting. | 32 people in 16 approximately ten-minute debates. Wearable and audiovisual. Group by pair. | [Descriptor](https://www.nature.com/articles/s41597-020-00630-y) |
| COGNIMUSE | Retrospective | Perceived and induced movie affect streams. | Seven film excerpts in emotion subset. Audiovisual and subtitles are stimulus features. Group by film. | [Dataset project](https://charis.pelades.com/cognimuse) |
| EmoWork | Retrospective | Self-report affect and workload. Continuous VA compatibility unverified. | Worker role-play physiology and behavior. Obfuscated audiovisual features and controlled access. | [Descriptor](https://www.nature.com/articles/s41597-025-06531-2) |
| AffectiveROAD | Retrospective | Continuous stress rather than paired VA. | Driver physiology. Group by driver if benchmarking. | [MIT catalog](https://www.media.mit.edu/groups/affective-computing/data/) |
| Aff-Wild2 | Retrospective | Frame-level VA benchmark, [−1,1]. | In-the-wild audiovisual. Release sizes vary. Group by source and verify identities. | [Dataset versions](https://sites.google.com/view/dimitrioskollias/databases) |
| DEAP | Retrospective | Post-clip VA, 1–9. Trial recognition compatible. | 32 people, 40 one-minute music stimuli per participant. EEG and peripheral streams, frontal video subset. | [DEAP archive](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) |
| MAHNOB-HCI | Retrospective | Post-clip VA, 1–9. Trial recognition compatible. | 27 participants in the cited emotion subset, 20 clips. Physiology, face and gaze. | [Database paper](https://doi.org/10.1109/T-AFFC.2011.25) |
| PPB-Emo | Retrospective | Self-report affect ratings including VA/D, 1–9. | 40 drivers and 240 retained trials around 135 s each. Driver and stimulus-road video are distinct. | [Descriptor](https://www.nature.com/articles/s41597-022-01557-2) |
| SEMAINE | Retrospective | Continuous external affect ratings. Exact local rate and scale unknown. | Audiovisual agent interactions with participant grouping. | [Database paper](https://doi.org/10.1109/T-AFFC.2011.20) |
| CMU-MOSEI | Retrospective | Segment sentiment and emotion intensities. No native continuous VA pair in cited task. | Audiovisual text segments. Group by original video or speaker when identified. | [Original publication](https://aclanthology.org/P18-1208/) |
| EPiC Scenario 2 | Official benchmark on CASE | Recognition protocol with file-macro RMSE. | Uses the CASE corpus with official folds and organizer rules. | [Organizer archive](https://github.com/Emognition/EPiC-2023-competition) |

The old heatmap remains an archived task-fit illustration. For manuscript insertion use this decision table and appendix matrix, which explicitly distinguish EPiC from datasets and display evidence for each role. The historical corpus inventory and bibliographic record remain available. [V3.9 historical screening](../thesis_visualization_v39/CANDIDATE_DATASETS.md)

## Pending original selection notes template

| Candidate | Date first studied | Original note or correspondence | Criterion or measured availability | Historical decision | Evidence location |
|---|---|---|---|---|---|
| To be supplied by student | Unknown | Pending | Unknown | Unknown | Pending |

This file carries forward the prior 15 candidate datasets and one CASE benchmark protocol. No historical ranking or weights have been reconstructed. The links to the previous V3.9.1 editable decision files are in the handoff.
