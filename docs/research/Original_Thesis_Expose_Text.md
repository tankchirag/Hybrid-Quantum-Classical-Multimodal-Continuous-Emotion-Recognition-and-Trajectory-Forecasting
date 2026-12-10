# Original thesis exposé

Text extracted from the [tracked original PDF](../../thesis_expose_detailed.pdf). The PDF is the source for layout and any extraction ambiguities.

## Page 1

Exposé
in the Master of Science in AI Engineering of Autonomous Systems
Faculty of Computer Science
Thesis Title
Hybrid Quantum–Classical Multimodal Continuous Emotion
Recognition and Trajectory Forecasting
First and Last Name:Tank Chirag Girishbhai
Student ID: 00147844
First Supervisor: Prof.Dr. Ignacio Alvarez
Second Supervisor: Vanchha Chandrayan
Submission Date: 31.10.2026

## Page 2

I
Contents
1 Introduction and Motivation 1
2 Problem Statement and Research Questions 2
3 Objectives 3
4 Related Work 4
4.1 Cluster 1 — Multimodal Emotion Recognition & Continuous VA Modeling . . . . 4
4.2 Cluster 2 — Temporal Modeling & Quantum Machine Learning . . . . . . . . . . 4
4.3 Cluster 3 — Gaps & Open Challenges . . . . . . . . . . . . . . . . . . . . . . . . 5
5 Methodology 5
5.1 Use Case Definition . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5
5.2 Independent Variables . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6
5.3 Dependent Variables . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7
5.4 Procedure / Research Steps . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7
5.5 Validity Considerations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 10
6 Expected Contributions and Results 11
7 Baseline B1: Classical Self-Attention Fusion + Transformer Encoder–Decoder 12
7.0.1 Baseline B2: Unified Transformer without Explicit Fusion . . . . . . . . . 16
8 End-to-End Architecture Pipeline 21
8.1 Quantum Self-Attention Layer (QSAL) . . . . . . . . . . . . . . . . . . . . . . . . 24
9 Work Plan and Schedule VI
Bibliography VII
Chirag Tank Exposé

## Page 3

1
1 Introduction and Motivation
Affective computing has become increasingly important as modern human–machine systems
move toward more adaptive, personalised, and anticipatory interaction. Automotive OEMs and
HMI systems increasingly require predictive affective models for safety-critical scenarios such
as driver state monitoring, where systems must not only recognise a user’s current emotional
state but also anticipate how it may evolve over time. Collaborative robotics and intelligent
user interfaces similarly demand such anticipatory capabilities. Continuous valence–arousal (VA)
modelling provides a richer and more dynamic representation of emotion than discrete categories,
enabling systems to capture subtle fluctuations in affective behaviour [12]. At the same time,
the availability of multimodal data—including audio, video, and physiological signals such as
ECG and EDA—has significantly advanced the robustness and contextual awareness of emotion
recognition systems [8, 10].
Despite these developments, two major challenges remain. First, multimodal fusion is still domi-
natedbyclassicalmechanismssuchasconcatenation, MLPs, orclassicalattention, whichstruggle
to capture nonlinear cross-modal dependencies and subtle affective cues [12]. Second, emotion
trajectory forecasting remains largely unexplored: existing work focuses primarily on perception
rather than prediction, and the only explicit benchmark, Hi-EF, operates on discrete emotion
intensities rather than continuous multimodal VA trajectories [9]. As a result, no established
architecture jointly addresses multimodal fusion, continuous VA recognition, and multi-step fore-
casting.
Recent advances in quantum machine learning (QML) offer a promising direction. Quantum
circuits can model high-dimensional interactions and entanglement patterns that are difficult
to approximate classically, and early studies demonstrate benefits for representation learning
[2] and time-series forecasting [3, 1]. However, quantum models alone lack temporal modelling
capabilities and remain constrained by hardware limitations. This creates a timely opportunity
forhybridquantum–classical architectures that combine quantum-enhanced fusion with classical
sequence models such as Transformers.
This thesis investigates such a hybrid approach. Specifically, it explores whether a Quantum
Self-Attention Layer (QSAL)—implemented as a small variational quantum circuit acting as a
quantum-inspired structural prior—can improve multimodal fusion across audio, video, ECG,
and EDA signals, and whether integrating QSAL with a classical Transformer encoder–decoder
can enhance both continuous VA recognition and multi-step VA trajectory forecasting. The
RECOLA dataset [10] provides a suitable testbed, offering synchronised audiovisual and physi-
ological signals with continuous VA annotations.
The scope of the thesis is limited to perception and short-horizon prediction; it does not ad-
dress downstream control, real-time deployment, or quantum hardware execution. The fo-
cus is on architectural design, empirical evaluation, and understanding the potential role of a
quantum-inspired structural prior for multimodal fusion within a practical hybrid framework.
The remainder of this exposé is organised as follows. Section 2 formulates the problem and
presents the research questions. Section 3 outlines the objectives of the thesis. Section 4 reviews
related work in multimodal affective computing, temporal modelling, and quantum machine
learning. Section 5 describes the methodology, including dataset preparation, model design,
baselines, and evaluation procedures. Section 6 summarises the expected contributions and
anticipated findings. Section 7 presents the work plan and schedule for completing the project.
Chirag Tank Exposé

## Page 4

2
2 Problem Statement and Research Questions
Problem Statement
Human emotion is continuous, multimodal, and dynamically evolving, yet most affective com-
puting systems focus solely on perception—estimating the current emotional state [12]. The pre-
diction component of the perception–prediction–control pipeline remains largely underexplored:
only a few recent works attempt emotion trajectory forecasting [9], and none operate in the mul-
timodal continuous valence–arousal (VA) setting with audio, video, ECG, and EDA. Existing
multimodal emotion recognition methods struggle to capture nonlinear cross-modal dependen-
cies, subtle mixed emotions, and long-range temporal dynamics, especially when heterogeneous
modalities must be fused coherently. Classical fusion mechanisms are limited in modeling these
interactions [11], while pure quantum models remain impractical due to hardware constraints
and lack of temporal modeling capability. This creates a clear research gap: how to design a
hybrid quantum–classical architecture that improves multimodal fusion and enables continuous
emotion trajectory forecasting.
Why Existing Solutions Are Insufficient
Current multimodal affective models either rely on classical fusion—which cannot fully capture
nonlinear cross-modal relationships and often focuses only on recognition at timet—or on quan-
tum models that lack temporal forecasting capability and remain restricted to simulators. No
existing work combines quantum self-attention with classical temporal modeling to jointly ad-
dress continuous VA recognition and multi-step trajectory forecasting on a multimodal dataset
such as RECOLA. As a result, the potential benefits of quantum fusion for continuous emotion
trajectories remain untested.
Research Questions
To address this gap, the thesis investigates the following research questions:
RQ1 (Quantum Fusion).Doesquantumself-attentionoveraudio,video,ECG,andEDAmodal-
ity tokens improve multimodal fusion compared to classical fusion mechanisms?
RQ2 (Recognition Performance).Does a quantum-inspired fusion mechanism lead to better
continuous valence–arousal recognition at time t compared to classical baselines under
capacity-matched conditions?
RQ3 (Forecasting Performance).Does combining quantum fusion with a classical Transformer
encoder–decoder improve multi-step valence–arousal trajectory forecasting compared to
purely classical temporal models?
Hypotheses
Based on prior work in quantum representation learning and quantum time-series forecasting,
the following hypotheses are formulated:
Chirag Tank Exposé

## Page 5

3
•H1 (Fusion Quality):Quantum self-attention produces richer cross-modal representa-
tions than classical fusion, leading to improved multimodal fusion quality.
•H2 (Recognition):The hybrid quantum–classical model achieves higher concordance
correlation coefficient (CCC) for continuous VA recognition than classical baselines.
•H3 (Forecasting):The quantum-inspired structural prior may influence temporal mod-
eling and improve short-term forecasting performance compared to classical fusion mecha-
nisms.
3 Objectives
Primary Objective
Design, implement, and evaluate ahybrid quantum–classical architecturethat improves
multimodal fusion for continuous valence–arousal (VA) modeling and multi-step trajectory fore-
casting on the RECOLA dataset, and assess its generalisation through external validation on
SEWA.
Secondary Objectives
•Developa Quantum Self-Attention Layer (QSAL), implemented as a small variational
quantum circuit acting as aquantum-inspired structural prior, to model nonlinear cross-
modal interactions across audio, video, ECG, and EDA modality tokens (RQ1).
•Integratethe QSAL fusion layer with a classical Transformer encoder–decoder to capture
long-range temporal dependencies required for continuous VA recognition and multi-step
forecasting (RQ2–RQ3).
•Implementthree capacity-matched comparative baselines to isolate the contribution of
the quantum-inspired fusion mechanism:
–Classical self-attention fusion + Transformer (Baseline B1),
–Single unified Transformer (Baseline B2),
–Multimodal entangled PQC baseline (Baseline B3).
•Evaluateall models on continuous VA recognition and forecasting using CCC, RMSE,
Pearson correlation, and multi-step degradation curves, ensuring fair and controlled com-
parisons under matched parameter budgets (RQ1–RQ3).
•Validatecross-datasetgeneralisationbyevaluatingthebestclassicalbaselineandQSALon
theSEWAdatasetforrecognition-onlyexperiments,addressingthelimitedsizeofRECOLA
and assessing whether the quantum-inspired structural prior generalises beyond a single
dataset (RQ1–RQ2).
Chirag Tank Exposé

## Page 6

4
4 Related Work
Search Strategy
The literature review surveyed IEEE Xplore, ACM Digital Library, SpringerLink, Elsevier, and
arXiv over the past decade. Search terms includedmultimodal emotion recognition,continuous
valence–arousal,affective computing,emotion forecasting,quantum machine learning,variational
quantum circuits, andhybrid quantum–classical time-series forecasting. From approximately 120
screened papers, 21 core works were analysed in depth.
4.1 Cluster 1 — Multimodal Emotion Recognition & Continuous VA
Modeling
Multimodal affective computing increasingly relies on continuous valence–arousal (VA) trajec-
tories, as they capture subtle and evolving affective states more effectively than discrete labels
[12, 8, 10]. Systems combining audio, video, ECG, and EDA consistently outperform unimodal
models [8]. Transformer-based temporal encoders further improve long-range emotional depen-
dency modeling [11]. In applied settings, EmoTake demonstrates the value of multimodal be-
havioral cues for predicting driver readiness and reaction time [5].
Despite progress, two limitations remain directly relevant to this thesis. First, fusion mechanisms
are predominantly classical and shallow, relying on concatenation, MLPs, or classical attention
[12, 10]. These approaches struggle to capture nonlinear cross-modal interactions, motivating the
investigation of quantum self-attention for improved fusion (RQ1, RQ2). Second, continuous VA
forecasting is nearly absent; the only explicit benchmark, Hi-EF, uses TV-series interactions and
discrete emotion intensities rather than multimodal physiological VA trajectories [9]. Thus, the
forecasting problem remains largely unexplored in multimodal continuous VA settings (RQ3).
4.2 Cluster 2 — Temporal Modeling & Quantum Machine Learning
A. Temporal Modeling for Affective Dynamics
Temporal models such as LSTMs and Transformers are widely used for sequential affective data
[11]. Transformer-basedarchitecturescapturelong-rangedependenciesandcross-modaltemporal
interactions more effectively than recurrent baselines. However, they do not inherently solve the
multimodal fusion bottleneck and rarely address multi-step VA forecasting. This motivates
combining quantum fusion with a classical Transformer encoder–decoder to evaluate whether
temporal modeling benefits from quantum-enhanced representations (RQ3).
B. Quantum Machine Learning for Representation Learning & Forecasting
Quantum machine learning (QML) has shown promise for modeling nonlinear, high-dimensional
relationships. PQC-based speech emotion recognition demonstrates richer emotional feature
extraction than classical CNNs [2]. Hybrid quantum–classical forecasting models have been
proposed for multivariate time-series [3]. The Quantum Temporal Fusion Transformer inte-
grates variational quantum circuits into gating and attention [1]. QuLTSF demonstrates hybrid
Chirag Tank Exposé

## Page 7

5
QML advantages for long-term forecasting [4]. QGCN-LSTM introduces quantum graph con-
volutions and quantum LSTM gates for spatiotemporal prediction [6]. Prior work has explored
quantum-inspired attention mechanisms for dependency modeling, showing that parametrized
quantum circuits can introduce alternative structural priors for sequence processing [7].
However, theseQMLworksoperateonsingle-modalitydata, donotaddresscontinuousVArecog-
nition or forecasting, and lack multimodal fusion mechanisms. This motivates the development
of a quantum self-attention fusion layer (QSAL) and its integration with a classical Transformer
backbone to evaluate potential benefits for multimodal VA modeling (RQ1–RQ3).
4.3 Cluster 3 — Gaps & Open Challenges
Three central gaps emerge:
1.No multimodal continuous VA forecasting.No existing architecture forecasts con-
tinuous VA trajectories using multimodal audiovisual and physiological signals. Hi-EF is
discrete and non-physiological [9]. This gap motivates RQ3.
2.Fusion remains the bottleneck.Classical fusion mechanisms struggle with nonlinear
cross-modal interactions and modality-specific noise [12, 10]. This motivates evaluating
quantum self-attention for fusion (RQ1, RQ2).
3.Quantum models lack multimodal affective forecasting.Existing QML works focus
on single-modality data and do not integrate quantum components with classical temporal
modeling [2, 3, 1, 4, 6]. This motivates the hybrid quantum–classical architecture proposed
in this thesis (RQ1–RQ3).
These gaps directly motivate the research questions on quantum-enhanced multimodal fusion
(RQ1–RQ2) and hybrid temporal forecasting (RQ3).
5 Methodology
This thesis follows a quantitative, model-building and empirical evaluation design. The goal is to
develop and assess a hybrid quantum–classical architecture for multimodal continuous valence–
arousal (VA) recognition and multi-step VA trajectory forecasting. All methodological choices
are explicitly linked to the research questions (RQ1–RQ3).
5.1 Use Case Definition
Application domain.The study is situated in multimodal affective computing, focusing on
continuous VA recognition and forecasting from audio, video, ECG, and EDA signals. Such
capabilities are relevant for anticipatory human–machine interaction, driver monitoring, and
adaptive interfaces. The thesis concentrates on perception and short-horizon prediction, not on
downstream control or real-time deployment.
Dataset.Experiments are conducted on the RECOLA dataset [10], which provides synchro-
nised audio, video, physiological signals (ECG, EDA), and continuous VA annotations at 25 Hz.
RECOLA is suitable for answering RQ1–RQ3 because it contains all modalities required for
Chirag Tank Exposé

## Page 8

6
multimodal fusion, offers continuous VA trajectories for both recognition and forecasting, and is
widely used in affective computing, enabling comparability with prior work.
External validation dataset (SEWA).To address the limited size of RECOLA and improve
external validity, the SEWA dataset will be used for recognition-only experiments. SEWA pro-
videsaudiovisualandphysiologicalsignalswithcontinuousvalence–arousalannotations, enabling
cross-dataset evaluation of the proposed fusion mechanisms. SEWA does not support forecast-
ing; therefore, it is used exclusively for recognition experiments. SEWA supports RQ1–RQ2 by
enabling recognition-only evaluation of fusion mechanisms, but does not support RQ3 because
forecasting labels are not available.
Constraints.Physiological signals require filtering; VA annotations require smoothing and
delay compensation; the moderate dataset size motivates efficient architectures and careful vali-
dation.
5.2 Independent Variables
The following independent variables (design parameters) are manipulated to address RQ1–
RQ3:
V1: Fusion mechanism (RQ1, RQ2, RQ3).
•Classical self-attention fusion over modality tokens,
•Quantum Self-Attention Layer (QSAL),
•Entangled PQC fusion baseline (4-qubit multimodal circuit).
V2: Temporal architecture (RQ3).
•Transformer encoder–decoder (used in the hybrid model and classical fusion baseline),
•Unified Transformer (single large Transformer without an explicit fusion block),
•Small temporal model for the PQC baseline (capacity-matched).
V3: Forecasting horizon (RQ3).
•Short (0.5–1 s),
•Medium (2–4 s),
•Long (5–6 s, if supported by data and stability).
V4: Quantum circuit configuration (RQ1, RQ3).
•Number of qubits: 4 (shared across QSAL and PQC baseline),
•Circuit depth: 2–3 layers,
•Entanglement pattern: ring or full,
•Angle encoding with 1–2 parameters per qubit.
V5: Capacity matching (Problem 2).
•All models (B1, B2, B3, QSAL) are matched by total trainable parameter count,
•FLOPs per forward pass are reported for transparency,
Chirag Tank Exposé

## Page 9

7
•Ensures performance differences arise from fusion mechanisms, not model size.
5.3 Dependent Variables
D1: Continuous VA recognition performance (RQ2).
•Concordance Correlation Coefficient (CCC),
•RMSE,
•Pearson correlation.
D2: Multi-step VA forecasting performance (RQ3).
•CCC and RMSE at each prediction horizon,
•Degradation curves (CCC vs. horizon length).
D3: Model efficiency (RQ1, RQ3).
•Number of trainable parameters,
•Training time per epoch,
•Inference latency,
•PQC simulation cost.
5.4 Procedure / Research Steps
The study follows a structured pipeline comprising data preparation, baseline implementation,
hybrid model design, training, and evaluation.
Step 1: Data Preparation
1. Perform a subject-independent train/validation/test split to avoid identity leakage and
ensure fair generalisation.
2. Extract modality-specific features for the RECOLA dataset:
•Audio:resampling, loudness normalisation, and feature extraction using wav2vec2-
base (frozen or lightly fine-tuned), producing embeddingsA∈RT×768, followed by a
linear projection768→128.
•Video:frame extraction, face detection and alignment, 112×112 crops, and feature
extraction using ResNet18 pretrained on AffectNet, producingV∈RT×512, followed
by a projection512→128.
•ECG:band-pass filtering, normalisation, and a lightweight 1D CNN encoder, pro-
ducingE∈RT×128.
•EDA:smoothing, normalisation, and the same 1D CNN architecture as ECG, pro-
ducingD∈RT×128.
Chirag Tank Exposé

## Page 10

8
•VA history:smoothed and delay-compensated continuous valence–arousal annota-
tions, formingV A t−T+1:t ∈RT×2.
3. Construct sliding windows of lengthTfor history and horizonSfor forecasting:
•Recognition target:V A(t),
•Forecasting target:V A(t+ 1, . . . , t+S).
4.Prepare SEWA for external validation (recognition only).
•Extractaudioandvideofeatures using the same wav2vec2 and ResNet18 encoders
to ensure cross-dataset consistency.
•Construct recognition-only samples with targetV A(t)using SEWA’s continuous va-
lence–arousal annotations.
Step 2: Baseline Implementations
Baseline B1: Classical Self-Attention Fusion + Transformer.Modality-specific encoders
extract frame-level embeddings from audio, video, ECG, and EDA. Each embedding is projected
to 64 dimensions and treated as a modality token. A classical self-attention fusion layer operates
over these four tokens to produce a fused 256-dimensional representation (4×64). The fused
sequence is processed by a Transformer encoder–decoder (model dimension 256) for continuous
VA recognition at timetand short-horizon forecasting fort+ 1. . . t+H. This baseline isolates
the effect of replacing classical attention with quantum-inspired self-attention (RQ1–RQ3).
Baseline B2: Unified Transformer without Explicit Fusion.All modality-specific en-
coders produce 128-dimensional frame-level embeddings, which are projected to 64 dimensions
and concatenated into a single 256-dimensional multimodal vector per time step. This yields a
sequence of frame tokens (one token per frame), with no modality-specific tokens and no explicit
fusion mechanism. A classical Transformer encoder–decoder (model dimension 256) processes
this sequence to jointly perform continuous VA recognition and multi-step forecasting. This
baseline evaluates whether model capacity alone can implicitly learn cross-modal interactions
(RQ1–RQ3).
Baseline B3: Multimodal Entangled PQC Fusion.Modality-specific embeddings are
compressed into a shared low-dimensional representation and encoded into a 4-qubit entan-
gled parameterised quantum circuit (PQC). The PQC applies structured entanglement to model
nonlinear cross-modal dependencies, and its measurement outputs form the fused representa-
tion. A small temporal model (capacity-matched for fairness) performs recognition and fore-
casting. This baseline evaluates whether pure quantum entanglement—without classical atten-
tion—provides meaningful multimodal fusion benefits, and contrasts entangled PQC fusion with
hybrid quantum–classical attention (RQ1, RQ3).
Model Fusion Type Purpose
B1 Classical self-attention Classical fusion baseline
B2 No explicit fusion Capacity-only baseline
B3 PQC entanglement Quantum-only fusion baseline
QSAL (Proposed) Quantum self-attention Hybrid quantum–classical fusion
Table 1: Summary of baseline models and their scientific purpose.
Chirag Tank Exposé

## Page 11

9
Step 3: Proposed Hybrid Model
1. Modality tokenisation.Temporal pooling over the history window produces one 128-D
summary per modality, which is projected to 64 dimensions:
atok, vtok, etok, dtok∈R64,
stacked into
Xtokens∈R4×64.
2. Quantum Self-Attention Layer (QSAL).Each modality token is linearly compressed
to 4 dimensions and encoded into a 4-qubit register via angle embedding. Three parameterised
quantum circuitsU q(θq), Uk(θk), Uv(θv)(depth 2–3, shared across modalities) produce quantum
query, key, and value vectors. A Gaussian kernel computes attention weights:
αc,c′= exp(−(q c−kc′)2).
Aggregated quantum values are projected back to 64 dimensions and refined using residual
connections, layer normalisation, and a feed-forward network, yielding:
Xquant
tokens∈R4×64.
3. Frame-level fusion (4×64 = 256).Frame-level features from each modality are projected
from 128 to 64 dimensions and concatenated per frame:
z(256)
t= [a64
t;v64
t;e64
t;d64
t]∈R256.
4. Injection of VA history and 258→256 projection.Past valence and arousal values are
concatenated per frame:
zfull
t= [z(256)
t;val t;aro t]∈R258,
and projected to the fixed Transformer dimension:
˜zt=W VAproj zfull
t∈R256.
5. Temporal modelling.A Transformer encoder–decoder (model dimension 256) models
emotional dynamics and forecasts future VA. The decoder receives positional embeddings for
future steps and attends to encoder outputs. The prediction head outputs:
ˆY∈RS×2,
corresponding to future valence and arousal.
6. Outputs.The model jointly predicts:
Chirag Tank Exposé

## Page 12

10
V A(t)(recognition), V A(t+ 1. . . t+S)(forecasting).
Step 4: Training Protocol
All models (baselines and proposed) are trained under comparable conditions:
•Same optimiser, learning rate schedule, batch size, and regularisation settings,
•Matched parameter budgets for capacity-controlled evaluation,
•Early stopping based on validation CCC,
•3–5 random seeds to assess robustness,
•PQC components simulated on GPU/CPU backends with fixed precision settings.
Step 5: Evaluation and Analysis
Quantitative evaluation (RQ1–RQ3).Models are compared on D1–D2 metrics for both
recognition and forecasting across different horizons. Degradation curves (CCC vs. horizon
length) are plotted, and paired statistical tests are applied where appropriate.
Qualitative analysis.Predicted and ground-truth VA trajectories are visualised for repre-
sentative sequences. Classical and quantum attention patterns are inspected to gain insight
into modality contributions and temporal dynamics, and to qualitatively assess the effect of the
quantum-inspired fusion mechanism.
Step 6: External Validation Dataset (SEWA)
To address the limited size of RECOLA and improve external validity, the SEWA dataset is used
for recognition-only experiments. SEWA provides audiovisual signals with continuous valence–
arousalannotations,enablingcross-datasetevaluationoftheproposedfusionmechanisms. SEWA
does not support forecasting and is therefore used exclusively for recognition experiments.
5.5 Validity Considerations
Internal validity.Consistent preprocessing, splits, and training protocols; controlled random
seeds; comparable capacity across models.
External validity.Cross-dataset evaluation on SEWA improves generalisation assessment be-
yond RECOLA.
Reliability.Document all hyperparameters; release code and configuration files; use determin-
istic PQC simulation where possible.
Ethical considerations.Use publicly available datasets with consent; avoid sensitive attribute
inference; no real-time deployment.
Chirag Tank Exposé

## Page 13

11
6 Expected Contributions and Results
This thesis is expected to contribute both scientifically and practically to the fields of multi-
modal affective computing and hybrid quantum–classical machine learning. The anticipated
contributions and findings are summarised below.
Scientific Contribution
The primary scientific contribution will be a validated hybrid quantum–classical architecture for
multimodal continuous valence–arousal (VA) recognition and multi-step VA trajectory forecast-
ing. Specifically, the work is expected to provide:
•a novelQuantum Self-Attention Layer (QSAL)for multimodal fusion, implemented
as a small variational quantum circuit acting as aquantum-inspired structural prioracross
audio, video, ECG, and EDA modalities (RQ1);
•a systematic comparison betweenclassical self-attention fusion,single unified Trans-
former, andentangledPQCfusionbaselines, isolatingthecontributionofthequantum-
inspired structural prior under capacity-matched conditions (RQ1–RQ3);
•an empirically tested framework forjoint VA recognition and forecastingusing the
RECOLA dataset [10];
•empirical evaluation of whether the quantum-inspired structural prior (QSAL) offers any
measurable benefit for multimodal VA modeling when compared to capacity-matched clas-
sical baselines (RQ1–RQ3);
•external validation on SEWAfor recognition-only experiments, addressing the limited
size of RECOLA and assessing whether QSAL generalises beyond a single dataset (RQ1–
RQ2).
•a fair and controlled comparison across all models through explicit capacity matching
(parameter count and FLOPs), ensuring that architectural differences rather than model
size drive performance outcomes.
Together, these contributions aim to advance understanding of how quantum circuits can serve
as structural priors for multimodal fusion and temporal modeling in affective computing.
Practical / Applied Contribution
The thesis will deliver:
•a working prototype implementation of the proposed hybrid architecture (QSAL + Trans-
former encoder–decoder);
•reproducible training and evaluation pipelines for multimodal VA recognition and forecast-
ing on RECOLA, and recognition-only evaluation on SEWA;
•design recommendations for integrating quantum layers into multimodal systems, including
guidelines on qubit count, circuit depth, and tokenisation strategies.
These outputs may support future development of anticipatory human–machine interaction sys-
tems that require robust affective state estimation.
Chirag Tank Exposé

## Page 14

12
Expected Findings
Based on prior work in quantum representation learning [2] and quantum time-series forecasting
[3, 1, 4], it is hypothesised that:
•the proposed QSAL fusion mechanism may outperform classical fusion in continuous VA
recognition (RQ1–RQ2);
•combining QSAL with a classical Transformer encoder–decoder may yield improved short-
horizon VA forecasting compared to classical baselines (RQ3);
•the quantum-inspired structural prior may yield different representation properties com-
pared to classical fusion for longer forecasting horizons, which will be evaluated empirically
without assuming quantum advantage (RQ3).
These expectations remain hypotheses and will be validated empirically.
Limitations
Several limitations are anticipated:
•the RECOLA dataset is moderate in size, which may constrain the performance of large
classical or quantum models;
•quantum circuit simulation is computationally expensive, limiting circuit depth and qubit
count;
•results may not generalise to other affective datasets without further validation, which
motivates the inclusion of SEWA for external evaluation;
•thethesisfocusesonperceptionandpredictiononly, notondownstreamcontrolorreal-time
deployment.
These limitations will be acknowledged when interpreting results and formulating conclusions.
7 Baseline B1: Classical Self-Attention Fusion + Transformer
Encoder–Decoder
Baseline B1 implements a fully classical multimodal fusion pipeline. It shares the same modal-
ity encoders (audio, video, ECG, EDA) and the same Transformer encoder–decoder temporal
backbone as QSAL. The only architectural difference is the fusion mechanism: B1 uses classical
self-attention over modality tokens, whereas QSAL replaces this with quantum self-attention.
Chirag Tank Exposé

## Page 15

13
1. High-Level Description
•Identical modality encoders as QSAL.
•Identical Transformer encoder–decoder (sameL enc,Ldec,dmodel,nheads).
•Only the fusion module differs:
B1: classical self-attention QSAL: quantum self-attention.
2. Temporal Granularity and Alignment
A common time grid withTaligned frames is defined (e.g. 40ms or 100ms). All modalities are
resampled/interpolated to this grid. At each time stept∈ {1, . . . , T}, one feature vector per
modality is available.
3. Modality-Specific Encoders
For batch sizeB, each encoder outputs a 128-dimensional embedding per frame:
Eaudio, Evideo, Eecg, Eeda∈RB×T×128.
These encoders are identical across QSAL and all baselines.
4. Projection to Fusion Dimension and Modality Tokens
Let the fusion dimension bed f= 64. For each modalitym:
Wm:R128→R64, Zm= Projm(Em)∈RB×T×64.
Stacking across modalities yields:
Z∈RB×T×4×64,
whereZ b,t,:,:∈R4×64are the four modality tokens at timet.
5. Classical Self-Attention Fusion (Per Time Step)
Fusion is performed at the frame level, producing one fused token per time step.
5.1 Reshape for AttentionFlatten batch and time:
Z′∈R(B·T)×4×64.
Chirag Tank Exposé

## Page 16

14
5.2 Multi-Head Self-Attention Over ModalitiesA multi-head self-attention layer with
sequence length4and model dimension64is applied:
U∈R(B·T)×4×64.
5.3 Pooling to a Single Fused TokenMean pooling over modalities:
fb,t=1
44X
m=1U(b,t),m,: ∈R64.
Reshape back to sequence form:
F∈RB×T×64.
6. Projection to Transformer Model Dimension
Letd model = 256. Apply:
Wfuse:R64→R256, H in= Projfuse(F)∈RB×T×256.
7. Transformer Encoder–Decoder (Shared with QSAL)
The temporal backbone is identical to QSAL and explicitly models VA history.
7.1 Encoder (VA History)The encoder processes the full fused sequence (or optionally the
lastKframes):
Hin∈RB×T×256.
After positional encoding,L encTransformer encoder layers yield:
Henc∈RB×T×256.
7.2 Decoder for ForecastingLet the forecast horizon beH(e.g. 1–2 seconds ahead). Create
Hlearned query tokens:
Qdec∈RB×H×256.
The decoder attends overH enc(optionally restricted to the lastKencoder frames):
Hdec∈RB×H×256.
Chirag Tank Exposé

## Page 17

15
8. Heads for Recognition and Forecasting
8.1 Recognition Head (Current VA)
ˆyrec
b,t= MLP rec
Henc
b,t,:
∈R2, ˆYrec∈RB×T×2.
8.2 Forecasting Head (Future VA)
ˆyfor
b,h= MLP for
Hdec
b,h,:
∈R2, ˆYfor∈RB×H×2.
9. Loss Functions
CCC loss is used for both tasks:
L=L CCC
ˆYrec, Yrec
+λL CCC
ˆYfor, Yfor
,
with
Yrec∈RB×T×2, Yfor∈RB×H×2.
10. Capacity Matching (Parameters and FLOPs)
To ensure a fair comparison between B1 and QSAL:
•Sharedcomponents:identicalmodalityencoders,identicalTransformerencoder–decoder,
identical recognition and forecasting heads.
•Fusioncapacitymatching:B1usesclassicalself-attentionover4tokens(dim64). QSAL
usesPQC-basedquantumself-attentionwithcomparableeffectivedimension. Internalsizes
(attention heads, PQC depth/width) are chosen such that:
|θB1| ≈ |θ QSAL|
and FLOPs differ by at most±5%.
Summary:All models share identical encoders, temporal modeling, and prediction heads. Only
the fusion mechanism differs. Capacity matching ensures that performance differences arise from
the fusion mechanism rather than model size.
Chirag Tank Exposé

## Page 18

16
7.0.1 Baseline B2: Unified Transformer without Explicit Fusion
Baseline B2 follows the same multimodal processing pipeline established for the other models in
this work. All modality-specific encoders are reused without modification: wav2vec2 for audio,
a ResNet18 backbone for video, lightweight 1D-CNNs for ECG and EDA, and the text encoder
when available. Each encoder produces a 128-dimensional frame-level representation, and these
embeddings form the common input space for all baselines. The temporal modelling stage is
also shared across models and consists of a Transformer encoder–decoder with a fixed model
dimension of 256, identical depth, number of heads, and feed-forward size. The continuous VA
recognition head and the multi-step forecasting head are likewise unchanged. VA history is
incorporated in the same manner as in the other baselines: at each time step, the 2-dimensional
valence–arousal history vector is concatenated with the fused frame token before entering the
temporal model, followed by an internal projection back to 256 dimensions.
The only component specific to Baseline B2 is the construction of the multimodal frame token.
In contrast to Baseline B1 and the quantum-based models, no modality tokens, modality embed-
dings, or explicit fusion mechanisms are used. Instead, each modality embedding is projected
from 128 to 64 dimensions through a dedicated linear layer. These projections are shared across
time but remain modality-specific. For a given time stept, the projected embeddings
A′
t, V′
t, E′
t, D′
t, T′
t∈R64
are concatenated to form a unified multimodal representation
Ft= [A′
t∥V′
t∥E′
t∥D′
t∥T′
t]∈R256,
with the concatenation configured to maintain a fixed dimensionality of 256 for the modality set
used in the experiment. This yields a sequence of frame tokens
F∈RB×T×256,
which matches the interface expected by the shared Transformer encoder–decoder.
At each time step, the frame tokenF tis concatenated with the corresponding VA history vector
Ht∈R2to obtain
Zt= [F t∥Ht]∈R258.
The sequenceZis then forwarded to the temporal model, which performs joint continuous VA
estimation and multi-step forecasting using the same heads and loss functions as the other base-
lines. No additional parameters, fusion layers, or quantum components are introduced beyond
the per-modality projection layers. Baseline B2 therefore isolates the effect of model capacity
alone, providing a capacity-matched control condition for evaluating the contribution of classical
fusion (Baseline B1), quantum-only fusion (Baseline B3), and hybrid quantum–classical fusion
(QSAL).
Chirag Tank Exposé

## Page 19

17
Four–Qubit Entangled PQC for Multimodal Fusion
The fusion module in Baseline B3 is implemented as a four–qubit parameterised quantum circuit
(PQC) designed to model nonlinear interactions between modalities through superposition, data
reuploading, and structured entanglement. The circuit architecture is fixed across datasets and
operates on four qubits, enabling a consistent fusion mechanism regardless of the number of
available modalities.
Data encoding.At each time stept, the fused classical representationZ(t)∈R64is mapped
to four rotation angles,
α(t) =W encZ(t) +b enc∈R4,
whereW enc∈R4×64andb enc∈R4. These angles serve as data–dependent parameters for the
quantum circuit.
Initialisation and first data injection.The circuit operates on qubitsq 0, . . . , q 3, initialised
in the state|0000⟩. The classical information is injected throughR yrotations,
|ψ(0)(t)⟩=3O
i=0Ry(αi(t))|0⟩ i,
which prepares a data–dependent superposition state.
Layer structure.The PQC uses a depth ofL= 3layers. Each layerL(ℓ)consists of three
components:
1.Data reuploading.The anglesα(t)are reintroduced at every layer to increase expressive
capacity,
|˜ψ(ℓ)(t)⟩=3O
i=0Ry(αi(t))|ψ(ℓ−1)(t)⟩.
2.Trainable single–qubit rotations.Each qubit undergoes a pair of trainable rotations,
|ˆψ(ℓ)(t)⟩=3O
i=0Rz(ϕ(ℓ)
i)Ry(θ(ℓ)
i)|˜ψ(ℓ)(t)⟩,
whereθ(ℓ)
iandϕ(ℓ)
iare learned parameters.
3.Ring entanglement.Cross–modal dependencies are modelled through a ring of CNOT
gates,
CNOT(q 0→q1),CNOT(q 1→q2),CNOT(q 2→q3),CNOT(q 3→q0).
Chirag Tank Exposé

## Page 20

18
q0Ry(α0)Ry(α0)Ry(θ0,1)Rz(ϕ0,1) Ry(α0)Ry(θ0,2)Rz(ϕ0,2) Ry(α0)Ry(θ0,3)Rz(ϕ0,3)
q1Ry(α1)Ry(α1)Ry(θ1,1)Rz(ϕ1,1) Ry(α1)Ry(θ1,2)Rz(ϕ1,2) Ry(α1)Ry(θ1,3)Rz(ϕ1,3)
q2Ry(α2)Ry(α2)Ry(θ2,1)Rz(ϕ2,1) Ry(α2)Ry(θ2,2)Rz(ϕ2,2) Ry(α2)Ry(θ2,3)Rz(ϕ2,3)
q3Ry(α3)Ry(α3)Ry(θ3,1)Rz(ϕ3,1) Ry(α3)Ry(θ3,2)Rz(ϕ3,2) Ry(α3)Ry(θ3,3)Rz(ϕ3,3)
Figure 1: Topologyofthe4-qubitparameterisedquantumcircuitusedinBaselineB3. Thecircuit
first applies angle encodingR y(αi)to inject the fused multimodal representation. Each
of the three layers then reuploads the data viaR y(αi), applies trainable single-qubit
rotationsR y(θi,ℓ)andR z(ϕi,ℓ), and introduces a ring-structured entanglement pattern
between(q 0, q1),(q 1, q2),(q 2, q3), and(q 3, q0). Finally, all qubits are measured in the
Z basis to obtain a 4-dimensional fused quantum representation.
The state after three layers is
|ψ(3)(t)⟩=L(3)L(2)L(1)|ψ(0)(t)⟩.
Measurement.Each qubit is measured in the Pauli–Zbasis,
qi(t) =⟨ψ(3)(t)|Z i|ψ(3)(t)⟩, i= 0, . . . ,3,
yielding the fused quantum representation
q(t) = [q 0(t), q 1(t), q 2(t), q 3(t)]⊤∈R4.
Projectiontothetemporalmodel.Thequantumoutputismappedtothe256–dimensional
input space of the temporal encoder–decoder Transformer,
f(t) =W fuseq(t) +b fuse∈R256,
withW fuse∈R256×4andb fuse∈R256.
Circuit sketch.A schematic representation of one layer of the four–qubit circuit is shown
below. The pattern is repeated for all three layers with new trainable parametersθ(ℓ)
iandϕ(ℓ)
i.
Chirag Tank Exposé

## Page 21

19
Rationale and Scientific Positioning of Baseline B3
Baseline B3 is designed to isolate the contribution of quantum entanglement to multimodal
fusion. Unlike the classical self-attention baseline (B1) and the capacity-only baseline (B2),
B3 introduces a single entangled quantum state that jointly encodes all modality slots. This
design enables the model to represent cross-modal dependencies through quantum correlations
rather than through classical similarity measures or attention weights. The temporal encoder–
decoder, loss functions, and training protocol are kept identical across all baselines, ensuring that
differences in performance can be attributed to the fusion mechanism rather than to architectural
or capacity-related confounders.
Design principles.The PQC architecture follows three principles that guide its suitability
for multimodal affect modelling:
1.Dataset independence.A fixed four-qubit register is used regardless of the number of
available modalities. This abstraction allows the same fusion mechanism to operate on
RECOLA (four modalities), SEWA (three modalities), and future datasets with different
modality configurations.
2.Expressive but trainable quantum layers.The circuit depth is restricted to three
layers to balance expressive capacity with optimisation stability. Data reuploading and
ring entanglement provide a rich hypothesis space without introducing excessive parameter
growth or susceptibility to barren plateaus.
3.Controlled capacity.The PQC introduces a small and well-defined number of trainable
parameters. This ensures that B3 is neither underpowered nor artificially inflated relative
to the QSAL model, which uses multiple PQCs for its query–key–value projections.
Rolewithintheexperimentalframework.BaselineB3servesasthe“quantum-only” fusion
model in the study. It enables the following comparisons:
•B1 vs. B3:classical attention fusion versus quantum entanglement fusion;
•B2 vs. B3:capacity-only baseline versus entangled fusion;
•B3 vs. QSAL:pure quantum fusion versus hybrid quantum–classical attention.
These comparisons directly address research questionsRQ1andRQ3, which examine the con-
tribution of quantum operations to multimodal affect modelling and the relative benefits of
entanglement-based fusion versus quantum-enhanced attention.
Interpretability considerations.Although the four-qubit PQC does not assign individual
qubits to specific modalities, the model remains amenable to post-hoc interpretability analyses.
Gradient-based sensitivity, modality ablation, and perturbation studies can be applied to the
fused representationq(t)to assess the influence of each modality on the predicted valence–
arousal trajectory. This provides a practical means of analysing model behaviour in scenarios
where ground-truth labels are unavailable, such as real-time inference.
Chirag Tank Exposé

## Page 22

20
Summary.BaselineB3providesaprincipledanddataset-independentimplementationofquan-
tum entanglement for multimodal fusion. By maintaining architectural parity with the other
baselines and isolating the fusion mechanism as the only point of variation, B3 enables a clean
and scientifically meaningful evaluation of the role of quantum entanglement in continuous emo-
tion recognition and forecasting.
PQC Capacity Variants: 4Q, 6Q, and 8Q
To assess whether the performance of Baseline B3 is limited by the capacity of its quantum
fusion module, we additionally consider higher-capacity variants based on six and eight qubits.
All variants follow the same architectural principles as the four-qubit model: (i) a fixed number
of modality slots, (ii) linear angle encoding, (iii) data reuploading at each layer, and (iv) a
ring-structured entanglement pattern. The only differences lie in the number of qubits and the
corresponding entanglement topology.
Six-qubit variant (B3–6Q).The six-qubit model extends the fusion register toq 0, . . . , q 5.
The fused classical representationZ(t)is mapped to six rotation angles via a linear layerW enc∈
R6×64. Each layer applies data reuploading, trainable single-qubit rotations, and a six-node ring
entanglement pattern,
q0→q1, q1→q2, q2→q3, q3→q4, q4→q5, q5→q0.
The measurement yields a six-dimensional fused representation that is projected to the 256-
dimensional Transformer input space.
Eight-qubit variant (B3–8Q).The eight-qubit model further increases the expressive capac-
ity of the PQC. Angle encoding mapsZ(t)to eight rotation parameters, and each layer applies
data reuploading, trainable rotations, and an eight-node ring entanglement pattern. The result-
ing eight-dimensional quantum output is linearly projected to 256 dimensions before entering
the temporal encoder–decoder.
Purpose of the capacity study.These variants allow us to examine whether the rela-
tive performance of Baseline B3 is constrained by the size of the quantum register. If larger
qubit counts do not substantially improve performance, this suggests that the hybrid quantum–
classical attention mechanism in QSAL provides structural advantages beyond raw quantum
capacity. Conversely, if higher-capacity PQCs narrow the performance gap, this indicates that
pure entanglement-based fusion can approach the effectiveness of quantum-enhanced attention
when provided with sufficient expressive power.
Four-slot abstraction.All fusion models in this work adopt a fixed four-slot abstraction
that decouples the fusion mechanism from the number of available modalities. Each modality
is first projected to a 16-dimensional representation, and the resulting vectors are placed into
four predefined slots. For datasets with fewer than four modalities, the remaining slot is filled
with a learned “null” embedding. This design ensures that the dimensionality of the fused
representationZ(t)remains constant across datasets, enabling a single PQC architecture to be
Chirag Tank Exposé

## Page 23

21
used for RECOLA, SEWA, and future datasets with different modality configurations. The
abstraction also avoids the need to redesign the quantum circuit whenever the modality set
changes, thereby providing a stable and dataset-independent fusion interface.
Motivation for data reuploading.The PQC in Baseline B3 employs data reuploading to
increase its expressive capacity without requiring deep circuits. A single layer of angle en-
coding restricts the circuit to representing functions that are essentially linear in the encoded
parameters. By reinjecting the classical anglesα(t)at every layer, the circuit can construct
higher-order nonlinear transformations of the input, enabling it to approximate more complex
cross-modal relationships. This mechanism is particularly valuable in affect modelling, where
emotional dynamics arise from subtle and temporally varying interactions between modalities.
Data reuploading therefore provides a principled way to enhance the representational power of
a shallow, trainable PQC while maintaining stability during optimisation.
8 End-to-End Architecture Pipeline
This section outlines the complete processing pipeline of the proposed hybrid quantum–classical
model for continuous valence–arousal (VA) recognition and multi-step forecasting. The archi-
tecture integrates four heterogeneous modalities, a compact quantum self-attention mechanism,
and a temporal Transformer operating at a fixed model dimension of 256.
1. Data Streams and Windowing
The model operates on four synchronised input streams: audio, video, ECG, and EDA, together
with the corresponding continuous VA annotations at 25Hz. For each time indext, a history
window ofT inframes is extracted:
X(m)
t−T in+1:t, m∈ {audio, video, ECG, EDA}.
The associated VA history(v τ, aτ)forτ∈[t−T in+ 1, t]is included as an auxiliary conditioning
signal. The forecasting horizon spans the interval[t+ 1, t+H].
2. Modality-Specific Encoders
Each modality is processed by a dedicated feature extractor producing 128-dimensional frame-
level embeddings:
X(m)∈RB×T in×128.
Audio features are obtained using wav2vec2-base, video frames are encoded using ResNet18, and
ECG/EDA signals are processed using lightweight 1D convolutional networks. All encoders are
followed by a linear projection to ensure a uniform 128-dimensional representation.
Chirag Tank Exposé

## Page 24

22
3. Modality Tokenisation
To obtain a compact representation suitable for cross-modal fusion, each modality sequence is
summarised over the history window using a pooling operator:
¯x(m)= Aggt
X(m)
∈R128.
These summary vectors are projected to 64-dimensional modality tokens:
x(m)
tok=W(m)¯x(m)∈R64.
Stacking the four tokens yields:
Xtokens∈R4×64.
4. Quantum Self-Attention Layer
Each modality token is compressed to a 4-dimensional quantum embedding:
u(m)=W qencx(m)
tok∈R4.
This is encoded into a fixed 4-qubit register via angle embedding. Three parameterised quantum
circuits,U q(θq),Uk(θk), andU v(θv), produce quantum query, key, and value vectors. Cross-token
attention weights are computed using a Gaussian kernel:
αc,c′= exp
−∥qc−kc′∥2
.
The aggregated quantum values are decoded back to 64 dimensions and refined using residual
connections, layer normalisation, and a feed-forward network:
Xquant
tokens∈R4×64.
5. Frame-Level Fusion
Frame-level embeddings from each modality are projected from 128 to 64 dimensions:
X(m,64)=X(m)W(m,frame)∈RB×T in×64.
For each time stept, the four projected modality features are concatenated:
z(256)
t= [a64
t;v64
t;e64
t;d64
t]∈R256.
This preserves all modalities explicitly and establishes a unified feature dimension for subsequent
temporal modelling.
Chirag Tank Exposé

## Page 25

23
6. Integration of VA History
The VA history at each frame is appended to the fused representation:
zfull
t= [z(256)
t;vt;at]∈R258.
A linear projection maps this to the fixed Transformer dimension:
˜zt=W VAproj zfull
t∈R256.
The resulting sequence:
Z∈RB×T in×256
serves as the input to the temporal model.
7. Temporal Transformer
A Transformer encoder–decoder with model dimension 256 captures temporal dependencies and
generates future latent states. The encoder processes the history sequenceZ, while the decoder
receives positional embeddings for the forecasting horizon and attends to the encoder outputs:
Henc∈RB×T in×256, Hdec∈RB×H×256.
8. Prediction Heads
Separate linear heads map the encoder and decoder outputs to continuous valence and arousal
values:
ˆy(v)
rec,ˆy(a)
rec∈RB×T in×1,
ˆy(v)
for,ˆy(a)
for∈RB×H×1.
The model therefore provides both frame-wise recognition at timetand multi-step forecasting
over the interval[t+ 1, t+H].
Chirag Tank Exposé

## Page 26

24
q0Ry(h0)Rz(h0)Ry(θ0,1)Rz(ϕ0,1) Ry(θ0,2)Rz(ϕ0,2)
q1Ry(h1)Rz(h1)Ry(θ1,1)Rz(ϕ1,1) Ry(θ1,2)Rz(ϕ1,2)
q2Ry(h2)Rz(h2)Ry(θ2,1)Rz(ϕ2,1) Ry(θ2,2)Rz(ϕ2,2)
q3Ry(h3)Rz(h3)Ry(θ3,1)Rz(ϕ3,1) Ry(θ3,2)Rz(ϕ3,2)
Figure 2: Topology of the 4-qubit PQC used in the Quantum Self-Attention Layer (QSAL). The
circuit comprises angle encodingR y(hi)Rz(hi), two variational layers with trainable
single-qubit rotationsR y(θi,L),R z(ϕi,L), and a ring-structured CZ entanglement pat-
tern between(q 0, q1),(q 1, q2),(q 2, q3), and(q 3, q0)in each layer, followed by Z-basis
measurement.
8.1 Quantum Self-Attention Layer (QSAL)
TheQuantumSelf-AttentionLayer(QSAL)introducesacompactparameterisedquantumcircuit
(PQC) as a structural prior for multimodal fusion. QSAL operates on the fused modality token
h= (h 0, h1, h2, h3)∈R4and produces quantum-enhanced query, key, and value representations.
Following the design philosophy of hybrid quantum–classical attention mechanisms, each QSAL
block contains three PQCs withidentical topology but independent parameters, denotedΘ Q,ΘK,
andΘ V.
In the proposed architecture, two QSAL blocks are stacked sequentially. This configuration in-
creases representational capacity while preserving the compactness required for efficient classical
simulation.
Circuit topology.Each PQC operates on a 4-qubit register initialised in the computational
basis|0000⟩. The circuit consists of (i) an angle-encoding layer, (ii) two variational layers, and
(iii) Z-basis measurement. The topology for a single PQC (used forQ,K, orV) is shown in
Fig. 2.
Angle encoding.The fused tokenhis injected into the quantum state via single-qubit rota-
tions:
qi←R y(hi)Rz(hi)|0⟩, i= 0, . . . ,3.
Variational layers.Each variational layer applies trainable single-qubit rotations followed by
a ring-structured entanglement pattern:
Ry(θi,L), R z(ϕi,L)fori= 0, . . . ,3, L∈ {1,2},
CZ(q 0, q1),CZ(q 1, q2),CZ(q 2, q3),CZ(q 3, q0).
Chirag Tank Exposé

## Page 27

VI
Two such layers (L= 1,2) are used to balance expressivity and trainability under classical
simulation.
Measurement and projection.Each qubit is measured in the Z basis, producing a 4-
dimensional quantum feature vector:
z= (⟨Z 0⟩,⟨Z 1⟩,⟨Z 2⟩,⟨Z 3⟩).
A classical linear projection maps this vector to the model dimension:
q=W Qz+b Q,k=W Kz+b K,v=W Vz+b V,
yielding64-dimensionalquery,key, andvalueembeddingscompatiblewiththeTransformerfusion
module.
Summary.Each QSAL block contains three 4-qubit PQCs with identical topology and inde-
pendent parameters. Two QSAL blocks are stacked in the proposed architecture, providing a
compact yet expressive quantum-inspired fusion mechanism for continuous multimodal emotion
recognition and trajectory forecasting.
9 Work Plan and Schedule
The project is structured into sequential phases that ensure feasibility within the 24-week thesis
period. The early stages focus on topic refinement, supervisor alignment, and a systematic
literature review. Methodology and research activities include RECOLA preprocessing, baseline
implementations,anddevelopmentofthehybridQSAL+Transformerarchitecture. Experiments
for recognition and forecasting follow, after which writing and revision phases consolidate the
results. Critical-path dependencies include completing dataset preparation before model training
and finishing baselines before evaluating the proposed quantum fusion model. Buffer time is
included before submission to accommodate delays. Key milestones occur at thesis registration
(Week 4), mid-point check-in (Week 12), and final submission (Week 24).
Chirag Tank Exposé

## Page 28

VII
Thesis Schedule in Weeks
123456789101112131415161718192021222324
Phase 1: Topic & Orientation
Topic exploration & selection
Initial supervisor meetings
Define research questions & scope
Thesis registered
Phase 2: Literature Review
Systematic literature search
Reading & annotating sources
Write literature review chapter
Phase 3: Methodology & Research Design
Develop methodology / framework
RECOLA preprocessing & feature extraction
Midpoint check-in
Phase 4: Baselines & Proposed Model
Implement Baseline B1 (Classical fusion + Transformer)
Implement Baseline B2 (Single large Transformer)
Implement Baseline B3 (Entangled PQC)
QSAL design (qubits, depth, encoding)
QSAL integration + Transformer encoder–decoder
Phase 5a: Experiments on RECOLA
Recognition experiments (RQ2)
Forecasting experiments (RQ3)
Phase 5b: External Validation on SEWA
SEWA recognition-only experiments
Model comparison & evaluation (RQ1–RQ3)
Phase 6: Writing
Write methodology chapter
Write results chapter
Write discussion & conclusion
Write introduction & abstract
Phase 7: Revision & Submission
Self-revision & proofreading
Supervisor feedback round
Final revisions & formatting
Printing & binding
Thesis submitted
Bibliography
[1]Barik, et a.: Quantum Temporal Fusion Transformer. In:arXiv(2025)
[2]Chen, et a.: Representation Learning with Parameterised Quantum Circuits for Advancing
Speech Emotion Recognition. In:arXiv(2024)
[3]Chittoor, et a.: Quantum Neural Network Architectures for Multivariate Time-Series
Forecasting. In:arXiv(2025)
[4]Chittoor, et a.: QuLTSF: Long-Term Time Series Forecasting with Quantum Machine
Learning. In:arXiv(2025)
[5]Gu, Yu u.a.: EmoTake: Exploring Drivers’ Emotion for Takeover Behavior Prediction. In:
IEEE Transactions on Affective Computing(2024)
Chirag Tank Exposé

## Page 29

VIII
[6]Han, et a.: QGCN-LSTM: Quantum Graph Convolutional Network Fusion for Spatiotem-
poral Prediction. In:Preprints(2025)
[7]Iqbal, et a.: Quantum-Enhanced Attention Mechanism in NLP. In:arXiv(2025)
[8]Koelstra, et a.: DEAP: A Dataset for Emotion Analysis Using Physiological Signals. In:
IEEE Transactions on Affective Computing(2012)
[9]Li, et a.: Hi-EF: Benchmarking Emotion Forecasting in Human Interaction. In:ACM
Multimedia(2023)
[10]Ringeval, et a.: RECOLA: A Multimodal Database for Affective Computing. In:IEEE
Transactions on Affective Computing(2015)
[11]Tsai, et a.: Multimodal Transformer for Emotion Recognition. In:ACL(2019)
[12]Zhang, et a.: A Survey on Multimodal Emotion Recognition. In:IEEE Transactions on
Affective Computing(2021)
Chirag Tank Exposé
