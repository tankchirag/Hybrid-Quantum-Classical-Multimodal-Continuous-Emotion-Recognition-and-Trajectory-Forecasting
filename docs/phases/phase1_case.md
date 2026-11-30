# Phase 1: CASE Detailed Pipeline Specification

> ## Implementation status and scope (verified 2026-11-30)
>
> This file preserves the original Phase 1 design proposal. Its Stage 1A–1I
> descriptions are not a record of what was implemented. In particular, the
> proposed `(T, 500)` waveform frames, `T/K/H = 10`, moving-average label
> decimation, 1D-CNN frame encoder, fixed 1–20/21–25/26–30 split, and history-
> conditioned primary model do **not** describe the current CASE-V1 four-method
> benchmark.
>
> The current source-level implementation and its research boundaries are
> summarized below and in the linked audit records. The completion report
> retains earlier integration/test claims as historical claims; it is not
> evidence that the frozen four-method benchmark is complete.
>
> - [CASE temporal/preprocessing audit](../audits/CASE_Phase1_Temporal_and_Preprocessing_Audit_2026-11-28.md)
> - [CASE physiology investigation](../audits/CASE_Physiological_Preprocessing_Investigation_2026-11-28.md)
> - [Four-method readiness and provenance record](../audits/CASE_V1_Four_Method_Benchmark_Readiness_2026-11-28.md)
> - [CASE dataset specification](../datasets/case_dataset_spec.md)

## Current CASE-V1 implementation (source-verified 2026-11-30)

| Stage | Implemented behavior |
|---|---|
| Raw input and calibration | `CaseAuthorPipeline` reads the DAQ and joystick text files, converts time/physiology units and annotation values, attaches video IDs, and removes rows with video ID 0. |
| Regridding | `CaseInterpolator` linearly interpolates physiology onto a 1-ms grid and annotations onto a 50-ms grid. `CaseHarmonizer` then directly linearly interpolates physiology and valence/arousal onto a 500-ms (2-Hz) grid. The configured label boxcar is not used as a physiological anti-alias filter. |
| Normalization and labels | `SubjectNormalizer` computes per-channel z-score statistics over the full subject dataframe before window creation/video export. `LabelScaler` maps the converted `[0.5, 9.5]` labels to `[-1, 1]`. |
| Stored windows | A window contains `X: (120, 8)`, `label_history: (120, 2)`, and `y: (20, 2)`. At 2 Hz these represent a 60-second observed context and 10-second future trajectory. NPZ archives store those arrays plus names/IDs and processing metadata. |
| Training adapter | Each CASE channel is split into its own `(T, 1)` modality stream. Recognition targets are the final observed valence/arousal; forecast targets are the 20 labels immediately following the observed window. |
| Modality representation | Registered modality encoders use the temporal-convolution stack on 120-step, low-rate channel streams and produce 128-D embeddings per modality and time step. These convolutions operate across the 2-Hz sequence; they are not CNNs over 500 raw samples per 500-ms frame. The inputs do not preserve validated ECG/BVP/EMG waveform morphology. |
| Fusion and temporal model | B1 uses classical attention fusion; B2 uses projected concatenation; B3 uses PQC fusion; QSAL uses PQC-based Q/K/V with Gaussian attention. Each feeds the common Transformer encoder-decoder and recognition/forecast heads. |
| Primary comparison policy | `training/train_case_four_method_cv.py` disables both history modules for all four methods, validates the final-observed recognition target and 20-step forecast, and uses the development folds over participants 1–25. Participants 26–30 remain sealed. The ordinary method YAMLs still enable ground-truth history by default; they are not equivalent to this no-history protocol unless overridden. |

CASE-V1 is a retrospective, full-subject-normalized representation. Direct
2-Hz interpolation has no explicit physiological anti-alias filter; possible
aliasing and loss of rapid signal content are acknowledged limitations whose
effect on performance is unquantified. These are frozen methodology
disclosures, not resolved preprocessing issues. No CASE-V2 regeneration is
required or authorized for the primary comparison.

The four-method runner and CASE adapter are tracked and clean at the source
checkout inspected for this update: branch `research/b2-generalisation`,
HEAD `a105fc62e6a6ab62dbcc39309225cca0b817ceb3`. This current source state
does not establish the provenance of older checkpoints.

### Source pointers

- Processing order and subject/video normalization boundary:
  [case_processor.py](../../datasets/processors/case_processor.py#L93),
  [case_processor.py](../../datasets/processors/case_processor.py#L147),
  [case_processor.py](../../datasets/processors/case_processor.py#L232).
- Unit conversion and video-zero filtering:
  [case_author_pipeline.py](../../datasets/preprocessing/case_author_pipeline.py#L84),
  [case_author_pipeline.py](../../datasets/preprocessing/case_author_pipeline.py#L144),
  [case_author_pipeline.py](../../datasets/preprocessing/case_author_pipeline.py#L198).
- 1-ms / 50-ms grids and linear interpolation:
  [case_interpolator.py](../../datasets/preprocessing/case_interpolator.py#L47),
  [case_interpolator.py](../../datasets/preprocessing/case_interpolator.py#L63),
  [case_interpolator.py](../../datasets/preprocessing/case_interpolator.py#L84).
- Direct 2-Hz interpolation, full-subject z-score, label scaling and temporal
  boundaries:
  [case_harmonizer.py](../../datasets/preprocessing/case_harmonizer.py#L124),
  [subject_normalizer.py](../../datasets/preprocessing/subject_normalizer.py#L68),
  [label_scaler.py](../../datasets/preprocessing/label_scaler.py#L79),
  [temporal_contract.py](../../datasets/preprocessing/temporal_contract.py#L170).
- NPZ arrays and training targets:
  [npz_exporter.py](../../datasets/export/npz_exporter.py#L44),
  [case_training_adapter.py](../../datasets/adapters/case_training_adapter.py#L75),
  [case_training_adapter.py](../../datasets/adapters/case_training_adapter.py#L93).
- Low-rate modality encoding and the four fusion implementations:
  [temporal_conv_encoder.py](../../models/encoders/temporal_conv_encoder.py#L69),
  [classical_fusion.py](../../models/fusion/classical_fusion.py#L173),
  [unified_concat_fusion.py](../../models/fusion/unified_concat_fusion.py#L23),
  [pqc_fusion.py](../../models/fusion/pqc_fusion.py#L116),
  [qsal_fusion.py](../../models/fusion/qsal_fusion.py#L152).
- No-history protocol enforcement and run defaults:
  [train_case_four_method_cv.py](../../training/train_case_four_method_cv.py#L27),
  [train_case_four_method_cv.py](../../training/train_case_four_method_cv.py#L91),
  [train_case_four_method_cv.py](../../training/train_case_four_method_cv.py#L243).

## Status of the original blueprint below

The detailed stages that follow are retained as design history. Treat their
specific proposed shapes, split, downsampling method, history policy, losses,
and training matrix as proposals unless the implementation summary above or
an audit explicitly confirms them. In particular, the original `T=10`,
`K=10`, `H=10` plan is superseded for CASE by 120 observed steps and 20 future
steps.

## Phase 1 — Visceral Domain Pipeline (CASE)

```text
  [CASE Dataset: Figshare Source]
  ├── interpolated/physiological/sub_XX.csv (1000 Hz, 8 Channels: ECG, BVP, GSR, RSP, SKT, 3x EMG)
  └── interpolated/annotations/sub_XX.csv   (20 Hz Joystick, [0.5, 9.5])
                     │
                     ▼
  [STAGE 1A: Pre-flight Audit & Inspection]
  Verify subject completeness (1-30), channel non-flatlining, and valid video IDs (1-8 vs 10-12).
                     │
                     ▼
  [STAGE 1B: Offline Preprocessing & Synchronization (@ 2 Hz Standard)]
- Filter non-stimulus video IDs (10, 11, 12)

- Session Z-score normalization per channel on valid trials

- Rescale joystick: [0.5, 9.5] -> [-1.0, 1.0]

- Decimate annotations: 20 Hz -> 2 Hz (10:1 boxcar filter)

- Window raw physiology: exactly 500 samples per 2 Hz step (T=10 -> shape (10, 500))

- Slice sliding windows: T=10 (5.0s), K=10 (5.0s), H=10 (5.0s), stride=1 (0.5s)

                     │
                     ▼
  [STAGE 1C: Anti-Leakage Subject Manifest Generation]
  Split YAML: Train (Subs 1-20), Val (Subs 21-25), Test (Subs 26-30)
  Emits: case_train_manifest.csv, case_val_manifest.csv, case_test_manifest.csv
                     │
                     ▼
  [STAGE 1D: Disk Dataset Loader (Universal Invariant Contract)]
  Emits standard batch dictionary: {"modalities": {8 streams of (B, T, 500)}, "history": (B, K, 2), ...}
                     │
                     ▼
  [STAGE 1E: 1D-CNN Waveform Encoders]
  8 Independent Conv1D encoders map (B, T, 500) -> (B, T, 128)
  Stacked representation: (B, T, 8, 128)
                     │
                     ▼
  [STAGE 1F: Universal Capacity-Matched Fusion]
  Select: B1 (Classical Attn) | B2 (Concat) | B3 (PQC Pooling) | QSAL (Quantum Attn)
  Decoupled register: Q in {4, 6, 8}
  Output Contract: Z_fused in R^(B x T x 256)
                     │
                     ▼
  [STAGE 1G: History-Aware State Conditioning Subsystem]
  Dynamic Adapter (Nc=2, Nd=0) -> 2-layer Causal GRU (H = 256 // 4 = 64-D) -> Post-fusion injection -> (B, T, 256)
                     │
                     ▼
  [STAGE 1H: Temporal Backbone & Forecasting Heads]
  Transformer Encoder (T=10) -> Transformer Decoder (H=10) -> Recognition Head + Forecasting Head
                     │
                     ▼
  [STAGE 1I: Benchmark Matrix & Metric Extraction]
  Evaluate CCC and RMSE at H in {4, 6, 10} for Thesis Chapter 5.1
```

---

## Step-by-Step Technical Blueprint: Alternatives, Pros, Cons & Recommendations
### Stage 1A: Pre-flight Audit & Inspection
#### Objectives
Before running any preprocessing script, an automated audit tool scans interpolated/physiological/ and interpolated/annotations/ across all 30 subjects.
#### Alternatives Considered
- Alternative 1 (Blind Preprocessing without Audit):
  - Method: Run preprocessing directly on raw files.
  - Pros: Saves 15 minutes of script setup.
  - Cons: High risk. Corrupted rows, dropped channels, or misaligned headers cause preprocessing to crash halfway or silently inject NaN tensors into model training.
- Alternative 2 (Comprehensive Pre-flight Diagnostic Audit):
  - Method: A standalone audit script (tools/inspect_case_dataset.py) verifies:
    1. All 30 subject files exist in both physiological/ and annotations/.
    2. Column headers match exactly: daqtime, ecg, bvp, gsr, rsp, skt, emg_zygo, emg_coru, emg_trap, video.
    3. No zero-variance flatlines (disconnected sensors) or unexpected NaNs exist.
    4. Label ranges stay bounded within $[0.5, 9.5]$.
  - Pros: Recommended. Produces reports/case_statistics.json and docs/datasets/case_dataset_spec.md as empirical artifacts for your thesis appendix.
  - Cons: Requires writing a dedicated verification script.
Decision: Alternative 2 (Comprehensive Audit).
### Stage 1B: Offline Preprocessing & Synchronization
#### Objectives
Convert raw, variable-length subject CSV files into uniform, rapidly loadable .npz slices on disk at the $2\text{ Hz}$ temporal standard.
#### Core Transformations
1. Stimulus Segment Extraction: Retain only emotional videos (IDs 1 through 8). Remove IDs 10, 11, and 12 (calibration screens and blue pauses).
2. Subject-Level Z-Score Standardization: Calculate $\mu$ and $\sigma$ for each of the 8 channels strictly across valid emotional clips per subject to remove baseline tonic drift:
3. $$x_{\text{norm}}^{(s, c)}(t) = \frac{x^{(s, c)}(t) - \mu^{(s, c)}}{\sigma^{(s, c)} + 10^{-6}}$$
4. Label Calibration & Decimation:
  - Rescale from $[0.5, 9.5]$ to $[-1.0, 1.0]$: $y_{\text{scaled}} = (y_{\text{raw}} - 5.0) / 4.5$.
  - Decimate from $20\text{ Hz}$ to $2\text{ Hz}$ using an anti-aliasing moving-average boxcar filter ($N = 10$):
  - $$y_{2\text{Hz}}[k] = \frac{1}{10} \sum_{j=0}^9 y_{20\text{Hz}}[10k + j]$$
5. Physiological Waveform Preservation: Each $500\text{ ms}$ frame ($2\text{ Hz}$) spans $1000\text{ Hz} \times 0.5\text{ s} = 500\text{ raw points}$. Store each channel window as an array of shape (10, 500).
#### Alternatives Considered
- Alternative 1 (Scalar Point-Averaging, $500 \to 1$):
  - Pros: Small file sizes; simple linear layers.
  - Cons: Rejected. Destroys morphological information: QRS peaks, heart rate variability, skin conductance response (SCR) rise slopes, and EMG energy bursts.
- Alternative 2 (Handcrafted Feature Extraction via Pan-Tompkins / TEAP):
  - Pros: Biologically interpretable summary metrics.
  - Cons: Rejected as primary input. Heuristic peak detectors fail during motion artifacts and block end-to-end gradient backpropagation through raw biosignals.
- Alternative 3 (Preserved 500-Sample Raw Waveform Frames):
  - Pros: Recommended. Preserves full physiological morphology; allows 1D-CNN encoders to learn spatial-temporal representations directly from physical waveforms.
  - Cons: Processed data footprint is $\approx 2.5\text{ GB}$ (negligible on modern storage).
Decision: Alternative 3 (Preserved Waveform Slices).
### Stage 1C: Anti-Leakage Split & Manifest Generation
#### Objectives
Partition data into disjoint training, validation, and test sets, and compile static manifest CSV indexes to eliminate runtime disk globbing.
#### Alternatives Considered
- Alternative 1 (Random Window Shuffling):
  - Method: Pool all slices from all subjects and split $70\% / 15\% / 15\%$ at random.
  - Cons: Fatal flaw. Because sliding windows advance by $\text{stride} = 1$ ($500\text{ ms}$), adjacent windows share $90\%$ identical sensory data. If window $i$ is in training and window $i+1$ from the same subject is in testing, catastrophic data leakage occurs, yielding artificially inflated, unpublishable correlation scores ($\text{CCC} > 0.95$).
- Alternative 2 (Subject-Independent Partitioning via YAML):
  - Method: Segregate subjects completely using data/splits/case_subject_split.yaml:
    - Train Split: Subjects 1 through 20 (20 participants, $\approx 67\%$).
    - Validation Split: Subjects 21 through 25 (5 participants, $\approx 16.5\%$).
    - Test Split: Subjects 26 through 30 (5 participants, $\approx 16.5\%$).
  - Pros: Recommended. Guaranteed zero subject leakage; fully reproducible and audit-compliant.
Decision: Alternative 2 (Subject-Independent Manifests).
### Stage 1D: Disk Dataset Loader (Universal Invariant Contract)
#### Objectives
Create datasets/loaders/case_disk_dataset.py to read manifest CSVs and emit batches matching the framework's universal interface.
```python
# Universal Output Contract emitted by CaseDiskDataset
batch = {
    "modalities": {
        "ecg": torch.Tensor,       # (B, T=10, 500)
        "bvp": torch.Tensor,       # (B, T=10, 500)
        "eda": torch.Tensor,       # (B, T=10, 500)
        "resp": torch.Tensor,      # (B, T=10, 500)
        "skt": torch.Tensor,       # (B, T=10, 500)
        "emg_zygo": torch.Tensor,  # (B, T=10, 500)
        "emg_coru": torch.Tensor,  # (B, T=10, 500)
        "emg_trap": torch.Tensor,  # (B, T=10, 500)
    },
    "history_continuous": torch.Tensor,  # (B, K=10, 2) [Valence, Arousal]
    "history_discrete": torch.Tensor,    # (B, K=10, 0) [Empty for CASE]
    "recognition_targets": {
        "continuous": torch.Tensor       # (B, T=10, 2)
    },
    "forecasting_targets": {
        "continuous": torch.Tensor       # (B, H=10, 2)
    },
    "metadata": {
        "subject_id": int,
        "video_id": int
    }
}
```

- Downstream modules (Fusion, History Engine, Transformer, Task Heads) receive this standard contract, remaining completely decoupled from CASE-specific file structures.
### Stage 1E: 1D-CNN Physiological Feature Encoders
#### Objectives
Map each raw channel frame from shape $(B, T, 500)$ to a dense latent representation $(B, T, 128)$.
#### Alternatives Considered
- Alternative 1 (Direct Linear Projection, $500 \to 128$):
  - Cons: Treats raw samples as unstructured independent features, ignoring temporal translation invariance and waveform shape.
- Alternative 2 (Recurrent Encoder / LSTM over 500 Points):
  - Cons: Recurrent step-by-step unrolling over 500 samples at every frame creates massive computational bottlenecks and slows training by $20\times$.
- Alternative 3 (Hierarchical 1D-CNN Frame Encoder):
  - Architecture:
    - Reshapes $(B, T, 500) \to (B \cdot T, 1, 500)$.
    - 3 Conv1D blocks with kernel sizes $[7, 5, 3]$, strides $[2, 2, 1]$, batch normalization, GELU activations, and max-pooling ($500 \to 250 \to 125 \to 31$).
    - Adaptive average pooling to 1 and linear projection to $128$-D.
    - Reshapes back to $(B, T, 128)$.
  - Pros: Recommended. Efficient, parameter-friendly, and captures localized waveform slopes and peaks.
Decision: Alternative 3 (1D-CNN Frame Encoder).
### Stage 1F: Universal Fusion Operators (Capacity-Matched Benchmarking)
#### Objectives
Stack the 8 physiological token streams into $(B, T, 8, 128)$ and fuse them into $\mathbf{Z}_{\text{fused}} \in \mathbb{R}^{B \times T \times 256}$.
```text
                     STAGE 1F: FUSION OPERATOR ALTERNATIVES
                     
     [B1: Classical Self-Attention]                 [B2: Unified Concatenation]
     Input: (B, T, 8, 128)                          Input: (B, T, 8, 128)
- Multi-Head Attention over 8 tokens           • Proj: 8 x Linear(128 -> 32)
- Linear(128 -> 256)                           • Channel Cat: 8 x 32 = 256
     Output: (B, T, 256)                            Output: (B, T, 256)
     
     [B3: Entangled PQC Pooling]                    [QSAL: Quantum Self-Attention]
     Input: (B, T, 8, 128)                          Input: (B, T, 8, 128)
- Compress: 8 x (128 -> 16)                    • Proj: 8 x (128 -> Q), Q in {4, 6, 8}
- MeanPool over 8 tokens -> (B, T, 16)         • Query PQC & Key PQC
- Proj: 16 -> 64 -> Q angles                   • 8 x 8 Quantum Attention Map
- Circular CNOT Entangled PQC                  • Attentive Token Pooling
- Linear(Q -> 256)                             • Linear(128 -> 256)
     Output: (B, T, 256)                            Output: (B, T, 256)
```
#### Decoupling Modalities from Qubits ($M \neq Q$)
- The 8 physiological channels are not mapped to 8 qubits.
- In B3, the 8 channels are mean-pooled down to $(B, T, 16)$ and encoded into $Q$ rotation angles.
- In QSAL, each of the 8 channel tokens is projected $128 \to Q$. Parameterized Query and Key circuits evaluate state overlaps across $Q$ qubits, generating an $8 \times 8$ cross-modal attention matrix across the 8 channels.
- Evaluating $Q \in \{4, 6, 8\}$ across both B3 and QSAL systematically tests the impact of quantum expressive capacity on biological signal fusion.
### Stage 1G: History-Aware State Conditioning Subsystem (Version A)
#### Objectives
Condition fused representations on historical emotion trajectories while preventing sensory bypass.
#### Protocol
1. Dynamic State Adapter: Projects continuous valence and arousal labels over the preceding $K = 10$ steps ($5.0\text{ seconds}$) into latent history space:
2. $$\mathbf{U}_{\text{hist}} = \text{GELU}(\text{LayerNorm}(\mathbf{W}_c \mathbf{Y}_{\text{hist\_cont}})) \in \mathbb{R}^{B \times 10 \times H}$$
3. Dynamic Capacity Bottleneck ($4:1$ Balanced Baseline):
4. $$H = \frac{d_{\text{transformer}}}{\text{ratio}} = \frac{256}{4} = 64\text{-D}$$
5. 
6. Allocating $64$-D to history alongside the $256$-D sensory stream ensures the model remains primarily driven by incoming physiology ($80\%$ sensory vs. $20\%$ history).
7. Trajectory Engine: A 2-layer causal GRU processes $\mathbf{U}_{\text{hist}}$ and outputs the final hidden state $\mathbf{h}_K \in \mathbb{R}^{B \times 64}$.
8. History Dropout ($p = 0.20$): During training, $\mathbf{h}_K$ is masked to $\mathbf{0}$ with $20\%$ probability, forcing the Transformer backbone to maintain strong reliance on the 8 physiological streams.
9. Post-Fusion Injection: Broadcast $\mathbf{h}_K$ across time $T$, concatenate with $\mathbf{Z}_{\text{fused}}$, and project back to $(B, T, 256)$:
10. $$\mathbf{Z}_{\text{in}} = \text{LayerNorm}\left(\mathbf{W}_{\text{inj}} [\mathbf{Z}_{\text{fused}} \,\Vert{}\, \mathbf{H}_{\text{broadcast}}]\right) \in \mathbb{R}^{B \times 10 \times 256}$$
11. 
12. Because injection occurs post-fusion, quantum circuit widths remain fixed, simulation speed is preserved, and sequence length $T$ is kept intact.
### Stage 1H: Temporal Backbone & Forecasting Heads
#### Objectives
Jointly estimate current emotional state and forecast multi-step future trajectories.
#### Architecture
- Transformer Encoder: 4 layers, 4 heads, $d_{\text{model}} = 256$ processing observation steps $T = 10$ ($5.0\text{ seconds}$) via causal self-attention. Emits memory tensor $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times 10 \times 256}$.
- Transformer Decoder: 4 layers, 4 heads, $d_{\text{model}} = 256$. A set of $H = 10$ learned positional query tokens $\mathbf{Q}_{\text{dec}} \in \mathbb{R}^{B \times 10 \times 256}$ attends over $\mathbf{H}_{\text{enc}}$ via cross-attention, decoding the future trajectory $\mathbf{H}_{\text{dec}} \in \mathbb{R}^{B \times 10 \times 256}$ in a single non-autoregressive forward pass.
- Task Heads:
  - Recognition Head: Linear projection $\mathbf{H}_{\text{enc}} \to \hat{\mathbf{Y}}_{\text{rec}} \in \mathbb{R}^{B \times 10 \times 2}$.
  - Forecasting Head: Linear projection $\mathbf{H}_{\text{dec}} \to \hat{\mathbf{Y}}_{\text{fore}} \in \mathbb{R}^{B \times 10 \times 2}$[cite: 30].
- Multi-Task Loss Objective:
- $$\mathcal{L}_{\text{total}} = 1.0 \cdot (1 - \text{CCC}(\mathbf{Y}_{\text{rec}}, \hat{\mathbf{Y}}_{\text{rec}})) + 1.0 \cdot \text{RMSE}(\mathbf{Y}_{\text{fore}}, \hat{\mathbf{Y}}_{\text{fore}})$$
### Stage 1I: Benchmark Matrix & Metric Extraction
#### Objectives
Run all baseline and proposed models across quantum capacities and history conditions to populate the primary results table for Thesis Chapter 5.1 (Visceral Physiological Affect Benchmark)[cite: 30].
#### Execution Order
1. Baseline B2 (Unified Concat): Establishes the non-attentive capacity control baseline[cite: 30].
2. Baseline B1 (Classical Attention): Establishes the parameter-matched classical self-attention baseline[cite: 30].
3. Baseline B3 (Entangled PQC): Evaluated across $Q \in \{4, 6, 8\}$ qubits[cite: 30].
4. Proposed QSAL (Quantum Self-Attention): Evaluated across $Q \in \{4, 6, 8\}$ qubits[cite: 30].
5. History Ablation Suite (on QSAL-4Q):
  - Condition A: history_encoder.enabled: false ($H = 0$, baseline)[cite: 30].
  - Condition B: ratio: 8 ($H = 32$, minimalist prior)[cite: 30].
  - Condition C: ratio: 4 ($H = 64$, standard baseline)[cite: 30].
  - Condition D: ratio: 2 ($H = 128$, high-capacity prior)[cite: 30].
6. Multi-Horizon Reporting: Every experiment evaluates forecasting accuracy at $H = 4$ ($2.0\text{ s}$), $H = 6$ ($3.0\text{ s}$), and $H = 10$ ($5.0\text{ s}$) to generate the trajectory degradation curves required for RQ3[cite: 29, 30].
#### Deliverable: Thesis Chapter 5.1 Results Table
Running this pipeline produces the following empirical benchmark table for your thesis report[cite: 30]:
| Model Index | Model Name | Fusion Mechanism | Qubits (Q) | History (H) | Recog. CCC (Valence) ↑ | Recog. CCC (Arousal) ↑ | Forecast CCC (H=4, 2s) | Forecast CCC (H=6, 3s) | Forecast CCC (H=10, 5s) | Overall RMSE ↓ |
|---|---|---|---:|---|---|---|---|---|---|---|
| M1 | Baseline B2 | Direct Concat | — | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M2 | Baseline B1 | Classical Attn | — | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M3 | Baseline B3 | PQC Pooling | 4 | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M4 | Baseline B3 | PQC Pooling | 6 | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M5 | Baseline B3 | PQC Pooling | 8 | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M6 | Proposed QSAL | Quantum Attn | 4 | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M7 | Proposed QSAL | Quantum Attn | 6 | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M8 | Proposed QSAL | Quantum Attn | 8 | 4:1 (64) | eval | eval | eval | eval | eval | eval |
| M9 | QSAL Ablation | Quantum Attn | 4 | Off (0) | eval | eval | eval | eval | eval | eval |
| M10 | QSAL Ablation | Quantum Attn | 4 | 8:1 (32) | eval | eval | eval | eval | eval | eval |
| M11 | QSAL Ablation | Quantum Attn | 4 | 2:1 (128) | eval | eval | eval | eval | eval | eval |

# Phase 1 Implementation Deviations and Engineering Notes

The source-aligned implementation table near the beginning of this document
supersedes any incompatible claim in this retained design history. The
original Stage 1A–1I pipeline was not implemented exactly as written.

The final implementation remained faithful to the
scientific objectives of Phase 1 while introducing
several engineering adaptations based on actual
dataset characteristics and framework requirements.

## Major Differences

### Temporal Configuration

Original Design

T = 10
K = 10
H = 10

Final CASE Integration

Observation Length = 120

History Length = 120

Forecast Horizon = 20

Reason:

The framework's final continuous forecasting setup
uses longer observation histories and a 10 second
future prediction horizon.

---

### Dataset Contracts

Original Design

Dedicated CASE-specific batch format.

Final Implementation

Unified framework contract shared across:

- CASE
- Synthetic TSST
- Future OMG integration

Reason:

Allows all architectures to train without
dataset-specific model code.

---

### History Subsystem

Original Design

Conceptual History-Aware State Conditioning.

Final Implementation

Operational pipeline:

HistoryAdapter
    ->
HistoryRepresentation
    ->
HistoryEncoder
    ->
HistoryInjection

reported in historical integration tests for:

- B1
- B2
- B3
- QSAL

---

### Forecasting

Original Design

Single planning horizon description.

Final Implementation

Unified forecasting subsystem:

Recognition Head

Forecasting Head

Transformer Encoder-Decoder

shared by all architectures.

---

### Quantum Models

Original Design

Conceptual benchmark plan for B3 and QSAL.

Final Implementation

Working implementations:

- Baseline B3
- QSAL

reported in historical integration tests through:

Forward Pass
Loss
Backward
Training

under CASE.

---

### Integration Outcome

Successfully validated:

✅ Baseline B1

✅ Baseline B2

✅ Baseline B3

✅ QSAL

using:

✅ CASE Dataset

✅ History Conditioning

✅ Forecasting

✅ End-to-End Training

See:

docs/phase1_case_completion_report.md

### Historical Git Branch & Workspace Plan

The following commands describe an earlier plan and are not current
repository instructions. Do not execute them as part of the current
documentation update.
Following your project convention, keep the integration branch clean[cite: 30]:
1. Current working branch: synthetic-multimodal-framework (contains the verified baseline and synthetic TSST code)[cite: 30].
2. Create and switch to the Phase 1 branch[cite: 30].

```bash
git checkout synthetic-multimodal-framework
git pull
git checkout -b phase1-case-benchmark
git push -u origin phase1-case-benchmark
```

3. Implement in order:
  - Stage 1A: tools/inspect_case_dataset.py $\to$ reports/case_statistics.json[cite: 30]
  - Stage 1B: datasets/preprocessing/case_preprocessor.py $\to$ data/processed/case/*.npz[cite: 30]
  - Stage 1C: data/splits/case_subject_split.yaml and build_case_manifest.py $\to$ manifest CSVs[cite: 30]
  - Stage 1D & 1E: case_disk_dataset.py and case_physio_encoders.py[cite: 30]
  - Stage 1F to 1I: Integration check $\to$ Run B2, B1, B3, QSAL $\to$ Record Chapter 5.1 results[cite: 30].
