# Controlled multi-seed B1/B2/B3/QSAL training and generalization

7 December 2026 · Technische Hochschule Ingolstadt

The four production methods were compared on the frozen direct joint MSE objective. B1 uses classical attention, B2 uses projected concatenation, B3 uses a parameterized quantum circuit fusion map, and QSAL uses separate quantum query, key and value transforms before Gaussian attention. Each domain uses its original modality and temporal contracts. The comparison measures overall fusion performance, held-group recognition and forecast level and change skill.

## Protocol

Native OMG uses the original training sources only, with a seed-42 split held fixed across seeds 42, 43 and 44. Cached audio, text and video use ten history and ten future steps at 2 Hz. All methods use the frozen cap of 128 windows per source, batch size eight, 12 epochs, AdamW at 0.0003, clip 1.0, and the original wrapper-specific weight decay. Selection is the earliest minimum of four equal-source VA MSE terms on the complete fixed inner split.

CASE-V1 uses all 28,560 fit and 7,140 held historical scalar windows of Fold 1, corresponding to 20 and five disjoint participants. Eight physiology channels and a 120/20 history/forecast contract are preserved at 2 Hz. Each method uses the same three epochs, batch size eight, AdamW learning rate and weight decay 0.0001, and clipping at 0.5. Selection minimizes the four-term pooled validation MSE, with subject-macro scores shown separately. All CASE results are retrospective under legacy full-record normalization.

Both predictors receive history observations only. Ground-truth current VA is supervision and evaluation data. Model recognition hold repeats predicted current VA and zero change is the displacement baseline. Ridge uses fit-only group weighting and standardization, with pre-cutoff modality pooling. Training mean, ridge, recognition hold and zero change are available on the exact held keys. CCC and Pearson use whole-split scores. Epoch-zero measures initialization. Selected weights are retained using the predeclared criterion. Variance ratios, worst-group MSE, both displacement anchors and horizon-specific metrics are in the machine-readable files.

## Allocation and artifact provenance

The remote and local starting revision matched `067abc3f801eca6c4164fe3491d99b873555b62e`, with convergence implementation `8ab420b69ccf10926b0fb5e29167a36d47356f67` as an ancestor. The first SLURM job, 12805, was allocated to the cluster login host. It was cancelled after 53 seconds and its partial results are preserved privately. The comparison uses replacement job 12806 with that host excluded. CASE job 12807 is serially gated on successful OMG completion and verification of all 12 optimizer registrations, parameter counts, checkpoints and epoch budgets.

The decoded OMG cache was enabled only after all 954 fit and 539 held-window inputs and evaluation targets matched the single-shard path byte-for-byte. The check used the original loader and identical minibatch identities. The old single-shard run and this run used different devices and storage conditions, so elapsed differences do not isolate cache effects. The new CASE runner retains decoded original NPZ records in local process memory and uses the existing training dataset adapter.

CPU job 12808 verified and exported all OMG checkpoints and metrics. It could not reach SLURM accounting, which was recovered from the submission host. CASE export job 12815 and assembly job 12816 replace the original pending dependencies. Large checkpoints and complete logs stay in the approved private experiment directory. The checked CPU suite passed 194 tests. Both GPU phases exclude the login host and use one GPU allocation at a time.

## Native OMG findings and CASE status

All 12 native OMG runs completed. Joint held-source MSE fell from initialization in every run and rebounded after its selected minimum. The best average architecture was B3 at 0.34701, compared with train mean 0.40354 and ridge 0.38204. B1 and B2 also beat the ridge point estimate. B3's seed-averaged paired source difference against ridge was −0.03503 [−0.12617, +0.05167]. All four intervals against both mean and ridge span zero. B3 led at seeds 42 and 43, and QSAL led at seed 44. QSAL averaged 0.38707 and did not show a repeatable advantage.

Paired forecast differences versus each model's recognition hold were small and their intervals crossed zero in both channels for all methods. First-future displacement effects versus zero change were on the order of millionths of squared VA units, with intervals crossing zero. Native OMG currently supports improved validation level point estimates under some configurations. A robust held-source forecasting or circuit benefit remains unestablished.

The full Fold-1 retrospective CASE allocation has started after the verified OMG phase. Its 12-run results are pending. The prior bounded CASE-V1 B3 result is a separate pilot with fewer windows per subject/video. It cannot answer whether the advantage persists with full coverage and multiple seeds.

## Native OMG

12 of 12 runs report selected checkpoints. The fit and held sets contain 954 and 539 windows from 33 and 17 groups.

| Model | Seed | Fit joint MSE initial → final | Held joint MSE initial → selected → final | Selected epoch | Checkpoint SHA-256 |
|---|---:|---:|---:|---:|---|
| B1 | 42 | 0.68781 → 0.07348 | 0.79026 → 0.35533 → 0.52451 | 3 | `68e9d1aa047a964412ca98d537b2123c64cad91c2a1ef6c965a57dc01213d132` |
| B2 | 42 | 0.63274 → 0.05983 | 0.79305 → 0.36446 → 0.37549 | 8 | `57ca5b66a300673c777db400569d0ef41bead12939b42002c1baa5502b9ba47d` |
| B3 | 42 | 0.99659 → 0.12293 | 1.17080 → 0.35153 → 0.46828 | 3 | `80ea6715a4890bed5134a71dea47abd83eb046c3f01bc78b9ab4fd175f34e4da` |
| QSAL | 42 | 0.88331 → 0.14693 | 1.10491 → 0.41915 → 0.56401 | 4 | `533219080f85cd5756a2b34a383c9ad4abdf7f45670bb1ec011e2a0464379fb4` |
| B1 | 43 | 0.72747 → 0.11839 | 0.92506 → 0.38179 → 0.40330 | 3 | `ad9acfdbe99b0984615ca6871ea247b8d2a1843bf42e5be987f1f7468669db29` |
| B2 | 43 | 1.19197 → 0.21701 | 1.37038 → 0.34632 → 0.48930 | 4 | `d1e773363049793589a611cc1e3652141aa6d62f53b220a8544b03754b119ab9` |
| B3 | 43 | 0.81390 → 0.12676 | 0.99010 → 0.29672 → 0.53723 | 4 | `0dc905563d48c6cfe7f0ef66792531cd177873e2e58de047e749b1f5bafa1937` |
| QSAL | 43 | 0.73702 → 0.11373 | 0.89129 → 0.38541 → 0.64260 | 2 | `1b499f8b6b6c8a28abb9af6b26f1de9e04db5c500209191607b683005cb0fc37` |
| B1 | 44 | 0.78662 → 0.04235 | 0.89099 → 0.36711 → 0.41570 | 2 | `fb09abcf7283681506505e651501cfd126399a23b6e5f7392c0b93838c6de28c` |
| B2 | 44 | 0.73608 → 0.13870 | 0.79349 → 0.39732 → 0.49183 | 9 | `68ab861bdb79581b039645a5f8e0d7a22925ace3f554e184ea883697d533e83d` |
| B3 | 44 | 1.13910 → 0.12916 | 1.37865 → 0.39278 → 0.53998 | 2 | `39cb54ecdc33bb5b13e48808c95c7e772904aac6e80326cf324f6780a4216a2a` |
| QSAL | 44 | 0.83626 → 0.13324 | 0.94018 → 0.35666 → 0.53259 | 3 | `63d60d7d8af47e3cbbddb488d7bc46a9687c5720b0585f625755624d56dcb358` |

| Estimator | Joint selected MSE, mean over seeds | Between-seed SD |
|---|---:|---:|
| B1 | 0.36807 | 0.01326 |
| B2 | 0.36937 | 0.02585 |
| B3 | 0.34701 | 0.04819 |
| QSAL | 0.38707 | 0.03128 |
| Train-only mean | 0.40354 | — |
| Train-only ridge | 0.38204 | — |

| Model | Recognition MSE V/A | Forecast MSE V/A | Forecast minus own hold V/A | Current-anchor skill V/A | First-future skill V/A |
|---|---:|---:|---:|---:|---:|
| B1 | 0.12991/0.05461 | 0.12475/0.05881 | -0.00056/-0.00018 | -0.32037/-0.35081 | -0.00019/-0.00010 |
| B2 | 0.13176/0.05225 | 0.13140/0.05396 | 0.00581/-0.00269 | -0.49044/-0.44534 | 0.00020/0.00014 |
| B3 | 0.11261/0.06084 | 0.11024/0.06332 | 0.00318/-0.00217 | -0.07710/-0.52484 | 0.00048/-0.00048 |
| QSAL | 0.13376/0.06013 | 0.13156/0.06162 | -0.00234/-0.00517 | -0.30816/-0.60550 | 0.00110/0.00045 |

The following paired effects are selected source- or subject-macro MSE differences against ridge. Negative values favor the model.

| Method / task | Valence estimate [95% interval] | Arousal estimate [95% interval] |
|---|---:|---:|
| B1 recognition | -0.01446 [-0.07437, +0.03921] | +0.00629 [-0.01350, +0.02706] |
| B1 forecast | -0.00933 [-0.07945, +0.05392] | +0.00353 [-0.01806, +0.02549] |
| B2 recognition | -0.01261 [-0.06278, +0.03308] | +0.00393 [-0.01316, +0.02038] |
| B2 forecast | -0.00267 [-0.06055, +0.04583] | -0.00132 [-0.01695, +0.01455] |
| B3 recognition | -0.03176 [-0.08871, +0.01680] | +0.01252 [-0.01169, +0.03952] |
| B3 forecast | -0.02384 [-0.08576, +0.02590] | +0.00805 [-0.01728, +0.03594] |
| QSAL recognition | -0.01060 [-0.06522, +0.03821] | +0.01181 [-0.01244, +0.03592] |
| QSAL forecast | -0.00252 [-0.06940, +0.05340] | +0.00635 [-0.01791, +0.03052] |

B3 had the lowest mean selected joint MSE among the available runs for this domain.
B3, B1, B2, QSAL scored below the fitted mean point estimate.
B3, B1, B2 scored below the fitted ridge point estimate.
QSAL ranked first on the selection metric in 1 of three seeds.

SLURM job 12806 used NVIDIA A100 80GB PCIe. Its batch state was COMPLETED, walltime 00:25:28, total CPU time 25:21.171, and peak host RSS 2115684K.

The variance of these metrics across seeds and per-group effects against model hold, zero-change forecasts and the other original fusion approaches are saved in the tables.

![Recognition and forecast curves](../../reports/final_multiseed_comparison_v1/omg/recognition_forecast_curves.svg)

![Horizon and displacement diagnostics](../../reports/final_multiseed_comparison_v1/omg/horizon_displacement.svg)


## Historical CASE-V1 Fold 1

Results are pending in the private execution workspace.


## Inference limits and next experiment

Seed replicates share the same held groups. Paired bootstrap resampling uses groups as the independent unit and averages seed-specific contrasts inside each group. The resulting intervals are conditional on this split and its checkpoint selection. The examined outer OMG development split played no role in model or hyperparameter choice. The archived CASE-V2 B2 waveform and the reconstructed OMG PCHIP endpoint remain separate studies.

Architecture rankings include changes in parameterization and fusion. The circuit attribution experiment requires active, frozen, nonentangling and parameter-matched classical maps within the same B3 and QSAL topologies, with matched inputs, initializations, budgets and paired held groups. The remaining CASE folds require explicit authorization. Prospective CASE remains gated on original DAQ and acquisition timing metadata.
