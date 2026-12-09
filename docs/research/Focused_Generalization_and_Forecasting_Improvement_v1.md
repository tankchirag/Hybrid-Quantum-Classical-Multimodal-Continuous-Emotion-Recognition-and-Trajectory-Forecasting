# Focused generalization and forecasting improvement

8 December 2026 · Technische Hochschule Ingolstadt · Native OMG development · Reference `5855e25eff197b40a4fda463d9b76037d6903f73`

## Why decoder capacity was selected

The earlier controlled comparison verified trainability, with held-source error rebounding after the selected epoch in every OMG run. Production B2 has 7.86M trainable weights, of which 7.38M are in the temporal encoder–decoder. The 33 fit sources are the relevant independent units in the principal fold. The previous small GRU changed the representation and temporal architecture together. Its negative result leaves the effect of decoder depth in production B2 untested. This test preserves B2 while reducing one capacity setting.

CASE has a verified legacy cutoff violation. The raw timing audit recovered the authored nominal schedule and shared-clock streams, but independent playback boundaries remain unavailable for an acquisition-certified waveform study. Guarded raw CASE centering improved relative scalar ridge level error and did not improve trajectory-change skill. A new CASE export would add timing assumptions to the representation comparison. Recent OMG work also ruled against simply reusing source-balanced GRU loss, the tested residual/delta intervention and using PCHIP as observed continuous ground truth. The cached single-frame vision and decoded-support questions remain separate. [Root-cause report](Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md) · [Multiseed reference](Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) · [CASE representation protocol](case_v1_v2_matched_comparison.md) · [Native and PCHIP protocols](OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md)

## Hypothesis and implementation

If the forecast decoder's depth materially drives overfitting, reducing it from four blocks to one should lower held-source forecast error in both development folds. A narrower final fit–held gap is only favorable when held error improves. Positive first-future skill over zero change is a separate criterion. A one-fold benefit or a reduction in joint MSE without forecast improvement does not justify replacing the production protocol.

Both arms construct production B2, including the same history-only cached modality projectors and masks, projected concatenation fusion, four-block temporal encoder, distinct learned future queries, and recognition and forecast heads. The diagnostic removes the last three decoder blocks and unregisters their parameters before the first update. All common parameters are bitwise identical at initialization by the integration test. Random minibatch order is matched by seed and epoch. Later dropout streams and training updates can differ because fewer operations execute. The depth change also alters the forecast gradients reaching the shared encoder. This comparison therefore identifies the effect of a decoder-depth intervention under a fixed training recipe. The production wrappers and configurations for B1, B2, B3 and QSAL are preserved. [Encoder framework](../encoder_framework.md) · [B2 fusion](../fusion_framework_concat.md) · [Temporal contract](temporal_framework_contract.md) · [Training framework](../training.md)

Both fits use original-training OMG native utterance-assigned VA, cached audio/video/text histories at 2 Hz, T=10 and H=10 and no VA-history or future-media inputs. The first held fold matches the frozen production identities, with up to 128 evenly spaced windows per source. The second held cohort was predefined by the next source split before examining shallow-arm outcomes. Each trial uses seed 42, batch size eight, 12 epochs, direct MSE, AdamW LR 0.0003 and weight decay 0.0001, clipping at 1.0, with no scheduler. Earliest minimum four-term held source-macro MSE selects the checkpoint. Each fold fits only its remaining source groups. Held sources of the two folds are distinct, and the fit populations overlap. The second fold is development confirmation, with no independent evaluation of a retuned configuration.

The baseline train mean and ridge use the exact fit and held keys. Each recognition hold repeats that model's predicted present. Matched causal persistence and trend regress current levels from permitted history features, with the trend using first-half and second-half history estimates and clipping to [−1,1]. Zero-change errors use observed displacement on the evaluation side. Current-anchor error compares model future minus predicted current against observed future minus observed current. First-future error compares differences relative to each trajectory's first future step. Rising/falling/stable strata use terminal-displacement thresholds of ±0.025. Machine tables include CCC, Pearson, RMSE, pooled and source-macro MSE, worst-group MSE, prediction/target variance ratios, and each horizon.
## Measured effects

| Fold / decoder | Windows fit/held | Groups fit/held | Fit joint initial → final | Held joint initial → selected → final | Epoch | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| 1 / 4 | 954/539 | 33/17 | 0.63274 → 0.07959 | 0.79305 → 0.31563 → 0.36198 | 7 | 7,860,804 |
| 1 / 1 | 954/539 | 33/17 | 0.69518 → 0.10151 | 0.81297 → 0.34435 → 0.38856 | 9 | 4,700,484 |
| 2 / 4 | 867/626 | 33/17 | 0.77543 → 0.11456 | 0.51607 → 0.37471 → 0.50930 | 9 | 7,860,804 |
| 2 / 1 | 867/626 | 33/17 | 0.82619 → 0.09469 | 0.55866 → 0.40348 → 0.55074 | 6 | 4,700,484 |

| Fold / decoder | Recognition macro MSE V/A | Forecast macro MSE V/A | Forecast pooled MSE minus own hold V/A | Anchored skill V/A | First-future skill V/A |
|---|---:|---:|---:|---:|---:|
| 1 / 4 | 0.10728/0.04805 | 0.11239/0.04791 | 0.00195/-0.00166 | -0.04202/-0.11698 | 0.00009/-0.00007 |
| 1 / 1 | 0.10645/0.05759 | 0.11608/0.06423 | 0.01450/0.00073 | -1.02982/-0.68090 | -0.00631/-0.06846 |
| 2 / 4 | 0.14778/0.03752 | 0.14761/0.04178 | -0.00015/0.00006 | -0.03521/-0.43147 | 0.00034/-0.00126 |
| 2 / 1 | 0.16202/0.03809 | 0.16390/0.03947 | 0.00798/-0.00043 | -0.05457/-0.12043 | -0.01778/0.00653 |

| Fold / baseline | Recognition macro MSE V/A | Forecast macro MSE V/A | First-future skill V/A |
|---|---:|---:|---:|
| 1 / mean | 0.14318/0.06136 | 0.13533/0.06367 | 0.00000/0.00000 |
| 1 / ridge | 0.14437/0.04832 | 0.13408/0.05528 | -0.31285/-0.24722 |
| 1 / causal predicted persistence | 0.14537/0.05390 | 0.13599/0.05839 | 0.00000/0.00000 |
| 1 / causal predicted trend | 0.14537/0.05390 | 0.17806/0.07078 | -2.81569/-2.40901 |
| 2 / mean | 0.15559/0.05691 | 0.15787/0.05286 | 0.00000/0.00000 |
| 2 / ridge | 0.11014/0.06062 | 0.11385/0.06107 | -0.20297/-0.41242 |
| 2 / causal predicted persistence | 0.13809/0.06465 | 0.14227/0.06166 | 0.00000/0.00000 |
| 2 / causal predicted trend | 0.13809/0.06465 | 0.19219/0.07890 | -0.94446/-0.89734 |

### Paired held-source differences

Differences are one decoder block minus four. Negative values favor the smaller decoder. Intervals use a paired held-source bootstrap conditional on the fitted checkpoints and their selection. The table keeps first-future error separate from level error.

| Fold / endpoint | Valence or joint estimate [95% interval] | Arousal estimate [95% interval] |
|---|---:|---:|
| 1 / joint level | +0.0287187 [-0.0606629, +0.1206481] | — |
| 1 / recognition | -0.0008284 [-0.0397415, +0.0422888] | +0.0095406 [-0.0133624, +0.0321473] |
| 1 / forecast | +0.0036854 [-0.0518112, +0.0595819] | +0.0163212 [-0.0147535, +0.0457443] |
| 1 / first future displacement | +0.0003629 [-0.0009964, +0.0021424] | +0.0005961 [-0.0000248, +0.0016165] |
| 2 / joint level | +0.0287768 [+0.0005629, +0.0609915] | — |
| 2 / recognition | +0.0142360 [-0.0012832, +0.0344265] | +0.0005691 [-0.0057338, +0.0072890] |
| 2 / forecast | +0.0162878 [+0.0022823, +0.0313210] | -0.0023161 [-0.0111239, +0.0057434] |
| 2 / first future displacement | -0.0002035 [-0.0014942, +0.0007346] | -0.0000654 [-0.0001653, +0.0000138] |

![Joint loss and displacement skill](../../reports/focused_generalization_forecasting_v1/decoder_depth_comparison.svg)

## Interpretation and decision

The one-block decoder worsened joint held MSE by +0.02872 and +0.02878. The first fold interval crossed zero. The second fold interval was [+0.00056, +0.06099], and its valence forecast MSE difference was +0.01629 [+0.00228, +0.03132]. Recognition gains were inconsistent. Both runs still fit strongly, and the final fit-to-held gap widened with the smaller decoder from 0.28239 to 0.28705 on Fold 1 and from 0.39474 to 0.45605 on Fold 2. Thus the single-block intervention did not improve generalization or prevent overfitting. This result leaves moderate depth reductions, encoder capacity, dropout and other regularizers untested. The one tested depth change is causal for this paired computation, with run-to-run uncertainty beyond the fixed seed still open.

The shallow decoder moved more. For example, on Fold 1 its valence first-future variance ratio increased from 0.00000115 to 0.00990, while skill fell from +0.00009 to −0.00631. The corresponding arousal skill worsened to −0.06846. On Fold 2 the shallow decoder had a small positive arousal skill of +0.00653, with paired change effects unresolved. No arm achieved useful, reproducible change skill or held-level improvement over its own recognition hold across both folds. The target semantics and loss favor levels differently from movement. These experiments do not establish which mechanisms limit change skill on independently measured continuous labels.

Keep four decoder blocks in the frozen production B2 and preserve the one-block arm as a negative capacity result. There is no evidence to extend it to B1, B3 or QSAL as a generalization correction. The smaller arm reduces parameters by 3,160,320 and lowers peak PyTorch allocated memory from about 220 MiB to 147 MiB. That is a resource result. RQ1 still requires controlled circuit-map substitutions within the same fusion topology. RQ2 continues to need generalization over independent sources or subjects. RQ3 needs positive displacement skill on causal data and competitive level prediction against persistence. This milestone leaves the original CASE waveform and OMG native/PCHIP protocol decisions intact.

## Resources, provenance and reproduction

Job 13319 stopped after 1m07s when constructing the shallow optimizer from PyTorch's recorded defaults passed an unsupported `decoupled_weight_decay` key to AdamW. The completed control and error log remain in its private run directory. The correction retains the original optimizer and removes only parameter references belonging to removed layers before training. The CPU integration test verified the retained initial state, optimizer membership and a genuine forward, backward and optimizer update. The full selected regression suite passed **202 tests**. Job 13320 completed all four fitted trials in **3m24s** on one dedicated-worker NVIDIA A100 MIG 2g.20gb. Total GPU allocation walltime was **4m31s** including the failed attempt. Successful CPU time was 3m17.972s, peak scheduler host RSS was 2,037,500 KiB and peak scheduler GPU memory was 488 MiB. The scheduler did not provide a usable energy measurement.

The [versioned results](../../reports/focused_generalization_forecasting_v1/) record the full configuration, code and ordered window hashes, provenance of all four selected checkpoints, metrics and resource accounting. The retry used identical capped split keys across arms and the first fold matches the frozen comparison. Checkpoint digests were verified against private weights and each selected epoch was recomputed from all 12 held epochs. No raw media, official OMG test labels, CASE subjects or historical weight files were accessed by this experiment. Private logs and weights remain in the approved persistent experiment directory.

```bash
export FOCUSED_BASE_REVISION=$(git rev-parse HEAD)
sbatch slurm/focused_generalization_forecasting_v1.sbatch "$PWD" "$PROJECT_PYTHON" \
  "$FRESH_PRIVATE_RUN" "$OMG_NATIVE_WINDOWS"
"$PROJECT_PYTHON" -B -m tools.diagnostics.omg_decoder_depth_results \
  --private "$FRESH_PRIVATE_RUN" --out "$FRESH_AGGREGATES"
"$PROJECT_PYTHON" -B -m tools.diagnostics.plot_omg_decoder_depth "$FRESH_AGGREGATES"
```
