# OMG optimization, generalization and forecasting remediation

6 December 2026 · Technische Hochschule Ingolstadt · Bounded production-model experiments · Parent revision `0ec36dd59a7e336be6e9b02719a4557db190979d`

## 1. Decision and scope

The four production wrappers can optimize on the existing cached-feature training data. They passed optimizer-registration, gradient, missing-value invariance and checkpoint round-trip checks. B3 and QSAL circuit parameters received measurable gradients and changed during optimization. The actionable validation problem was the historical use of batch-averaged CCC-based loss for checkpoint selection. The new versioned training route selects on full-split, source-macro VA MSE.

On matched inner sources, training B2 with its legacy batchwise CCC-plus-MSE objective gave a better global recognition/forecast score than training it with plain MSE and using the **same new selection rule**. It did not beat the ridge reference on forecast levels, and it worsened current-anchor valence change relative to direct MSE. Zero-initialized residual forecasting kept the output close to recognition hold, with no material future-change gain. No method is scientifically ready for full GPU training on the strength of this pilot. All four are technically ready for a review of the proposed matched GPU comparison, subject to a separate allocation and authorization.

CASE historical results stand. The prospective CASE export is blocked on raw timestamps and acquisition boundaries. This task generated no CASE data.

## 2. Original production architecture and engineering findings

The opt-in runner imports the same B1, B2, B3 and QSAL classes used by the original evaluator. In these classes the executable order is **cached encoder representations → trainable modality projectors and configured fusion → shared temporal encoder–decoder → current recognition head and direct 10-step forecast head**. The production paths studied here use direct horizon queries. No additional autoregression or simplified replacement architecture is used. The residual treatment preserves the production decoder and forecasting MLP, zeroes its final linear layers, and adds its outputs to the model's predicted present VA.

| Engineering question | Verified result |
|---|---|
| B2 lazy projection | The historical `train_omg_full.py` already materializes the lazy concat projection before AdamW. The new runner reuses that guard. No new B2 optimizer patch was necessary. |
| Parameter registration | Matched model parameters appear exactly once after warmup. Coverage is asserted after every overfit update and after each pilot epoch. |
| Quantum gradient and update | Every intended B3 and QSAL theta/phi tensor receives finite nonzero gradient norms and measurable updates. This covers registered tensors, not a claim about every scalar. |
| Frozen features | Raw pretrained backbones are absent from this cached-feature production path. Only cache projection, fusion, temporal and head parameters are optimized. Cache artifacts are immutable. No raw-mode backbone training was exercised. |
| Masks and padding | History length is fixed at ten, with no padded time positions. The two existing projector semantics are learned missing vectors and zeroed vectors. Perturbing masked input values leaves predictions unchanged even when a missing observation is forced in every modality. Neither policy structurally removes tokens from downstream attention. The zero-mask arm is a projector intervention, not an attention-mask fix. |
| Modes and checkpoint contract | Warmup runs in eval/no-grad and restores mode. Training uses train mode and validation uses eval/inference mode. All four direct models, B2 residual and B2 zero-mask passed strict weights-only in-memory restoration and identical prediction checks. |
| Validation aggregation | The historical evaluator and training metadata are preserved. The new runner concatenates sample predictions on each split, reports global and source-macro metrics and applies an explicit global selection rule. |

A loader option now allows the caller to validate partitions and disjointness in the manifest **before opening any payload**, then verify only the requested partition's shards. This allows bounded model training exclusively on OMG training-source payloads while retaining both-partition checks in the original default loader. Targets are supplied only to the loss and evaluator. Model forward receives modality histories and observation masks; no VA history, future text, future media, or oracle current VA enters it.

## 3. Production overfit and optimizer evidence

The deterministic overfit test uses eight native windows from the inner fit source pool, full production model dimensions, and 12 AdamW updates. The loss is the sum of mean squared recognition and forecast errors, averaged over both channels within each task. Eval-mode losses before/after use the identical batch.

| Model | Trainable scalars | Training-batch objective before → after | Updated parameter tensors |
|---|---:|---:|---:|
| B1 | 7,844,804 | 0.54472 → 0.20260 | 159 |
| B2 | 7,860,804 | 0.68344 → 0.19860 | 153 |
| B3 | 7,729,680 | 0.40174 → 0.20352 | 156 |
| QSAL | 7,788,497 | 0.35811 → 0.20535 | 155 |

B3 theta/phi maximum gradient norms were approximately 0.002853 and 0.0000510, with largest absolute parameter changes 0.002006 and 0.001487. Across QSAL Q/K/V theta/phi tensors, maximum observed gradient norms range from approximately 0.0000196 to 0.004189. Largest corresponding absolute changes range from 0.001355 to 0.002073. These checks complement the preceding finite-difference and synthetic pipeline controls, which remain available under `models/fusion/omg_circuit_controls.py`. They are direct production-wrapper checks on real cached development features.

## 4. Controlled learning and validation methodology

The immutable native cache defines ten input steps and ten forecast steps at 2 Hz. All model fitting and selection used the existing **training partition only**, with a fixed seed-42 split of **33 fit sources and 17 inner validation sources**. The cap of five evenly spaced windows per source yielded **135 fit windows and 74 inner windows**; short sources contributed fewer. Training and validation use identical sampled keys across treatments. The outer 14-source validation payloads were never opened by the model runner. The separate PCHIP coverage-only procedure verified outer development data and never selected a model.

The matrix uses AdamW with LR 0.0003, batch size 8, gradient clipping at norm 1 and three epochs, preserving the method-specific production widths, projections and dropout. All four use direct MSE in the matched architecture comparison. B2 additionally contrasts historical batch-CCC-plus-0.2×MSE optimization, recognition-only MSE, direct MSE plus delta supervision, zero-initialized predicted-current residual plus delta supervision, inverse-source-frequency MSE weights, and projector zero-fill with direct MSE. The delta term weights predicted-current error versus true-current error in supervision only. All joint arms use the **same checkpoint objective**, sum of source-macro recognition and forecast MSE for both channels. Recognition-only selects on its two supervised terms and has no interpretable forecast score.

For a channel, pooled CCC is computed from all predictions and targets of the corresponding split or source. Averaging batch CCCs computes a different functional, even with sample-size weighting. The B2 legacy-CCC arm at epoch 3 yields **4.05354** unweighted historical batch formula, **4.04993** sample-weighted batch formula, and **3.85454** whole-split formula. The formula sums four channel-task losses. In this short run, counterfactual batch CCC selected the same epoch as global source-macro MSE for the joint arms. The engineering correction therefore changes the declared objective and reporting validity. These experiments do not attribute any score gain to epoch reselection.

![Solid curves show inner validation and dashed curves show fit scores](../../reports/omg_generalization_forecasting_remediation_v1/production_learning_curves.svg)

## 5. Convergence, generalization and held-out intervention results

| Arm | Selected epoch | Fit / inner sum of supervised macro MSEs | Inner minus fit |
|---|---:|---:|---:|
| B1 direct | 3 | 0.42351 / 0.42152 | −0.00199 |
| B2 direct | 3 | 0.42406 / 0.40943 | −0.01463 |
| B2 legacy CCC training | 3 | 0.44314 / 0.37997 | −0.06317 |
| B2 recognition only | 3 | 0.21006 / 0.20729 | −0.00276 |
| B2 delta | 3 | 0.43478 / 0.41968 | −0.01511 |
| B2 anchored residual | 3 | 0.43173 / 0.41516 | −0.01657 |
| B2 source weighted | 3 | 0.43858 / 0.43209 | −0.00649 |
| B2 zero-mask projector | 3 | 0.42401 / 0.40957 | −0.01444 |
| B3 direct | 2 | 0.43056 / 0.42072 | −0.00984 |
| QSAL direct | 2 | 0.43399 / 0.44106 | +0.00708 |

Recognition-only uses a two-term sum and should be compared only with recognition metrics. B2 direct training step loss fell **0.32689 → 0.20483** and the global inner criterion **0.81049 → 0.40943**. The B2 CCC training objective did not decrease monotonically (**4.10952 → 4.21655 → 4.17882**), while its global inner MSE decreased. These losses use different objectives and units. B3 and QSAL selected epoch 2 because the inner criterion worsened at epoch 3 while step loss continued to fall. Negative inner-minus-fit sums can reflect differing source distributions. They do not prove an absence of overfitting. For example B2 direct has a **+0.02076** pooled recognition valence gap, despite its negative macro total gap.

| Matched inner result | Recognition MSE V / A | Forecast MSE V / A |
|---|---:|---:|
| Training mean | 0.16053 / 0.04708 | 0.14995 / 0.05089 |
| Train-only feature ridge | 0.14239 / 0.03934 | 0.11950 / 0.04747 |
| B2 direct MSE | 0.15960 / 0.04648 | 0.14671 / 0.05001 |
| B2 legacy CCC training | 0.13934 / 0.04585 | 0.14201 / 0.04952 |
| B2 recognition only | 0.15918 / 0.04625 | — |
| B2 delta | 0.15842 / 0.05106 | 0.14221 / 0.05491 |
| B2 residual | 0.16261 / 0.04820 | 0.15157 / 0.05209 |

The legacy CCC objective improves B2's recognition association in this matched comparison (pooled valence CCC **0.115** versus **0.001** for direct MSE); a higher mean gradient norm under heavy clipping shows that the objectives made different updates. Forecast source-macro MSE changes versus B2 direct are −0.00362 and −0.00211, with 95% descriptive source-bootstrap intervals **[−0.05036, +0.04384]** and **[−0.00782, +0.00331]**. B2 CCC has pooled forecast errors above the ridge in both channels. These results support repeating the CCC-training/MSE-selection comparator over additional frozen inner folds before choosing an objective. They do not establish that plain MSE is generally unsuitable or that CCC trains a better calibrated forecaster.

The source-weighted arm had a smaller total fit–inner gap in absolute value than direct, while worsening inner macro MSE (**0.43209**). Its forecast arousal MSE rose to **0.06569**. B2 recognition-only provides very small gains on this split. Zero masking produces almost no change under this cache distribution. No intervention here establishes robust source-generalization improvement over ridge. Additional normalization, calibration, or capacity changes were not layered into this pilot. The ridge already fits normalization on fit sources alone; the neural models keep their historical inputs to avoid confounding the objective comparisons.

## 6. Forecasting and transition strata

The current-anchor comparison subtracts predicted recognition VA from predicted future VA, and true current VA from targets. Its zero-change reference holds the predicted recognition anchor and predicts zero displacement. First-future displacement uses the first forecast value on each side as the evaluation anchor, never as an input. Positive skill is `1 − MSE(change)/MSE(zero)` on matched rows with nonzero target displacement. The horizon CSV also keeps level MSE and its hold delta, prediction/target variance ratios, CCC and PCC.

| Matched B2 arm | Current-anchor skill V / A | First-future skill V / A |
|---|---:|---:|
| Direct | −0.00395 / −0.02083 | −0.00012 / −0.00007 |
| Legacy CCC training | −0.63106 / −0.02600 | −0.00722 / −0.04118 |
| Delta | −0.15696 / +0.00019 | −0.00011 / −0.00004 |
| Zero-initialized residual | +0.00123 / +0.00010 | ~0 / ~0 |

The residual improves current-anchor error versus a more variable ridge path. It gains essentially no skill over flat trajectories, which is consistent with the residual initialization and weak learned horizon movement. The source-paired residual versus direct current-anchor MSE differences are small (−0.000093 V, −0.000169 A) and both intervals include zero. Some level predictors beat their own holds at some horizons; this criterion can improve from a change in average level alone. Reporting separate transition and no-transition rows avoids inflating dynamics evidence by frequent unchanged supervision. No-transition strata have zero true displacement, for which relative skill is undefined. Counts and errors for boundaries and observed modality availability are stored with source-macro and anonymous per-source tables. Oracle current VA was not a predictor or a normalization input in this experiment.

## 7. PCHIP coverage sensitivity, outside model selection

N remains the primary protocol for the production experiments. P remains midpoint shape-preserving retrospective reconstruction. The new coverage-only rule requires support at the **cutoff and ten scored forecast ticks within the same contiguous reconstruction segment**, while leaving the ten historical media/feature observations unchanged. Earlier retrospective history labels are neither scored nor inputs, so requiring those labels to be reconstructable was unnecessarily restrictive for H0. The pause threshold stays 0.5 s, and the rule does not extrapolate or bridge an invalid span, overlap, or unsupported segment. It was evaluated as a separate sample-eligibility change, without tuning any models against it.

| Protocol | Train windows / sources | Outer development windows / sources | Outer mean adjacent VA change V / A |
|---|---:|---:|---:|
| N native | 1,517 / 50 | 345 / 14 | 0.01019 / 0.00519 |
| P whole-window support | 277 / 18 | 46 / 6 | 0.01694 / 0.00753 |
| P cutoff + forecast support | 427 / 21 | 80 / 8 | 0.01515 / 0.00626 |

This legitimately adds two outer sources and 34 windows, but remains selective and too small to replace native supervision as the primary endpoint. Any near-term P experiment must predeclare this eligibility rule and compare on the resulting matched native keys. Reconstructed movement is still not an independently observed emotional trajectory.

## 8. Production-readiness gate

| Method | CPU optimizer, gradient, mask and strict restore | Predictive result on the bounded run | Full GPU decision |
|---|---|---|---|
| B1 | Passed | Forecast did not beat ridge; change at zero floor | Implementation ready for controlled comparison review; full GPU deferred |
| B2 | Passed, including legacy CCC, residual, and zero-mask routes | CCC training best within the B2 neural matrix on joint level selection; no reliable forecast lift over ridge or zero change | Best candidate for another frozen inner-fold check; full GPU deferred |
| B3 | Passed, including actual PQC parameter updates | Forecast did not beat ridge; no change skill | Keep matched map controls available; full GPU deferred |
| QSAL | Passed, including actual Q/K/V PQC updates | Forecast did not beat ridge; no change skill | Keep matched map controls available; full GPU deferred |

The review-only four-method GPU config keeps common seeds, objective, source split, frozen nominal timeline and resource limits. One GPU, four CPUs, 40 GB RAM and a three-hour walltime are requested per job, with a four-arm array constrained to one concurrent job. The CPU runner records measured per-arm elapsed time. The longest CPU arm was QSAL at about 17.9 s including repeated evaluation, compared with about 11.7 s for B1; these are not estimates of GPU performance. B3 and QSAL still invoke CPU simulators in the unified circuit implementation even with GPU tensors at their boundaries.

## 9. Reproduction, files and next decision

Use the verified native window artifact `omg_native_va_windows_full_dev_candidate_v2` and its dataset parent, with existing project Python. Full benchmark execution was not attempted. The next informative step is to repeat the predeclared CCC-training versus MSE-training contrast on more disjoint inner folds with an identical learning budget, include the ridge and hold, and keep source-level effects and both displacement anchors. An approved GPU comparison can serve as an engineering/capacity experiment even if some methods lose to baseline. A claim of useful forecast performance requires a held-out level improvement with reproducible positive change skill. A claim of quantum benefit additionally requires matched within-topology circuit replacements and stable grouped effects.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m training.omg_production_remediation \
  --config-root configs --dataset-root "$OMG_DATASET_ROOT" --window-dir "$OMG_WINDOWS" \
  --recipe configs/omg_production_remediation_cpu_v1.yaml --out "$NEW_REPORT_ROOT"
python -B -m tools.diagnostics.omg_production_contract_check \
  --config-root configs --window-dir "$OMG_WINDOWS" \
  --recipe configs/omg_production_remediation_cpu_v1.yaml --output "$NEW_REPORT_ROOT/checkpoint_and_mask_contracts.json"
python -B -m tools.diagnostics.omg_protocol_coverage \
  --dataset-root "$OMG_DATASET_ROOT" --window-dir "$OMG_WINDOWS" --out "$NEW_REPORT_ROOT/pchip_coverage_sensitivity.json"
python -B -m tools.diagnostics.summarize_omg_production_remediation --root "$NEW_REPORT_ROOT"
python -B -m pytest -q -p no:cacheprovider tests/test_omg_*.py tests/test_case_v2_*.py tests/test_pretrained_encoders_compatibility.py
```

The proposed, unexecuted GPU command is:

```bash
sbatch slurm/omg_production_remediation_review_v1.sbatch "$PWD" "$PROJECT_PYTHON" \
  "$OMG_DATASET_ROOT" "$OMG_WINDOWS" "$PRIVATE_RUN_PARENT"
```

Numerical evidence lives under `reports/omg_generalization_forecasting_remediation_v1/`. The directory contains the optimizer audit, strict restore and mask checks, learning curves, selection and gap table, horizon and source metrics, transition strata, paired source intervals, coverage sensitivity, exact config/dataset hashes and readiness decision. The versioned CPU and review-only GPU YAMLs declare the budgets. **182 CPU tests passed** in 5.98 s. Sources in result tables are anonymous group codes. No original benchmark artifacts, checkpoint bytes, training routes or other branches were rewritten. No official/sealed OMG or CASE data were opened, no training jobs submitted and no model weights saved by the CPU pilots.

## 10. RQ1, RQ2 and RQ3 implications

- **RQ1:** All fusion routes can be compared under a common pipeline. Nonzero PQC gradients are a necessary engineering check, not evidence of quantum advantage. Preserve previously implemented circuit controls.
- **RQ2:** Some continuous-valued VA level association is present on new inner sources under the CCC-training route. It remains source-sensitive and cannot be inferred to improve the historical outer benchmark. Retain the ridge as a serious comparator.
- **RQ3:** Stronger coupling to the recognition anchor can stop forecast level discontinuities, but no current intervention reliably predicts future change. Keep utterance-transition and reconstructed-trajectory claims separate, and gate predictive claims on matched zero-change lift alongside level scores.
