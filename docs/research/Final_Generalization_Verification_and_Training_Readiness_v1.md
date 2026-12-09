# Final generalization verification and training readiness

7 December 2026 · THI master’s thesis · Base `36632fbe1946a62db2e772f4d30bb25a0cfda15f`

## Decision

Authorize a **controlled four-method comparison** on historical CASE-V1 and native OMG, beginning with an allocation-bound smoke for each method. The CPU checks support a fair comparison of the original production pipelines at their documented information contracts. They do not establish positive trajectory skill or a quantum advantage. A well-controlled failure to beat ridge or hold is a valid thesis result. No GPU execution is part of this milestone.

Freeze direct MSE for the joint production OMG comparison. The earlier Fold 1 benefit from training B2 with CCC+MSE reproduces on that fold but **reverses on the other two**. Retain the CCC result as objective-ablation evidence. Keep PCHIP as a separate reconstructed endpoint and defer prospective CASE until the original acquisition evidence is available.

## Executed B2 generalization verification

The persistent worktree already held two completed deterministic production-width CPU runs when final verification began. I verified the existing results against each other and the exact code, data and recipe digests in the repeat manifest. Seven numeric files are byte-identical, and the nine selected weight fingerprints and checkpoint metadata agree apart from elapsed time. The two executions test numerical reproduction of the frozen recipe. They are the same seed and split, so they do not supply independent replication across initialization seeds. I reran the domain readiness gates and regression suite.

The recipe held out each of 50 original training sources exactly once using seed-42 source groups, never opening the 14-source outer development payloads for fitting or selection. At most five chronological-spaced windows per source yielded 209 held-source rows across the three folds. Fit/held window counts were 135/74, 129/80 and 154/55, with 33/17, 33/17 and 34/16 sources. All competing neural arms use the same production-width B2, initialization seed, native modality cache, fixed source groups, AdamW settings, batch size 8 and three epochs. The joint arms select on the same global criterion, the sum of four source-macro VA MSE terms. Recognition-only uses its two supervised terms. Training-mean and ridge estimates use fit sources only. Model recognition hold repeats the predicted present, with no true VA history.

| Fold | Direct MSE joint | CCC+MSE joint | CCC−MSE joint | Direct forecast V+A | CCC forecast V+A | Ridge joint / forecast |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.40943 | 0.37997 | −0.02945 | 0.20032 | 0.19459 | 0.35894 / 0.17381 |
| 2 | 0.42719 | 0.52028 | +0.09309 | 0.20706 | 0.33267 | 0.32955 / 0.16667 |
| 3 | 0.46125 | 0.80146 | +0.34021 | 0.23553 | 0.45093 | 0.43680 / 0.21931 |

Across 50 out-of-fold sources, the joint macro MSE was **0.43475 mean, 0.37386 ridge, 0.43205 direct, and 0.56255 CCC+MSE**. The paired CCC−MSE difference was **+0.13050**, with descriptive source-bootstrap interval **[+0.05664,+0.21445]**. Only 14/50 sources favored CCC on the joint score. The intervals resample paired held-source errors with fitted models fixed. They do not capture training-seed or fold-generation uncertainty, and the fold used for epoch selection remains a development fold. Recognition-only macro sums (0.20729/0.18820/0.22262) are reported separately and do not have supervised forecast heads.

| Forecast comparison, candidate minus reference | Valence source-macro MSE delta (95% descriptive interval) | Arousal delta (interval) |
|---|---:|---:|
| CCC minus direct | +0.00995 [−0.02744, +0.04741] | +0.09973 [+0.06064, +0.14717] |
| CCC minus ridge | +0.03995 [+0.00523, +0.07857] | +0.09767 [+0.05649, +0.14712] |
| Direct minus ridge | +0.03000 [−0.00186, +0.06254] | −0.00206 [−0.01174, +0.00712] |
| Direct minus own hold | −0.00045 [−0.01805, +0.01667] | −0.00503 [−0.00814, −0.00200] |
| CCC minus own hold | +0.02011 [−0.00677, +0.04861] | +0.06674 [+0.01436, +0.11758] |

The direct arm improved arousal level MSE against its own hold. It did **not** improve current-anchor displacement against zero change in either channel. Its current-anchor change MSE exceeded hold by **+0.00524/+0.00084**; first-future changes are effectively at the zero-change floor (+0.0000092/+0.0000093 MSE). The CCC arm worsened both displacement diagnostics relative to direct MSE. Keeping these anchors separate distinguishes sustained level offsets from actual learned movement. The result supports direct MSE as the safer frozen joint objective for this bounded comparison. It does not show that CCC can never improve an alternative architecture, budget or target.

## Production readiness by domain

The CPU contract check used the original classes and registered parameters, with no replacement architecture. OMG uses cached projected video/audio/text, ten history steps and ten forecast steps. It passed genuinely perturbed-mask invariance and weights-only checkpoint round-trip checks. Previous production overfit audit and circuit updates remain applicable and were not repeated. The CASE probe used an actual development-only historical scalar input, eight modality tensors of shape [1,120,1], current and future label checks, an H0 forward and backward pass, and identity coverage after model execution. The model input omitted targets and label history. All five CASE fold manifests passed development-only identity and subject disjointness checks. A one-example runtime check does not establish full-batch CUDA memory or throughput.

| Method | Historical CASE-V1 scalar H0 | OMG native H0 | Important limitation |
|---|---|---|---|
| B1 | Forward/backward and optimizer pass | CPU contract and prior overfit pass | Capacity/topology differ from the other arms |
| B2 | Fixed-no-history wrapper with prebuilt concat projection passed | CPU contract and prior optimizer/overfit pass | CCC joint improvement does not generalize across inner folds |
| B3 | Scalar CASE fusion gradient and optimizer pass | CPU contracts and prior circuit update pass | Same-topology real-data attribution remains separate |
| QSAL | Scalar CASE fusion gradient and optimizer pass | CPU contracts and prior Q/K/V updates pass | Simulator cost and same-topology real-data attribution remain separate |

The saved readiness record reports original model parameter counts, measured CPU check times, and approximate FP32 weights+gradients+AdamW moment lower bounds. CASE has approximately 7.93–8.22 million parameters across methods; OMG has 7.73–7.86 million. The parameter-only memory floor is roughly 118–126 MiB, excluding activations, input batches, simulator state, checkpoint buffers and GPU overhead. Resource requests below are experimental reservations, not measured GPU utilization. CASE-V2 waveform compatibility remains B2-only; the current matched CASE comparison uses the common scalar input.

## Frozen experiment matrix

| Domain | Source split and time contract | Shared training and selection | Decision |
|---|---|---|---|
| OMG native | Original training sources, inner group fold 1 of 3 with split seed 42. Outer 14 development sources are previously examined and exploratory. 10 history/10 forecast at 0.5 s. | Original B1/B2/B3/QSAL, seeds 42/43/44, AdamW LR 0.0003, batch 8, clip 1, 12 epochs, cap 128 windows per source. Direct level MSE. Select earliest minimum four-term global source-macro MSE, fixed budget. | Technically ready for approved controlled comparison after CUDA smoke. |
| Historical CASE-V1 scalar | Five development subject-disjoint folds, start with Fold 1 for resource smoke, then run all five without retuning. 120 history/20 forecast at 0.5 s. | Original four CASE wrappers, seeds 42/43/44, AdamW LR/weight decay 0.0001, clip 0.5, batch 8, three epochs. Select earliest minimum global pooled four-term MSE, report subject macro separately. | Technically CPU-compatible, approved controlled retrospective comparison only. Full-record normalization is part of its offline estimand. |
| OMG PCHIP secondary | Bounded retrospective midpoint reconstruction and strictly matched native keys, no reconstructed VA inputs. Earlier whole-window support 277/46 and coverage-only H0 sensitivity 427/80. | Same production/group/seed/metric contract only after a paired P artifact path is frozen and all four actual-path models are verified. | Technically incomplete for the full production matrix. Reconstruction is a distinct endpoint. |
| Prospective CASE | Requires original DAQ, trustworthy acquisition boundaries in a common clock, causal export, and actual matched keys. | Train-fitted fixed scaling and a new matched fit; never regenerate from normalized artifacts. | Blocked by missing raw data and acquisition provenance. |
| B3/QSAL within topology | Same domain, features, keys, readout, temporal backbone, paired initializations and budgets. | Active/frozen/nonentangling/parameter-matched classical map replacements. | Controls are CPU-verified. Full real-data integration is a separate readiness requirement. No attribution claim from the four-model ranking. |

Each authorized comparison must use identical within-domain target rules and group keys across methods. Fit means, ridge with training-only standardization, and matched model recognition hold; keep them separate from any true-current oracle. Report recognition and level MSE/RMSE/CCC; forecast horizon levels and adjacent/anchored displacement, variance, zero-change skill, group-macro and pooled scores, paired source/subject effects, and transition strata where available. Classical and quantum capacity differences must be reported. Success for a **fair comparison** is complete matched runs with finite outputs, identical coverage, verifiable configuration provenance and valid checkpoints. Positive predictive claims separately require repeatable held-group lift against mean/ridge/hold and evidence of nontrivial change skill for dynamics. A matched negative result remains interpretable. Abort a job on invalid alignment, forbidden input, nonfinite metrics, failed optimizer/mask checks, or exceeded resource bounds. Do not silently drop sources, horizons or seeds.

## Resources, reproduction and authorization

The review-only launcher requests **one GPU, four CPU cores, 40 GiB host RAM, and three hours per arm**, with a 12-job array limited to one concurrent job. CASE uses one array per fold. Timing and CUDA prerequisites are checked again before an authorized full run. Scheduler availability and simulator runtime may block completion. No GPU or SLURM job was launched for this milestone.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m training.omg_final_generalization_gate --config-root configs \
  --dataset-root "$OMG_ROOT" --window-dir "$OMG_WINDOWS" \
  --recipe configs/omg_final_generalization_gate_cpu_v1.yaml --out "$FRESH_CPU_OUTPUT"
python -B -m tools.diagnostics.final_domain_training_readiness --windows "$OMG_WINDOWS" \
  --config-root configs --legacy-results reports/omg_generalization_forecasting_remediation_v1 \
  --case-fold-manifest "$CASE_FOLD_MANIFEST" --out "$FRESH_READINESS_OUTPUT"
python -B -m pytest -q -p no:cacheprovider tests/test_omg_*.py tests/test_case_v2_*.py tests/test_pretrained_encoders_compatibility.py
```

For subsequent explicit approval, rather than from the CPU-only environment:

```bash
sbatch slurm/final_domain_training_review_v1.sbatch omg "$PWD" "$PROJECT_PYTHON" \
  "$PRIVATE_RUN_PARENT" "$OMG_ROOT" "$OMG_WINDOWS"
sbatch slurm/final_domain_training_review_v1.sbatch case "$PWD" "$PROJECT_PYTHON" \
  "$PRIVATE_RUN_PARENT" "$CASE_FOLD_MANIFEST" 1
```

The versioned [outputs](../../reports/omg_final_generalization_gate_v1/) include fold metrics, learning curves, horizons, transition strata, anonymous group tables, paired uncertainty, checkpoint hashes, provenance, resource matrix and actual domain checks. **186 CPU tests passed** in 6.99 s, and the launcher passed shell syntax validation. No individual predictions, checkpoints, raw recordings or source names were added to Git. Historical artifacts, source branches, scratch repeats and the separate independent audit were preserved. No official/sealed OMG or sealed CASE data were opened.
