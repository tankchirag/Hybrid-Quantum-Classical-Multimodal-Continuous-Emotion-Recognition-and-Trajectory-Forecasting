# OMG target reconstruction, PCHIP and controlled quantum–classical experiments

6 December 2026 · Technische Hochschule Ingolstadt · Development-only research · Parent revision `bfc6d0a7e608bbcbf2d49c8ab0b8d6ab555b0f3e`

## 1. Scientific rationale and decision

The Phase 2 design proposed continuity between utterance-level Evaluator Weighted Estimator (EWE) valence and arousal values, using midpoint PCHIP on a 2 Hz computational grid. Continuity makes it possible to define a smooth, densely indexed supervised target. The later development benchmark chose native, utterance-assigned values on the same grid. The two endpoints answer different questions. This work preserves native supervision as the utterance-label control and adds a **retrospectively reconstructed** target as a diagnostic protocol. It does not treat the reconstructed grid as independent measurements of emotion.

The matched design reduced the usable outer validation cohort to **46 windows from six sources**. On these windows PCHIP eliminated constant future targets and materially reduced their acceleration, while preserving neither the native timing nor the original target values. A source-selected ridge improved level scores against its protocol-specific training means under both systems on the matched subset. Its PCHIP displacement skill was negative for both channels. The neural change objective reduced errors against the level-trained arm in an independent inner split, but still lost to zero predicted displacement. Synthetic circuit controls verified nonzero gradients and learnability under observable dynamics. The evidence does not justify a full GPU comparison yet.

## 2. Original Phase 2 protocol and implemented history

`docs/phases/phase2_omg.md` presents EWE VA in valence `[-1,1]`, arousal `[0,1]` and recommends (t_i=(start_i+end_i)/2) as anchors. `docs/research/emotion_temporal_resolution.md` distinguishes the operational 2 Hz representation from the rate at which emotional states are annotated. `docs/research/temporal_framework_contract.md` describes a common clock without forcing the same window size across CASE and OMG.

The executable `datasets/preprocessing/omg/trajectory_reconstruction.py` already produced standalone reconstructed target timelines. It groups by partition and sequence, checks that each sequence has a single source, refuses duplicate midpoint anchors and extrapolation, uses linear interpolation for two anchors and cubic interpolation for three or more, and records singleton exclusions. It did not check permissible pause length or match the existing 20-tick window/cache identities. The frozen artifact used `tools/preprocessing/build_omg_native_va_windows.py`, which assigns a retrospective utterance label when exactly one eligible utterance owns an observation's end timestamp. The project EWE fields are the supervision source. The raw rater streams were outside this diagnostic.

## 3. Protocols, equations and boundary assumptions

| Contract | N, native | P, matched midpoint PCHIP |
|---|---|---|
| Supervision | Unique owner at token end in `(start,end]` | EWE VA values at utterance midpoints, evaluated by SciPy's shape-preserving cubic interpolator |
| Granularity | Utterance label repeated across its ticks | Reconstructed continuous-valued VA, sampled exactly on the same frozen 0.5 s grid |
| Window | Ten history ticks including cutoff and ten future ticks at +0.5 through +5 s | Identical keys and observations, also requiring finite P support across all 20 label ticks |
| Partition | Frozen development train/validation by source | Exactly the same partition on the supported intersection |
| Fitting boundaries | Owner does not cross utterance | Each source/monologue is processed independently. Invalid or uncached utterance annotations, overlaps, or pauses greater than one tick (0.5 s) split support. At least two valid anchors are required. No extrapolation before first or after last anchor. |

The primary support limit of half a second permits only gaps no longer than one modelling tick. Strict touching (zero gap) is a sensitivity, not a post hoc default. When an intervening excluded utterance exists, the code does not bridge it even if its neighbors would otherwise appear close. Finite, ordered, uniquely identified spans and admissible VA values are checked. Precision clipping retains the VA domain and guards against unexpected overshoot before clipping. Ambiguous source or sequence identities and repeated annotation IDs are rejected. The selected builder still rejects ambiguous native ownership first.

On each retained segment between (t_i) and (t_{i+1}) the interpolator evaluates a cubic Hermite polynomial with endpoint values and estimated endpoint derivatives. For interior knots with neighboring secants of the same sign it uses a weighted harmonic mean of those secants; it sets the derivative to zero when the secants disagree in sign or either is zero. This preserves monotone interval ranges without forcing the entire trajectory to be monotone. With two anchors it reduces to a line. The bounded segment often smooths change over ticks before an utterance boundary. This timing is induced by the interpolator, rather than observed in the EWE annotations.

## 4. Predictor visibility and anchor dependence

The prediction cutoff is the tenth history token's end time. All modalities come from the previously digest-verified historical cache. The masking and input clock are identical across N and P. The last reconstructed history target, if applicable, is recognition supervision. No VA history or forecast label is a model input. The opt-in neural pilot accepts only history tensors and their Boolean observation masks. The history target may depend on future utterance values because its construction is retrospective.

For each query the audit records the latest annotation end in the PCHIP local structural stencil, with a special exact-anchor path. A cubic segment uses its endpoint values and endpoint slopes, which may depend on its neighboring anchors, including one beyond the right bracketing anchor. Every retained recognition target in this study has a stencil reaching past the cutoff on the annotation-end clock (277 train and 46 validation). This clock regards an utterance ending later as unavailable even if its midpoint precedes cutoff. The measure identifies possible structural dependence, not the measured magnitude of each anchor's effect. Offline labels can use that support; any model taking such labels as causal history would overstate the available information. No future utterance text, future media features or target labels were added to either input path.

## 5. Source, utterance and support coverage

| Development split | Original N windows / sources | Matched windows / sources | Monologues before / after | Visible utterances before / after |
|---|---:|---:|---:|---:|
| Train | 1,517 / 50 | 277 / 18 | 54 / 18 | 263 / 73 |
| Validation | 345 / 14 | 46 / 6 | 16 / 6 | 59 / 15 |

The matched analysis retains 18.3% of training and 13.3% of validation windows. Strict touching would retain only one training and two validation windows. It would be scientifically misleading to compare the original 345-window native scores with the 46-window paired PCHIP scores as a target-only contrast. The retained set includes utterances with denser and more contiguous support, differing in makeup from the full split. It also retains fewer independent sources than the raw window count suggests.

## 6. Matched dynamics

| Validation statistic on identical windows | N native | P midpoint PCHIP |
|---|---:|---:|
| Constant future VA windows | 10 / 46 | 0 / 46 |
| Windows with change before the next different utterance owner | 0 | 40 |
| Forecast target SD, V / A | 0.36903 / 0.08618 | 0.35276 / 0.07153 |
| Pooled adjacent autocorrelation, V / A | 0.9630 / 0.8876 | 0.9988 / 0.9955 |
| Mean absolute adjacent velocity per second, V / A | 0.05189 / 0.02315 | 0.03388 / 0.01506 |
| Mean absolute acceleration per second squared, V / A | 0.20465 / 0.09096 | 0.00822 / 0.00385 |

The between-protocol future target MAE is **0.09422 / 0.03982** and RMSE is **0.15433 / 0.05263**. Source-macro target MAE is **0.08246 / 0.03712**. Cubic versus linear interpolation on identical midpoints yields VA MAE **0.04216 / 0.01067** across the 20 ticks. Moving anchors to the 25% or 75% utterance position yields matched intersections of 26 and 39 validation windows and valence MAE **0.06444** and **0.05566** versus the primary PCHIP. Thus both cubic shape and anchor placement influence the apparent temporal task. The numerical summaries give horizon quantiles and source-grouped paired intervals. The figure is aggregated across matched histories, with no identifiable sequence.

![RMS target displacement from the cutoff across matched validation windows](../../reports/omg_target_protocol_and_quantum_controls_v1/matched_target_displacement.svg)

## 7. History-only recognition and forecast baselines

Evaluated train mean, horizon mean, zero-change, recognition hold, unimodal and paired/multimodal ridge, mask-only, and temporal mean/contrast predictors. The oracle holds true current target and is scored only as a privileged diagnostic. For each of N and P, inner selection uses three disjoint folds of matching training sources, equally weighted source macro MSE, and candidates video, audio, text and all modalities at penalties 30/100/300/1000. Recognition and forecast selection are separate. The outer six sources did not select a model. Both N objectives selected text at penalty 1000; both P objectives selected text at penalty 30. This result is specific to the retained subset.

| Protocol | Baseline | Recognition MSE V / A | Forecast MSE V / A | First-future change skill V / A |
|---|---|---:|---:|---:|
| N | Training mean | 0.11310 / 0.02575 | 0.13793 / 0.01334 | 0 / 0 |
| N | Inner-source-selected ridge | 0.08056 / 0.01681 | 0.11079 / 0.00693 | +0.1035 / −0.0969 |
| P | Training mean | 0.10573 / 0.02011 | 0.12446 / 0.01237 | 0 / 0 |
| P | Inner-source-selected ridge | 0.07276 / 0.01140 | 0.10085 / 0.00564 | −0.1083 / −0.7761 |

The horizon CSV includes CCC, PCC, RMSE, variance ratios, transition-stratum results and displacement curves. At 0.5, 2.5 and 5 s the selected P ridge valence forecast MSEs were **0.07683, 0.09754, 0.12582**; the corresponding current-anchor skills were **−0.0506, −0.2258, −0.0022**. For N they were **0.08410, 0.10711, 0.13578** and **−0.0390, +0.0248, +0.1293**. The fixed, non-selected P temporal arousal change probe had positive pooled current-anchor skill (+0.169), an exploratory exception rather than the result of a frozen displacement-selection experiment. Neither the absolute MSE difference between N and P nor a post hoc probe establishes superior target validity.

## 8. Source generalization and anchor error

P ridge source-macro forecast MSE is **0.09962 / 0.00651** compared with **0.12018 / 0.01482** for the P mean. Four of six sources improve per channel. Participant-equivalent source resampling of paired group errors gives forecast MSE difference intervals **[−0.07816, +0.04157]** for valence and **[−0.02200, +0.00387]** for arousal, conditional on this split and fitted model. The six sources and overlapping windows preclude independent-window uncertainty or stable generalization claims.

With forecast level error `e_f` and recognition anchor error `e_r`, cutoff displacement MSE is `E[e_f²] + E[e_r²] − 2E[e_f e_r]`. The P selected valence predictor has terms **0.10085 + 0.07276 − 0.16027 = 0.01334**. Its zero-change MSE is approximately 0.01206, so the smaller level errors did not make its changes useful. Native valence terms are **0.11079 + 0.08056 − 0.13326 = 0.05809**. The positive correlation of errors explains why anchor-adjusted errors can look modest despite large absolute errors. Both current-anchor and first-future metrics are needed.

## 9. Controlled neural learning and optimization

The opt-in `training/omg_protocol_cpu_pilot.py` uses production Transformer encoder/decoder components with a 16-wide, one-layer-per-stack CPU model. Trainable modality projectors are averaged over observed modalities only at each time step. Fully empty time steps fail explicitly; the original benchmark's retained data always has audio available. Targets cannot be passed to the predictor API. AdamW is constructed after modules are registered and tested by parameter identity. Training uses additive MSE, avoiding within-batch CCC as a surrogate for global validation CCC. Validation concatenates all predictions and computes population CCC and source-macro metrics. Selection is the mean across channels of source-macro MSE accumulated over the tasks in each active objective. Changing the objective changes which validation terms rank checkpoints. This does not isolate gradient interference.

Identical six-epoch seed-42 budgets were used for N and P with 192 fit windows from 12 training sources and 85 inner holdout windows from 6 other training sources. The outer development validation targets were loaded for paired construction checks but did not affect model fitting or selection. The recognition-only arm trains no forecast task and reports recognition only.

| Target and objective | Inner recognition macro MSE V / A | Inner forecast macro MSE V / A | Inner cutoff displacement macro MSE V / A |
|---|---:|---:|---:|
| N mean | 0.10741 / 0.06525 | 0.09683 / 0.05699 | 0.00265 / 0.00235 |
| N recognition only | 0.09627 / 0.04755 | — | — |
| N joint level | 0.09021 / 0.05445 | 0.10260 / 0.06929 | 0.02942 / 0.03559 |
| N joint change | 0.09538 / 0.05641 | 0.08884 / 0.06059 | 0.01535 / 0.01558 |
| P mean | 0.10909 / 0.06364 | 0.09897 / 0.05947 | 0.00154 / 0.00088 |
| P recognition only | 0.09684 / 0.04732 | — | — |
| P joint level | 0.09191 / 0.05356 | 0.10369 / 0.07006 | 0.02797 / 0.03193 |
| P joint change | 0.09627 / 0.05598 | 0.08981 / 0.06291 | 0.01373 / 0.01370 |

Change supervision lowered the displacement error relative to level-only, but both still exceed the constant reference by large margins. These are bounded pilots and not evidence that wider/deeper architectures cannot learn such dynamics. Full per-channel metrics and selected epochs are in the neural artifact.

## 10. Quantum/classical attribution controls

`models/fusion/omg_circuit_controls.py` reuses original B3 projection/mean/angle/readout and QSAL projection/Gaussian attention/pool/readout, replacing only maps. The active and frozen versions share the exact initial circuit, while nonentangling circuits share initial upload, rotation and measurement weights and omit the ring CNOT gates. The classical four-to-four map has 24 trainable parameters (matrix, bias and output gains), matching the four-qubit depth-three template. QSAL uses three independent maps, hence 72 active or classical map parameters. Frozen maps remove 24 or 72 parameters from optimization while keeping their forward function. Common projections and temporal architecture are initialized and trained on the same streams, seeds and schedules. Classical initialization has a different output distribution and the matched parameter budget alone does not remove that difference.

CPU double-precision directional finite differences on inputs and each trainable map parameter tensor agreed with backpropagation within **2.73×10⁻¹⁰** absolute error. Frozen parameters receive no update and retain input gradients. Observed within-input-batch output variance for active/frozen, nonentangling and classical maps was **0.17147**, **0.49659**, and **0.06264**. In the first active QSAL update, theta gradient norms were approximately **5.24×10⁻⁵**, **7.96×10⁻⁵**, and **6.61×10⁻²** for Q, K, and V. Small nonzero Q/K gradients in this fixture do not imply their absence on real inputs. Registered, differentiable parameters do not by themselves guarantee comparable sensitivity.

## 11. Observable synthetic trajectory experiment

The toy task generates bounded linear trajectories with independent VA intercepts and slopes. Three projected streams expose the complete noisy history, and the next ten values are exactly known from the latent trajectory. Models saw readings only, with no labels in history. Train/held-out counts are 56/24, with 14 epochs and batch size 8. Forecast skill against a fit mean improved in every arm. Within-forecast displacement also beat zero change in all eight arms, even though no arm beat zero change on the more stringent current-anchor displacement. This validates ability to learn some dynamics when the signal is present while exposing the effect of separately estimated recognition anchors.

| Topology | Map | Total trainable scalars | Held synthetic forecast MSE | First-future change skill |
|---|---|---:|---:|---:|
| B3 | active | 18,752 | 0.02360 | 0.300 |
| B3 | frozen | 18,728 | 0.02536 | 0.287 |
| B3 | nonentangling | 18,752 | 0.01611 | 0.313 |
| B3 | classical | 18,752 | 0.01628 | 0.239 |
| QSAL | active | 27,457 | 0.02785 | 0.055 |
| QSAL | frozen | 27,385 | 0.02484 | 0.042 |
| QSAL | nonentangling | 27,457 | 0.01870 | 0.196 |
| QSAL | classical | 27,457 | 0.01959 | 0.176 |

Zero change MSE is 0.006238 from the first predicted future point and 0.007584 from the current point. All active circuits lagged classical and nonentangling alternatives on held forecast MSE in this one fixture. The toy data and budget do not answer RQ1 on affective inputs. They confirm gradient flow and give falsifiable controls with matched topology for future work.

## 12. Scientific outcomes and thesis questions

- **Outcome 1, native utterance prediction.** Hypothesis: an H0 model can forecast future utterance-level VA better than source-fitted mean and recognition hold, including change after shared-utterance conditioning. The minimum experiment is fixed native targets with additional unseen development sources and predeclared boundary strata. Require paired improvement in source-macro levels and positive change skill across independent groups. Shared-source annotations, stimulus identity, sparse labels and cutoff/end conventions are confounders. The prior 345-window result was negative for levels; the restricted 46-window result does not overturn it.
- **Outcome 2, reconstructed benchmark.** Hypothesis: a prespecified midpoint/gap policy yields a reliably learnable reconstructed slope across sources and against a straight-line reconstruction sensitivity. Minimum informative experiment is a broader, independently frozen paired cohort with the same keys, H0 history and masked probe controls. Require positive source-grouped displacement lift over zero change under primary and credible sensitivity variants. Model scores can track interpolation smoothness or future anchor spacing even when genuine affect changes are unmeasured.
- **Outcome 3, insufficient change evidence.** This is the present decision for a full GPU run. A larger fixed N/P evaluation can falsify it if history-only predictors provide consistent source-grouped trajectory lift. If they do not, report the limits, prioritize recognition/fusion and avoid physical or physiological claims about the true rate of emotional dynamics. It is not a conclusion that OMG affect is intrinsically unpredictable.

For **RQ1**, circuit effects require same-topology comparisons among active, frozen, nonentangling, and classical maps on valid grouped splits, plus repeated seeds. For **RQ2**, retained-window level scores are encouraging exploratory results with high source uncertainty and cannot be generalized to the original split. For **RQ3**, interpolated smoothness alone is an invalid success criterion; both anchors, zero skill and coverage must accompany any claim.

## 13. Next experiment and limits

A full GPU experiment is not justified now, so no SLURM launcher or job was created. First freeze a broader development-only acquisition/target contract, predeclare maximum permitted gap, validate the boundary clocks, retain more independent sources or define what coverage is scientifically acceptable, and repeat the source-held-out mean/ridge/hold gates. Use the existing versioned CPU matrix (N/P × recognition/joint level/joint change) before deciding whether to transfer to GPU. A future attribution matrix is then two eligible protocols × two fixed topologies × four map treatments × at least three matched seeds. It should proceed only if the level and displacement gates are satisfied for the specific claims, and separately require authorization. With independent denser labels, assess reconstruction error directly. Until then, EWE anchors are the only affect observations these interpolations inherit.

## 14. Reproduction and safeguards

Use the existing project virtual environment. Set `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. The inputs are the frozen `omg_native_va_windows_full_dev_candidate_v2` and its original linked development metadata and feature caches. Give each command a fresh output directory.

```bash
windows="$OMG_DATASET_ROOT/omg_native_va_windows_full_dev_candidate_v2"
python -B -m tools.diagnostics.omg_target_protocols --dataset-root "$OMG_DATASET_ROOT" \
  --window-dir "$windows" --out "$MATCHED_OUT"
python -B -m training.omg_protocol_cpu_pilot --dataset-root "$OMG_DATASET_ROOT" \
  --window-dir "$windows" --config configs/omg_protocol_cpu_pilot_v1.yaml --out "$NEURAL_CPU_OUT"
python -B -m tools.diagnostics.omg_circuit_control_pilot --epochs 14 --out "$CIRCUIT_CPU_OUT"
python -B -m pytest -q -p no:cacheprovider \
  tests/test_omg_*.py tests/test_case_v2_*.py tests/test_pretrained_encoders_compatibility.py
```

**177 CPU tests passed** in 6.12 seconds, including the 165 earlier regression cases. All five earlier matched numeric CSVs reproduced byte-for-byte before adding the independent anchor breakdown and figure. All new aggregate artifacts live under `reports/omg_target_protocol_and_quantum_controls_v1/`. The directory contains input/config/code hashes, eligibility and sensitivity, pooled and source-grouped metrics, horizon/transition tables, anchor-error decomposition, dependency and numerical reproduction records, CPU neural and synthetic fusion results, and the experiment readiness decision. Keys, utterance IDs, raw labels, embeddings, and individual predictions are excluded. Prior native outputs were preserved. No official or sealed dataset, new model download, GPU training or job submission was used.
