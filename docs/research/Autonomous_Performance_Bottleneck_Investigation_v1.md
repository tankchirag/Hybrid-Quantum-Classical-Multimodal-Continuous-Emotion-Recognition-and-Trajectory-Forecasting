# Autonomous Performance Bottleneck Investigation v1

9 December 2026 · Master's thesis · Development evidence

## Conclusion

The strongest evidence points to **cross-group transfer and weak generalizable motion signal in the tested inputs**. In CASE, models transfer poorly across clips, and extreme held physiology feature values make linear readouts extrapolate far outside the target range. A fit-only safeguard sharply reduced this failure, but the safeguarded physiology model still lost to stimulus and elapsed time alone. In native OMG, the available embeddings support some unseen-source level prediction. Chronological feature contrasts did not provide repeatable level or change gains, while more source diversity improved every matched point estimate at a fixed window count. The latter intervals are wide, so the diversity result supports a practical design choice without establishing its population effect.

Three CPU worker experiments were sufficient. No production training, architecture replacement or repeat circuit sweep was needed. No new training-system defect was demonstrated. The work identified a concrete extrapolation failure in the diagnostic readout and isolated how much its simple safeguards recover.

## Scope and evidence before these experiments

B1 uses attention, B2 projected concatenation, B3 a circuit fusion map, and QSAL quantum Q/K/V with Gaussian attention. Shared modality encoders, tokenization, the four-block temporal encoder–decoder, continuous recognition and direct multi-step forecasting remain the production references. The thesis asks whether circuits add predictive value (RQ1), whether the models transfer across people or sources (RQ2), and whether they predict future levels and meaningful changes beyond causal references (RQ3).

Historical CASE-V1 and CASE-V2 retain their retrospective full-record normalization identities. The guarded analysis here instead uses the previous raw-clock implementation with participants 1–25, a 5 s nominal boundary guard and a past-only physiological summary and joystick label lookup. The common CASE data producer maps seconds to milliseconds, reconstructs the DAQ and joystick video spans, intersects and guards them and samples the history and future targets at 2 Hz. Independent playback events and sensor/joystick latency remain unknown. Playback-relative interpretations remain conditional on the nominal reconstruction. CASE is conceptually valuable because annotators continuously operated the joystick, which permits actual observed change at multiple horizons. [CASE dataset paper](https://doi.org/10.1038/s41597-019-0209-0) · [Raw representation and causal discussion](Generalization_Overfitting_and_Forecasting_Root_Cause_Remediation_v1.md)

OMG uses native utterance-assigned EWE, ten history steps and ten forecast steps at 2 Hz, frozen cached audio/video/text embeddings and masks. Masked values remain zero and are excluded from means. Only approved original-training development shards were opened. A 2 Hz window implies neither independently measured emotion every 500 ms nor verified within-utterance changes. PCHIP is secondary reconstruction. Actual decoded support and transcript availability still limit prospective interpretation. The OMG paper describes a gradual expression corpus whose continuous VA targets were assigned to utterance clips. Official OMG test data and CASE participants 26–30 stayed sealed. [OMG dataset paper](https://arxiv.org/abs/1803.05434) · [Native/PCHIP audit](OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md)

Previous controlled development experiments demonstrated parameter updates, post-epoch validation replay and optimizer coverage. They also showed training/held divergence and limited motion forecasts. A one-block decoder, simple GRU, equal-source weighting in the tested GRU, prior delta and residual objectives, waveform descriptors and waveform substitution, channel offset augmentation, stronger dropout and later-horizon weighting failed their respective promotion gates. The increment-loss variant slightly improved some CASE forecast levels while valence change skill stayed below zero. This evidence lowered the priority of additional optimizer settings or larger neural fits. [Multiseed baseline](Controlled_Multiseed_B1_B2_B3_QSAL_Comparison_v1.md) · [Decoder experiment](Focused_Generalization_and_Forecasting_Improvement_v1.md) · [Waveform experiment](Forecasting_and_Generalization_Resolution_v1.md) · [Prior diagnostic program](Generalization_and_Forecasting_Integrated_Remediation_Program_v1.md) · [Training and circuit attribution](Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md)

## Ranked explanations and discriminating tests

| Prior rank | Explanation | Test and resulting update |
|---:|---|---|
| 1 | Shift and shortcut dependence. Repeated stimuli carry coarse VA information and subject sensor ranges shift. | Cross people and clip holdout while keeping each held window fixed. Separate schedule-only signal from residual physiology. Clip transfer degraded conditional fits, and the large failure was traceable to extrapolation on extreme held features. |
| 2 | Target persistence and limited transferable temporal information. Models can estimate levels better than changes. | Compare ordered and shuffled OMG features holding value multiset and masks fixed, and compare predicted-current and observed-current hold. Ordered contrasts had inconsistent level effects and did not beat zero change. The observed-current diagnostic showed substantial scope for improving current-state estimation. |
| 3 | Limited independent groups relative to capacity. More correlated windows may not replace broader sources. | Match 96 fit windows and compare 8 versus 23 original-training sources across three draws. All paired level point estimates favored breadth, with intervals crossing zero and heterogeneous source composition. |
| 4 | Representation or learning limitations. Features might carry information that is not available in the tested summaries or that the production objective does not exploit. | Pooled OMG levels beat the mean in point estimates, evidencing useful observed feature information. CASE residual and OMG ordering changes provided no stable motion gain. The experiments do not establish an information-theoretic ceiling or distinguish all nonlinear signal hypotheses. |
| 5 | A production training or data implementation bug. | Existing objective, registration, masking and cutoff verification plus current regression tests support the executed pathways. No new production bug was demonstrated. Unverified playback/media timing remains a protocol limitation. We discovered an unbounded out-of-distribution readout problem and isolated fixed protections in the secondary probe. |

The primary comparison metric is the sum of four group-macro recognition/forecast VA level MSE terms. Displacement and signed skill against zero change are evaluated separately. Intervals are participant- or source-paired percentile bootstrap summaries with 20,000 draws. In CASE, the two clip-subset differences are averaged within participant before bootstrapping each cohort. We do not infer generalization over a population of clips from eight related stimuli. For OMG shuffle and breadth draws we first average paired errors within held source, then resample held sources. These intervals are conditional on the sampled clip sets or fit sources. We use group-based resampling because overlapping windows affect the effective replication unit. [Cross-validation design discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC5441396/)

## CASE. Does physiological history add beyond stimulus and elapsed time?

Fit participants 11–25 and held cohorts 1–5 and 6–10 each contribute six eligible windows per main clip. There are four stimulus families, each with a suffix-1 and suffix-2 clip. The matched fit uses 360 windows from the same clips as the 120 held windows, and the crossed fit uses 360 windows from the other clips of the same families. Both fits use identical training participants, held participants and held keys. Each case repeats with clip suffixes reversed. This measures a transfer contrast for these two clip sets. Which training clips are sampled necessarily changes. The schedule probe uses known family, elapsed time and fit-clip indicators. A held clip activates its family terms and no unseen clip indicator. This is a declared schedule-aware diagnostic. A wearable without stimulus metadata cannot use this prior.

Every learned regression uses fit-only scaling, equal-participant ridge and fixed regularization. The conditional candidate estimates physiology and VA from the schedule and then learns residual VA from the residual physiology. A concatenated phase-plus-physiology ridge is a separate control. The calibration and 40 scalar history inputs follow the existing CASE implementation. The observed-joystick comparator uses current annotation for oracle persistence and the preceding five-second same-clip observation for an oracle trend. Exact prior support is required at window assembly. Only timestamp eligibility, never the numerical VA target values, selects the windows. The readout inputs never include past true VA. Eligibility requires later scoring labels, as in the earlier diagnostics.

| Held people | Held clips | Familiar schedule | Crossed schedule | Familiar conditional physiology | Crossed conditional physiology | Crossed train mean |
|---|---|---:|---:|---:|---:|---:|
| 1–5 | Suffix 1 | 0.51230 | 0.85756 | 0.86410 | 1.40249 | 1.29535 |
| 1–5 | Suffix 2 | 0.36576 | 0.52227 | 1.08109 | 1.21495 | 0.83209 |
| 6–10 | Suffix 1 | 0.32338 | 0.49130 | 0.76298 | 0.65776 | 0.78556 |
| 6–10 | Suffix 2 | 0.21849 | 0.33917 | 3.42395 | 11.85102 | 0.59123 |

The crossed-minus-familiar conditional error was +0.33612 [0.00335, 0.87309] and +4.16092 [0.10709, 12.16351] by participant cohort. The second contrast is dominated by the highest-error cell. The phase-only result also degraded with held clips in all four comparisons while beating the appropriate train mean. This shows some transferable family/time structure with a sizable advantage when the exact clip is represented in fit. The conditional attempt to remove schedule-related feature variation failed to improve on schedule alone or direct concatenation consistently. Across crossed cells it had negative first-future skill on both channels. The schedule-only model occasionally had small positive skill, with sign reversals across cohorts, clips or channels. Forecasting beyond zero change was unconfirmed.

Observed-current joystick hold achieved joint error 0.00766–0.01472 across the same keys. Recognition is zero by oracle construction, so these numbers equal the sum of the two future-level errors. Even the oracle five-second trend had negative first-future skill in both channels in every cell. CASE trajectories varied more often than native OMG in this study: only 13–30% of future windows by channel stayed at their current label. Actual motion is present, but short extrapolation from average observed velocity and the tested physiological summaries did not predict it reliably. The oracle levels are a task decomposition and cannot be read as a deployable forecast. [Paired CASE evidence](../../reports/autonomous_performance_investigation_v1/paired_comparisons.json)

### Post-diagnostic extrapolation control

After seeing the 11.85 error cell, I froze a separate follow-up comparing raw output, clipping predictions to the verified annotation range and fit-only 1st/99th percentile feature clipping with bounded outputs. No thresholds were selected by sweeping held results. Both raw hashes and all window digests match the primary experiment. This is a diagnostic follow-up on previously scored groups without independent validation.

| Crossed cell | Raw conditional | Prediction bound | Fit quantiles + bound | Schedule only |
|---|---:|---:|---:|---:|
| Cohort 1, suffix 1 | 1.40249 | 1.40068 | 0.98766 | 0.85756 |
| Cohort 1, suffix 2 | 1.21495 | 0.80374 | 0.56779 | 0.52227 |
| Cohort 2, suffix 1 | 0.65776 | 0.65129 | 0.57889 | 0.49130 |
| Cohort 2, suffix 2 | 11.85102 | 0.80852 | 0.58241 | 0.33917 |

In the last cell, an engineered feature in the sixth physiology channel had a maximum standardized departure of 182 fit SD, and 7.75% of unbounded forecast values exceeded the permitted output range. The 182-SD result refers to the maximum over history-summary features, not an individual raw sample. The physical cause and prevalence outside these selected groups are unverified. Bounding alone removed the catastrophic squared error. Fit-only clipping further reduced joint point error in every cell, with uncertainty spanning zero in three of four cells versus the bounded-only comparator. The robust model still lost to schedule alone in every cell and did not achieve positive change skill in both channels in any cell. Treat this as a verified robustness safeguard for a diagnostic, with no case for adopting it as a production predictor. [Robustness protocol](../../reports/autonomous_performance_investigation_v1/robustness_plan.json) · [Extrapolation data](../../reports/autonomous_performance_investigation_v1/robustness_followup.json)

## Native OMG. Does temporal order add useful information?

The original-development window split has 368 fit windows over 23 sources, 288 inner over 17 and 221 confirmation over 10. Groups are disjoint within this study and have already appeared in earlier work. Ridge fits use the same keys, group weighting and penalty for the masks-only, pooled-plus-mask, ordered and shuffled designs. The ordered probe adds the difference between observed means in the second and first five history bins. The shuffle controls randomly reassign observed vectors to observed slots within each window and modality, preserving pooled features, coverage and every missing slot. We independently shuffle fit and held windows, refit each control, and average their paired errors over three seeds. This contrast tests low-order time structure in the native cache. It neither tests every temporal architecture nor accounts for chronology already embedded by the source feature extractors.

| Probe | Inner joint MSE | Confirmation joint MSE |
|---|---:|---:|
| Train mean | 0.41693 | 0.41677 |
| Masks only | 0.44239 | 0.42418 |
| Pooled and masks | 0.36465 | 0.32572 |
| Ordered contrast | 0.34586 | 0.34606 |
| Shuffled contrast, mean of three fits | 0.36098 | 0.33218 |
| Pooled-predicted-current persistence | 0.36316 | 0.32322 |
| Observed-current hold, privileged evaluation only | 0.02558 | 0.01673 |

Pooled features improved the mean at both point estimates. The confirmation difference was −0.09106 [−0.25818, +0.06147]. Confirmation pooled recognition MSE was 0.10347/0.04976 by channel and forecast MSE 0.11833/0.05415 (CCC 0.17542/−0.09002, pooled RMSE 0.36718/0.25869). Pooled valence improved more consistently than arousal. In inner, the pooled valence recognition worst-source MSE of 0.87015 exceeded that of the mean (0.52977), illustrating why the joint average cannot justify source-wide performance claims.

Ordered minus pooled joint MSE was −0.01879 [−0.06909, +0.01894] inner and +0.02034 [−0.02991, +0.08067] confirmation. Ordered minus shuffled reversed similarly. On first-future displacement the inner ordered error was worse than pooled by +0.00441 [0.00172, 0.00771], and worse than shuffled by +0.00375 [0.00088, 0.00749]. On confirmation, the ordered skill versus zero change was −0.45566/−0.07054. Within-future labels were constant in 52.1% of inner and 56.1% of confirmation windows. The observed-current comparison establishes a strong persistent-level signal, which partly reflects repeated utterance annotations. It suggests improving current state estimates before attempting to add forecast movement from this cache. It does not show that the oracle-level gap would disappear with a better recognition head, or establish that native temporal cues above and beyond these contrasts have no value. [Per-source and endpoint results](../../reports/autonomous_performance_investigation_v1/metrics.csv)

### Equal-window source breadth sensitivity

The statistical follow-up uses an exact 96 fit windows per trial, with either eight randomly drawn fit sources or all 23 fit sources. It uses three fixed draws from the original-fit group pool. Quotas are balanced as far as source availability allows. Windows within each source are spaced across its eligible origins. The model family, scaler, weighting, masks and exact held windows remain fixed. The all-368-windows fit uses an unequal budget and is provided only for context.

| Fit draw | Inner, 8 sources | Inner, 23 sources | Confirmation, 8 sources | Confirmation, 23 sources |
|---|---:|---:|---:|---:|
| 17 | 0.37382 | 0.34502 | 0.36745 | 0.34891 |
| 31 | 0.40704 | 0.34765 | 0.54724 | 0.36656 |
| 53 | 0.39851 | 0.34549 | 0.44456 | 0.34577 |

Broader-minus-narrower effects averaged −0.04707 [−0.14416, +0.03623] inner and −0.09934 [−0.26868, +0.05295] confirmation. The direction held in all six comparisons, and the wider fit estimates varied less by draw. Using all 368 windows still gave the best confirmation point estimate, 0.32572. Source breadth, within-source redundancy, target distributions and sequence placement change together. The results show why a count of heavily overlapping windows is an inadequate proxy for benchmark size. They do not isolate the effect of one extra source or replace evaluation on fresh sources. [Source breadth outputs](../../reports/autonomous_performance_investigation_v1/source_breadth_followup.json)

## RQ1. What the completed circuit comparison supports

The previous 24 matched fits controlled the architecture within B3 and QSAL across three seeds. Active B3 was slightly worse than frozen (+0.000149) and classical (+0.000467) on seed-averaged confirmation joint MSE. Its advantage against nonentangling was concentrated in one seed. Active QSAL averaged slightly better than frozen (−0.000156) but reversed in seed 42. The QSAL classical map had lower confirmation joint MSE in all three seeds. Neither topology passed the within-topology quantum attribution gate. All comparable neural mean confirmation scores lost to the fit-only ridge persistence result on those keys. This supports a bounded negative result for the tested attribution protocol. It does not establish a universal circuit limit. The current evidence favors addressing input support and source coverage before another simulator sweep. A further circuit comparison would need a new testable question, such as a subgroup on independently verified representations with a baseline-passing level signal. [Three-seed attribution](Training_Generalization_Forecasting_and_Quantum_Attribution_v1.md)

## Decisions before final thesis submission

1. **RQ2:** Include schedule-only CASE and pooled ridge OMG as primary references, with uncertainty by person or source. Use source breadth before increasing overlap density where feasible. Treat the guarded CASE clip effect and extreme feature distributions as evidence against relying on retrospective or stimulus-familiar scores for broad deployment. A future validation should reserve independent stimuli and people, and ideally obtain playback events before making playback-relative claims.
2. **RQ3:** Present evidence for persistent levels separately from prediction of changes. Keep predicted-current hold and zero change as mandatory deployment-compatible references. Use separately labeled observed-current hold to quantify task difficulty and develop the recognition bottleneck. A stronger forecast claim needs transferable change skill on independently timed targets and validation groups. These probes cannot establish a predictive ceiling.
3. **RQ1:** Retain the completed within-topology controls, negative findings and numerical bounds. Do not select a favorable seed or combine rankings across CASE historical, guarded CASE and native OMG protocols. No further quantum sweep is warranted for the present question and inputs.

The verified implementation handoff is an optional paired CPU evaluation suite and train-only extrapolation safeguards for diagnostic baselines. No variant passed the promotion requirements for a production architecture or loss. All development cohorts were drawn from previously used groups. None is a fresh sealed holdout.

## Reproduction and publication

Experiment plans and decision log record the primary hypotheses and the two distinct follow-ups. The CPU analysis ran on `zits-slurmworker2`. Jobs **13335**, **13338** and **13340** completed in **60 s**, **59 s** and **9 s**, respectively. GPU allocation was **0 minutes**. **63 focused tests passed**, including checks for preserving masked observations under shuffling, zeroing unknown clip identities, fitting bounds on fit inputs only and preserving exact breadth budgets. No new weight files were produced. Prior production checkpoint and metric links identify the archived evidence used here. Both branch tips and source/configuration hashes are in machine-readable provenance. The primary source code and plans were kept separate from the two result-informed follow-ups.

Use a fresh private output directory and the thesis Python environment. Run the initial worker before submitting the two follow-ups.

```bash
sbatch slurm/autonomous_performance.sbatch "$PWD" "$PROJECT_PYTHON" "$CASE_RAW" "$OMG_DEV" "$PRIVATE/study"
sbatch slurm/autonomous_case_extrapolation.sbatch "$PWD" "$PROJECT_PYTHON" "$CASE_RAW" "$PRIVATE/study/case.json" "$PRIVATE/robust.json"
sbatch slurm/autonomous_omg_breadth.sbatch "$PWD" "$PROJECT_PYTHON" "$OMG_DEV" "$PRIVATE/study/omg.json" "$PRIVATE/breadth.json"
"$PROJECT_PYTHON" -B -m tools.diagnostics.assemble_autonomous_performance "$PRIVATE/study" "$FRESH_REPORT" --robust "$PRIVATE/robust.json" --breadth "$PRIVATE/breadth.json"
```

[Held-group plot](../../reports/autonomous_performance_investigation_v1/held_group_errors.svg) · [Decision log](../../reports/autonomous_performance_investigation_v1/decision_log.json) · [Provenance](../../reports/autonomous_performance_investigation_v1/provenance.json) · [Resources](../../reports/autonomous_performance_investigation_v1/resources.json) · [Prior checkpoint manifest](../../reports/training_generalization_quantum_attribution_v1/checkpoint_manifest.json)
