# CASE-V1 B2 H1 — Professional Evaluation Protocol

## Scope and objective

Evaluate the **already-trained** B2 H1 (`TargetSafeHistoryB2`) best checkpoint on the **development Fold 1** validation participants 1–5. The sealed participants 26–30 are never loaded. No training, checkpoint overwrite, or dataset mutation is required.

## Research questions

1. Does H1 outperform the **information-matched** `y_(t−1)` oracle-persistence baseline in recognition and 20-step forecasting?
2. Does H1 predict **within-horizon emotion changes**, measured by change CCC and model/true delta SD ratio?
3. Does H1 outperform its own **recognition-hold** forecasting baseline?
4. How do errors vary by participant and forecast horizon?
5. Does re-evaluation of the best checkpoint reproduce the saved combined validation MSE?

## Model information budget

- Physiology: 120 sampled steps, eight CASE channels.
- Historical annotated VA: 119 steps up to and including `t−1`, exclusive of recognition target `y_t`.
- Current recognition target: `y_t`.
- Future targets: 20 points from `t+1` to `t+20`.
- History encoder: existing two-layer GRU, ratio 4, latent history dimension 64.
- **H1 is oracle-history, not a causal predicted-history deployment evaluation.**

## Outputs

- `evaluation.json`: all global, participant and step-level metrics, provenance and caveats.
- `per_subject.csv`: held-out participant metrics for valence and arousal.
- `per_horizon.csv`: model/persistence/recognition-hold MSE for steps 1–20.
- `thesis_report.md`: automatically generated concise thesis-ready descriptive report.

## Definitions

- **Global four-term MSE:** recognition valence + recognition arousal + forecast valence + forecast arousal, with each individual term averaged across its relevant observations.
- **Within-horizon changes:** `prediction[:, k] - prediction[:, 0]` for future steps k=2..20. Same definition for the ground truth; k=1 excluded because its delta is identically zero.
- **Change CCC:** Lin's CCC computed by pooling differences across all validation windows and change steps. Because windows overlap, the observations are not statistically independent.
- **Delta variability ratio:** standard deviation of predicted deltas / standard deviation of true deltas.
- **Oracle persistence:** forecast constant `y_(t-1)`, the exact latest annotation legally supplied to H1.
- **Recognition hold:** forecast constant H1's own recognition prediction; available to physiology-only models, but not an information-matched baseline for H1.
- **Horizon-specific metrics:** across all windows separately at each future step.

## Validation gates

1. Exact existing checkpoint shape and strict loading of `model_state_dict`.
2. The H1 source hashes in `protocol.json` match live sources before evaluation.
3. Fold-manifest checksum and participant membership match saved experiment.
4. Sequential, non-truncated validation sampler and verified window-to-subject mapping.
5. Full 7140 development-fold windows evaluated.
6. Recomputed combined MSE matches saved best-validation MSE within `1e-4`.
7. Output directories are timestamped and never reused.

## Scientific limitations

- Annotated emotion histories are privileged oracle information. Historical ground-truth access can dominate physiology-only information.
- This experiment is on **one** development fold, and the checkpoint was selected using validation metrics from the same fold.
- Subject-disjoint evaluation is **not** unseen-stimulus evaluation; stimulus-video identities are shared across folds.
- CASE-V1 downsampling and full-subject normalization were previously frozen and are not modified here.
- Predictions need not improve over persistence merely because they have high absolute CCC.
- No final statistical significance or deployment claims should be made from these metrics alone.

## Follow-on experiments

After interpreting H1 Fold 1 trajectory metrics, run H1 on all five development folds and compare paired fold-level metrics with existing H0, then investigate causal predicted-history H2 and/or trajectory-aware objectives as **separate** experiments.
