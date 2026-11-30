# CASE-V1 Four-Method Benchmark Readiness and Reprovenance Freeze

**Record date:** 2026-11-28  
**Scope:** CASE Phase 1 primary B1/B2/B3/QSAL retrospective benchmark  
**Audit mode:** Read-only source/artifact inspection; no jobs submitted and no datasets, source code or checkpoints modified  
**Git branch:** `research/b2-generalisation`  
**Git HEAD:** `6225bebd9c5cbb4e1c67213c6bdf8f29fcfb09eb`

## 1. Executive decision

**Conditional GO** for preparing and preflighting the four-method CASE-V1 benchmark.

**No-GO** for proceeding directly to five-fold full training.

> **Current-source addendum (2026-11-30):** Sections 2 and 14 below describe
> the repository snapshot inspected on 2026-11-28 (HEAD
> `6225bebd9c5cbb4e1c67213c6bdf8f29fcfb09eb`). The current checkout is branch
> `research/b2-generalisation`, HEAD
> `a105fc62e6a6ab62dbcc39309225cca0b817ceb3`. The CASE adapter and unified
> four-method runner are now tracked and clean at that HEAD; the historical
> statement that the runner is untracked is no longer current. This resolves
> the source-tracking issue for the present checkout, not the provenance gap
> for older checkpoints or run artifacts. The current runner's protocol
> ledger still does not hash every input-critical source (including the CASE
> adapter and all fusion/quantum implementations), so old results must not be
> treated as reproducible from the current HEAD without matching run records.
> This addendum is a source-state update, not a new performance audit or
> training run.

The frozen CASE-V1 scientific protocol is consistent with the unified runner. Existing B1 Fold 1 and B2 Fold 1 runs share a unified runner, fold manifest, seed and MSE checkpoint objective. B3 and QSAL have passed smoke tests but do not have comparable completed unified Fold 1 runs.

The primary blockers identified in the 2026-11-28 repository snapshot were:

- the unified runner and most four-method supporting files were untracked in that snapshot (the current-source addendum above records that tracking is now resolved);
- the runner's artifact ledger does not hash the CASE adapter or all fusion/quantum source files;
- the exact source revision/provenance of existing B1/B2 run artifacts is therefore not fully reproducible;
- B3/QSAL need bounded matched pilot measurements before full training;
- one fixed seed and a three-epoch budget are preliminary, not evidence of architectural superiority.

## 2. Verified repository state

### 2.1 Relevant working-tree changes

The repository has one relevant uncommitted source diff:

- [datasets/adapters/case_training_adapter.py](../../datasets/adapters/case_training_adapter.py:74) changed from using `y[0, :]` to `label_history[-1, :]` for recognition.
- [quantum/unified_pqc.py](../../quantum/unified_pqc.py:197) contains the batched, differentiable CPU-simulator/restore-device implementation.

The current working tree also contains untracked:

- [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py)
- [training/train_case_b2_fixed_mse_safe.py](../../training/train_case_b2_fixed_mse_safe.py)
- [training/train_case_b2_fixed_no_history.py](../../training/train_case_b2_fixed_no_history.py)
- [slurm/case_four_method_train.sbatch](../../slurm/case_four_method_train.sbatch)
- all four-method smoke and fold-run directories

Therefore no exact-source claim should treat the unified runner as committed repository code.

**Verified working source:** the files currently present and the hashes listed in this report.

**Committed source:** Git HEAD alone does not contain an authoritative unified four-method runner freeze.

## 3. CASE-V1 protocol enforcement

The unified runner:

- disables `history.enabled` and `history_encoder.enabled` at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:38);
- rejects ground-truth history at model construction at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:91);
- validates the final historical label as the recognition target at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:100);
- requires 20 forecast points and 120 history points at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:54);
- requires exactly the eight CASE channels at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:58);
- checks full train/validation window counts at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:136);
- performs one full MSE backward probe and finite fusion-gradient check at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:161);
- requires at least 893 validation batches before selecting a run result at [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:220).

The dataset adapter sets:

- recognition Valence/Arousal to `label_history[-1]` at [datasets/adapters/case_training_adapter.py](../../datasets/adapters/case_training_adapter.py:74);
- the forecast array to all 20 points in `y` at [datasets/adapters/case_training_adapter.py](../../datasets/adapters/case_training_adapter.py:66);
- exactly the eight CASE physiological modality arrays at [datasets/adapters/case_training_adapter.py](../../datasets/adapters/case_training_adapter.py:91).

No wrapper can add emotion history in the unified run: B1/B2/B3/QSAL receive runner configuration with history and history_encoder disabled, and their forward methods call the temporal model with `label_history=None`.

Relevant wrapper evidence:

- B1: [models/wrappers/baseline_b1.py](../../models/wrappers/baseline_b1.py:731)
- B2: [models/wrappers/baseline_b2.py](../../models/wrappers/baseline_b2.py:706)
- B3: [models/wrappers/baseline_b3.py](../../models/wrappers/baseline_b3.py:789)
- QSAL: [models/wrappers/qsal.py](../../models/wrappers/qsal.py:805)

The runner does not remove the remaining `source: ground_truth` text in the copied YAML dictionaries, but it disables the modules that consume it. The enforced runtime fact is module-level no-history, not the YAML text alone.

## 4. Loss and checkpoint selection

The unified objective is the sum of four MSE terms:

- valence recognition MSE;
- arousal recognition MSE;
- all 20 valence forecast points;
- all 20 arousal forecast points.

Implementation:

- [training/train_case_b2_fixed_mse_safe.py](../../training/train_case_b2_fixed_mse_safe.py:27)

The validation metric accumulator calculates moments over all validation predictions and targets before CCC/MSE/RMSE computation:

- [training/train_case_b2_fixed_mse_safe.py](../../training/train_case_b2_fixed_mse_safe.py:51)
- [training/train_case_b2_fixed_mse_safe.py](../../training/train_case_b2_fixed_mse_safe.py:138)

The checkpoint is selected as the minimum combined validation MSE from the complete epoch history:

- [training/train_case_four_method_cv.py](../../training/train_case_four_method_cv.py:220)

This is a verified implementation choice for the unified runner.

## 5. Fold and sealed-test protocol

The existing fold manifest is:

- [runs/case_b2_cv_folds/20261126/fold_manifest.json](../../runs/case_b2_cv_folds/20261126/fold_manifest.json)
- SHA-256: `29b118e1fe170c0fed010a805fa9eac2fc017ebba64527035eebee29804af212`

The manifest:

- uses participants 1-25 for development;
- uses five validation groups of five participants;
- uses 20 training participants and five held-out validation participants per fold;
- uses 160 training NPZ files and 40 validation NPZ files per fold;
- states `test_set_accessed: false`;
- points folds to symlinks of the same CASE-V1 processed sample files.

Participants 26-30 are not included in the development manifest.

## 6. Existing B1 and B2 Fold 1 provenance

### 6.1 Shared provenance

Both existing unified artifacts:

- use fold 1, validation participants 1-5;
- use training participants 6-25;
- use fold manifest SHA-256 `29b118e1fe170c0fed010a805fa9eac2fc017ebba64527035eebee29804af212`;
- use seed 42;
- use batch size 8;
- use learning rate `1e-4`;
- use weight decay `1e-4`;
- use gradient clipping 0.5;
- use MSE-only loss;
- use global sum of recognition/forecast channel MSE for validation selection;
- use no-ground-truth-history configuration;
- use full 893 validation batches;
- report `test_set_accessed: false`.

Relevant artifacts:

- B1 summary: [runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/summary.json](../../runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/summary.json)
- B1 protocol: [runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/protocol.json](../../runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/protocol.json)
- B1 config: [runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/config_used.json](../../runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/config_used.json)
- B1 checkpoint: [runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/best.pt](../../runs/case_four_method_cv/b1/fold_01/20261127_224353_004272/best.pt)
- B2 summary: [runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/summary.json](../../runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/summary.json)
- B2 protocol: [runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/protocol.json](../../runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/protocol.json)
- B2 config: [runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/config_used.json](../../runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/config_used.json)
- B2 checkpoint: [runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/best.pt](../../runs/case_four_method_cv/b2/fold_01/20261128_121138_003033/best.pt)

### 6.2 Known source hashes

The run protocols record the following current exact hashes:

| File | B1 protocol | B2 protocol |
|---|---|---|
| unified runner | `6a1bf3060700f2105ed018f417dc543e880482c1a4fdc33b572ea1cbad3f7133` | same |
| MSE trainer | `7f8a0fbbb8778c7b5e4f5cf65ed4710c79eee0a4721107cbde2f8827c39487fe` | same |
| no-history B2 helper | `48e7132a5f43cc66cf61e4161c55623bf3261d8367a0a1994a7bdf192ba6f68f` | same |
| B1 wrapper | `3f3cd80b5bb95133a9eda6e4ba9e1192cf2d5a8f1c29ab50e1af80a86141e5fd` | omitted |
| B2 wrapper | omitted | `908aaa0f51d8e99709ad7ba39a037f7e08c62ef59e9855c960cf879c63680e27` |

The hashes match the current working source for all recorded files.

### 6.3 Missing provenance

The protocols do not hash:

- `datasets/adapters/case_training_adapter.py`;
- `datasets/wrappers/case_training_dataset.py`;
- `datasets/preprocessing/temporal_contract.py`;
- `models/fusion/classical_fusion.py`;
- `models/fusion/unified_concat_fusion.py`;
- `quantum/unified_pqc.py`;
- Git commit and worktree dirty state;
- Python/PennyLane/PyTorch environment hashes;
- SLURM job ID and GPU allocation;
- actual NPZ SHA-256 set.

At the 2026-11-28 audit snapshot, the adapter was uncommitted and was identified
as the source of the final-observation target. It is tracked at the
2026-11-30 HEAD noted above; this does not establish which source revision
produced historical checkpoints.

**Classification:**

- **B1 Fold 1:** protocol-compatible unified-runner result; preliminary until adapter and Git provenance are frozen.
- **B2 Fold 1:** protocol-compatible unified-runner result; preliminary until adapter and Git provenance are frozen.
- Neither result is evidence of five-fold comparative superiority.

### 6.4 Measured Fold 1 results

These are existing measured preliminary results, not performance claims for the four-method experiment.

B1:

- best epoch: 3;
- combined validation MSE: `0.7313102516235387`.

B2:

- best epoch: 1;
- combined validation MSE: `0.7345069940044897`.

The two existing runs are close in one fold, but fold 1 alone is not enough to compare architectures.

## 7. B1/B2 existing-run compatibility

### Compatible elements

- participant fold;
- full 7140-window validation;
- no history modules;
- 120 history steps;
- 20 forecast steps;
- batch size;
- seed;
- optimizer;
- learning rate;
- weight decay;
- gradient clipping;
- MSE-only objective;
- global combined-MSE selection;
- same CASE-V1 NPZ files.

### Differences that need control

- B1 config retains `training.patience: 10`; B2 retains `training.patience: 15`, inherited by the unified config in their saved files.
- The unified runner currently passes both values to the trainer, so patience differs between B1 and B2 despite a three-epoch run.
- B1 and B2 use different model-specific fusion implementations, as intended.
- B2 uses `FixedNoHistoryB2`, which explicitly registers the concat projection before optimizer construction.
- The fixed subclass is not a third preprocessing or target change.

For the primary frozen three-epoch benchmark, this patience difference is not reached because three epochs are below both thresholds, but it must be standardized or explicitly reported if longer robustness or primary budgets are added.

## 8. Quantum implementation readiness

### 8.1 B3

[models/wrappers/baseline_b3.py](../../models/wrappers/baseline_b3.py:648) constructs a unified entangled PQC fusion.

The B3 config:

- 4 qubits;
- depth 3;
- `default.qubit`;
- `diff_method: backprop`;
- eight active CASE modalities.

The unified PQC:

- executes a batched four-qubit circuit;
- preserves `theta` and `phi` gradients;
- moves simulator tensors to CPU and restores outputs to the caller device at [quantum/unified_pqc.py](../../quantum/unified_pqc.py:197).

The existing B3 Fold 1 smoke passed with nonzero fusion and quantum parameter gradients.

### 8.2 QSAL

[models/wrappers/qsal.py](../../models/wrappers/qsal.py:650) constructs QSAL fusion with all active CASE sources.

QSAL config:

- 4 qubits;
- circuit depth 3;
- `default.qubit`;
- `diff_method: backprop`;
- independent Q/K/V PQCs.

All eight source names and order are propagated into [models/fusion/qsal_fusion.py](../../models/fusion/qsal_fusion.py:178), and separate Q, K and V circuits are created.

The existing QSAL Fold 1 smoke passed with nonzero quantum and fusion gradients.

### 8.3 Successful fixes that must be preserved

Do not revert:

- batched `UnifiedPQC` execution;
- CPU-simulator tensor movement with retained autograd;
- output transfer back to the PyTorch/accelerator device;
- independent QSAL Q/K/V parameter registration;
- configured all-eight-source propagation;
- finite-gradient registration guards in the unified runner.

### 8.4 Runtime pilot limit

The existing runtime package measures only synthetic T=2 or explicitly requested temporal length. It does not use real CASE NPZ data or the real MSE training objective.

The package does measure:

- synchronized forward time;
- forward/backward time;
- loss time;
- backward time;
- peak CUDA memory;
- nvidia-smi sample;
- finite required gradients;
- source-input gradients;
- QNode calls and component timings.

Documentation: [tools/runtime_profiling/README.md](../../tools/runtime_profiling/README.md)

It is appropriate for a bounded readiness pilot at T=120, but it does not establish a full-epoch duration.

## 9. Frozen experimental configuration

| Item | Frozen primary CASE-V1 setting |
|---|---|
| Dataset | Existing CASE-V1 NPZ archive |
| Modalities | ECG, BVP, GSR, RESP, SKT, EMG-ZYGO, EMG-CORU, EMG-TRAP |
| History | 120 observed 2-Hz steps / 60 seconds |
| Recognition target | Final observed valence/arousal in history |
| Forecast target | 20 steps / 10 seconds immediately after history |
| Emotion history input | Disabled; no ground-truth VA history |
| Normalization | Existing full-subject z-score CASE-V1 |
| Preprocessing | Existing direct 2-Hz interpolation; acknowledged limitation |
| Development subjects | 1-25, five disjoint folds |
| Sealed subjects | 26-30, excluded from selection and diagnosis |
| Loss | Sum of recognition V/A MSE plus forecast V/A MSE |
| Checkpoint selection | Minimum full-validation combined MSE |
| Validation aggregation | Global moments over all 7140 validation windows |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | `1e-4` |
| Weight decay | `1e-4` |
| Gradient clipping | 0.5 |
| Seed | 42 |
| Scheduler | Reduce-on-plateau, patience 3 |
| Fixed primary budget | 3 epochs |
| Patience | Standardize before extending beyond 3 epochs |

The 3-epoch setting should be described as a **preliminary fixed-budget benchmark**, not a biologically or architecturally converged primary result.

It may be used for the initial four-method matched Fold 1 pilot. It must not be presented as a final capacity-saturation comparison.

## 10. Repeated-seed and robustness policy

### Essential primary experiment

Before claiming robust architecture differences:

- freeze source and dataset provenance;
- run seed 42 for B1/B2/B3/QSAL across folds 1-5;
- retain 3 epochs as the fixed preliminary budget;
- use identical checkpoint-selection logic;
- report fold means and sample variability descriptively.

### Optional robustness checks

After the fixed-budget primary experiment:

- repeat the complete set or selected folds with one additional fixed seed, such as 43;
- increase epochs only as a separate predefined experiment;
- add compute-matched or parameter-matched analyses rather than silently changing B2 only;
- evaluate convergence-sensitive models only after the primary result.

The primary experiment and robustness study must not be mixed into one aggregate.

## 11. Meaningful-learning evaluation

Reuse existing diagnostic infrastructure rather than create duplicate implementations.

### Existing reusable scripts

- [tools/diagnostics/evaluate_case_b2_subject_generalization.py](../../tools/diagnostics/evaluate_case_b2_subject_generalization.py) calculates:
  - recognition MSE/CCC/RMSE;
  - forecast MSE/CCC/RMSE;
  - input-matched recognition hold;
  - per-horizon forecast MSE/CCC;
  - within-horizon change from first forecast point;
  - participant-level metrics.
- [tools/diagnostics/evaluate_case_b2_grouped_cv_trajectories.py](../../tools/diagnostics/evaluate_case_b2_grouped_cv_trajectories.py) verifies all five B2 folds, recomputes checkpoint MSE and reports fold/subject/horizon trajectory metrics.
- [tools/diagnostics/evaluate_case_b2_fixed.py](../../tools/diagnostics/evaluate_case_b2_fixed.py) provides fixed-no-history checkpoint diagnostics and global/per-horizon horizons.

### Missing generalization baseline

No existing script is currently generic enough to calculate a constant-mean recognition baseline for all four methods.

Constant-mean baselines should be obtained from the development validation truth:

- overall mean valence/arousal;
- optionally training-fold mean valence/arousal;
- optionally participant/stimulus baselines only in a separately defined ablation.

These must be computed from training data before validation and must not tune on held-out validation participants.

### Four-method reuse requirement

Before evaluating B1/B3/QSAL, the existing B2 subject-generalization implementation should be generalized by configuration/model class or a thin shared wrapper. It currently creates `FixedNoHistoryB2`, so it is not directly reusable for all four models.

The B2 five-fold trajectory script also hardcodes `FixedNoHistoryB2`; it should not be silently used to interpret B1/B3/QSAL.

## 12. B3/QSAL bounded pilot recommendations

### Pilot A: unified smoke pilot

Use the current unified runner for each quantum method:

```bash
python -m training.train_case_four_method_cv --method b3 --fold 1 --smoke --batch-size 8
python -m training.train_case_four_method_cv --method qsal --fold 1 --smoke --batch-size 8
```

This verifies:

- model construction;
- no-history enforcement;
- target shapes;
- finite forward/backward/loss;
- trainable fusion and quantum parameter gradients;
- parameter registration.

It does not measure realistic step time or full validation.

### Pilot B: T=120 runtime profile

Use the existing runtime profiler with exact temporal length 120:

```bash
python -m tools.runtime_profiling.cli profile \
  --model b3 --config configs/case_b3.yaml --temporal-length 120 \
  --warmup-runs 1 --measurement-runs 3 \
  --output artifacts/case_v1_pilot/b3-fold1-T120.json

python -m tools.runtime_profiling.cli profile \
  --model qsal --config configs/case_qsal.yaml --temporal-length 120 \
  --warmup-runs 1 --measurement-runs 3 \
  --output artifacts/case_v1_pilot/qsal-fold1-T120.json
```

Record:

- forward median;
- one-pass forward/loss/backward total;
- peak CUDA allocated/reserved memory;
- nvidia-smi memory;
- GPU utilization;
- finite required gradients;
- source-input gradients;
- QNode calls;
- component/QNode timing.

This is synthetic-batch profiling, not a CASE Fold 1 learning run.

### Pilot C: bounded real-CASE training pilot

After explicit approval, the recommended one-fold bounded run is:

```bash
python -u -m training.train_case_four_method_cv \
  --method b3 --fold 1 --train --epochs 1 \
  --batch-size 8 --lr 0.0001 --clip 0.5 --weight-decay 0.0001

python -u -m training.train_case_four_method_cv \
  --method qsal --fold 1 --train --epochs 1 \
  --batch-size 8 --lr 0.0001 --clip 0.5 --weight-decay 0.0001
```

The one-epoch run is still expensive and must not be assumed to be a training-complete benchmark.

It should measure:

- wall time per 250 training batches;
- wall time for the complete training epoch;
- full 893-batch validation epoch;
- peak GPU memory;
- finite loss/gradients/parameters;
- complete history and metrics;
- best checkpoint provenance.

Estimated full epoch feasibility can be extrapolated only from measured step and epoch data, never from the T=120 synthetic profile alone.

## 13. Required HPC commands

### Preflight

```bash
python -m training.train_case_four_method_cv --method b1 --fold 1
python -m training.train_case_four_method_cv --method b2 --fold 1
python -m training.train_case_four_method_cv --method b3 --fold 1
python -m training.train_case_four_method_cv --method qsal --fold 1
```

### Smoke

```bash
python -m training.train_case_four_method_cv --method b1 --fold 1 --smoke --batch-size 1
python -m training.train_case_four_method_cv --method b2 --fold 1 --smoke --batch-size 1
python -m training.train_case_four_method_cv --method b3 --fold 1 --smoke --batch-size 1
python -m training.train_case_four_method_cv --method qsal --fold 1 --smoke --batch-size 1
```

### Existing SLURM launcher

The current SLURM launcher requires `METHOD` and `FOLD` environment variables:

```bash
sbatch --export=METHOD=b3,FOLD=1 slurm/case_four_method_train.sbatch
sbatch --export=METHOD=qsal,FOLD=1 slurm/case_four_method_train.sbatch
```

These commands contain `--train --epochs 3` and are not to be submitted until explicit approval.

## 14. Genuine blocking issues

1. **Historical run artifacts do not contain a complete source/provenance freeze.** The current runner and adapter are tracked at the 2026-11-30 HEAD, but the runner's artifact ledger omits the adapter and key fusion/quantum source hashes.
2. **NPZ and environment provenance are not captured in existing B1/B2 protocols.**
3. **B3/QSAL full unified CASE-V1 runs are absent.**
4. **Three epochs are only a fixed preliminary budget.**
5. **Patience differs in saved B1/B2 configs and would need standardization beyond three epochs.**
6. **Existing B1/B2 evaluation scripts and trajectory scripts are partly B2-specific.**

## 15. Acknowledged non-blocking limitations

1. CASE-V1 is retrospective due to full-subject z-score normalization.
2. CASE-V1 lacks explicit physiological anti-alias filtering.
3. CASE-V1 2-Hz data cannot preserve ECG/BVP/EMG rapid morphology.
4. Aliasing impact on performance is unquantified.
5. CASE-V1 uses seen stimuli; participants 1-25 and 26-30 are held out, but stimulus identities are shared.
6. Three epochs may not measure converged learning.
7. Pooled overlapping-window CCC is not a sufficient trajectory-forecast quality metric.

These limitations are documented and do not prevent a controlled identical-input comparison. They prevent unsupported real-time or high-frequency physiological claims.

## 16. Final readiness result

**CONDITIONAL GO**

The four-method CASE-V1 runner is ready for source freeze, preflight and bounded quantum profiling.

The next valid HPC sequence is:

1. freeze Git/working-source provenance and complete the artifact ledger;
2. run read-only/preflight and four smoke probes;
3. run bounded B3/QSAL T=120 profile pilots;
4. with explicit approval, run bounded one-epoch B3/QSAL Fold 1 pilots;
5. only then decide whether to run the fixed three-epoch matched four-method Fold 1 and subsequent CV.

**No-GO** for full five-fold training at this time because source/provenance freeze and matched complete quantum evidence are incomplete.
