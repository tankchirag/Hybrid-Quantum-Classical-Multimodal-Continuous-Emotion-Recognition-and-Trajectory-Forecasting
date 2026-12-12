# EPiC four-method execution, failures and recoveries

## Scientific decisions

- Retained the pilot window and optimization recipe to isolate major pipeline changes and preserve its interpretation. Used all five folds with one seed. Fold 0 carries the known B2 test exposure, and the result table also gives folds 1–4 alone.
- Used training-side participant validation for checkpoint selection and queued test scoring only after all training had locked checkpoints.
- Kept the original local metric as a sensitivity analysis. Added the recovered organizer metric on identical predictions, without retraining or changing any checkpoint.
- Replayed archived VSL outputs under the organizer metric. Exact VSL training remains unresolved, and model features, context and architecture differ from this thesis experiment.
- Left guarded causal CASE and forecasting studies independent. No extra causal or forecasting training ran for this milestone.

## Failures and recoveries

| Check or attempt | Observed result and handling |
|---|---|
| 14500–14503, initial CPU preparation | Exit 2. CLI rejected `--fold` and `--inner-people`. The stage logic already supported them, but the scripted parser edit missed the actual line formatting. Added the parser declarations and an executable help regression. Explicitly verified the CLI before resubmitting. No recordings were processed by these failed commands. |
| 14505–14506, first GPU submissions | Cancelled before allocation after the prerequisite failures. No GPU runtime or weights from these attempts. |
| 14504, CPU interface and scorer preflight | Passed 14 tests. An existing QSAL test warns about converting a gradient-tracking tensor to a scalar. The genuine gradient paths and recognition contracts passed. |
| 14507–14510, corrected preparation | Completed. Produced new fold-specific prep manifests and reused the prior fold 0 preparation read-only. |
| Scheduler accounting under default sandbox | The default sandbox denied connecting to Slurm's local accounting socket. Authorized scheduler queries recovered state and resource provenance. |
| Public scorer discovery | Earlier GitHub and standard OSF checks left the exact scorer unresolved. OSF's public children API exposed its Scoring component. Download, SHA verification and Git bundle clone succeeded. |
| First organizer dependency probe | The thesis Python environment lacked `benedict`. Installed the pinned package into scratch and replayed the VSL output with the original scorer unchanged. |
| Organizer versus pilot aggregation | Same test keys, different RMSE aggregation. Organizer averages clip RMSE within fold. The pilot pools squared errors within fold before taking their root. Both values are retained for transparency. |
| Historical test collection scope | The shared-framework validation uses the established CPU regression selection, excluding two standalone import-time encoder demo files, `tests/framework/test_ecg_encoder_contract.py` and `tests/framework/test_encoder_shapes.py`. The actual EPiC CPU interface checks explicitly exercise all four waveform models. |

The full run, histories, hashes, stdout and execution receipt are available in the persistent run directory in the [reproduction record](reproduction.md). Job allocation status and exit codes are in [Slurm accounting](slurm_accounting.psv).

## Completed execution

| Job | Stage | Wall time | Allocated resources |
|---|---|---:|---|
| 14511 | All 20 training runs | 00:09:19 | billing=4,cpu=4,gres/gpu:nvidia_a100_80gb_pcie=1,gres/gpu=1,mem=18G,node=1 |
| 14512 | All 20 native-key evaluations | 00:10:04 | billing=4,cpu=4,gres/gpu:nvidia_a100_80gb_pcie=1,gres/gpu=1,mem=18G,node=1 |
| 14513 | Independent score and provenance aggregation | 00:00:08 | billing=2,cpu=2,mem=8G,node=1 |
| 14514 | Organizer and archived VSL replay | 00:00:14 | billing=2,cpu=2,mem=4G,node=1 |
| 14515 | Research regression suite, 136 passed with one existing QSAL warning | 00:00:33 | billing=2,cpu=2,mem=10G,node=1 |

Final integration test, remote verification and archive digest are in the persistent execution receipt.
