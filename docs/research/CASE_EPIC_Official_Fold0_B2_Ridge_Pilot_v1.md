# CASE–EPiC official fold 0 B2 and ridge pilot

One prespecified official development fold and one seed (42) completed. The pilot used B2 H0, held the eight-channel time contract fixed, used only current VA MSE, and retained the original forecast head with zero forecast loss. Stage C trains on revised official permissions and is separate from all earlier guarded studies. Stage D was deferred because sound local scoring is established but authoritative scorer parity is unresolved. The synthetic compatibility checks exercised all four genuine production fusions. There is no trained four-method ranking from this milestone.

## Held scores

| Method | Valence RMSE / CCC / MAE | Arousal RMSE / CCC / MAE |
|---|---:|---:|
| b2 | 1.68505 / 0.10134 / 1.17731 | 1.96361 / 0.11261 / 1.48710 |
| mean | 1.76362 / -0.00000 / 1.25890 | 2.04391 / 0.00000 / 1.53937 |
| eda_ridge | 1.71542 / 0.06414 / 1.25882 | 1.95717 / 0.09515 / 1.45907 |
| all_ridge | 1.58578 / 0.24689 / 1.19854 | 1.88163 / 0.20349 / 1.44990 |

These are released-scale pooled metrics from all 28,848 timestamps of the six official test participants. Their keys join one-to-one with the official targets. Test predictions and labels are stored privately. An independent NumPy recomputation passed for RMSE and MAE. MSE and per-person metrics are in the [results JSON](../../reports/case_epic_official_v1/pilot_metrics.json).

The six-person bootstrap of B2 minus EDA ridge macro MSE gives valence -0.10325 [-0.32468, +0.08948] and arousal +0.02525 [-0.17377, +0.18819]. These intervals are descriptive for six people and one seed. [Participant bootstrap](../../reports/case_epic_official_v1/participant_bootstrap.json)

## Training and reproduction

epoch 1 fit normalized batch mean MSE 0.08835, inner summed VA macro MSE 4.95367; epoch 2 fit normalized batch mean MSE 0.07837, inner summed VA macro MSE 4.16350; epoch 3 fit normalized batch mean MSE 0.07147, inner summed VA macro MSE 4.11251. Epoch 3 won by inner participant-macro recognition MSE. The checkpoint was frozen and hashed before the separate scoring job. The model had 8,123,204 parameters, including preserved forecast components. The trainer used 11.19 seconds measured inside the run on NVIDIA A100 80GB PCIe. Raw checkpoint `/hpc/faststorage/chandrayan/experiments/case_epic_official_v1.nFohrqh7/b2_train/epoch_3.pt`, SHA-256 `c8a3a2b567f1d5671ab91489b320cf4df94f5f3601468fbd4cb7e6682273b714`. [Training lock](../../reports/case_epic_official_v1/training_lock.json) · [Scoring receipt](../../reports/case_epic_official_v1/scoring_receipt.json)

Use the versioned config `configs/case_epic_official_v1.json` and `training.case_epic_official` with stages prepare, train and evaluate. The fit and score jobs are separate, and evaluation requires the locked checkpoint and same preparation hash. Consult the HPC execution update for exact worker commands. The comparison with published VSL remains literature-only because this is one fold and a documented local scorer.
