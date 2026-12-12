# EPiC Scenario 2 four-method benchmark reproducibility

The integrated starting revision was `572ed7334eb14259cde94652e575c1b9a9656a04`. Production train/evaluate jobs used `b51c46068a07b0909a617005e028eecb1572ed9e` with `configs/case_epic_four_method_v1.json`. The branch is `research/case-epic-four-method-v1`. The Slurm dispatcher prints the designated execution SHA and reads fixed preparation manifests. The worktree remained at that revision during job submission, and subsequent commits only touch diagnostics, packaging or documentation. Verify the execution SHA and manifest hashes before reproducing. The reproducible scientific results and full observations are in the [benchmark report](../../docs/research/CASE_EPIC_Five_Fold_Four_Method_Recognition_v1.md).

## Persistent evidence

The data and artifacts from the actual run remain under `/hpc/faststorage/chandrayan/experiments/case_epic_four_method_v1.yludzwvX`. Only aggregate tables and provenance are tracked. The release archive and the fold 0 preparation are reused from the prior official run `/hpc/faststorage/chandrayan/experiments/case_epic_official_v1.nFohrqh7`. Checkpoints, original labels, predictions and organizer bundle are stored in the experiment directories; the documentation ZIP is built from committed sources and Markdown.

| File | Contents |
|---|---|
| `fold_manifest_provenance.json` | Fit, inner and test participants, counts and preparation SHA-256 for each fold |
| `checkpoint_provenance.json` | Selected epoch/checkpoint digest and path relative to the run, config, fitted normalization, training seconds, GPU |
| `training_curves.csv` | All three epochs for each method and fold |
| `fold_metrics.csv` | Local pooled original-scale RMSE, CCC, MAE and macro participant RMSE |
| `aggregate_metrics.csv` | Original-scale pooled and mean-fold alternatives, CCC/MAE, with and without fold 0 |
| `organizer_metrics.csv` | Original organizer per-clip mean RMSE, by fold and summary |
| `participant_comparisons.json` | Paired MSE estimates and percentile bootstrap intervals |
| `organizer_reference.json` | Replayed VSL values and archived final submission scores |
| `slurm_accounting.psv` | Allocation, elapsed time, state and return code for each attempt |
| `execution_ledger.md` | Failures, recoveries and verification details |

## Launch protocol

Use the repository thesis Python environment on compute workers. Define `WORKTREE` at the execution revision, `PYTHON` as its worker interpreter, `PILOT` as the earlier official run and `RUN` as a fresh persistent run directory. The official archive/map can be reused read-only. Use an equivalent Slurm GPU queue with a single GPU and capture stdout for each job. For a newly reproduced fold 0, use the same prep command as folds 1–4 with `--fold 0 --inner-people 1 7 16 24`; the original benchmark reused the prepared fold 0 from the pilot.

```bash
cd "$WORKTREE"
export CASE_EPIC_EXECUTION_SHA=$(git rev-parse HEAD)
ln -s "$PILOT/prepared_v2" "$RUN/prepared_f0"
# Submit the following prepare command as a CPU job for each of the other folds.
# Inner IDs by fold: 1 -> 1 2 4 5; 2 -> 2 3 5 6; 3 -> 1 3 4 5; 4 -> 1 2 3 4.
"$PYTHON" -m training.case_epic_official prepare \
  --archive "$PILOT/scenario_2_with_test.zip" --mapping "$PILOT/id_map.json" \
  --metadata reports/case_epic_recognition_v1/official_fold_metadata.json \
  --fold "$FOLD" --inner-people "${INNER[@]}" --out "$RUN/prepared_f$FOLD"
TRAIN=$(sbatch --parsable --dependency="afterok:$CPU_TEST:$PREP1:$PREP2:$PREP3:$PREP4" \
  --partition=gpu --gres=gpu:1 --time=00:45:00 --output="$RUN/train_%j.log" \
  slurm/case_epic_four_method.sbatch "$WORKTREE" "$PYTHON" "$RUN" train)
SCORE=$(sbatch --parsable --dependency="afterok:$TRAIN" --partition=gpu --gres=gpu:1 \
  --time=00:45:00 --output="$RUN/evaluate_%j.log" \
  slurm/case_epic_four_method.sbatch "$WORKTREE" "$PYTHON" "$RUN" evaluate)
```

After successful scoring, run the following at the integrated research revision. `ORG` is a checkout of the public OSF scoring bundle linked in the benchmark report. The scorer environment must provide NumPy, pandas, scikit-learn, tqdm and python-benedict 0.30.0. This run used the thesis environment plus an isolated installation of python-benedict. Run the jobs with after-success dependencies to keep them independent of the client.

```bash
"$PYTHON" -m tools.diagnostics.case_epic_four_results --run "$RUN" --out "$RUN/summary"
"$PYTHON" -m tools.diagnostics.case_epic_organizer_replay \
  --organizer "$ORG" --mapping "$PILOT/id_map.json" --run "$RUN" --out "$RUN/organizer_replay"
```

The aggregator validates provenance and selected checkpoint SHA-256, performs independent NumPy RMSE calculations and verifies prediction keys, targets, participants and baseline outputs agree across methods. The organizer replay independently validates keys and exact score-file targets, compares its per-clip macro mean against NumPy, and replays VSL Attempt 3. No scorer writes into the organizer checkout.

Reference scorer runtime used Python 3.13.5, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, tqdm 4.70.1 and python-benedict 0.30.0. The thesis environment had PyTorch 2.15.0 and PennyLane 0.45.1. The scorer code was unchanged. Reproducing archived fold and scenario metrics at 10⁻¹² verifies results in this environment despite newer versions of several dependencies than the organizer's original pins.
