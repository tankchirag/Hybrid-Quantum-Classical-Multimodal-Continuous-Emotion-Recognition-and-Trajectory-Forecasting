# EPiC training adequacy artifacts, job record and reproduction

The historical benchmark is frozen at integration revision `8f03587bd3b65b1752677c44b31d5cff9e3c0e8f`. The new development worker source is recorded in `execution_sha.txt` at the new run root. The persistent run is `/hpc/faststorage/chandrayan/experiments/case_epic_adequacy_v1.IXTFaEcu`, and the read-only historical run is `/hpc/faststorage/chandrayan/experiments/case_epic_four_method_v1.yludzwvX`. Only aggregates, checkpoint digests, fold provenance and research documentation go in Git. Neither run's raw arrays, predictions or weights are included in the thesis documentation ZIP.

| Artifact | Contents |
|---|---|
| `weights.json` | All 60 epoch file names, byte counts, complete SHA-256, layer-level changes, circuit-gradient probe, initial block digests and selected epochs |
| `replay.json` | Full native-key historical replay differences for each of the 20 fits |
| `organizer_metrics.csv` | Organizer scores of the regenerated historical predictions |
| `organizer_reference.json` | Replayed archived VSL and archived external scores |
| `dynamics.json` | Per-method/fold within-clip variance, correlations and error decomposition |
| `participant_summary.json` | Aggregate per-person centered tracking and fit-mean error comparisons |
| `convergence.csv` | All new epochs, original-scale and normalized metrics, and selected epochs |
| `convergence.pdf` in the persistent run | Four-method training-loss and inner-validation curves with selected epochs marked |
| `development.json` | Train/inner counts, gradient telemetry, exact optimizer step count, normalizer, checkpoint digests and runtime |
| `inner_controls.json` | Paired common-grid historical and new model results, ridge baselines and time-shifted comparison |
| `slurm_accounting.psv` | Actual allocations, durations and return codes |

Restart into a fresh `NEW` experiment directory from the corresponding worktree. Let `PILOT` be the original official release directory containing the authorized Scenario 2 archive and ID map. Set `HISTORICAL` to the frozen three-epoch run. Execute via Slurm with one GPU per training/replay job.

```bash
export CASE_EPIC_EXECUTION_SHA=$(git rev-parse HEAD)
for path in "$HISTORICAL"/prepared_f* "$HISTORICAL"/train_f*; do
    ln -s "$path" "$NEW/${path##*/}"
done
bash slurm/case_epic_four_method.sbatch "$WORKTREE" "$PYTHON" "$NEW" evaluate
"$PYTHON" -m training.case_epic_adequacy prepare --archive "$PILOT/scenario_2_with_test.zip" \
    --mapping "$PILOT/id_map.json" --prior "$NEW/prepared_f1" --out "$NEW/development"
for method in b1 b2 b3 qsal; do
    # Submit each method separately with an after-success dependency on CPU preparation.
    bash slurm/case_epic_adequacy.sbatch "$WORKTREE" "$PYTHON" "$NEW" "$method"
done
for audit in weights dynamics replay participants; do
    # The replay verifier needs completion of full GPU historical evaluation.
    "$PYTHON" -m tools.diagnostics.case_epic_authenticity "$audit" \
      --historical "$HISTORICAL" --repeated "$NEW" --out "$NEW/$audit.json"
done
"$PYTHON" -m tools.diagnostics.case_epic_inner_controls --run "$NEW" --out "$NEW/inner_controls.json"
"$PYTHON" -m tools.diagnostics.case_epic_organizer_replay --run "$NEW" --organizer "$ORG" \
    --mapping "$PILOT/id_map.json" --out "$NEW/organizer_replay"
```

`ORG` is the organizer's scoring Git checkout at `dfb47e9354574ed46b8f55783ee95879e4df4ab5`. The previous milestone's isolated organizer dependencies can be reused read-only. The primary Python environment supplies PyTorch, NumPy, pandas, scikit-learn and tqdm. The replay additional dependency is python-benedict 0.30.0. Repository sources and scripts are revision-controlled. Development artifacts provide the selected checkpoint, manifest hashes and per-epoch telemetry. Restoring optimizer state and resuming mid-epoch are outside this trainer's contract.

## Failures and recoveries

- Historical replay job 14517 was submitted before the frozen inputs had been linked. The first fold command failed with `argument --inner-people: invalid int value: '--out'` following the missing manifest error. The job exited before generating predictions. I linked and checked the inputs read-only, then submitted 14518 into the new run directory. The old artifacts were untouched.
- The in-session web client could read the official competition repository and arXiv but returned an internal access error on the OSF scoring landing page. The previously recovered public bundle was available on HPC and matched the OSF SHA-256. Source and archived predictions were read from that copy.
- The organizer replay submission succeeded. An unrelated diagnostic `tail` in the same shell returned exit 1 because the weight audit stdout file had yet to appear. The accounting record shows each worker's actual exit code independently.
- An attempt to remove the control job’s wait on the unrelated final QSAL arm was rejected by Slurm with `Job dependency problem for job 14528`. The control kept its original after-success dependencies.
- Neither archived optimizer moments nor original per-minibatch gradient traces were saved. The audit uses saved tensor differences and a fresh gradient probe. Exact VSL model training remains unresolved.

The historical replay used a full NVIDIA A100 80 GB PCIe allocation. The four development workers each used a 2g.20gb partition of an A100 80 GB PCIe GPU. Timings are resource-specific. The Git remote checks, final integration suite and archive verification are in the execution receipt at the persistent run root.
