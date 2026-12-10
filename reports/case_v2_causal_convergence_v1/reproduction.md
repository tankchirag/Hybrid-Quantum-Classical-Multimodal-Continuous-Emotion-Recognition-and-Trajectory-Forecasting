# Reproduce guarded CASE-V2 full-traversal B2

Use the source revision from the checkpoint manifest and a fresh private output root. The verified prepared directory is /hpc/faststorage/chandrayan/experiments/case_v2_causal_full_coverage_v1.CKoU32qH/prepared. The previous run is its parent.

```bash
export CASE_WAVEFORM_GIT_SHA="$(git -C "$repo" rev-parse HEAD)"
sbatch --partition=gpu --gres=gpu:1 --time=00:35:00 \
  "$repo/slurm/case_causal_convergence.sbatch" "$repo" "$python" "$out" "$prepared"
```

Wait for all three locked selections. Run evaluation and publication on CPU compute workers from the research worktree. The evaluation checks hashes before inference and scores the selected, first-pass, two-pass and final policies. The cohort audit checks every waveform asset against its preparation manifest.

```bash
"$python" -m training.case_causal_convergence evaluate --config configs/case_causal_convergence_v1.json \
  --prepared "$prepared" --runs "$out" --out "$out/evaluation"
"$python" -m tools.diagnostics.case_causal_convergence_cohorts \
  --prepared "$prepared" --config configs/case_causal_convergence_v1.json --out "$out/cohort_audit.json"
"$python" -m tools.diagnostics.case_causal_convergence_results --run "$out" --previous "$previous" \
  --prepared "$prepared" --out "$out/published"
```

Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to one on CPU workers. All input artifacts are reused read-only. The manifest preserves selected-weight hashes, and the original trainer's best.pt and optimizer state remain archived with the run. The confirmation split is development-used. No commands open sealed participants.
