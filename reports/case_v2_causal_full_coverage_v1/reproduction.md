# Reproduce the CASE-V2 coverage study

Start with the exact source commits and environment from the machine-readable records. Set `CASE_WAVEFORM_GIT_SHA` to the clean worktree revision used for each worker. Keep the original artifacts intact. Use a fresh private output root for the following commands. The author dataset root is in the recorded configuration. `$previous` points to the prior H0/H2 run whose `prepared_v2` and B2 H0 snapshots are retained in persistent storage.

```bash
export CASE_WAVEFORM_GIT_SHA="$(git -C "$repo" rev-parse HEAD)"
worker="$repo/slurm/full_case.sbatch"
sbatch --partition=cpu --time=00:20:00 "$worker" "$repo" "$python" prepare --raw "$raw" --historical "$previous/prepared_v2" --out "$out/prepared"
sbatch --partition=cpu --time=00:20:00 "$worker" "$repo" "$python" baselines --prepared "$out/prepared" --out "$out/baselines"
sbatch --partition=gpu --gres=gpu:1 --time=00:20:00 "$worker" "$repo" "$python" train --prepared "$out/prepared" --reference "$previous/b2_pilot/b2_h0_42" --seed 42 --minutes 17 --out "$out/b2_42"
sbatch --partition=gpu --gres=gpu:1 --time=00:20:00 "$worker" "$repo" "$python" train --prepared "$out/prepared" --reference "$previous/matrix/b2_h0_43" --seed 43 --minutes 17 --out "$out/b2_43"
sbatch --partition=gpu --gres=gpu:1 --time=00:20:00 "$worker" "$repo" "$python" train --prepared "$out/prepared" --reference "$previous/matrix/b2_h0_44" --seed 44 --minutes 17 --out "$out/b2_44"
```

Submit fits in order with successful-job dependencies to keep one GPU active. Wait for successful preparation before baseline and teacher jobs. On a CPU worker in the worktree and with the same Python environment, run the two commands below, with the publisher after all selected-checkpoint evaluations complete.

```bash
"$python" -m tools.diagnostics.case_full_coverage_teacher --prepared "$out/prepared" --out "$out/teacher_quality.json"
"$python" -m tools.diagnostics.case_full_coverage_results --root "$out" --out "$out/published"
```

The previous study's fixed 480 fit anchors determine sensor scaling, and its 160 inner and 160 confirmation anchors determine scoring keys. The new fit pool broadens coverage without changing evaluation keys or scaling. No source raw data or checkpoint is written by the builder. The machine-readable experiment matrix distinguishes completed, incomplete and unexecuted arms.

For the fixed-exposure diagnostic, repeat the three B2 training commands with fresh output paths under `fixed_exposure/`, omit `--reference`, and add `--fixed-checkpoints 6 9`. Run this on a single GPU allocation serially. Publish the lightweight outputs with `python -m tools.diagnostics.case_full_coverage_fixed --root "$out" --out "$out/published_fixed"` on a CPU worker. Original selected checkpoints and both exposure snapshots are preserved.
