# CASE-V2 causal H0/H2 reproduction and resources

Use a fresh persistent working directory and the source revisions in `git_and_workload_provenance.json`. Set `CASE_WAVEFORM_GIT_SHA` to the clean worktree's full commit before each submission. The worker takes the worktree and Python executable followed by the protocol stage and options. The validated training environment used PyTorch 2.15.0+cu132 on one A100 MIG 2g.20gb. CPU diagnostics use the corresponding workspace virtual environment. Replace `$out`, `$repo`, and `$python` below with the new persistent run directory, pinned worktree and interpreter.

```bash
export CASE_WAVEFORM_GIT_SHA="$(git -C "$repo" rev-parse HEAD)"
launcher="$repo/slurm/case_v2_causal_h0_h2.sbatch"
raw=/hpc/faststorage/chandrayan/thesis_source_archive/case/original_complete
sbatch --partition=cpu --time=00:20:00 "$launcher" "$repo" "$python" prepare --raw "$raw" --out "$out/prepared_v2"
sbatch --gres=gpu:1 --time=00:20:00 "$launcher" "$repo" "$python" train --prepared "$out/prepared_v2" --out "$out/b2_pilot" --methods b2 --seeds 42 --minutes 17
sbatch --gres=gpu:1 --time=01:40:00 "$launcher" "$repo" "$python" train --prepared "$out/prepared_v2" --out "$out/matrix" --exclude-pair b2:42 --minutes 95
```

Wait for preparation and then the B2 pair before launching the matrix. Use the same GPU partition/site options as the recorded allocation. Run `tools.diagnostics.audit_case_v2_causal_replay` on a CPU worker with `--prepared "$out/prepared_v2" --runs "$out/b2_pilot" "$out/matrix" --out "$out/all_primary_replay.json"`. Run `tools.diagnostics.summarize_case_v2_causal_h0_h2` with `--run "$out" --prepared "$out/prepared_v2" --out "$out/published"`. Its optional `--replay` argument accepts the per-checkpoint directory emitted by the `reevaluate` stage; the independent all-checkpoint replay JSON is a separate artifact.

The follow-up uses `tools.diagnostics.probe_case_v2_causal_teacher` and `tools.diagnostics.prepare_case_v2_robust_teacher`; see their command-line help and the recorded workloads. Train against the new clipped preparation with `--methods b2 --conditions h2` for the three configured seeds, then summarize primary and secondary runs together. Keep the primary fit unchanged.

| Worker | Task | Elapsed | Allocation limit |
|---|---|---:|---:|
| 13850 | Successful real-waveform preparation | 01:02 | 20 min CPU |
| 13851 | B2 matched seed-42 pilot | 02:34 | 20 min GPU |
| 13853 | Remaining 22 primary fits | 55:53 | 100 min GPU |
| 13854 | Independent B2 CPU reevaluation | 01:36 | 20 min CPU |
| 13855/13856 | Teacher probe and clipped preparation | 00:07 / 00:12 | CPU |
| 13857 | Three clipped-teacher B2 H2 fits | 03:58 | 25 min GPU |
| 13858 | Focused CPU integration suite | 00:13 | 10 min CPU |
| 13859/13860 | Summaries and 24-checkpoint replay | 00:07 / 00:23 | CPU |

Total charged GPU wall time from Slurm elapsed fields was **62 min 25 s** across three serial jobs. Their submitted limits summed to **145 minutes** against the 180-minute ceiling. Initial CPU attempts 13847–13849 failed during preparation/testing; final jobs completed. Logs, individual artifacts and predeclared trajectory figure are retained under the run root in the main report. The focused CPU suite passed 45 tests with the existing QSAL warning. Raw arrays, participant traces and weights stay in persistent storage.
