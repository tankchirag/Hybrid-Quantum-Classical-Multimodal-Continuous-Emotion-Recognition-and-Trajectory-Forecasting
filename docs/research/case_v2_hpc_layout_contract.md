# CASE-V2 HPC repository layout and SLURM artifact policy

**Owner worktree:** `/hpc/home/chandrayan/projects/Thesis-CASE-V2` (branch `research/case-v2-hpc`; source `3358b78` at document cutoff).  
**Do not place new launchers, reports, experiment scripts or loose artifacts at repository root.** Keep original thesis worktrees independent.

## Canonical locations

```text
Thesis-CASE-V2/
├── docs/research/                       # Protocols, findings, dated status updates
├── slurm/                               # SLURM scripts and job stdout/stderr (or slurm/logs/)
├── training/                            # Existing model training entrypoints; source only
├── tools/                               # Audit / diagnostics / transfer utilities
├── runs/
│   └── case_v2_b2/
│       └── fold_01/
│           └── <run_id>/                # Config snapshot, metrics, best/last checkpoints
└── datasets/case_processed/samples/     # Existing V1 targets; do not overwrite

/hpc/faststorage/chandrayan/thesis_case_v2/
├── dataset/                              # Extracted V2 + symlink to existing V1 targets
├── transfers/CASE_V2_HPC_data.zip       # Verified provenance artifact
└── jobs/                                # HISTORICAL job 12127 launcher/logs only
```

The `runs/` output folder should remain **untracked by Git**. The user-provided original repository convention puts stable SLURM launchers in `slurm/`, and completed experiment artifacts in `runs/`. For new CASE-V2 jobs, use those same relative locations **inside the CASE-V2 worktree**, not the original worktree and not arbitrary directories. Preserve the already successful external smoke artifact; don't erase or move it merely to normalize appearance.

## SLURM launcher safety contract

- Create `slurm/` / `slurm/logs/` before submitting if used in `#SBATCH --output` or `--error`. `#SBATCH` paths are interpreted by Slurm, not normal shell variable substitution.
- In a launcher, anchor explicitly to `/hpc/home/chandrayan/projects/Thesis-CASE-V2` or verify `${SLURM_SUBMIT_DIR}` equals that path before `cd`, so submission from the original thesis repo cannot inadvertently run a different branch.
- Use the existing HPC venv by absolute path if needed; explicitly log `sys.executable`, `torch.__version__`, `git rev-parse HEAD`, hostname, GPU, and dataset root.
- Use the `gpu` partition for longer training **only after** confirming valid requested resources and trainer CLI. Don't hardcode old/deprecated wiki `qos`/`account` options without cluster evidence. Maintain separate names for experiments so old logs are not overwritten.
- Save immutable experiment manifests (code SHA, config, random seed, dataset/manifest hashes, subject IDs, input/target contract, job ID, checkpoint selection rule). Define checkpoint/resume support from inspected `training/train_case_v2_b2_fold1.py`, not assumptions.
- No automatic long run or new `.sbatch` launcher is part of this **documentation-only** patch; the known-good job was `12127`.
- Retain `research/case-v2-hpc` as an isolated **local HPC branch**; any Git commit/push must be deliberate. Don't modify `research/b2-generalisation`, B1, B3/QSAL, OMG, or other worktrees during V2 work.
