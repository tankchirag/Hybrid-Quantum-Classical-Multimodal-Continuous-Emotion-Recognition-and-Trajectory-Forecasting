# OMG Phase 2 — HPC Native-VA Window Generation

Date: 2026-12-04

## Execution

- HPC worktree: `~/projects/thesis-omg-phase2`
- Git branch: `hpc/omg-phase2`
- Source commit before this documentation change: `3fe8fde`
- SLURM job: `12183`
- Job script: `slurm/omg_native_va_full_dev_windows.sbatch`
- Cache: `omg_feature_cache_full_dev_v1`
- Output: `omg_native_va_windows_full_dev_candidate_v1`

## Parameters

- Sampling rate: 2 Hz
- Observation: T=10
- Forecast: H=10
- Stride: 1
- Per-modality minimum valid history: 5
- VA history as input: disabled
- Target policy: retrospective utterance-span assignment, no PCHIP

## Reported output

| Partition | Input sequences | Sequences with windows | Windows |
|---|---:|---:|---:|
| Train | 65 | 54 | 1517 |
| Internal validation | 19 | 16 | 345 |
| Total | 84 | 70 | 1862 |

## Integrity and scientific limitations

The 84-file feature cache passed SHA-256 integrity verification
on HPC, with zero train/validation source overlap.

The generated windows are development candidates, not an
approved final benchmark.

The generated summary contains an older reference to an
80-step truncated pilot. Temporal coverage must be verified
against the full-duration cache before correcting the builder.

OMG VA labels are retrospective utterance-level annotations
assigned to a 2 Hz grid, not independently annotated
continuous frame-level trajectories.

Pretrained feature-extractor checkpoint restoration, especially
wav2vec2, remains to be verified.

The original/local held-out test partition was not used.

No benchmark-performance claim is made by this record.
