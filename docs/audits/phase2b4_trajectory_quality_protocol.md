# OMG Phase 2B-4: Retrospective Trajectory Support and Window Feasibility Audit

## Scope

Read-only audit of `reports/omg_canonical_metadata.csv` and `reports/omg_pchip_2hz_targets.csv`.
Implements a **diagnostic**, not training window selection, media integrity validation, or a new model.

## Files

- `datasets/audit/omg_trajectory_quality.py`: audit logic using only target and anchor metadata.
- `tools/audit/audit_omg_trajectories.py`: thin CLI entry point.
- `configs/datasets/omg_trajectory_audit.yaml`: all experimental sensitivity settings.
- `tests/test_omg_trajectory_quality.py`: synthetic tests.

## Method

- Group on `(partition, sequence_id)`, require exactly one source ID per group.
- Recompute utterance anchor midpoints; record maximum and median adjacent midpoint gaps.
- For every reconstructed grid sample, record distance to the nearest real anchor and the width of the **bracketing** anchor interval.
- `long_gap_flag` means bracketing anchor gap exceeds configurable diagnostic threshold (default 10 seconds). This is an assumption, not calibrated annotation confidence.
- Compare hypothetical **T+H** complete windows per sequence and stride. Stored label history K, when present, is within the observed T interval per CASE-V1 and is not added as a third sequential segment. The primary no-GT-history policy remains unchanged.
- A strict-gap candidate requires every sample in its observed + forecast window to be outside flagged long midpoint gaps; this is deliberately conservative, not a normative exclusion rule.
- Calculate train/validation counts separately, retaining the original partition identifier.

## Commands

```powershell
python -m unittest discover -s tests -p "test_omg_trajectory_quality.py" -v
python -m tools.audit.audit_omg_trajectories `
    --config configs/datasets/omg_trajectory_audit.yaml `
    --canonical-csv reports/omg_canonical_metadata.csv `
    --targets-csv reports/omg_pchip_2hz_targets.csv `
    --reports-dir reports
```

## Reports

- `omg_trajectory_quality_summary.json`
- `omg_trajectory_quality_sequences.csv`
- `omg_trajectory_quality_frames.csv`
- `omg_temporal_candidate_feasibility.csv`

## Critical scientific boundaries

1. None of the candidate T/H settings becomes the OMG experiment configuration. The CASE reference T=120,H=20 is included only for comparison.
2. Full-sequence PCHIP uses future annotations; never feed reconstructed labels as causal model inputs or claim samplewise ground truth.
3. Window count is **not** multimodal dataset yield. It ignores 2,035/3,059 basic media eligibility, source timestamps, 49 missing videos, cross-partition source overlap and missing transcripts.
4. Sequence grouping by official partition does not prove that train/validation share no YouTube source. Source-disjoint evaluation policy remains mandatory before benchmarks.
5. The gap threshold is an audit sensitivity parameter, not a learned statistical confidence or justification to delete annotated data.
6. This module does not alter CASE-V1 code or the shared four fusion paths.
