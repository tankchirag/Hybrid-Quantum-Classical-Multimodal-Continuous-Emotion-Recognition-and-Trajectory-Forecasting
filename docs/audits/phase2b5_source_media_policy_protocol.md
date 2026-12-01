# Phase 2B-5 — Source-disjoint and media-aware feasibility (diagnostic)

This is a **read-only comparison of development split policies**, not a manifest builder, reannotation step, or finalized experiment definition. The source of truth for dataset settings is `configs/datasets/omg.yaml`.

- `validation_priority`: keep original validation rows for overlapping sources; quarantine their original training rows. Retain all nonoverlap rows in their original partition.
- `train_priority`: keep original training rows for overlapping sources; quarantine their original validation rows. Retain all nonoverlap rows in their original partition.
- Neither policy moves utterances between original partitions. Neither changes PCHIP grouping or merges sequences. The source ID is the isolation unit; it is **not** proven to identify distinct speakers or identical/duplicate content.
- Candidate windows use the existing gap-mask frame report. A media-feasible window also requires an eligible A/V source whose local duration covers each frame (to the end of its bin). This is only preliminary availability, not verified full-file decode, temporal content alignment, transcript quality, or feature availability.
- PCHIP values are retrospective pseudo-continuous targets and must not enter causal ground-truth history inputs. Counts of overlapping windows are not independent observations. Neither the 10s annotation-gap cutoff nor any T/H candidate is scientifically frozen.

## Run (from repository root)

```powershell
python -m unittest discover -s tests -p 'test_omg_source_media_feasibility.py' -v
python -m tools.audit.audit_omg_source_media_feasibility --config configs/datasets/omg.yaml --canonical-csv reports/omg_canonical_metadata.csv --eligibility-csv reports/omg_utterance_media_eligibility.csv --quality-frames-csv reports/omg_trajectory_quality_frames.csv --reports-dir reports
```

Outputs under `reports/`: `omg_source_policy_diagnostic.csv`, `omg_source_media_candidate_feasibility.csv` and `omg_source_media_feasibility_summary.json`. Review before committing. Keep official partitions intact, audit transcript presence and audiovisual alignment, then decide a *separate* source-disjoint manifest protocol prior to training.
