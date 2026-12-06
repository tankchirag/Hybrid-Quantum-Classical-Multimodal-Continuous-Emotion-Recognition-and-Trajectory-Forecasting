# Phase 2B-6 — Traceable OMG transcript/media/source availability (2026-12-01)

**Status:** implementation patch; synthetic tests passing; real-data audit remains to be executed and reviewed.

## Goal and scope

Extend the existing Phase 2B-5 source/media audit to incorporate the previously joined *official* OMG-Emotion utterance transcripts. **No new dataset configuration, model, feature pipeline, split-manifest builder, or standalone audit framework is created.** The same `configs/datasets/omg.yaml` supplies the two existing diagnostic source policies. This module does not approve any temporal window size or perform model training.

## Existing inputs

1. `reports/omg_canonical_metadata.csv`: base canonical utterances and original partition/source/sequence/utterance/sample identities.
2. `reports/omg_canonical_metadata_with_transcripts.csv`: the identity-safe transcript enrichment already produced by the existing transcript pipeline.
3. `reports/omg_utterance_media_eligibility.csv`: basic media eligibility and explicit temporal alignment verification status.
4. `reports/omg_trajectory_quality_frames.csv`: consumed by the existing Phase 2B-5 window audit, not by the new transcript availability join.

The new join requires identical sets of unique `sample_id` values and matching original partition/source/sequence/utterance fields across all three tables. It fails closed on identity mismatches, missing records, contradictory transcript flags or invalid media flags. The retained partitions are determined from the *full canonical dataset* before applying any coverage filtering.

## Execution

```powershell
python -m tools.audit.audit_omg_source_media_feasibility `
    --config configs/datasets/omg.yaml `
    --canonical-csv reports/omg_canonical_metadata.csv `
    --enriched-transcripts-csv reports/omg_canonical_metadata_with_transcripts.csv `
    --eligibility-csv reports/omg_utterance_media_eligibility.csv `
    --quality-frames-csv reports/omg_trajectory_quality_frames.csv `
    --reports-dir reports
```

This invokes the **unchanged** underlying Phase 2B-5 window audit, followed by the new optional transcript/media/source availability report. Leaving `--enriched-transcripts-csv` unset keeps previous CLI behavior.

## Persisted outputs

- `reports/omg_multimodal_availability_by_sample.csv` — every canonical sample under each configured diagnostic policy, with original and retained partitions, IDs, transcript/media/alignment flags and exclusion reason.
- `reports/omg_multimodal_availability_summary.json` — counts by policy and partition; unique viable source and sequence counts; SHA-256 of every input and of the per-sample output. These small audit outputs should be retained for scientific reproducibility and compared between runs.
- Existing `omg_source_policy_diagnostic.csv`, `omg_source_media_candidate_feasibility.csv` and `omg_source_media_feasibility_summary.json` retain their existing purpose and format.

Do **not** substitute these results for final train/validation manifests. Official partition metadata is preserved; conflicting sources are quarantined under the selected diagnostic policy, never transferred. This audit does not verify video/audio timeline offsets, extraction success, face/audio continuity, word-level timing or whether the sparse-label/PCHIP targets are reliable. A full utterance's transcript is available causally only after utterance end time; no complete-utterance text may leak into earlier feature frames.

## Empirically verified before this patch

A separate user-executed read-only diagnostic previously found **994 train utterances, 337 validation utterances, 75 train sources and 24 validation sources**, after combining basic media eligibility, nonempty transcripts and validation-priority source isolation; source overlap was zero. These are **expected cross-checks**, not assertions about completed audiovisual alignment or final forecasting windows. If the generated report does not agree, investigate before committing.

## Tests

```powershell
python -m unittest discover -s tests -p "test_omg_source_media_feasibility.py" -v
python -m unittest discover -s tests -p "test_omg_multimodal_coverage.py" -v
```

Synthetic tests check disjoint policy, source counts, input hashes, uniqueness, complete identity joins, conflicting status, and invalid media flags.
