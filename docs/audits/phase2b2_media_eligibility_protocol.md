# OMG Phase 2B-2: Utterance-Level Media Eligibility Protocol

## Purpose

The source verification report rejects an entire YouTube source if **any** OMG annotation exceeds file duration. This is overly conservative for long sources (e.g., `f7W-4HEGtHk`, where 486/491 intervals fit the current downloaded source). This stage marks **each canonical utterance** independently, preserving the original canonical rows.

## Inputs

- `reports/omg_canonical_metadata.csv` (original canonical utterances; train + validation)
- `reports/omg_media_verification.csv` (regenerate after manual imports or downloading)

## Run

```powershell
python -m tools.media.verify_omg_media --canonical-csv reports/omg_canonical_metadata.csv --media-root "D:\Datasets\OMG_media" --reports-dir reports
python -m tools.media.build_omg_media_eligibility --canonical-csv reports/omg_canonical_metadata.csv --verification-csv reports/omg_media_verification.csv --reports-dir reports
python -m unittest discover -s tests -p "test_omg_media_eligibility.py" -v
```

## Outputs

- `reports/omg_utterance_media_eligibility.csv`: canonical rows plus media path, status, duration, stream/decode flags, within-duration decision, exclusion reason, and explicit `temporal_alignment_verified=false`.
- `reports/omg_utterance_media_eligibility_summary.json`: totals, reason counts, partitions, number of sources with at least one eligible utterance.

Both outputs are deterministic for fixed inputs. Store videos outside Git. The CSV may contain personal/source metadata and is intended as a local generated artifact.

## Decision policy

- **Eligible basic:** one local source file, both A/V streams, first-five-second decode succeeds, and the utterance's end time is inside the file duration (1 ms tolerance consistent with `media_verification.py`).
- **Partially covered:** `annotation_out_of_duration` source rows are tested individually; valid intervals remain eligible.
- **Ineligible:** missing, ambiguous or broken media, missing streams, failed decode, invalid source verification status, or an annotation outside file duration.
- All original rows retained: do not silently drop missing media annotations or modify labels.

## Scientific limitations

1. The computed eligibility is **provisional** and is not confirmation of content/timestamp identity, full-file decode, original annotation correctness, face presence, utterance-level speech intelligibility, or leakage-free partitioning.
2. Source identifiers can occur in both official train and validation; avoid interpreting official-split results as source-independent generalization without a documented source-disjoint policy.
3. The label-reconstruction (PCHIP) pipeline may still use valid annotations without source media, but multimodal feature extraction should require additional timeline and clip-level validation.
4. Manual downloads should be recorded with provenance separately; a filename/title alone cannot prove audiovisual source identity.
