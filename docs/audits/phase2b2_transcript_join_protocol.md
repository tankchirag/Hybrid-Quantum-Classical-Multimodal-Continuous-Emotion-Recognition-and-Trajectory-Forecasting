# OMG Phase 2B — Transcript identity join protocol

**Status:** Implementation provided, pending execution on local OMG data.

## Inputs and output

- Input canonical metadata: `reports/omg_canonical_metadata.csv` (Phase 2B-1; 3,059 train/validation rows).
- Dataset input: `omg_TrainTranscripts.csv`, `omg_ValidationTranscripts.csv` under `--dataset-root`.
- Enriched local output: `reports/omg_canonical_metadata_with_transcripts.csv`.
- Aggregate report: `reports/omg_transcript_join_summary.json`.

## Identity and safeguards

The join uses **partition, normalized YouTube source ID, OMG sequence/video ID, utterance basename**, never row position or utterance basename alone. The source ID parser reuses `datasets.preprocessing.omg.identity.source_id`. Duplicate transcript keys and missing canonical transcript keys are errors. Extra transcript keys are counted but cannot create new label rows. Transcript text is preserved without editing; blank or whitespace-only values have `transcript_status=empty`. Canonical sample identifiers and numeric VA annotations are unchanged. Media state is unchanged. This step does not use test labels or test transcripts.

This is a **derived file** rather than a destructive edit of the frozen canonical metadata. Repeated runs on identical inputs must create identical bytes and the aggregate report records the SHA256 digest of the derived CSV. The text-bearing derived CSV is ignored by the repository's default `*.csv` rule and should not be force-committed without explicit dataset licensing/privacy review.

## Execution

```powershell
python -m unittest discover -s tests -p 'test_omg_transcript_metadata.py' -v
python -m tools.build_omg_transcript_metadata --dataset-root 'D:\Datasets\OMG' --reports-dir reports
```

The initial transcript identity audit reported 2,442 train matches and 617 validation matches, with four extra validation transcript identities and 56/8 blank transcript records respectively. Verify those counts in the new implementation; do not hard-code them.

## Boundary

PCHIP target reconstruction at 2 Hz is separately specified and does not depend on this transcript join. The video/audio modality remains unavailable until authorized source media can be recovered and decoded. Full-utterance text cannot be presented as causally available at an earlier within-utterance forecast timestamp.
