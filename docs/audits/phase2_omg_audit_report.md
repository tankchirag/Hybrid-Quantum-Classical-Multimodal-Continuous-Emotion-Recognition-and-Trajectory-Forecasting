# Phase 2A Audit Report: OMG-Emotion Dataset

**Project:** Hybrid Quantum-Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting  
**Phase:** 2A - OMG-Emotion dataset audit and implementation-readiness assessment  
**Target path:** `docs/audits/phase2_omg_audit_report.md`  
**Status:** Phase 2A broad audit closed; Phase 2B-1 canonical metadata implemented and locally validated; evaluation policy and media verification pending  
**Author:** Tank Chirag Girishbhai  
**Degree programme:** M.Sc. Artificial Intelligence Engineering of Autonomous Systems  
**Institution:** Technische Hochschule Ingolstadt (THI), Faculty of Computer Science  
**Supervisors:** Prof. Dr. Ignacio Alvarez; Vanchha Chandrayan

---

## 1. Purpose

This report records the outcome of the Phase 2A audit of the locally available OMG-Emotion dataset and defines the evidence-based boundary between dataset investigation and Phase 2B preprocessing.

The audit was undertaken before implementing feature extraction, trajectory reconstruction, sliding-window generation, manifests, or the universal dataset loader. Its purpose was to test whether the assumptions in the original Phase 2 design are valid for the data that are actually available in the project environment.

This report is intentionally conservative. It distinguishes:

1. facts established by the local audit;
2. properties reported for the complete public OMG-Emotion release;
3. decisions that remain provisional until canonical metadata and local media are validated.

---

## 2. Scope and evidence boundary

### 2.1 Audited scope

The Phase 2A investigation covered the locally available OMG metadata, available train/validation partitions, source-video recovery information, utterance timing and ordering, text fields, dimensional and categorical annotations, source-to-sequence relationships, duplicate risks, temporal gaps and overlaps, and the relationship between metadata availability and usable local media.

### 2.2 Evidence boundary

The public OMG-Emotion paper describes the complete corpus as 567 videos and 7,371 utterance clips, with utterance-level valence, arousal, and categorical emotion annotations. It also describes 118 training videos and 60 test videos in its original evaluation protocol. These publication-level values describe the intended corpus and must not be used as evidence that the same volume or every partition is present and usable locally.

Therefore:

- local processing counts must come from generated audit artifacts, not from the paper;
- unavailable media must not be synthesized or silently treated as usable;
- a test manifest must not be created unless test metadata/media required by the chosen protocol are actually present and validated;
- publication-level counts and local verified counts must be reported separately.

---

## 3. Audit objectives

The audit evaluated the following questions:

1. Which official partitions are present locally?
2. Can each metadata row be assigned a stable source, sequence, and utterance identity?
3. Are utterance filenames globally unique?
4. Can one source URL map to more than one OMG sequence/video identifier?
5. Are timestamps ordered, positive, and compatible with sequence construction?
6. How common are temporal gaps, overlaps, and exact duplicates?
7. Are transcripts and continuous/categorical annotations present and within their expected domains?
8. Does a recovery or availability flag correspond to a locally present and decodable media file?
9. Are there extreme sequence-length outliers requiring explicit investigation?
10. Can the available metadata support causal recognition and forecasting without leakage?

---

## 4. Authoritative inputs and implementation context

The audit and follow-on implementation should treat the following repository artifacts as authoritative, in descending order:

1. generated local audit reports and exported tables;
2. the exact source metadata files read by the audit tools;
3. source-code behavior in the audit parsers and validators;
4. the Phase 2 planning specification;
5. the OMG-Emotion publication for corpus-level context.

Relevant project paths include:

```text
tools/inspect_omg_dataset.py
reports/
docs/audits/
docs/phases/phase2_omg.md
datasets/preprocessing/
datasets/manifests/
datasets/loaders/
```

The universal model framework remains outside the audit's modification scope. B1, B2, B3, QSAL, the Transformer, task heads, and shared training interfaces are not to be redesigned during the dataset audit or canonicalization milestone.

---

## 5. Principal findings

### 5.1 The local dataset is not equivalent to the complete published release

The local audit found a smaller and operationally different subset than the complete corpus described in the publication. The audit therefore rejected the assumption that all published videos, utterances, and partitions are immediately available for preprocessing.

**Decision:** all downstream counts and manifests will be derived from locally verified records. Publication counts will be retained only as external corpus context.

### 5.2 Official partition labels must be preserved

The available local metadata contains train/validation partition information that must be retained. No replacement random split should be generated during preprocessing, and no missing test partition should be invented.

**Decision:** `partition` is a mandatory canonical column and part of the stable sample identity.

### 5.3 One source can map to multiple OMG sequences

The audit found that a single source URL or source identifier can be associated with multiple OMG video/sequence identifiers. Grouping only by source URL would therefore merge distinct annotated sequences.

**Decision:** sequence construction must group primarily by:

```text
(partition, source_id, sequence_id)
```

`source_id` alone is not a valid sequence boundary.

### 5.4 Utterance filenames are not globally unique

Names such as `utterance_4.mp4` cannot serve as primary keys. The same basename can occur in different partitions, sources, or sequences.

**Decision:** filenames are descriptive fields only. Stable identity must combine partition, normalized source identity, sequence identity, utterance identity, and timestamps.

### 5.5 Gaps and overlaps are real dataset properties

The audit identified both gaps and overlaps between adjacent utterance intervals. A simple assumption that every utterance ends before the next begins is not valid for all records.

**Decision:** non-identical overlaps must be preserved and diagnosed rather than deleted. Canonicalization must calculate:

```text
gap_before_seconds
overlap_before_seconds
```

The current canonicalizer does not silently remove rows: duplicate composite sample identities are treated as validation errors. Any future explicit deduplication policy must preserve an audit count.

### 5.6 Correction: the 491-row finding was a source-level aggregation

The original 491-row diagnostic was **a source-level aggregation**, not a 491-utterance OMG sequence. The source ID `f7W-4HEGtHk` contains 491 annotation rows across **36 separate OMG sequence IDs**: 398 train rows across 29 sequence IDs and 93 validation rows across seven sequence IDs. The largest actual OMG sequence found in the canonical summary has **78 utterances**.

**Decision:** sequence identity is `(partition, source_id, sequence_id)`, not source ID alone. The repeatable artifact is `reports/omg_largest_source_summary.json`; `omg_outlier_491.json` is obsolete and must not be treated as an authoritative current output. No source or sequence is automatically excluded merely for having many annotations.

**Related split finding:** 23 source IDs appear in both official train and validation partitions. None of these share an identical OMG sequence ID across partitions, but seven sources contain overlapping train/validation annotation intervals **under the assumed source-video timestamp coordinate system**. This overlap requires media-level verification before concluding that the same audiovisual content is reused. See `reports/omg_source_partition_crossover.csv`.

### 5.7 Recovery status is not proof of local usability

A metadata row marked available or recoverable does not establish that the corresponding file exists locally, is readable, contains the expected streams, or covers the annotation interval.

**Decision:** use separate fields for source availability and verified local usability:

```text
availability_status
local_media_path
media_verified
```

`media_verified` may become true only after path existence and media-decoding checks.

### 5.8 Sequence order must be deterministic

Ambiguous ordering would make trajectory reconstruction and forecasting irreproducible.

**Decision:** within each `(partition, source_id, sequence_id)` group, rows must be sorted by:

```text
(start_time, end_time, utterance_id)
```

A stable zero-based or one-based `utterance_index` must then be assigned and documented consistently.

### 5.9 Labels are utterance-level anchors, not native frame-level trajectories

OMG continuous labels are attached to utterances. They are not equivalent to the directly sampled continuous trajectories used in CASE.

**Decision:** preserve the original utterance anchors and support two explicit target modes:

- `utterance_step`: original utterance-level labels held over defined intervals;
- `pchip_2hz`: reconstructed two-hertz trajectories through utterance midpoint anchors.

PCHIP output must be documented as reconstructed targets, not measured affect.

### 5.10 Text availability must obey the forecasting information boundary

Assigning an embedding of the complete utterance to every frame inside that utterance can expose words that occur later than the prediction timestamp.

**Decision:** preprocessing must store an explicit text-availability policy. For causal forecasting, a complete utterance embedding may become available only after the utterance end unless word-level causal alignment is implemented and validated. Offline utterance recognition may use a separate full-utterance policy, but the two protocols must not be conflated.

---

## 6. Stable identity policy

### 6.1 Canonical identifiers

The canonical metadata layer must define:

```text
source_id   = normalized source-platform identifier
sequence_id = OMG video/session/sequence identifier
utterance_id = source metadata utterance identifier
sample_id   = stable composite identifier derived from:
              partition + source_id + sequence_id +
              utterance_id + start_time + end_time
```

### 6.2 Required invariants

1. Every retained row has a non-empty `sample_id`.
2. `sample_id` is unique after exact-duplicate handling.
3. Source URL normalization is deterministic.
4. Sequence grouping never uses utterance basename alone.
5. Official partition labels are preserved exactly.
6. Timestamp precision and serialization rules are fixed in code and tests.
7. Re-running canonicalization on unchanged inputs produces byte-equivalent identities and deterministic ordering.

---

## 7. Recommended canonical schema

The first Phase 2B artifact should use at least the following columns:

```text
partition
source_url
source_id
sequence_id
utterance_id
utterance_index
sample_id
start_time
end_time
duration_seconds
valence
arousal
emotion
transcript
availability_status
local_media_path
exact_duplicate
gap_before_seconds
overlap_before_seconds
media_verified
```

The list above is the **planned scientific schema**, not an exact export of column order. The implemented metadata generator additionally records `transcript_status`, `source_csv`, and `source_row_number`; its actual CSV header is authoritative for field names. The current CSV has no real transcript strings or verified media paths. Avoid presenting empty placeholders as observed values.

---

## 8. Validation gates

### 8.1 Metadata-critical failures

Canonical metadata construction must fail for missing required input files or CSV columns; missing source, sequence, or utterance identity; invalid or non-positive duration; duplicate `sample_id`; invalid VA label bounds; or contradictory joined availability statuses. The current implementation (`datasets/preprocessing/omg/validation.py`) checks source/sequence/utterance identity, timestamp order and bounds, VA ranges, and duplicate sample IDs. Other checks belong to future media verification and should not be described as already implemented.

### 8.2 Reportable warnings and evaluation gate

The canonicalizer reports temporal gaps, temporal overlaps, and source IDs shared across train and validation. **Shared-source overlap is a warning by default**, preserving official partition labels. The CLI option `--require-source-independent` exits nonzero if any source appears in both partitions. The canonical metadata is therefore reproducible but its present official split is **not certified source-disjoint**.

Missing transcripts are represented explicitly (`transcript_status=not_in_metadata`); media paths are empty and `media_verified=false`. These are not claims of successful transcript or media inspection. Later audits must inspect decodability, duration compatibility, unavailable media, and causal text availability.

The `warning_count` is the number of emitted warning records (including per-row gaps/overlaps and source crossover), not the number of unusable samples or a failed execution.

## 9. Canonicalization artifacts and closure evidence

### Current Phase 2B-1 implementation artifacts

```text
datasets/preprocessing/omg/__init__.py
datasets/preprocessing/omg/identity.py
datasets/preprocessing/omg/metadata.py
datasets/preprocessing/omg/sequences.py
datasets/preprocessing/omg/validation.py
datasets/preprocessing/omg/crossover.py
tools/build_omg_canonical_metadata.py
tests/test_omg_canonical_metadata.py
```

The CLI entry point is **`python -m tools.build_omg_canonical_metadata`** and accepts `--dataset-root`, `--reports-dir`, and the optional strict `--require-source-independent` flag. This is the implemented entry point, superseding the earlier proposed `datasets/preprocessing/omg_preprocessor.py` for the canonical metadata milestone.

Current generated outputs:

```text
reports/omg_canonical_metadata.csv
reports/omg_canonicalization_summary.json
reports/omg_sequence_summary.csv
reports/omg_validation_issues.csv
reports/omg_source_partition_crossover.csv
reports/omg_largest_source_summary.json
```

The earlier `reports/omg_outlier_491.json` is **obsolete**. Historical files may still exist locally, but are not authoritative current outputs. A separate `reports/omg_true_trajectories.csv` has **not been demonstrated as generated**; the existing `reports/omg_true_trajectory_report.json` is an earlier source-level diagnostic. Distinguish these accordingly.

`reports/*.csv` is ignored by the current Git configuration. A report existing locally is not evidence that it is committed. Before committing any generated CSV, confirm its allowed provenance and size and explicitly decide whether to force-add it.

## 10. Decision log

| Decision | Status | Rationale |
| --- | --- | --- |
| Broad Phase 2A investigation | Closed | The major structural risks are known. |
| Canonical metadata before feature extraction | Frozen | Identity and sequence boundaries must be reliable before decoding or encoding media. |
| Preserve official available partitions | Frozen | Prevents leakage and avoids inventing unavailable splits. |
| Group by partition, source, and sequence | Frozen | One source can contain multiple OMG sequences; source-level 491-row aggregation is not one OMG sequence. |
| Official split source-independent | Not established | 23 source IDs cross train/validation, seven with interval-overlap flags; no shared OMG sequence IDs. |
| Canonicalization deterministic | Verified locally | Two repeated runs produced matching SHA256 hashes for the original five outputs; the updated patch has three passing unit tests. |
| Legacy `omg_outlier_491.json` | Retired | Replaced by largest-source summary and dedicated crossover CSV. |
| Utterance basename as primary key | Rejected | Basenames are not globally unique. |
| Delete all overlaps | Rejected | Non-identical overlaps are dataset evidence and require diagnosis. |
| Availability equals local usability | Rejected | Local path and decodability require independent verification. |
| PCHIP as the only ground truth | Rejected | Interpolated samples must remain distinguishable from original anchors. |
| PCHIP as configurable trajectory mode | Accepted | Supports the forecasting study while preserving provenance. |
| Full-utterance text at every in-utterance frame for causal forecasting | Rejected | Can expose future linguistic content. |
| Feature extraction before metadata validation | Rejected | Would cache features against unstable identities. |
| Modify B1/B2/B3/QSAL during OMG integration | Rejected | Phase 2 must preserve the shared architecture for a controlled comparison. |

---

## 11. Phase 2A completion and Phase 2B-1 implementation assessment

### Completed and locally verified (29 November 2026)

- Phase 2A broad dataset investigation is closed.
- The locally available CSVs are `D:\Datasets\OMG\omg_TrainVideos.csv` and `D:\Datasets\OMG\omg_ValidationVideos.csv`; these paths are **workstation-specific inputs**, not hard-coded universal paths.
- Canonicalization retained **3,059 rows**: **2,442 train** and **617 validation**, belonging to **148 source IDs** and **291 `(partition, source_id, sequence_id)` groups**.
- The CSV preflight found **zero exact duplicate rows, zero duplicate composite identities, zero invalid durations, and zero out-of-range normalized VA labels**.
- Availability joined to **3,047 rows**, but online availability does not imply downloaded or decoded media. **Verified local media count: 0**.
- The final canonical summary reports **zero errors** and **2,755 warning records**, so its status is `review_required`.
- **23 YouTube sources cross train and validation; none share exact OMG sequence IDs; seven sources have at least one cross-partition interval-overlap pair under current timestamp assumptions**.
- The 491 rows belong to **36 separate OMG sequences**, with a maximum individual sequence length of **78 utterances**.
- The initial two unit tests passed and two runs of the initial five outputs matched SHA256 hashes. After the crossover update, **three unit tests passed** and the revised canonical summary was generated successfully. A second SHA256 rerun of all six revised outputs has not been supplied and is not claimed here.
- The new source and test files were **staged** in the latest supplied terminal log. No commit of this code update is evidenced yet; the earlier Phase 2A document commit `f339f0d` was pushed.

### Remaining before freezing Phase 2B-1

- Reconcile documentation, remove obsolete report references and obsolete local file if appropriate.
- Repeat six-output determinism verification on the updated implementation if byte-level reproducibility is required for acceptance.
- Review the intended source-level evaluation protocol, while preserving official partition provenance.
- Commit implementation/tests and approved small summaries to `phase2_omg_preprocessing`.

### Phase boundary

**Phase 2A completed. Phase 2B-1 canonical metadata implemented and validated locally, but its documentation/Git checkpoint and source-disjoint evaluation policy are not yet frozen. Phase 2B-2 media verification has not begun.**

## 12. Current implementation and next phase

The active working branch is **`phase2_omg_preprocessing`** (actual Git branch name; the older planned `phase_2_omg_preprocessing` is not the branch shown in the terminal).

The implemented CPU-only canonicalization command is:

```powershell
python -m tools.build_omg_canonical_metadata `
    --dataset-root "D:\Datasets\OMG" `
    --reports-dir reports
```

The implementation does **not** reconstruct PCHIP trajectories, resample to 2 Hz, verify local media, extract pretrained features, generate windows, or train any model. The current metadata checkpoint is not a model-ready dataset.

### Acceptance status

| Gate | Status |
| --- | --- |
| Valid 3,059-row canonical metadata, stable identities | Passed in supplied execution |
| Train/validation partition preserved | Passed |
| Source-to-sequence grouping and 491 clarification | Passed |
| Existing three unit tests | Passed |
| Revised crossover output (23 shared, seven interval-overlap sources) | Passed |
| No critical metadata validation errors | Passed |
| SHA256 comparison of original five outputs | Passed |
| SHA256 comparison of all six revised outputs | Pending |
| Source-independent evaluation policy | Pending; current official partition is not source-disjoint |
| Local audiovisual content verification | Pending, next stage |
| Git commit/push of updated canonicalization code | Not yet evidenced |

**Next execution milestone: Phase 2B-2, local-media inventory and verification**, after documentation and Git checkpoint closure. Do not confuse a source's availability flag with an existing verified video file.

## 13. Subsequent execution order

After closing the Phase 2B-1 documentation and Git checkpoint:

1. **Phase 2B-2 - Local-media verification**  
   Verify path existence, decodability, expected audio/video streams, media duration, and annotation endpoint compatibility.

2. **Phase 2B-3 - Sequence and target construction**  
   Preserve original utterance anchors and implement the **already selected PCHIP reconstruction at 2 Hz** (500 ms spacing) through utterance midpoint anchors, with a step-target diagnostic/control where feasible. Document sequence boundaries and fallback behavior; interpolated values remain derived labels.

3. **Phase 2B-4 - Offline multimodal encoding**  
   Extract video, audio, and text embeddings only for canonical, media-verified records; cache provenance with every output.

4. **Phase 2C - Window and manifest generation**  
   Generate manifests only for available validated partitions and prevent source/sequence leakage.

5. **Phase 2D - Universal disk loader**  
   Emit the framework's invariant batch contract.

6. **Phase 2E - Four-model integration smoke test**  
   Validate B2, B1, B3-4Q, and QSAL-4Q without architecture-specific dataset code.

7. **Phase 2F - Core benchmark**  
   Run a common leakage-free protocol with identical inputs, targets, losses, splits, checkpoint selection, and metrics.

8. **Phase 2G - Optional ablations**  
   Evaluate interpolation, history, causal text policy, and quantum-capacity variants only after the core benchmark is stable.

---

## 14. Scientific interpretation

OMG-Emotion is suitable for the expressive behavioral benchmark because it provides sequential multimodal utterances annotated in context. However, its continuous forecasting task is not identical to CASE. CASE contains natively sampled continuous self-reports, whereas OMG supplies utterance-level perceptual anchors from which a finer trajectory may be reconstructed.

Accordingly, Phase 2 must report:

- the original annotation granularity;
- the target reconstruction method;
- the reconstruction boundary;
- the sample rate;
- gap and overlap handling;
- causal availability of text;
- the number of locally verified sequences and utterances used;
- the available official partitions;
- exclusions and their reasons;
- results separately for original-anchor-sensitive and reconstructed-trajectory evaluations where implemented.

This distinction is essential for a defensible comparison across visceral physiological affect and expressive behavioral affect.

---

## 15. References

1. Barros, P., Churamani, N., Lakomkin, E., Siqueira, H., Sutherland, A., and Wermter, S. *The OMG-Emotion Behavior Dataset*. 2018.
2. `docs/phases/phase2_omg.md` - Phase 2 scientific specification and architectural blueprint.
3. `docs/phase1_case_completion_report.md` - authoritative record of the shared framework components frozen after Phase 1.
4. `docs/thesis_roadmap_plan.md` - universal framework and cross-dataset execution plan.

---

## 16. Final conclusion

Phase 2A is complete and the Phase 2B-1 canonicalizer now operates on the local train/validation metadata. Its reports establish 3,059 rows, 291 OMG sequences, 148 source IDs, zero critical validation errors and reproducible original outputs. The prior 491-utterance-sequence interpretation has been corrected to source-level aggregation. The current official partition shares 23 source videos across train/validation, seven with timestamp-overlap flags; these require explicit interpretation and an evaluation policy rather than silent repartitioning.

The canonicalization code and crossover report have been exercised successfully, but local audiovisual streams have **not** been verified, and the updated source changes have not yet been shown committed. Finish the documentation and code checkpoint, then verify media and timestamp semantics. Thereafter implement the already selected PCHIP reconstruction on a 2 Hz timeline, extract and align audio/video/text embeddings, create model-ready windows and manifests, and evaluate the frozen shared B1/B2/B3/QSAL fusion frameworks under a common protocol.
