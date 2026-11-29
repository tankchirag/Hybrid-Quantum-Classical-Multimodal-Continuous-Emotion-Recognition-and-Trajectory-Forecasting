# Phase 2A Audit Report: OMG-Emotion Dataset

**Project:** Hybrid Quantum-Classical Multimodal Continuous Emotion Recognition and Trajectory Forecasting  
**Phase:** 2A - OMG-Emotion dataset audit and implementation-readiness assessment  
**Target path:** `docs/audit/phase2_omg_audit_report.md`  
**Status:** Broad audit closed; closure artifacts and preprocessing acceptance gates remain  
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
docs/audit/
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

Only exact duplicate rows may be removed automatically, and their removal must be counted.

### 5.6 A 491-row sequence is a major outlier

The audit exposed one sequence with 491 metadata rows, far outside the normal sequence-length pattern observed in the available data. This may indicate metadata repetition, a source/sequence grouping problem, or a legitimate unusually long sequence. The audit evidence does not justify choosing among those explanations without a dedicated trace.

**Decision:** the outlier must remain excluded from silent normalization. Its source rows, identifiers, ordering, duplicates, timestamps, labels, and media mapping must be exported to:

```text
reports/omg_outlier_491.json
```

Its interpretation must be frozen before final window generation.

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

Additional provenance columns may be included, but the fields above form the minimum implementation contract.

---

## 8. Validation gates

### 8.1 Critical failures

Canonicalization must terminate with a non-zero exit status for:

- missing partition on retained rows;
- missing source or sequence identity that prevents safe grouping;
- invalid, non-finite, or negative duration;
- unexplained duplicate `sample_id` values;
- train/validation source leakage under the frozen identity policy;
- conflicting local-media matches for one canonical sequence;
- records marked locally usable when the media path is absent or unverified;
- label values outside the declared raw-label domain, unless an explicit documented transformation has already been applied.

### 8.2 Reportable warnings

The following should be counted and exported but do not automatically justify row deletion:

- missing transcript;
- temporal gap;
- non-identical temporal overlap;
- unavailable or unrecovered media;
- annotation endpoint exceeding verified media duration;
- unusually long sequence;
- incomplete optional categorical label;
- exact duplicate removed according to the frozen rule.

---

## 9. Required closure artifacts

Phase 2A is closed for broad discovery, but the following closure artifacts remain required as Phase 2B-1 acceptance evidence:

```text
docs/audit/phase2_omg_audit_report.md
reports/omg_true_trajectories.csv
reports/omg_outlier_491.json
```

The existing or regenerated general audit output should also remain under `reports/`, for example:

```text
reports/omg_statistics.json
```

The implementation must not fabricate numeric summaries when those generated artifacts are absent. Counts should be inserted into this report only from the actual machine-generated outputs.

---

## 10. Decision log

| Decision | Status | Rationale |
| --- | --- | --- |
| Broad Phase 2A investigation | Closed | The major structural risks are known. |
| Canonical metadata before feature extraction | Frozen | Identity and sequence boundaries must be reliable before decoding or encoding media. |
| Preserve official available partitions | Frozen | Prevents leakage and avoids inventing unavailable splits. |
| Group by partition, source, and sequence | Frozen | One source can contain multiple OMG sequences. |
| Utterance basename as primary key | Rejected | Basenames are not globally unique. |
| Delete all overlaps | Rejected | Non-identical overlaps are dataset evidence and require diagnosis. |
| Availability equals local usability | Rejected | Local path and decodability require independent verification. |
| PCHIP as the only ground truth | Rejected | Interpolated samples must remain distinguishable from original anchors. |
| PCHIP as configurable trajectory mode | Accepted | Supports the forecasting study while preserving provenance. |
| Full-utterance text at every in-utterance frame for causal forecasting | Rejected | Can expose future linguistic content. |
| Feature extraction before metadata validation | Rejected | Would cache features against unstable identities. |
| Modify B1/B2/B3/QSAL during OMG integration | Rejected | Phase 2 must preserve the shared architecture for a controlled comparison. |

---

## 11. Phase 2A completion assessment

### Completed

- inspected the structure of the locally available OMG metadata;
- established that public release counts cannot substitute for local verified counts;
- identified source-to-multiple-sequence relationships;
- identified non-global utterance filenames;
- identified temporal gaps and overlaps;
- identified the 491-row outlier;
- separated recovery status from verified local media usability;
- preserved available official partition semantics;
- defined the sequence identity and deterministic ordering policy;
- established the need to retain original utterance anchors alongside reconstructed trajectories.

### Remaining closure work

- generate or refresh the concise machine-backed summary counts;
- export true sequence/trajectory statistics;
- complete the dedicated 491-row outlier trace;
- freeze identity normalization in unit tests;
- verify local media with path and stream checks;
- record causal text-availability behavior in configuration and tests.

### Phase status

**Phase 2A is considered complete for broad audit and discovery.** The remaining items are bounded acceptance gates for Phase 2B-1, not a return to open-ended dataset investigation.

---

## 12. Approved next phase

Proceed on the development branch:

```text
phase_2_omg_preprocessing
```

The first implementation milestone is **Phase 2B-1: canonical metadata construction**.

Initial modules:

```text
datasets/preprocessing/
├── omg_preprocessor.py
└── omg/
    ├── __init__.py
    ├── metadata.py
    ├── sequences.py
    └── validation.py

tests/
└── test_omg_canonicalization.py
```

First authoritative outputs:

```text
reports/omg_canonical_metadata.csv
reports/omg_canonicalization_summary.json
```

### Exit criteria for Phase 2B-1

1. Every retained row has a stable unique `sample_id`.
2. Every sequence is ordered deterministically.
3. Official available partitions are retained.
4. Exact duplicates are handled by a documented rule.
5. Gaps and non-identical overlaps remain visible as diagnostics.
6. Missing and unusable media are explicit.
7. The 491-row outlier has a traceable decision.
8. Repeated execution produces equivalent canonical outputs.
9. Unit tests freeze the identity and grouping policies.
10. No neural feature extraction or trajectory windowing begins until these gates pass.

---

## 13. Subsequent execution order

After Phase 2B-1:

1. **Phase 2B-2 - Local-media verification**  
   Verify path existence, decodability, expected audio/video streams, media duration, and annotation endpoint compatibility.

2. **Phase 2B-3 - Sequence and target construction**  
   Preserve original utterance anchors and implement configurable `utterance_step` and `pchip_2hz` target modes.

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

The audit supports proceeding to Phase 2B, but not by implementing a monolithic media-to-feature pipeline. The evidence requires a canonicalization-first approach. Stable identity, deterministic sequence boundaries, official partition preservation, explicit media verification, provenance-preserving target reconstruction, and causal text availability are prerequisites for scientifically valid OMG recognition and forecasting experiments.

The next implementation is therefore `datasets/preprocessing/omg_preprocessor.py` as a CPU-only orchestration entry point for canonical metadata and validation. Neural feature extraction, PCHIP window generation, manifests, the disk loader, and model training follow only after the Phase 2B-1 exit criteria pass.
