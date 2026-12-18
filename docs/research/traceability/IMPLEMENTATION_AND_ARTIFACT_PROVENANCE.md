# Implementation and artifact provenance

## Evidence hierarchy

An execution lock or accounting record with a source revision, exact config, cohort digest, chosen checkpoint and scoring receipt has the strongest execution provenance. An archived aggregate or peer replay supports the specific rows it verifies. A report without locks is a historical report, and a branch or plan alone establishes at most source availability or intent. Dates on commits describe changes to the repository, and dates in job records describe execution. A merge SHA identifies the integration snapshot. It cannot replace a worker SHA. Earlier unavailable checkpoint histories are marked separately from genuinely negative findings. Draft publication is unverified for all rows because the current Overleaf project was not available.

## Implemented systems

| Layer | Implementation and evidence |
|---|---|
| Input and encoders | CASE scalar registry and waveform frame encoders process eight physiological channels. OMG offline caches use Wav2Vec2 audio, AffectNet ResNet18 visual features and MiniLM text; consult effective extractor manifests for each run. Cached and raw paths have different input contracts. [Encoders](../../encoder_framework.md) · [Waveform wrapper contract](../../../models/wrappers/case_waveform_interface.py) |
| Tokenization and fusion | B1 classical attention, B2 projected concatenation, B3 unified variational PQC, QSAL Q/K/V circuits with Gaussian self-attention. Some wrappers use a common tokenizer interface while others handle tokens inside the production path. [Architecture](../../architecture_comparison.md) · [Tokenization](../../tokenizer_framework.md) · [Wrappers](../../wrappers_framework.md) |
| Temporal model and heads | Shared Transformer encoder–decoder with current VA recognition and multi-horizon forecasting heads. Decoder-2 and one-block variants are intervention points with protocol-specific results. [Temporal contract](../temporal_framework_contract.md) · [Heads](../../heads_framework.md) · [Decoder experiment](EXPERIMENT_AND_RESULTS_REGISTRY.md#cas-05) |
| Losses, histories and auditing | Joint, current-only, future-only, delta and anchored-displacement studies require matching inference targets and loss/metric scale. Separate fit-mode training from global eval-mode validation and identify the selected checkpoint. [Training](../../training.md) · [History](../../history_framework.md) |
| Quantum and runtime | PennyLane circuits can update through the shared software stack. Backend migration and optimized timing need paired numerical verification. Production model rankings also include tokenization, capacities and initialization. [Quantum](../../quantum_framework.md) · [Runtime](../../B3_QSAL_Runtime_Optimisation_Technical_Record.md) · [Evidence](EXPERIMENT_AND_RESULTS_REGISTRY.md#x-02) |

## Git lineage around interpretation changes

| Integration or source marker | Research lineage and interpretation |
|---|---|
| `0149e96816e8`, `f8c121c`, `69114b45c087` | Historical RECOLA/SEWA launchers and synthetic branches. Source availability alone does not demonstrate real-case results. |
| `8b0e005`, `586f15b`, `a3a696e` | CASE-V2 retrospective B2 investigation and CASE/OMG integration preceding independent causality reconstruction. The original source forks remain separately inspectable. |
| `eadb6ec`, `fac76c9`, `b4cdfbb`, `0dc8070`, `02c86f1`, `dc5836f`, `6c2e71d` | Integration of later research, recovered B2 history, archived OMG preflight, independent audits and consolidation. See the [branch inventory](../Thesis_Branch_and_Worktree_Inventory_v1.md) and [consolidation](../Repository_Worktree_Branch_Consolidation_Report_2026-12-10.md). |
| `52b0c0a` ← `b8f39d9` | Guarded H0/H2. Worker preparation/pilot commit `cff4937114a76dbabb74d8a1d20362380219c65b`; the later matrix uses separate hashes in [workload provenance](../../../reports/case_v2_causal_h0_h2_v1/git_and_workload_provenance.json). |
| `fc7bbb7`, `09ffbc3`, `101ea8e` ← `463adfe` | Broad coverage, fixed-exposure follow-up, and true-pass convergence. For the latter, prep `d821dc5e012181c94790883d650d704a5f500f05`, fit `b109e8c00355f83ee26d29cc733bf3fd27752a04`. [Worker locks](../../../reports/case_v2_causal_convergence_v1/checkpoint_manifest.json) |
| `c1de3c5`, `572ed73` | EPiC release/readiness and official B2 pilot. Preparation and scoring source `2a73d62a8c782dfac4db3df9caf5eb75ea389ea1`. [Official accounting and replay](../CASE_EPIC_HPC_Execution_and_Resumption_Status_v1.md) |
| `8f03587` ← `642c5f7` | Official matrix. Executed train/eval source `b51c46068a07b0909a617005e028eecb1572ed9e`. [Checkpoint locks](../../../reports/case_epic_four_method_v1/checkpoint_provenance.json) |
| `cbbd55e` ← `2f9ceed` | Adequacy and authenticity. Development worker `3abfd8c574e61b4c3ced779a373f4c9da2a0f66b`. [Replay scope and execution](../../../reports/case_epic_training_adequacy_v1/reproduction.md) |
| `ab410053c0ec4ce89dfd1e7891ade063b5cf862f` ← `fe8a693` | Verified remote baseline for this traceability milestone. Previous ZIP SHA-256 `c68e52763202c4a987e84b298c118249c558ad6f3c7a08ac44fa1fcd4e92ff9a`. [Synthesis](../CASE_EPIC_Thesis_Scientific_Synthesis_v1.md) |

Use `git show <worker-sha>:<repo-path>` for historical code. Example `git show b51c46068a07b0909a617005e028eecb1572ed9e:training/case_epic_official.py`. Historical branch titles can persist after source evolution. Current worktrees observed include `Thesis-CASE-B2-V1-Recovery`, `Thesis-CASE-Causal-Normalization-V1`, `Thesis-CASE-Causal-Information-V1`, `Thesis-CASE-V2`, `thesis-omg-phase2`, the three guarded CASE-V2 research worktrees, and the EPiC official, four-method, adequacy and synthesis worktrees. No branch or worktree was pruned. Full observed topology is in the persistent audit directory.

## Read-only HPC verification

Paths below were checked for existence on 13 December 2026. A root listing establishes availability, not correspondence of every historical run to current code. Receipt and accounting entries in this table were found at the root; other evidence may be nested. Absolute historical paths remain location references.

| Experiment | Persistent path | Root evidence observed |
|---|---|---|
| CAS-09 / OM-03 | `/hpc/faststorage/chandrayan/experiments/final_multiseed_v1_7EJ6Bg` | Directory exists; consult linked original report |
| X-01 | `/hpc/faststorage/chandrayan/experiments/convergence_remediation_v1_wyS3B1` | Directory exists; consult linked original report |
| X-04 | `/hpc/faststorage/chandrayan/experiments/root_cause_remediation_v1_IefrUI` | Directory exists; consult linked original report |
| OM-09 | `/hpc/faststorage/chandrayan/experiments/focused_generalization_forecasting_v1_Gln4JB` | Directory exists; consult linked original report |
| OM-08 | `/hpc/faststorage/chandrayan/recognition_first.OJNOWY7k` | Directory exists; consult linked original report |
| X-02 / X-03 | `/hpc/faststorage/chandrayan/training_quantum_attribution.wMux9cnZ` | Directory exists; consult linked original report |
| OM-10 / GCA-09 | `/hpc/faststorage/chandrayan/autonomous_performance.VS2ohukF` | Directory exists; consult linked original report |
| GCA-02 | `/hpc/faststorage/chandrayan/experiments/guarded_case_waveform_v1_Ugz5TT` | Directory exists; consult linked original report |
| GCA-03 | `/hpc/faststorage/chandrayan/autonomous_case_resolution.s2ay0UmT` | Directory exists; consult linked original report |
| GCA-04 | `/hpc/faststorage/chandrayan/case_multitask_benchmark.u32ZSFce` | Directory exists; consult linked original report |
| GCA-05 | `/hpc/faststorage/chandrayan/case_integrated_program.pJ0zPynk` | Directory exists; consult linked original report |
| GCA-06 | `/hpc/faststorage/chandrayan/experiments/case_v2_causal_h0_h2_v1.AABz5zXs` | Directory exists; consult linked original report |
| GCA-07 primary | `/hpc/faststorage/chandrayan/experiments/case_v2_causal_full_coverage_v1.CKoU32qH` | `accounting.psv` |
| GCA-07 additional observed directory | `/hpc/faststorage/chandrayan/experiments/case_v2_causal_full_coverage_v1.crNoEfmU` | Directory exists; consult linked original report |
| GCA-08 | `/hpc/faststorage/chandrayan/experiments/case_v2_causal_convergence_v1.kW4AjxP7` | `accounting.psv` |
| EPC-01 | `/hpc/faststorage/chandrayan/experiments/case_epic_readiness_v1.PebbjoDd` | `execution_receipt.json`, `accounting.psv` |
| EPC-02 | `/hpc/faststorage/chandrayan/experiments/case_epic_official_v1.nFohrqh7` | `execution_receipt.json`, `accounting.psv` |
| EPC-03 / EPC-04 | `/hpc/faststorage/chandrayan/experiments/case_epic_four_method_v1.yludzwvX` | `execution_receipt.json`, `milestone_accounting.psv`, `execution_sha.txt` |
| EPC-05 | `/hpc/faststorage/chandrayan/experiments/case_epic_adequacy_v1.IXTFaEcu` | `execution_receipt.json`, `research_accounting.psv`, `execution_sha.txt` |
| EPC-06 | `/hpc/faststorage/chandrayan/experiments/case_epic_synthesis_v1.qjqq2ygf` | `execution_receipt.json`, `all_cpu_accounting.psv` |

Locally rehashed 39 artifacts against preserved digests. This covers the three GCA-08 selected checkpoints, all 20 EPC-03 selected checkpoints, 14 EPC-05 development selections, the EPC-02 selected checkpoint and the archived organizer bundle. Full checked paths, file sizes and digests are in `/hpc/faststorage/chandrayan/experiments/thesis_traceability_v1.67GqDaTT/hpc_inventory.json`.

- `/hpc/faststorage/chandrayan/experiments/case_v2_causal_convergence_v1.kW4AjxP7/seed_42/fit/best.pt` · SHA-256 `ba858c0c894110563a458bdbccfaf971e4f98874c0cd43556535d722063e78e5`
- `/hpc/faststorage/chandrayan/experiments/case_epic_official_v1.nFohrqh7/b2_train/epoch_3.pt` · SHA-256 `c8a3a2b567f1d5671ab91489b320cf4df94f5f3601468fbd4cb7e6682273b714`
- `/hpc/faststorage/chandrayan/experiments/case_epic_four_method_v1.yludzwvX/train_f0_b2/epoch_3.pt` · SHA-256 `1e5fd1dc6ea28ed1df845f019565bbe6a65157188c5e131243870c548d26ef89`
- `/hpc/faststorage/chandrayan/experiments/case_epic_four_method_v1.yludzwvX/scorer_inputs/EPiC-2023-scoring.bundle` · SHA-256 `f7f65dd35b420e78217aeac38aca89a2aa6b906261f16599d134ea0b68ac10df`

## Archive navigation and integrity

The ZIP is a source and research document export. Its generated master index links to all five traceability Markdown registers and the archive-wide source index. Within the archive, research-to-research links retain their relative locations. Links targeting live-only assets, private evidence or executable paths point to the Git checkout or the HPC files listed here. Use the archive source/config index for source listings inside the ZIP. Archive contents exclude raw data, recordings, trained weights, full job logs and Git internals.

Historical contradictions remain visible. Legacy completion statements predate the official-only cohort amendment; broader authorization cannot be inferred. Planned training is distinct from run locks. Epoch-count comparisons require update and traversal counts. The pilot pooled scorer differs from the later recovered organizer scorer. The older PDF exposé and later roadmap describe intent, and cannot upgrade a proposed experiment to completion. The previous benchmark and archive verification records remain unchanged.

## This milestone

Read-only local analysis plus a CPU regression job. No training, GPU or new official predictions were run. The PDF extractor initially produced text containing NUL characters; the inspection used binary-safe text search and extracted both versions with PyPDF2. The current Overleaf draft/source snapshot was unavailable in the accessible project files, checked Git trees and connected document sessions. No historical checkpoint optimizer state or live timing record was recovered. Exact older runs without an identifiable lock remain at report or implementation confidence. See the final execution receipt in `/hpc/faststorage/chandrayan/experiments/thesis_traceability_v1.67GqDaTT` for current Git, usage, validation and archive details.

## GCA-10 width pilot

Worker snapshot 74c1f1b, Slurm 15224. The 12 historical H0 selections were rehashed against their training receipts. The [checkpoint mapping](../../../reports/guarded_width_v1/reused_h0.json) records source revisions and HPC paths. [Guarded width and horizon results](../CASE_Guarded_Ablation_Results_v1.md)

## Guarded width and history replication

Worker 49fec3d, width array 15272, teacher 15273, students 15277. Look up per-arm selections, hashes, curves and teacher fold isolation in the report. [Width and causal history replication](../CASE_Guarded_Width_History_Results_v2.md)

## CASE guarded evaluation visualization

The dedicated `case-evaluation-videos-v1` branch adds a configuration-driven
replay visualizer in `tools/visualization/case_evaluation_videos.py`. It consumes
the verified GCA-10 NPZ replay arrays and emits static PNG, MP4 and NPZ artifacts
under `/hpc/faststorage/chandrayan/research/case_evaluation_videos_v1`.
Raw data, checkpoints and stimulus media remain outside the Git checkout.
[Visualization report](../CASE_Guarded_Evaluation_Videos_v1.md)

GCA-13 uses authenticated raw streams, the locked historical normalizer and reloaded H0 checkpoint hashes plus comparison to stored predictions. [Advancing replay and retrospective videos](../CASE_Guarded_Evaluation_Videos_v2.md)

## V3.9 rendering provenance

The figure catalog locks inputs, code, plot definitions, output hashes and release classification. [V3.9 scientific figure library](../../../reports/thesis_visualization_v39/FIGURE_INDEX.md)

The V3.9.1 audit checks original figure inputs and outputs, selected checkpoints, aligned replay arrays and the public/private file boundary. [V3.9.1 quality audit](../../../reports/thesis_visualization_v391/FIGURE_QUALITY_AUDIT.md)

V3.11 locks the 514-member previous archive, real replay hashes, exact guarded waveform indices and new figure manifests. [V3.11 handoff](../../../reports/thesis_visualization_v311/THESIS_V311_MANUSCRIPT_HANDOFF.md)
