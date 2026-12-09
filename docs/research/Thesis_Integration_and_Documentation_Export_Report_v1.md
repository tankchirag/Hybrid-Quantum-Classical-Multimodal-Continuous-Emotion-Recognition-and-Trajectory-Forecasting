# Thesis integration and documentation export

9 December 2026 · Technische Hochschule Ingolstadt

## Integrated framework

The shared worktree started at `a3a696e17ccb831706b4e245acee4caf72c3f0d6`, with CASE-V2 and OMG Phase 2 already present. The tested implementation snapshot is `eadb6ec98d05d266a681d9a470485b94fc21ed42`. It was published with a normal fast-forward push to `integration/shared-framework`. Local and remote identity were verified after the push.

The scoped OMG patch comes from `13af877c195998864d4edd2599ddb40f479abe33`. It adds the opt-in decoded-shard cache, native diagnostics, secondary PCHIP and controlled circuits, production benchmark verification, the common CASE waveform interface, and historical research results. The only modified existing file is the native OMG window loader. Its defaults preserve the original development-payload verification and one-shard cache. The CASE patch comes from `f98a68def23b84656abc0df8849d9ffb0ebd28ee`, which contains `2f8827ce6103befd44c56886b970c76448ec79cc`. It adds the causal exporter, reader, configurations, safeguards, matched diagnostics and research documentation. Both scoped diffs applied without conflicts after checks against the same base. The imported paths are recorded in the manifest.

The original CASE-V1 and V2 contracts stay retrospective. Causal CASE is a separate dataset identity and requires validated acquisition boundaries for a prospective claim. OMG native remains primary and PCHIP remains a reconstructed secondary endpoint. The original prediction entry points, model wrappers and four-block decoder were preserved. The one-block arm is available only through the dedicated experiment driver and its negative result remains visible.

Research SLURM scripts and historical Git-publication automation stayed on their source branches. Their execution commands in the original records should be interpreted at those source revisions. No experiment was launched. No original data, checkpoints or existing experiment files were changed. Previously untracked research audits and repeat outputs remain in place and were copied to a private verified preservation directory.

## Branch and workspace disposition

The branch inventory records the live SHA, configured upstream, divergence, unique commits, changed paths and dispositions for every visible local and remote branch. The worktree inventory records dirty and untracked entries. Historical runtime optimization and OMG Phase-2 worktrees had local artifacts, and the temporary causal-normalization worktree also had uncommitted changes. Their contents remain with their respective worktrees. Only the integration branch was pushed during this milestone. Other refs were preserved. [Branch and worktree inventory](Thesis_Branch_and_Worktree_Inventory_v1.md)

## Integrated verification

The selected CPU suite passed 236 tests, with 16 additional CASE adapter, dataset, metric, trajectory and controlled-comparison tests passing. All eight synthetic B1/B2/B3/QSAL forward checks across the CASE-V1 and OMG native configurations verified finite VA outputs, the 20/10-step forecasting contracts, disabled VA history and four decoder blocks. The selected suite also exercises waveform inputs, causal prefix safeguards, sealed-subject rejection, development-only native OMG loading and PCHIP/control paths. No GPU or training job was submitted.

## Documentation evidence

The archive gathers active and historical Git Markdown snapshots and eligible uncommitted Markdown. Byte-identical documents share one archive member with aliases listed in the manifest. Distinct content is kept under branch or commit provenance. The source exposé is included as a text extraction from its tracked PDF. Selected aggregate metrics and compact figures accompany the Markdown. The archive index separates current, historical, uncommitted and negative-result evidence and maps it to thesis chapters. Branches without an attached worktree were inspected through their readable Git refs and history.

The external seal records the final ZIP filename, size, member count and SHA-256. The copy of this report inside the ZIP documents the verified implementation snapshot and collection method. Archive and commit self-identities are recorded outside their own hashed content.

## Verified archive seal

- Archive location `/hpc/faststorage/chandrayan/thesis_exports/Thesis_Research_Documentation_Complete_2026-12-08.zip`
- SHA-256 `cf0fd52960f85066038ca1e5d84331366747ef2f991ad0b312116e6e5ce84f68`
- 165 Markdown files and 281 total ZIP members
- 6,766,587 bytes
- 2,164 source-document occurrences catalogued, including 2,002 byte-identical aliases
- All inventoried worktrees were readable. Every eligible documented version is present as a member or an identical alias.
- CRC, member counts, extracted file hashes, manifest bytes and the installed archive hash passed verification.
- Final remote publication receipt `/hpc/faststorage/chandrayan/thesis_exports/Thesis_Research_Documentation_Complete_2026-12-08.receipt.json`
