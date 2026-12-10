# Repository, worktree and branch consolidation

10 December 2026. Target branch `integration/shared-framework`. Starting local and live remote tip `9dfc6569f1968ed1ccaaf987ee87d2d7b1048446`.

## Inventory and branch synchronization

The pre-change inventory covers 12 linked worktrees in one Git repository, 17 local branches, 24 live remote heads, 25 local remote tracking refs including the symbolic remote HEAD, and five tags. The nearby project directories inspected use the same common Git directory. The inventory includes per-worktree paths, HEAD, status, ignored path records, upstreams, merge bases and ahead/behind counts. The integration matrix has one row per inventoried ref and distinguishes reachable work from history retained on source refs. [Inventory](../../reports/consolidation_2026-12-10/repository_inventory.json) · [Integration matrix](../../reports/consolidation_2026-12-10/integration_matrix.csv)

| Source | Action and result |
|---|---|
| `research/omg-expressive-information-v1` | Committed the independent verification and native OMG repeat evidence on its source branch as `536b85ff766579a1184388bc01a5d487cb67f68a`, published its same-name upstream, then merged via `fac76c9e5d5b30d8399224e8bd6c1cf91929a178`. |
| `archive/case-b2-v1-diagnostics-recovered-20261206` | Merged the archived recovery via `b4cdfbbd0b29bcc4daebfc1e47830b0f8fa0a042`. Its historical diagnostics remain opt-in. The archive ref was preserved. |
| `research/case-causal-information-generalisation-v1` | Merged its documented history, which also includes `research/case-causal-normalization-persistent-v1`, via `0dc8070821c3891310a744192ef94920f093737a`. Both source branches were set to their identical same-name remote tips. |
| `hpc/omg-phase2` | Committed three lightweight preflight records as `362bee6366d80098e7c1515ebec58ab5de6ffaa7`, pushed normally and merged via `02c86f1f712c700fb8bc014eafbd650b999b2621`. |
| `research/case-v2-hpc` | Local tip matched both `origin/research/case-v2-waveforms` and `origin/research/b2-generalisation` at `8b0e005f63a6227ffa52e4e22df685aa27f6e041`, already reachable from integration. Published `origin/research/case-v2-hpc` at that SHA and set it as upstream. The waveform ref still points to the same SHA. |
| Independent local audits | Added the Codex, Copilot and CASE prefix audit reports in `dc5836f2b982b5994152612d39e35a6ecb520a27`. |

The historical B2 phase alias remains ahead of its same-name upstream by three commits already published under the performance branch and contained in integration. The independent main PR merge commit retains its main-only ancestry; its tree equals the common merge-base tree. Local-only historical markers, archives, backups and drafts remain in place. A private, access-restricted tarball of small residual nonignored worktree files is recorded in the readiness JSON. Dataset, media, checkpoints, environments, transient outputs and potentially private drafts are excluded from Git additions and the documentation export. Existing references to those files remain in the research records. [Synchronization and artifact records](../../reports/consolidation_2026-12-10/scientific_readiness.json)

## Scope and compatibility

The only conflict was add/add in `training/convergence_pilot.py`. The chosen research version preserves the defaults and adds optional train-step batch transformation, auxiliary loss and archived epoch weights. Active production model and quantum source files match the starting integration tip. CASE historical and guarded routes, OMG native and reconstructed targets, attribution, recognition-first and benchmark variations remain separate. [Framework status](Thesis_End_to_End_Implementation_Training_Evaluation_Status_2026-12-10.md)

## CPU verification

Job `13846` completed with exit code 0. B1, B2, B3 and QSAL imports passed. The supported suite passed 97 tests, covering framework contracts; causal CASE preprocessing and adapters; CASE-V2 waveforms, B2 integration and decoder; QSAL gradients and source propagation; OMG cache/batch optimization, targets and decoder; CASE multitask follow-up; convergence, matched quantum and multiseed tooling. The active QSAL gradient test emitted a tensor-to-scalar warning. Logs are in the persistent export directory. No GPU or training job was requested.

The initial wider suite exposed three pre-existing legacy test issues. The ECG contract file reads a nonexistent `ECGEncoder.synthetic` during collection, the old QSAL test imports removed module `models.wrappers.qsal_half`, and the encoder-shape test asks pytest for an undefined `name` fixture. Those files match the starting integration tip. A retry initially passed a literal shell brace expression to pytest; the final run used expanded, explicit test paths. [Test evidence record](../../reports/consolidation_2026-12-10/verification.json)

## Documentation preservation

The union of tracked Markdown paths at inventoried local and remote tips was checked against the merged tree. Historical revisions of a shared path remain accessible through Git ancestry. The root index prioritizes recent studies, carries the tracked exposé text, and lists the delivered Markdown by path. The current snapshot is exported from the verified integration SHA and includes full Markdown at original relative paths. Its adjacent receipt records the exact SHA, per-file hashes, archive SHA and extraction verification. The older broader historical export and the private worktree backup are separate artifacts. [Documentation index](../../THESIS_DOCUMENTATION_INDEX.md) · [Exact-commit exporter](../../tools/diagnostics/export_integrated_thesis.py)
