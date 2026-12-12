# EPiC thesis synthesis evidence and execution ledger

The synthesis starts from integration revision `cbbd55eb76549ab3caee482331b2300a848de9c2` and uses the frozen official predictions under `/hpc/faststorage/chandrayan/experiments/case_epic_four_method_v1.yludzwvX`. Only the official recognition scope was used. All historical experiment sources and reports were preserved. The sole new scientific computation is a read-only organizer-scale inference check and participant-level bootstrap from saved predictions. There was no new training, checkpoint selection or held-fold model scoring. [Chapter](../../docs/research/CASE_EPIC_Thesis_Scientific_Synthesis_v1.md)

Run from the root with a Python environment containing NumPy and Matplotlib. Use a fresh output directory and set `HISTORICAL` to the frozen official prediction run.

```bash
python -m tools.diagnostics.case_epic_synthesis --repo . --historical "$HISTORICAL" --out "$NEW"
(cd "$NEW" && sha256sum -c "$REPO/reports/case_epic_thesis_synthesis_v1/SHA256SUMS")
```

Set `REPO` to the absolute repository root for the checksum command. The first run checked all seven local conditions against organizer fold and aggregate records. A fresh CPU invocation reproduced the paired contrast JSON and PNG/PDF figures byte-for-byte in the thesis environment. It took 3.757 s wall time, 11.749 s user CPU and 0.410 s system CPU. The figures were inspected visually from PNG previews. Both figures are in Git in 300 dpi PNG and vector PDF. The AI-readable ZIP includes the Markdown, analysis source and result JSON. Obtain the rendered assets from Git or regenerate them with the analysis source.

| Action | Outcome and recovery |
|---|---|
| Baseline and separate research worktree | Remote and local matched the stated baseline before synthesis. |
| Organizer verification and uncertainty | All 70 fold/channel/method and 28 aggregate/channel/method point estimates matched at 10⁻¹². The participant bootstrap retains the original fold and pairing. |
| Figure preview | The first PDF preview command returned exit 127 because `pdftoppm` was unavailable. Existing 300 dpi PNG outputs were resized with Pillow and visually inspected. |
| Historical failures and gaps | The prior adequacy replay had a missing-input-link failure and recovered with job 14518. The historical optimizer state and exact VSL training remain unresolved. The original CLI/retry and archive format incidents are retained in the earlier execution reports. |
| Resources | This milestone used no GPU. The final targeted shared-framework suite ran as a CPU Slurm job. |

The persistent synthesis directory `/hpc/faststorage/chandrayan/experiments/case_epic_synthesis_v1.qjqq2ygf` contains both regeneration directories, timings, final integration tests, Git and ZIP verification, and the final execution receipt. Remaining scientific limitations and the single recommended causal follow-up are in the chapter.
