# V3.9 evidence and reproduction

The remote integration baseline was `de49e59ad55937b90ac090da76568bf00f6b398d`. Figure data come from that checked research state and corresponding HPC manifests. Source provenance records the exact plotting commit and SHA-256 of every figure input and rendered file. This milestone performed CPU extraction and rendering. Existing models supplied all prediction files.

Use a Python environment with Matplotlib, NumPy, SciPy, Pillow and the thesis framework dependencies. Run from the repository root with a fresh destination.

```bash
python -m tools.thesis_figures.library --hpc "$THESIS_HPC_ROOT" --out "$FRESH_DIRECTORY"
```

The authorized private rendering option `--include-restricted` additionally reads and displays authenticated participant-8 raw traces. The default generation contains aggregated data and derived plots from already approved research artifacts. The private waveform figures stay on HPC and are outside the portable ZIP. Original stimulus media, transcripts, raw streams, checkpoint weights and keyed prediction arrays remain at their evidence locations.

## Manuscript inventory and placement

The V3.8 manuscript and the compiled PDF were unavailable in the accessible project trees, HPC export tree and connected document sessions. No THI template or LaTeX compiler was found in the execution environment. The inventory therefore uses stable repository paths, not claimed V3.8 figure identifiers. The gallery uses a standard full-text-width layout as a preview. Final THI insertion size and exact replacement decisions remain pending access to the actual manuscript. Both earlier exposé versions and their checksums are recorded in the gap matrix. [Exposé and draft evidence](../../docs/research/traceability/EXPOSE_RQ_AND_THESIS_GAP_MATRIX.md)

## Data and interpretation

CASE EDA covers the authenticated guarded artifact and a participant-8 raw example with exact replay of all 120 input frames. The 25 development participants contribute 800 guarded windows. Distributions are conditional on window eligibility. Historical and guarded protocols stay separate. Full cohort per-record duration, detailed sensor dropout census, independent acquisition synchronization and independently validated stimulus playback offsets were outside the verified figure inputs. The raw figure labels DAQ units rather than guessing hardware calibration units.

OMG EDA includes the local train and validation utterance records, actual cache manifests and archived executed validation feature masks. Published full-corpus counts differ from the locally available subset. The reconstruction illustration demonstrates native utterance labels, a hold released at the utterance end and midpoint PCHIP. The matched empirical diagnostic concerns target construction and is not fresh native fine-grained ground truth.

Recognition and forecasting use the original score and prediction files. Observed seed ranges are descriptive. Confidence intervals are plotted only when the archived estimate explicitly provides paired participant bootstrap bounds. GCA-13 comparisons visualize the already exposed participants. Published EPiC references and the official organizer spread are in the EPiC synthesis. Width contrasts use exposed development selections. Runtime symbols distinguish full and MIG A100 allocations, and the classical MAC subtotal excludes simulator work. No attention tensors were recovered for a comparable B1/QSAL attention figure, and no new inference was used to generate them.

## Prior evidence and remaining gaps

The figure inventory distinguishes existing repository figures from new visualizations. The completed plot-only GCA-13 videos remain the synchronized-clock replay evidence. Their reveal timestamps correspond to the earlier simulated acquisition clock. Separate analysis of stimulus playback synchronization remains unresolved. [Evaluation video report](../../docs/research/CASE_Guarded_Evaluation_Videos_v2.md)

Use the placement and captions file to select a concise manuscript set. The architecture, CASE/OMG evidence, CASE horizon curves, illustrative trajectories, paired persistence contrasts and width/history contrasts cover the main narrative. The EPiC synthesis chart remains the primary visual for official/external organizer comparison. The companion fold spread and paired displays belong in the appendix. The related-work figure compares protocols rather than ranking incompatible metrics.

## Execution and recovery

The exploratory renderer revealed a schema error when a list-valued target delta was treated as a dynamics record. The revised plot reads explicitly named native and PCHIP entries. A submission was attempted before the worker script finished staging. The submitted CPU worker 15602 then failed because the compute image lacked Git. Job 15603 pinned the full plotting revision from the staged checkout and successfully validated the portable intermediate and private raw-waveform editions. Job 15604 rendered the final portable layout and additional width and computation comparisons. Each invocation used a fresh output directory.

Run receipts and original output files are under `/hpc/faststorage/chandrayan/thesis_exports/visualization_v39.sotwami3`. The two private waveform figures live under `authorized/research`, accompanied by checksums in `authorized/FIGURE_PROVENANCE.json`. Final portable figures omit both raw waveform items. No Slurm GPU allocation, training or checkpoint modification was required.

## Release verification

The checked release has 30 portable figures and 89 individual figure files. There are eight main recommendations and 22 appendix figures. The official EPiC comparison was reused byte-for-byte, and 29 portable figures were newly generated. Two additional raw CASE figures were rendered and verified in authorized storage. Contact sheets and the reproducible LaTeX gallery accompany the figure files. Thirty targeted Python tests passed. CPU jobs 15603 and 15604 completed in 60 and 31 seconds respectively. All portable figures were checked against the provenance manifest and inspected through contact sheets.

The local OMG input contains 3,059 labeled positive-duration train/validation records from 148 source IDs before media filtering. In the 800 eligible CASE windows, median observed absolute change at +10 s was 0.0146 valence and 0.0231 arousal on the normalized target scale. This is a label statistic conditioned on the archived windows and helps contextualize persistence as a comparator.

| Thesis section | Main recommendation | Companion appendix |
|---|---|---|
| Data and scope | CASE label coverage; OMG annotation and cache coverage | Candidate matrix, movement, stimulus strata, feature support, reconstruction |
| Methods | Executed recognition and forecasting architecture | Four fusion diagrams and circuit widths |
| Recognition | Official EPiC comparison | CASE and OMG recognition, EPiC fold spread and paired contrast |
| Forecasting | Lead curves, four replay examples and paired persistence contrast | Participant variation, displacement, native and reconstructed OMG target errors |
| Ablations and computation | Paired width and history contrasts | Convergence, H2 movement, module sizes, MAC subtotal, peak memory and width scores |

The first staged diff flagged Matplotlib SVG trailing spaces and a terminal blank caption line. The publication step normalized that whitespace, recalculated the SVG hashes and revalidated every exported file.
