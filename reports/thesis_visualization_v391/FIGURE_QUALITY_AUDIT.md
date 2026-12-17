# Figure quality audit

The frozen baseline was 7f9c0897f8897fdb2b50b936b8c8a6d771a06714. The V3.9 SHA-256 and 484 ZIP members matched. Each of the 30 portable figure records was checked against its PNG/PDF/SVG bytes and all stated input hashes. For the architecture registry input, the matching original blob was recovered from the pinned plotting revision because the registry subsequently changed. The audit reviewed the plotted panels and metric claims against their corresponding original plotting code and evidence. This milestone rerendered only the new figures and the existing raw example with corrected units.

## Provisional dimensions

No Overleaf source, compiled V3.8/V3.9 manuscript, THI template or LaTeX compiler was found in the accessible project locations. The raster PDF contact proof shows figures at up to 160 mm width, reduced further for tall panels. Full-width reproduction is recommended for the circuit, training, architecture and four-example trajectory panels. Some V3.9 legends use approximately 8 pt at native figure size and become smaller after scaling. Single-column and in-template readability are unverified. The proof PDF is a review aid; use the individual vector PDFs for insertion.

| Figure | Status | Evidence check and limitation |
|---|---|---|
| [case-distribution](../thesis_visualization_v39/main/case-distribution.pdf) | VERIFIED | GCA-06. 800 eligible keys and normalized target units. Eligibility conditions the density. |
| [case-strata](../thesis_visualization_v39/appendix/case-strata.pdf) | VERIFIED | GCA-06. 32 keys per participant. Stimulus comparisons pool cutoff keys. |
| [case-dynamics](../thesis_visualization_v39/appendix/case-dynamics.pdf) | VERIFIED | GCA-06. Pooled current–future correlation includes stable between-person effects. |
| [omg-distribution](../thesis_visualization_v39/main/omg-distribution.pdf) | VERIFIED | OM-01 / OM-02. 3,059 positive-duration records. Cache-source coverage and valid-frame coverage differ. |
| [omg-reconstruction](../thesis_visualization_v39/appendix/omg-reconstruction.pdf) | VERIFIED | OM-10. Drops absolute start time. Midpoint PCHIP uses retrospective neighbor support. |
| [omg-support](../thesis_visualization_v39/appendix/omg-support.pdf) | VERIFIED | OM-10. Native preintersection validation coverage and matched target dynamics use distinct denominators. |
| [candidate-screen](../thesis_visualization_v39/appendix/candidate-screen.pdf) | SUPERSEDED | FND-01 / FND-02 / EPC-04. Task-fit illustration. EPiC row must be read as a protocol. Prefer the updated table. |
| [architecture](../thesis_visualization_v39/main/architecture.pdf) | VERIFIED | GCA-06 / OM-03. Guarded CASE T=120 and F=20. Cited native OMG T=10 and F=10. Output VA has width two. |
| [fusion](../thesis_visualization_v39/appendix/fusion.pdf) | VERIFIED | GCA-06 / OM-03. B3 pools modality projections. QSAL simulates independent Q/K/V circuits before Gaussian attention. |
| [circuit-width](../thesis_visualization_v39/appendix/circuit-width.pdf) | VERIFIED | GCA-10 / GCA-11. At depth 3, 10q rotations, 3q ring CNOTs and q Z expectations. State size is 2^q. |
| [epic-folds](../thesis_visualization_v39/appendix/epic-folds.pdf) | VERIFIED | EPC-03 / EPC-06. Five organizer folds and original file-macro RMSE. |
| [epic-paired](../thesis_visualization_v39/appendix/epic-paired.pdf) | VERIFIED | EPC-06. Subset of archived valence contrasts against the fit mean. Existing synthesis covers both channels. |
| [related-protocols](../thesis_visualization_v39/appendix/related-protocols.pdf) | VERIFIED | CAS-05 / EPC-04. Protocol comparison without common performance scale. |
| [case-leads](../thesis_visualization_v39/main/case-leads.pdf) | VERIFIED | GCA-06 / GCA-10. 20 exact 0.5 s ticks. Mean selected-seed scores and fit-only EDA hold use 160 inner keys. |
| [case-recognition](../thesis_visualization_v39/appendix/case-recognition.pdf) | VERIFIED | GCA-10. Whiskers are seed range and share participants. |
| [omg-recognition](../thesis_visualization_v39/appendix/omg-recognition.pdf) | VERIFIED | OM-03. Whiskers are seed range and share held source groups. |
| [case-training](../thesis_visualization_v39/appendix/case-training.pdf) | VERIFIED | GCA-08. B2 full traversal only. Epoch/block updates and recognition/forecast joint components remain distinct. |
| [omg-training](../thesis_visualization_v39/appendix/omg-training.pdf) | VERIFIED | OM-03. Seed 42, component valence RMSE, fit and held by source. |
| [width-training](../thesis_visualization_v39/appendix/width-training.pdf) | VERIFIED | GCA-11 / GCA-12. Seed 42 visualization. The new exact audit covers all 19 runs and marks final rebound. |
| [case-persistence](../thesis_visualization_v39/main/case-persistence.pdf) | VERIFIED | GCA-08. Archived paired participant bootstrap for five exposed confirmation participants. |
| [case-generalization](../thesis_visualization_v39/appendix/case-generalization.pdf) | VERIFIED | GCA-08. Three repeated seeds at five participants. Seed dots are not additional subjects. |
| [case-trajectories](../thesis_visualization_v39/main/case-trajectories.pdf) | VERIFIED | GCA-13. Same signed keys and target ticks across methods. Current dot plus future trace are joined visually. B2 hold is the gray reference. |
| [case-displacement](../thesis_visualization_v39/appendix/case-displacement.pdf) | VERIFIED | GCA-13. Predicted change subtracts each method’s own current estimate. Zero represents no change. |
| [controlled-contrasts](../thesis_visualization_v39/main/controlled-contrasts.pdf) | VERIFIED | GCA-11 / GCA-12. Paired participant intervals condition on the five inner participants and paired seeds. |
| [h2-movement](../thesis_visualization_v39/appendix/h2-movement.pdf) | VERIFIED | GCA-12. Negative displacement skill favors zero change. Neural teacher portability remains unmeasured. |
| [runtime-capacity](../thesis_visualization_v39/appendix/runtime-capacity.pdf) | VERIFIED | GCA-10 / GCA-11. Parameter counts and measured mixed-device timings. No hardware-normalized ratio. |
| [omg-target-error](../thesis_visualization_v39/appendix/omg-target-error.pdf) | VERIFIED | OM-10. Separately constructed target representations and matched-key pooled error. |
| [width-performance](../thesis_visualization_v39/appendix/width-performance.pdf) | VERIFIED | GCA-11. Three paired seeds on the same inner cohort. No independent replication. |
| [compute-accounting](../thesis_visualization_v39/appendix/compute-accounting.pdf) | VERIFIED | GCA-10 / GCA-11. Conv1d/Linear arithmetic subtotal, measured peak allocation and analytic state sizes are different quantities. |
| [epic-official](../thesis_visualization_v39/main/epic-official.pdf) | REUSED | EPC-06. Reused organizer figure including external references. Keep on original scale. |
| [case-four-training](appendix/case-four-training.pdf) | IMPROVED | GCA-06. Twelve guarded H0 runs and selected epochs checked against the manifest. Each panel has its own vertical range. |
| [case-waveform-summary](main/case-waveform-summary.pdf) | IMPROVED | GCA-06. Archived calibrated waveform frames and frozen fit-only scales. Aggregate measurement and schematic are labeled separately. |
| [case-raw-units](CASE_RAW_EVIDENCE.md) | HPC_ONLY | Corrected acquisition voltage units and 21 archived current/future targets. |
| Prior CASE raw and support figures | HPC_ONLY | Existing six files were preserved and their hashes checked against the private provenance record. |
| Comparable attention data and final THI layout | BLOCKED | Comparable tensors and the actual template were unavailable. |

## Numeric verification

The four replay checkpoint hashes matched the seed-42 manifest. Each replay tensor used a single shared clock and 20 exact leads. The abstract per-example RMSE values reproduced within an absolute tolerance of 2e−7. V3.9 plot provenance and placement are retained. The architecture diagram is an executed-configuration schematic, with model-local rather than universal modality counts. The historical CASE support figure shows calibrated numerical units as used in stored features. The new private raw panel explicitly labels the source DAQ voltages.
The first audit attempt compared a current traceability registry against a historical input digest. The audit recovered the frozen Git blob and verified its SHA-256. A new packaging test initially expected the older error wording, then passed with the V3.9.1 rejection message. Neither incident changed data or results.

Reproduce with the pinned thesis virtual environment from the repository root.

```bash
python -m tools.thesis_figures.audit_v391 --hpc HPC_ROOT --prior V39_ZIP \
  --out NEW_PORTABLE_DIRECTORY --private NEW_AUTHORIZED_DIRECTORY
python -m tools.thesis_figures.validate reports/thesis_visualization_v391
```

The initial export exposed the repository-wide ignore rule for CSVs. The three explicitly approved derived tables were staged and the export repeated. The archive excludes participant-level raw data.
