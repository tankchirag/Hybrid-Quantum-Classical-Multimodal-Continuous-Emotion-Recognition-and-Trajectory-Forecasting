# Guarded CASE-V2 width replication and cross-fitted history

GCA-11 completed nine QSAL fits across 4Q, 6Q and 8Q with seeds 42–44. GCA-12 completed six recognition-only B2 teacher fits and ten paired B2 student fits with seeds 42–43. The student and width workloads each traversed 480 fit windows three times, 180 optimizer updates per run. Selection used minimum noninitial inner joint MSE on 160 windows from five previously inspected participants. This is exploratory participant-disjoint evaluation. [Frozen decisions](CASE_Guarded_Width_History_Decisions_v2.md) · [Research plan](CASE_Guarded_Quantum_Width_and_H2_History_Research_Plan_v2.md)

## Width

The comparison kept waveform input, 60-second history, H0, decoder, 20 leads, seed pairing, optimizer and loss fixed. Equal-shaped parameters copied the per-seed 4Q initialization. Width-dependent tensors retained shape-specific initialization. PyTorch complex64 analytic statevectors executed the same ring-entangled circuit with three reuploading layers. The gate compared outputs and derivatives for inputs and both trainable angle tensors to PennyLane at each width. Optimizer registration and nonzero circuit updates were verified for all nine runs. [Worker](../../training/guarded_width_history_v2.py)

6Q minus 4Q selected joint MSE averaged −0.00065 (participant-bootstrap 95% interval −0.00793 to +0.00714). The 8Q contrast was −0.00343 (−0.01167 to +0.00499). The 8Q minus 6Q point estimate was −0.00278 and the participant interval excluded zero, while one of three paired seeds reversed direction. These intervals condition on the observed seeds and five inner participants. Selected differences are small on the same data used for selection. Some final checkpoints rebounded. No width establishes a robust recognition or forecast advantage.

4Q, 6Q and 8Q had 7,886,673, 7,887,479 and 7,888,285 parameters. The classical Linear/Conv1d operation counts from the equivalent module shapes in GCA-10 were 1.0722, 1.0725 and 1.0728 GMAC per window, excluding attention products and simulator operations. Each circuit uses 40/60/80 rotations, 12/18/24 ring CNOTs and 4/6/8 analytic Z measurements respectively. Statevectors contain 16/64/256 amplitudes per instance before batching and backpropagation. Hardware includes full and MIG A100 allocations, so elapsed ratios also reflect device differences. [Cost and horizons](../../reports/guarded_width_history_v2/width_leads_cost.png) · [Reference MACs](CASE_Guarded_Ablation_Results_v1.md)

## H2

At 1:4, B2 with its corresponding recognition teacher averaged −0.01190 joint MSE versus ridge H2 (participant interval −0.01915 to −0.00437) and −0.00285 versus matched H0 (−0.00575 to −0.00021). These small differences condition on the same five inner participants and two student seeds. Ridge 1:2 versus 1:4 differed by +0.00810 (−0.02842 to +0.03995); ridge 1:8 versus 1:4 differed by −0.00057 (−0.01805 to +0.01691). There is no stable ridge ratio ordering. Neural H2 displacement skill remained negative for both channels in both seeds. The design estimates teacher source at 1:4 and latent ratio within ridge B2. It leaves teacher-by-ratio, width-by-history and B1/B3/QSAL teacher portability unmeasured.

Every teacher history excludes the student participant from teacher fitting, or uses the fit-only pool for inner participants. Each estimate uses ten completed frames with first delivery 500 ms after issue. An independent raw-waveform replay covering five keys in each of eight H2 selections reproduced predictions within 3.82e−6. H0 uses no VA input. [Teacher provenance and leakage tests](CASE_Guarded_H2_Teacher_Provenance_v2.md) · [Replay receipt](../../reports/guarded_width_history_v2/replay.json)

## Recognition, trajectories and thesis claims

Historical GCA-10 establishes evaluation-horizon degradation on the original F20 checkpoint families. This replication retained all 20 leads and concentrated on width and history. Historical inner EDA persistence RMSE at +10 s was 0.3976 V and 0.4002 A, lower than the new neural width seed means. Direct width and history results add controlled development evidence for RQ1 and RQ2. RQ3 gains evidence that small level gains can coexist with negative displacement skill. Independently locked generalization, broader H2 portability and parameter/compute-matched quantum attribution remain open. No dedicated short-head training was needed. [Trajectories](../../reports/guarded_width_history_v2/trajectories.png)

## Execution

Run root `/hpc/faststorage/chandrayan/experiments/guarded_width_history_v2.FOJ7B6v9`. Worker was `49fec3d16e1101695e9669ef798471edeb0a2943`; failed initial worker was `31d5001dd8a31cdabd044e2c110ce6abf235f33e`. Slurm array 15262 failed before training because PennyLane initialized a CPU state for CUDA angles. The analytic backend passed the parity gate and jobs 15272, 15273 and 15277 completed. CPU tests 15282 passed 24 cases with one existing tensor-to-scalar warning. Job 15287 replayed H2. Job 15295 failed when encoding NumPy float32 as JSON. The corrected serializer produced the complete aggregate in job 15297. All 19 selected student/width checkpoint hashes were independently recomputed. The accounting and model ledger identify each allocation and selection. [Ledger](../../reports/guarded_width_history_v2/ledger.json) · [Slurm accounting](../../reports/guarded_width_history_v2/accounting.psv) · [Aggregate metrics](../../reports/guarded_width_history_v2/aggregate.csv) · [All leads](../../reports/guarded_width_history_v2/leads.csv) · [Training curves](../../reports/guarded_width_history_v2/curves.csv)

Use the staged worker source, original prepared_v2 path, and preserved `width2.sh` and `history.sh` from the run root to reproduce the training in new directories. The historian CLI uses the original fit/inner key contract and teacher histories from job 15273. The source-controlled aggregation and replay utilities reproduce the published tables. [Results tool](../../tools/diagnostics/guarded_width_history_results_v2.py) · [Replay tool](../../tools/diagnostics/guarded_history_replay_v2.py)

## Selected inner metrics

Cells are seed means of normalized RMSE / CCC. Forecasts pool the 20 leads.

| Arm | Recognition V | Recognition A | Forecast V | Forecast A |
|---|---:|---:|---:|---:|
| h00 | 0.4257 / 0.0670 | 0.4200 / 0.0645 | 0.4292 / 0.0445 | 0.4254 / 0.0427 |
| neural4 | 0.4237 / 0.0661 | 0.4206 / 0.0644 | 0.4277 / 0.0450 | 0.4252 / 0.0430 |
| ridge2 | 0.4302 / 0.0708 | 0.4247 / 0.0401 | 0.4278 / 0.0549 | 0.4372 / 0.0242 |
| ridge4 | 0.4310 / 0.0693 | 0.4206 / 0.0475 | 0.4331 / 0.0478 | 0.4257 / 0.0393 |
| ridge8 | 0.4311 / 0.0687 | 0.4209 / 0.0623 | 0.4333 / 0.0453 | 0.4244 / 0.0403 |
| width4 | 0.4071 / -0.0008 | 0.4064 / 0.0208 | 0.4139 / -0.0004 | 0.4190 / 0.0018 |
| width6 | 0.4068 / -0.0067 | 0.4044 / 0.0268 | 0.4139 / -0.0009 | 0.4203 / 0.0025 |
| width8 | 0.4042 / -0.0002 | 0.4060 / 0.0057 | 0.4124 / -0.0001 | 0.4196 / 0.0004 |

| Arm | Seed | Selected epoch | Selected inner | Final inner | Final fit | Peak GB | Three training epochs (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| h00 | 42 | 1 | 0.68125 | 0.70994 | 0.49000 | 1.30 | 23.00 |
| h00 | 43 | 2 | 0.76625 | 1.24832 | 0.62589 | 1.30 | 23.30 |
| neural4 | 42 | 1 | 0.68026 | 0.70862 | 0.48649 | 1.30 | 23.01 |
| neural4 | 43 | 2 | 0.76155 | 1.24283 | 0.62592 | 1.30 | 23.51 |
| ridge2 | 42 | 1 | 0.68896 | 0.82868 | 0.42850 | 1.31 | 23.07 |
| ridge2 | 43 | 2 | 0.79285 | 1.16209 | 0.41707 | 1.31 | 23.45 |
| ridge4 | 42 | 1 | 0.68122 | 0.81490 | 0.42040 | 1.30 | 23.24 |
| ridge4 | 43 | 2 | 0.78440 | 1.29605 | 0.40159 | 1.30 | 23.23 |
| ridge8 | 42 | 1 | 0.68341 | 0.70737 | 0.46754 | 1.30 | 23.32 |
| ridge8 | 43 | 2 | 0.78105 | 1.19908 | 0.58113 | 1.30 | 23.48 |
| width4 | 42 | 1 | 0.67947 | 0.73316 | 0.53294 | 1.41 | 30.17 |
| width4 | 43 | 3 | 0.67348 | 0.67348 | 0.54948 | 1.41 | 30.20 |
| width4 | 44 | 2 | 0.68040 | 0.70646 | 0.57305 | 1.41 | 34.26 |
| width6 | 42 | 3 | 0.67664 | 0.67664 | 0.54214 | 2.01 | 41.49 |
| width6 | 43 | 3 | 0.67933 | 0.67933 | 0.56155 | 2.01 | 42.44 |
| width6 | 44 | 3 | 0.67541 | 0.67541 | 0.54997 | 2.01 | 42.33 |
| width8 | 42 | 1 | 0.67742 | 0.68660 | 0.55701 | 5.26 | 103.59 |
| width8 | 43 | 2 | 0.67200 | 0.67426 | 0.55919 | 5.26 | 44.35 |
| width8 | 44 | 3 | 0.67362 | 0.67362 | 0.55008 | 5.26 | 45.18 |
