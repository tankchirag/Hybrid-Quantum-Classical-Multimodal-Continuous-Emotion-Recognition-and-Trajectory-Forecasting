# Guarded CASE-V2 advancing replay and retrospective evaluation

GCA-13 uses the archived seed-42 H0 B1 classical attention, B2 projected concatenation, B3 4Q PQC and QSAL 4Q checkpoints. Strict state-dict loading, SHA-256 verification and deterministic CPU reruns establish model identity. The worker uses the same guarded waveform model factory and fit-only normalization as the historical worker. B1, B3 and QSAL trained at `c73f81c56f0dec764d4c1bc2a79319b7ba6a5b97` and B2 at `cff4937114a76dbabb74d8a1d20362380219c65b`. [Full checkpoint hashes and paths](../../reports/guarded_width_v1/reused_h0.json) · [Earlier visualization](CASE_Guarded_Evaluation_Videos_v1.md)

## Selected examples and timing

Selection uses median RMS future movement, the largest valence and arousal RMS movements and the largest mean four-method forecast RMSE on the 160 previously evaluated inner keys. The dense replay neighborhood spans up to four seconds on each side of the stored anchor, with nominal one-second inference stride. Unsupported cutoffs are skipped. The four methods share every retained cutoff and label. The table gives acquisition time from recording start, in seconds.

| Example | Participant | Stimulus | Anchor | Cutoffs |
|---|---:|---|---:|---:|
| Median movement | 8 | scary-2 | 2255.500 | 7 |
| Strong valence | 8 | boring-1 | 324.500 | 5 |
| Strong arousal | 7 | scary-2 | 2029.000 | 9 |
| High forecast error | 8 | scary-1 | 1168.500 | 9 |

The media search found metadata and duration tables in the authenticated CASE source tree. No matching original stimulus video was located there. The nominal schedule establishes clip identity and a five-second guard. Actual playback offsets and acquisition synchronization lack independent verification. CASE stimuli were watched by participants. The plots contain neither stimuli nor participant video. The files are suitable for thesis explanation subject to the applicable rules for presenting participant-derived research results. Raw streams, predictions containing keyed labels, weights and any copyrighted stimulus media should stay in authorized research storage.

## Causality and evaluation

For each cutoff, 120 completed frames contain 500 calibrated ticks in eight channels. The existing guarded support function enforces same-frame past-only selection and at most 10 ms sensor age. At all 30 cutoffs, running the same index calculation after dropping every post-cutoff DAQ row produced the identical prefix indices. The latest source at the final tick was 0.99 **milliseconds** before the decision. The v1 visualization report misstated this unit and described the historical sensor counterfactual as a future-label perturbation. The inference call accepts the extracted waveform and the frozen fit scale only. Current VA uses the preceding joystick sample within 250 ms, and the 20 target times are exact +0.5 s multiples. Historical labels matched at all four anchors and the largest absolute prediction difference against the saved replay was about 1.5e−7. Each repeated anchor inference matched exactly on CPU.

Causal mode shows the full prospective trajectory at issue, advances the simulated recording clock and reveals measured labels at their target timestamps. It updates predictions at each retained cutoff and keeps the final issuance visible through its last target. Retrospective mode shows the same inference arrays with all eligible labels visible. Identical colors and fixed normalized scales support comparison. Dotted lines are each method's own predicted-current hold. Values are raw joystick units divided by 26,225. These examples visualize previously exposed inner participants. Counts describe overlapping cutoffs within four examples, with two distinct participants.

## Metrics

The machine-readable summary reports per-example recognition RMSE, CCC and MAE, forecast scores, +2.5/+5/+10 s scores, prediction variance, own-hold MSE deltas, displacement skill and measured model CPU time. Recognition points and forecast leads in the same example are dependent. Forecast CCC pools the 20 leads across the example's eligible cutoffs. The examples describe selected behaviors and cannot support an overall ranking.

## Running and outputs

Use the thesis virtual environment with ImageIO and its FFmpeg encoder installed. Run the following from the repository. The destination must be new.

```bash
export CASE_REPLAY_HPC_ROOT=/hpc/faststorage/chandrayan
python -m tools.visualization.case_replay_v2 \
  --config configs/case_replay_video_v2.json --out /path/to/new/replay
```

The durable release is at `/hpc/faststorage/chandrayan/research/case_evaluation_v2.3Q4EXDM8/release`. It includes eight MP4 files, four PNGs, four PDFs, four NPZs and a JSON summary with each artifact SHA-256. The dataset, earlier visualization and width/H2 output directories were read-only inputs. Job 15402 lacked ImageIO in the training virtual environment. Using the installed user-site encoder recovered execution in job 15403. Job 15404 caught a renderer import regression before processing data. The release worker imports display constants from their defining module. [Worker](../../tools/visualization/case_replay_v2.py) · [Renderer](../../tools/visualization/case_replay_render_v2.py)

Slurm 15405 passed 15 focused tests and rendered the release. All eight MP4 files decoded without errors using FFmpeg. Replay and retrospective figures agree on the underlying prediction arrays. [Artifact hashes, metrics and CPU timings](../../reports/guarded_case_video_v2/release_receipt.json)

| Example | Model | Recognition RMSE V / A | Forecast RMSE V / A | Forecast CCC V / A |
|---|---|---|---|---|
| median_movement | B1 | 0.3274 / 0.3649 | 0.3963 / 0.4667 | -0.0000 / -0.0002 |
| median_movement | B2 | 0.2855 / 0.3664 | 0.3540 / 0.4401 | 0.0003 / 0.0001 |
| median_movement | B3 | 0.1881 / 0.4269 | 0.1709 / 0.4296 | 0.0001 / -0.0002 |
| median_movement | QSAL | 0.3471 / 0.4334 | 0.3751 / 0.4699 | -0.0001 / -0.0002 |
| strong_valence | B1 | 0.1255 / 0.6443 | 0.4098 / 0.5357 | -0.0010 / 0.0008 |
| strong_valence | B2 | 0.1617 / 0.6428 | 0.3734 / 0.5611 | 0.0039 / -0.0003 |
| strong_valence | B3 | 0.2642 / 0.6272 | 0.2321 / 0.5913 | -0.0042 / -0.0001 |
| strong_valence | QSAL | 0.1186 / 0.5818 | 0.3906 / 0.5356 | -0.0015 / 0.0004 |
| strong_arousal | B1 | 0.1747 / 0.2277 | 0.2052 / 0.6345 | 0.0005 / -0.0019 |
| strong_arousal | B2 | 0.1408 / 0.2259 | 0.1688 / 0.6104 | 0.0020 / 0.0007 |
| strong_arousal | B3 | 0.0666 / 0.1762 | 0.0865 / 0.5541 | -0.0169 / 0.0005 |
| strong_arousal | QSAL | 0.1634 / 0.3009 | 0.1851 / 0.6427 | 0.0001 / -0.0020 |
| poor_mean_forecast | B1 | 1.1011 / 0.8887 | 1.1471 / 0.9829 | 0.0000 / 0.0000 |
| poor_mean_forecast | B2 | 1.0613 / 0.8890 | 1.1062 / 0.9561 | 0.0000 / 0.0000 |
| poor_mean_forecast | B3 | 0.9856 / 1.0623 | 0.9587 / 1.0415 | 0.0000 / 0.0000 |
| poor_mean_forecast | QSAL | 1.1305 / 0.9467 | 1.1279 / 0.9812 | 0.0000 / 0.0000 |
