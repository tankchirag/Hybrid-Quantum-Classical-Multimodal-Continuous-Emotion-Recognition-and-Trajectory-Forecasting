# CASE-V2 status and HPC handover — 2026-12-04

## Scope and reproducibility

This record concerns the independent `research/case-v2-waveforms` worktree. Original CASE-V1, OMG-Emotion and the separate HPC research checkout are not to be modified by this handover.

**Last confirmed Git milestone:** `8f986eb`, `feat(case-v2): waveform preprocessing and verified B2 training integration`. All 16 CASE-V2 unit tests passed on Windows. The worktree was clean after this commit. The transfer patch added since then is not yet confirmed committed or pushed.

## Data, methods and checks completed

- CASE-V2 development cohort: 25 participants x 8 videos = **200 sequence files**. Physiological raw recordings calibrated with existing CASE preprocessing. Causal 500 ms waveform frames, 8 physiological channels, 1 kHz, aligned to the V1 2 Hz timestamps.
- Frame convention: waveform for time `t` covers `[t-499 ms, t]`. First logical V1 window per video excluded to avoid crossing stimulus boundaries. Per-video waveform arrays contain `N` frames in `(N,8,500)` layout.
- CASE-V1 `X`, `label_history` and `y` reproduced in the causal pilot. Per-video audits and 200-file export checks passed for development participants only.
- Fold 1: subjects **6–25 training (28,400 windows)**, subjects **1–5 validation (7,100 windows)**. Participants 26–30 remain sealed.
- Waveform frame CNN: each `(B,120,500)` modality yields `(B,120,128)` embedding; existing corrected no-history B2 fusion, Transformer, heads and MSE loss reused.
- B2 on real CASE-V2 samples: CPU and CUDA training gates passed, including finite gradients, optimizer updates and independent validation. Full runner CUDA one-batch smoke passed on Windows after enabling `torch.use_deterministic_algorithms(True, warn_only=True)` to accommodate memory-efficient attention and `adaptive_avg_pool2d_backward_cuda` nondeterministic operations. **This is not a full-epoch benchmark.**
- Current GPU environment confirmed: PyTorch `2.1.0+cu121`, CUDA available on RTX 4070. No claim is made about HPC dependencies until tested there.
- Development sequence files measured **200 / ~0.884 GiB** (PowerShell measurement), or ~0.889 GiB including reports/manifests in the transfer preflight.
- Transfer preflight and its two tests passed locally.

## Current blocker: transfer ZIP incomplete

On 2026-12-04, `python -m tools.case_v2.prepare_transfer --root 'D:\Datasets\CASE' --write --output 'D:\Datasets\CASE_V2_HPC_data.zip'` showed only initial `PASS` and then failed to progress overnight. A second PowerShell session found `D:\Datasets\CASE_V2_HPC_data.zip.partial` at **0 bytes** and two matching Python process entries. `D:\Datasets\CASE_V2_HPC_data.zip` **does not exist**. Its attempted ZIP read and SHA-256 failed because the final file was missing. Packaging must **not** be reported complete, and no archive checksum has been verified.

The original utility computes a complete SHA-256 pass *before* adding the first file to ZIP, so a zero-byte partial may mean it is stuck reading the first NPZ, not necessarily compressing. The exact blocking operation has not been proven. Do not delete `.partial` or restart the writer while the old process is active.

## Recovery path

1. Identify the `prepare_transfer` process IDs (with `Get-CimInstance Win32_Process`) and check disk activity/first NPZ readability. If demonstrably stalled, interrupt the original writer with Ctrl+C in its original terminal. Confirm matching processes ended before deleting any residual `.partial` archive.
2. Use `tools.case_v2.prepare_transfer_rescue` (added in a separate guarded patch). It streams each file into a `ZIP_STORED` archive and hashes bytes in the same pass, printing `START_FILE` before reading and progress during packaging. It refuses to overwrite an existing final/partial file.
3. Run archive CRC and all 403 per-file SHA-256 checks with `--verify`. Also record SHA-256 for the entire resulting ZIP using PowerShell `Get-FileHash`.
4. Commit new documentation, tests, and utility; push branch only to a **verified** remote. **No Git push has been observed or claimed.**
5. Transfer the verified ZIP to HPC using approved route, checksum it, extract to a new data directory; link V1 processed target samples from an existing HPC path without overwriting V1; run read-only preflight and CUDA smoke.

## Scientific protocol still pending

Match V1 to the *same* start indices as V2 (`start >= 1` for every video); original V1 Fold 1 results based on 28,560/7,140 windows cannot be compared directly to V2's 28,400/7,100. Hold model, labels, splits, normalization definitions, seed policies, loss and evaluation metrics fixed where possible; log the differing feature resolution, waveform encoder parameters/runtime, and nondeterministic CUDA operators. Evaluate current recognition and 20-step forecasting separately, including persistence and mean baselines. Do not access participants 26–30 during development.
