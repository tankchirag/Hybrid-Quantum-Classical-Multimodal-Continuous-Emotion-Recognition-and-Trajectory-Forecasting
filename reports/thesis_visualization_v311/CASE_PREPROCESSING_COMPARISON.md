# CASE preprocessing evolution

| Contract | CASE-V1 historical | CASE-V2 retrospective | CASE-V2 guarded |
|---|---|---|---|
| Raw acquisition | Eight DAQ sensor channels, nominal 1 kHz; joystick at 20 Hz | Same source family | Authenticated original DAQ and joystick |
| Input | Eight scalars per 2 Hz step | Eight 500-sample waveforms per 2 Hz step | Eight 500-sample calibrated past-only waveforms |
| Calibration | Author pointwise coefficients | Same | Same |
| Resampling | Linear 1 ms physiology grid and 50 ms annotation grid, then 500 ms harmonization | High-rate waveform and corresponding low-rate endpoint | Latest same-frame observation at or before each grid tick, age ≤10 ms |
| Normalization | Full participant 2 Hz mean and sample SD, epsilon | Same participant low-rate moments applied to waveform | Frozen fit-subject endpoint moments applied to every waveform tick |
| Temporal support | Retrospective full-subject statistics and interpolation | Retrospective full-subject statistics and interpolation | 120 frames, final observation cutoff, no future physiology |
| Labels | Historical interpolated aligned VA | Same indexed targets where verified | Latest annotation at target tick, age ≤250 ms, raw/26225 |
| History/forecast | Typical 120/20 steps, 60s/10s | Typical 120/20 | 120/20 |
| Partitions | Historical fold 1 fit 6–25, validation 1–5 | Same matched fold, 28,400/7,100 keys | GCA-06 fit 11–25, inner 6–10, confirmation 1–5; 480/160/160 keys |
| Scientific limits | Future-dependent inputs | Waveform preserves morphology but legacy preprocessing retains future dependence | Nominal stimulus schedule and guard; independent playback latency unresolved |

Source audit: [Prefix causality](../../docs/research/ai_audits/CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md), [historical matched comparison](../../docs/research/CASE_Causal_Validation_Forecasting_Information_and_Generalization_v1.md), [guarded real-data worker](../../docs/research/CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md). Exact historical serialized CASE-V1/V2 keys have a derived timeline and cannot be identified as the same acquisition timestamp solely from matching nominal stimulus metadata. The new private operator comparison uses the same real recording clock and source operators to illustrate scaling and temporal sampling, without claiming historical trained-input identity. The guarded branch matches stored waveforms. The 2 Hz grid is a shared task design with computationally manageable 120-step temporal context. No independent optimal frequency comparison was performed.

## Same recording comparison result

Authorized participant 8, scary-2, cutoff 2,255.500 s acquisition time. The private four-panel comparison shows ECG voltage, V1 scalar subject z-score, V2 linear waveform operator versus the past-only guarded frame and observed VA plus archived guarded target ticks. All 120 guarded frames reproduced byte-exact from raw support indices. Legacy operators use the CASE interpolation and subject-normalizer classes on the original whole-record 2 Hz grid and the local 500 ms waveform grid. The historical exported video-relative origin remains unverified. The plot is an operator reenactment on a common raw clock and does not establish historical serialized input parity.

Private artifact and its complete source hashes are in `/hpc/faststorage/chandrayan/thesis_exports/visualization_v311/authorized/research/case-preprocessing-private.pdf` and the adjacent private figure catalog. Use the existing [portable waveform summary](../thesis_visualization_v391/main/case-waveform-summary.pdf) for publication preparation. The earlier license review established the public CASE CC0 record; keeping individual waveform diagrams in authorized storage preserves the project's existing release practice.
