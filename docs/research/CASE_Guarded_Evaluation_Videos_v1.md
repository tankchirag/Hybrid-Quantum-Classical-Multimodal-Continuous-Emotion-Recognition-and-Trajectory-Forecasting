# Guarded CASE-V2 Evaluation Visualization Report

## Status

This artifact is a retrospective guarded H0 replay visualization. It is not a new
independent test, not a real-time demonstration, and not evidence of
stimulus-to-acquisition synchronization.

## Saved models

The four seed-42 H0 anchors used by the verified width replay were:

| Method | Epoch | SHA-256 |
|---|---:|---|
| B1 | 1 | `a6556c1ee72d2697f2d49af3e75207070cd96a6cc801d7fdb8d642899593c0ce` |
| B2 | 1 | `b09eb2e3cea58480decb81421f2a570beed5547d5fd35b7ed397bb7c2c7c13e5` |
| B3 | 9 | `ec1eb077fbfe82bf03e758f8a7541ef148805d6cc6310ad67db4e8c3bf8fdb09` |
| QSAL 4Q | 1 | `03370bf849b033b8a5e058ea06feeff91260029dd4ebba351db182d7eda39aee` |

The checkpoint paths and provenance are recorded in
`reports/guarded_width_v1/reused_h0.json`. B2 seed-42 hash text above is taken
from that manifest.

## Replay contract

The 160 selected inner cutoffs use the verified `prepared_v2` replay data:
participants 6–10, 120 past 500 ms waveform frames (60 seconds), 500 past-only
physiology samples per frame, and 20 future supervision targets at 0.5 through
10 seconds. The replay arrays contain recognition predictions, future forecasts,
ground-truth current values and future targets.

The existing replay audit confirms zero waveform differences under future-label
perturbation and a latest source age of 0.990 seconds for the sampled perturbation
checks. Independent sensor/stimulus clock alignment remains unverified.

## Prespecified clip selection

Selection is based only on the 160 inner replay keys and uses:

1. median joint future RMS movement;
2. maximum valence RMS movement;
3. maximum arousal RMS movement;
4. maximum mean four-method forecast RMSE.

The generated clips were:

| Category | Participant | Stimulus | Cutoff |
|---|---:|---|---:|
| Median movement | 8 | scary-2 | 2255.500 s |
| Strong valence movement | 8 | boring-1 | 324.500 s |
| Strong arousal movement | 7 | scary-2 | 2029.000 s |
| Poor mean forecast | 8 | scary-1 | 1168.500 s |

The displayed values are normalized guard-scale outputs. Raw joystick units may
be obtained by multiplying normalized values by 26,225.

## Media synchronization

No independently verified CASE stimulus playback offset or acquisition
synchronization evidence was found for these replay cutoffs. The generated
videos therefore contain a plot-only fallback panel and do not show CASE
stimulus footage. This avoids inventing frame-accurate alignment.

## Generated artifacts

Durable output directory:
`/hpc/faststorage/chandrayan/research/case_evaluation_videos_v1`

The directory contains four PNG retrospective figures, four MP4 plot-only
retrospective videos, `selected_predictions.npz`, and
`visualization_summary.json`. The NPZ contains the selected ground-truth current
values, future targets, recognition predictions and 20-lead forecasts for all
four methods.

The exact image, MP4 and JSON SHA-256 values are recorded in
`visualization_summary.json`.

## Reproduction

```bash
python3 tools/visualization/case_evaluation_videos.py \
  --replay-dir /hpc/faststorage/chandrayan/experiments/guarded_width_v1.JQypRUe2/pilot \
  --prepared /hpc/faststorage/chandrayan/experiments/case_v2_causal_h0_h2_v1.AABz5zXs/prepared_v2 \
  --out /hpc/faststorage/chandrayan/research/case_evaluation_videos_v1
```

Focused tests:

```bash
python3 -m pytest -q tests/test_case_evaluation_videos.py
```

## Limitations

- Participants 6–10 are an already inspected held-development cohort.
- The visualizations do not establish independent subject generalization.
- Stimulus identities are shared; the examples are not unseen-stimulus evidence.
- Source media is not included and playback alignment is unverified.
- The clips are individual qualitative examples, not population superiority
  claims.
- No model training was performed.
