# Phase 2B-3 — OMG continuous VA reconstruction at 2 Hz

## Input and scope

The canonical annotations (`reports/omg_canonical_metadata.csv`) remain immutable. Reconstruction operates on **all train/validation annotation rows**, irrespective of media recovery. Separate spline fits are created per `(partition, sequence_id)`; source IDs must agree within a sequence. No train/validation crossover is permitted in interpolation.

For each utterance with start/end times, anchor at `t_i = (start_i + end_i) / 2` using original `valence` and `arousal` columns. Sort by anchor time; reject duplicate / nonincreasing times. With 3+ anchors fit independent SciPy `PchipInterpolator` curves for V and A, with 2 anchors use linear interpolation, with one anchor skip (no synthetic time series). Sample the globally aligned half-second grid **only inside** `[first_anchor, last_anchor]`. No extrapolation. Enforce physical ranges V in [-1,1], A in [0,1].

The output is a **retrospectively synthesized target sequence**, not newly observed frame-level ground truth. Interpolation may use labels from utterances occurring after the query frame. **Do not feed these synthesized targets as observed causal history to a forecasting model** (and especially not at validation/test time); define an explicit deployable causal-history policy separately. Do not form forecasting windows across source/sequence boundaries, gaps that should be masked, or partition boundaries. Fixed framework dimensions: 2 Hz, T=10, K=10, H=10, stride 1; this step only builds targets, *not* windows.

## Command

```powershell
python -m unittest discover -s tests -p "test_omg_pchip_targets.py" -v
python -m tools.preprocessing.build_omg_pchip_targets --canonical-csv reports/omg_canonical_metadata.csv --reports-dir reports
```

## Outputs

- `reports/omg_pchip_2hz_targets.csv` — rows with `(partition, source_id, sequence_id, frame_index, time_seconds, valence, arousal, anchor_count, method, target_origin)`.
- `reports/omg_pchip_sequence_summary.csv` — per-sequence reconstruction method and coverage.
- `reports/omg_pchip_2hz_summary.json` — aggregate counts and warnings.

Do not mistake frame counts for independent observations; both sparsely annotated intervals and long gaps can create many synthetic points. Future step: inspect gap distribution, coverage and the causal-history contract before slicing windows.


## Configuration-driven revision (Phase 2B-3)

The operational sampling frequency is read from `configs/datasets/omg_trajectory.yaml`
by `python -m tools.preprocessing.build_omg_pchip_targets --config ...`.
The algorithm accepts `frequency_hz` as a keyword parameter, independently of
window length or available input modalities. Only the frequency is currently
parameterized; the declared interpolation/grouping policies are **fixed PCHIP
semantics for this version**, not implemented runtime switches. Do not silently
change the YAML policy declarations expecting changes to take effect.

This produces `omg_pchip_2hz_targets.csv` for the official 2 Hz setting.
At other frequencies the file is labeled with that frequency. The sequence
summary and JSON summary retain their original names and will be overwritten,
so use a separate `--reports-dir` for alternative-frequency experiments.

The old `T=10, K=10, H=10` OMG proposal must not be used by default. The completed
CASE experiment used `T=120, K=120, H=20` at 2 Hz; OMG values are **undecided**
pending annotation-gap, sequence-duration and leakage audit. No windows are built
by this target reconstruction module.
