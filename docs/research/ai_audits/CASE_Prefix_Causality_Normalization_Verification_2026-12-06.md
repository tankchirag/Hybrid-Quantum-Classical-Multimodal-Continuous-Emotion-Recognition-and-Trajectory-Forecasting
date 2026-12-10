# CASE prefix causality and normalization verification

6 December 2026 · THI master's thesis · `integration/shared-framework` at `a3a696e`

## Finding

**CASE-V1 and CASE-V2 both violate the prospective input contract.** Their model inputs depend on physiology after the forecast cutoff through full-record participant normalization. In an in-memory replay of the preprocessing operations, adding 1 V to raw ECG only in a *later video* changed all 120 ECG history values in the selected V1 input and all 60,000 ECG history samples in its V2 counterpart. The maximum absolute difference was 0.518718 normalized units in both. Unscaled pre-cutoff physiology and both VA target arrays were identical across runs. Replacing the statistics with fixed or prefix-only statistics in the counterfactual eliminated this difference.

Two-sided linear interpolation is a separate possible source of lookahead. On a synthetic raw support gap from 499 to 501 ms, changing only the 501 ms value moved the output at the 500 ms cutoff from 3 to 11 before any normalization. Exact-cutoff support in the normalization fixture ruled out that mechanism there. These checks establish input dependence. They do not measure score inflation or show that model inputs contain labels or another participant's data.

## Executable order at the frozen revision

| Order | Files and operations |
|---|---|
| 1. Load and calibrate raw values | V1 `scripts/generate_case_dataset.py:132–165` calls `CaseProcessor.process_video`. The processor resolves the DAQ and joystick files and invokes the author pipeline at `datasets/processors/case_processor.py:135–158`. V2 calls the same author pipeline at `tools/case_v2/build.py:40–53`. `datasets/preprocessing/case_author_pipeline.py:56–77,84–169,221–245` loads tab-separated files, converts seconds to milliseconds, and applies fixed channel calibration and joystick conversion. ECG is `(raw − 2.8) × 20`. |
| 2. Assign video IDs and trim unassigned rows | `case_author_pipeline.py:175–208,247–269` annotates each raw stream and drops rows with video ID zero. `datasets/preprocessing/case_label_generator.py:58–115` uses metadata sequence order and the nearest recorded timestamp to each cumulative duration, including that endpoint in the video. This early tagging is distinct from selecting a single video's rows for windows. Nearest-endpoint tagging and later interpolation of video IDs deserve independent boundary tests. |
| 3. Interpolate both streams on the participant timeline | `datasets/preprocessing/case_interpolator.py:9,47–77,84–116,124–178` builds a fixed-duration 1 ms physiology grid and 50 ms VA grid, starting at zero. It applies `np.interp` to each non-time column, including the video tag. The original implementation uses first/last endpoint values outside observed support. The exact raw time used by an interpolated value is distinct from its output timestamp. |
| 4. Construct the 2 Hz timeline | `datasets/preprocessing/case_harmonizer.py:108–118,124–184,192–225,233–285` interpolates again onto 500 ms grids, rounds interpolated physiology video IDs and inner-joins physiology and VA by timestamp. Under the normal 1 ms/50 ms grids the 500 ms ticks coincide with grid entries. The second interpolation then retrieves entries already computed by the first. The executed resampling loops apply no explicit antialias filter. |
| 5. Normalize across the harmonized participant table | V1 `case_processor.py:160–190` calls `SubjectNormalizer` before selecting a video. `datasets/preprocessing/subject_normalizer.py:45–96` computes a per-channel Pandas mean and sample SD over the supplied subject table, with `epsilon=1e-6` and eight input columns configured in `configs/datasets/case.yaml:143–173`. V2 `tools/case_v2/build.py:55–68` saves those same 2 Hz moments for later application to the 1 kHz arrays. `datasets/preprocessing/label_scaler.py:79–118` separately applies fixed affine VA scaling to label columns. |
| 6. Select a video and construct scalar windows | V1 `case_processor.py:232–289` filters by video after normalization. `datasets/preprocessing/temporal_contract.py:187–253,267–277` casts inputs/targets to float32 and slices features and history targets at `[s:s+120]`, with future targets at `[s+120:s+140]`. The recognition adapter at `datasets/adapters/case_training_adapter.py:62–76` takes the last history label. Forecast steps are +0.5 through +10.0 s relative to that cutoff. `scripts/generate_case_dataset.py:202–213` exports these arrays. |
| 7. Build V2 waveform frame sequence and index windows | `tools/case_v2/build.py:86–101` constructs and checks the corresponding 2 Hz contract against V1. Lines 103–130 select endpoint times from `times[1:len(video_df)-H]`, take 500 points `[t−499,t]`, check intra-frame video IDs and apply the 2 Hz statistics to the 1 kHz waveforms. The endpoint comparison tests alignment and consistent units. `datasets/wrappers/case_v2_indexed_dataset.py:33–62,82–111` maps V1 window key `s≥1` to physical frame offset `s−1`, slices 120 frames and reads V1 history/future labels at `s`. A V2 sample has shape `[120,8,500]` before the loader separates modalities. |

The full participant table can include later portions of the same video and other tagged videos. Filtering the export to emotional videos or group-disjoint partitions leaves those records in scope for the earlier normalization. The public V1 `CaseProcessor.process_subject` also normalizes the full table and directly constructs windows without the video selection used by the per-video exporter (`case_processor.py:194–212`). The results here concern the per-video export workflow. The V1 generation script iterates through all 30 participants and was never executed in this audit.

## Counterfactual and measurements

I executed the real raw parser, affine calibration, metadata-driven video labeling, two interpolation stages, subject normalizer, label scaler and temporal contract using synthetic tab-separated streams in memory. I reproduced the V2 frame slice and arithmetic directly from `tools/case_v2/build.py:106–129`, without calling the filesystem-writing exporter. The fixture uses 0–75 s at 1 kHz, video 1 through 70 s, a 60 s cutoff at logical window start 1, and fixed annotations. Only raw ECG voltage strictly after the cutoff is perturbed. The perturbation is a controlled stress test, not an estimate of physiological variation or score sensitivity in the development cohort.

| Raw change | 2 Hz ECG mean / sample SD | V1 ECG history changed, max / mean abs difference | V2 ECG history changed, max / mean abs difference | ECG cutoff value after normalization |
|---|---|---|---|---|
| Original | 10.000000 / 5.831206 | Reference | Reference | 1.028947 |
| +1 V after 70 s, video 2 | 11.324503 / 9.163531 | 120/120, 0.518718 / 0.250026 | 60,000/60,000, 0.518718 / 0.249845 | 0.510229 |
| +1 V after 60 s through 70 s, video 1 | 12.649007 / 10.942529 | 120/120, 0.722711 / 0.326350 | 60,000/60,000, 0.722711 / 0.325650 | 0.306236 |
| +1 V only at 60.001 s | 10.000000 / 5.831206 | 0/120, 0 / 0 | 0/60,000, 0 / 0 | 1.028947 |

The equality assertions cover all eight unnormalized channels on the pre-cutoff 2 Hz grid and 1 kHz timeline and both VA arrays. The V2 endpoint equivalence check passed for all channels at the exporter's tolerance. The counts in the table are restricted to the perturbed ECG channel. For unchanged pre-cutoff value `x`, its two normalized values differ by `(x−μ_after)/(σ_after+ε) − (x−μ_before)/(σ_before+ε)`. The perturbation enters through the moments. At cutoff the calibrated raw ECG value is 16 in every run. V1 and V2 share the same affine transformation, subject to V2's intermediate float32 conversion. V2 changes all observed waveform amplitudes and offsets in the fixture, preserving equal V1/V2 endpoint scores while changing interior samples.

The isolated spike at 60.001 s changes the 1 kHz ECG moments from mean 10.000000 and SD 5.773618 to mean 10.000267 and SD 5.774357. It leaves the 2 Hz moments unchanged and therefore produces no pre-cutoff V1 or V2 difference. This dependence on the lower-rate *sampling grid* distinguishes the actual V2 implementation from a hypothetical full-rate scaler. A full-rate scaler would still violate causality if fit on the complete record.

An initial exploratory fixture used exactly constant nuisance channels. The V2 intermediate float32 cast followed by centering with float64-derived moments amplified small roundoff through the epsilon denominator, and the all-channel endpoint assertion failed. I then used varying nuisance channels with identical prefixes across conditions and reran the assertions successfully. This was a synthetic corner case and its prevalence in CASE is unmeasured. Include near-zero variance and dtype-order checks in the correction.

### What changes under different policies

| Policy | Available information | Verified or expected behavior |
|---|---|---|
| Global train-fitted | Use a scaler fit exclusively on the training participants in the current fold, then freeze it for all validation/test transformations and inference. Standard statistics can use completed historical training sessions available before deployment. | Holding a reference scaler fixed gave exact invariance in the synthetic replay. The code used reference moments as a fixed-state stand-in, without simulating a separate training cohort. Fold provenance and training-only fitting must be enforced in production. |
| Per-subject full-record | Each transformed participant contributes their own entire harmonized record, including later epochs. | Executed V1/V2 policy. A disjoint participant split prevents train/validation identity overlap while leaving the violation within that participant's timeline. |
| Causal prefix-only | Estimate moments from raw-supported observations available by the cutoff, with explicit cold-start behavior. One set of moments at cutoff applied to the entire current prefix, or state updated as each sample arrives, are both possible contracts. | The fixture used moments through 60 s for the entire current window. All measured differences were exactly zero with dense raw support. Both sides must receive the same prefix preprocessing. A running per-tick policy can differ numerically and needs its own version. |
| Per-video full-record | Estimate moments from the entire current video. | Later-video perturbation caused exactly zero difference, while same-video perturbation still changed all 60,000 V2 ECG history samples (max 0.881244). The unchanged standardized cutoff in this condition shows that a single endpoint can miss a distribution change across the rest of the window. |
| Two-sided physiological interpolation | Each interpolated value inside a gap uses both raw support endpoints. | Given raw support at 499/501 ms, changing 501 ms from 4 to 20 changes 500 ms from 3 to 11, while the exact sample at 499 ms stays 2. The normal second stage retrieves this already altered 500 ms value from the dense grid. Feeding sparse input directly to the second stage also interpolates across the gap. A frozen scaler alone cannot remove this dependency. |

Buffered interpolation can be coherent if predictions are issued after the required future support is available and the forecast origin is shifted accordingly. The existing evaluation uses the nominal frame endpoint as the origin. How often real raw timestamps bracket the nominal cutoff, by how much, and near which gaps or video transitions remains unmeasured. The fixture proves a possible mechanism and the actual code path, rather than a real-record lookahead distribution. Annotation interpolation defines retrospective supervision. If a separate model consumes VA history as input, that path needs independent timestamp/availability and anti-leakage tests.

## Scientific interpretation and historical claims

- The confirmed violation concerns the **information set of the predictor**. The audited calculations use physiology moments, no target moments, and the counterfactual holds VA arrays fixed. Participant identity separation is a separate property. The V2 loader enforces development ranges and the saved matched Fold 1 metadata identify participants 6–25 for training and 1–5 for validation. No evidence here identifies participant overlap or target leakage in the physiology-only paths.
- Direction of score bias is unknown. A full-record scaler can stabilize session calibration, erase meaningful drift, or encode future stimulus response magnitude through mean and scale. The effect on an actual model depends on subject, signal, training distribution, architecture and target. The experiment changes input tensors and never evaluates a model.
- The controlled CASE-V1/V2 Fold 1 level comparison (`Thesis-CASE-V2/runs/case_v2/controlled_b2/evaluations/fold01_12258/comparison.json`) remains interpretable under an explicitly offline, whole-record information regime. Its published validation difference combines waveform and encoder effects. Common normalization gives a consistent offline reference; it does not ensure the relative ordering survives a causal preprocessing change.
- Saved V1 grouped/quantum-baseline and residual comparisons, and V2 joint, task-only, depth and adjacent-difference ablations, remain evidence of what the corresponding offline models did if the run provenance supports that pipeline. Report near-zero displacement skill and train/validation gaps for those runs. A ranking under real prospective access, a claim of causally predicted trajectories, or a revealed ceiling on future changes requires a corrected replay with matched preprocessing and retraining. A normalization-only checkpoint swap is informative about perturbation sensitivity, with covariate shift, and cannot stand in for training/evaluation under the new contract.
- Label-only analyses of target frequency and persistence remain descriptions of the saved label protocol. Oracle current/previous VA persistence retains its oracle interpretation. Recognition-hold uses model predictions and must be regenerated for the causal comparison. Historical H1 and H2 history experiments need explicit labeling of availability time and fold-exclusive teacher/cache provenance before making a prospective claim.
- The previous audit's V2 preprocessing witness `Thesis-CASE-V2/runs/case_v2/diagnostics/preprocessing_audit_20261204_v1/audit.json` reports 28,400 training and 7,100 validation windows and summarizes already-exported signals. It explicitly does not certify prefix-only normalization. Neither the Codex nor Copilot investigation established model-score changes due to this dependency. This follow-up resolves the preprocessing dependency with a direct counterfactual.

## Proposed correction and validation plan

**Version inputs and preserve the legacy benchmark.** Keep immutable existing paths and build new artifacts with an explicit preprocessing version. Use a fold-specific fixed scaler fit on eligible historical training participants as the first causal comparison. Fit the statistics on a documented 2 Hz causal input stream and share them between scalar endpoints and waveform samples for the first matched experiment. This changes normalization scope while preserving the original statistical sampling rate. Treat higher-rate fitting, period-specific fixed calibration, and prefix adaptation as separate ablations. Document sample weighting (row-weighted versus per-person balanced), ddof, minimum sample counts, low-variance fallback, epsilon and compute/cast ordering. Prefix adaptation, if evaluated, should use identical online/offline update order and a train-fitted cold-start fallback.

**Make source support explicit.** Replace two-sided interpolation in the predictor stream with a specified past-only rule such as last observation carry-forward, plus an allowed age and gap mask. Evaluate a causal resampling filter separately if needed for physiological fidelity, with boundary reset and group delay documented. Derive video identity from a boundary policy available at inference, and do not bridge gaps or video transitions with mixed samples. Cache availability time or latest raw support for every output tick or frame. Preserve retrospective target definitions for the first paired analysis unless eligibility requires changing them. For the prospective gate, apply input availability independently of the future supervision mask. Use the same rule in training, validation and inference.

**Extend manifests and enforce compatibility.** The current `tools/case_v2/manifests.py:24–42` and `datasets/wrappers/case_v2_indexed_dataset.py:33–62` identify keys, paths, folds, offsets and shapes. New records should additionally bind preprocessing schema, raw and metadata digests or immutable provenance IDs, source commit, split/fold hash, scaler artifact hash and training-subject provenance, channel order, support/gap policy, boundary policy, sample rate, cutoff timestamp/reference clock, maximum input support time, target version, and producing config digest. Loader checks should reject stale or mismatched scaler/split combinations, post-cutoff support, missing availability metadata, altered target identity and sealed participants. Use separate versioned filenames for scalers and waveform windows and publish only after validation. If eligibility changes, retain the intersection for paired results and report coverage on each full cohort separately.

| Required check | Acceptance criterion |
|---|---|
| Prefix perturbation and truncation | Change values, timestamps, or presence of data strictly after the cutoff. Earlier valid features, availability masks and selected windows remain invariant for a prefix with unchanged boundary metadata. Run a second test with disjoint following video perturbation. |
| Scaler fit isolation | Alter validation recordings and verify serialized scaler hash and training features are unchanged. Refit across folds and verify source members and fold hash. |
| Raw support and gaps | Exercise exact timestamps, straddling gaps, jitter, duplicates, missing first samples, trailing gaps and video boundaries. Valid inputs use only finite support in the same allowed segment and available by cutoff. |
| Numeric parity | Test constant/near-constant sensors, float32 conversion, cold start and scaler materialization. Check V2 endpoint parity to the V1 stream under identical support/rules, separately for ordinary and degenerate channels. |
| Target integrity and indexing | The paired cohort preserves V1/V2 label hashes, subject/video keys, cutoff and forecast-step offsets. Validate first/last eligible windows, window counts, channel order, and mask compatibility. |
| Measurement and comparison | First run read-only CPU probes on approved raw development participants to count actual support lookahead and distribution of old/new input differences by channel/person/video. Follow with old/new training and validation under matched causal inputs, equal splits, optimizers and budgets. Report held-out-group uncertainty, VA level MSE/CCC, displacement skill and baselines by horizon. |

A small development factorial can separate the two interventions: legacy versus train-fitted scaling crossed with two-sided versus past-only interpolation. The legacy arms are offline controls. Compare matched keys first, document lost coverage, and reserve prefix adaptation for a distinct experiment. Set model selection criteria and group splits before the paired evaluation. Quantitative raw-cohort sensitivity and performance were outside the performed checks. No change was applied.

## Reproduction

Run the following from the integrated repository with the existing scientific Python environment. For this audit the interpreter was `/hpc/home/chandrayan/miniforge3/envs/hybrid-qemotion/bin/python -B` with `OPENBLAS_NUM_THREADS=1` and `CUDA_VISIBLE_DEVICES=""`. It uses no files beyond Python imports, reads no CASE subjects, and never invokes an exporter, checkpoint evaluator or training script. The V2 frame function mirrors the read-only numeric portion of the exporter for the selected window.

```python
from io import StringIO
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
from datasets.preprocessing.case_author_pipeline import CaseAuthorPipeline
from datasets.preprocessing.case_label_generator import CaseLabelGenerator
from datasets.preprocessing.case_interpolator import CaseInterpolator
from datasets.preprocessing.case_harmonizer import CaseHarmonizer
from datasets.preprocessing.label_scaler import LabelScaler
from datasets.preprocessing.subject_normalizer import SubjectNormalizer
from datasets.preprocessing.temporal_contract import TemporalContract

c, end = 60_000, 75_000
t, a = np.arange(end + 1), np.arange(0, end + 1, 50)
metadata = NS(get_subject_sequence=lambda _: [1, 2],
              video_infos={1: NS(duration_ms=70_000), 2: NS(duration_ms=5_000)})
author = CaseAuthorPipeline(metadata, CaseLabelGenerator(metadata))
interp, harmonizer = CaseInterpolator(sequence_duration_ms=end), CaseHarmonizer()
norm = SubjectNormalizer()

def stream(values):
    return StringIO(pd.DataFrame(values).to_csv(sep="\t", index=False, header=False))

def run(change):
    raw = np.column_stack((t/1000, np.repeat((2.8 + t/end)[:, None], 8, axis=1)))
    raw[:, 1] += change
    data = author.process_subject(stream(raw), stream(np.c_[a/1000, a, -a/4]), 1)
    dense = interp.process(data.physiology, data.annotations)
    low = harmonizer.process_subject(dense.physiology, dense.annotations, 1).dataframe
    video = LabelScaler().process_subject(norm.normalize(low)).dataframe.query("video == 1")
    contract = TemporalContract().process_subject(video)
    ticks = video.time_ms.to_numpy()[1:121]
    assert contract.X.shape == (2, 120, 8) and ticks[-1] == c
    ht = dense.physiology.iloc[:, 0].to_numpy(dtype=np.float64)
    hx = dense.physiology.iloc[:, 1:9].to_numpy(dtype=np.float32)
    hv = dense.physiology.iloc[:, 9].to_numpy()

    def frame(stats):
        mean = stats[norm.columns].mean().to_numpy(dtype=np.float64)
        sd = stats[norm.columns].std().to_numpy(dtype=np.float64)
        frames = []
        for tick in ticks:
            lo = np.searchsorted(ht, tick - 499, side="left")
            hi = np.searchsorted(ht, tick, side="right")
            assert hi - lo == 500 and np.all(hv[lo:hi] == 1)
            frames.append(((hx[lo:hi].astype(np.float64)-mean)/(sd+norm.epsilon)).T.astype(np.float32))
        return np.stack(frames)

    np.testing.assert_allclose(contract.X[1], frame(low)[:, :, -1], atol=3e-4, rtol=3e-4)
    return low, hx, contract, frame

def compare(x, y):
    d = y.astype(float) - x.astype(float)
    return np.count_nonzero(d), np.abs(d).max(), np.abs(d).mean(), x.flat[-1], y.flat[-1]

low, hx, x, frame = run(0)
prefix = low.time_ms <= c
for name, change in [("later video", t > 70_000),
                     ("same video", (t > c) & (t <= 70_000)),
                     ("off grid spike", t == 60_001)]:
    alt, ax, y, aframe = run(change)
    np.testing.assert_array_equal(hx[:c+1], ax[:c+1])
    np.testing.assert_array_equal(low.loc[prefix, norm.columns], alt.loc[prefix, norm.columns])
    np.testing.assert_array_equal(x.label_history, y.label_history)
    np.testing.assert_array_equal(x.y, y.y)
    print(name, "2Hz moments", [(v.ecg.mean(), v.ecg.std()) for v in (low, alt)])
    print("1kHz ECG moments", [(v[:,0].mean(dtype=float), v[:,0].std(ddof=1, dtype=float)) for v in (hx, ax)])
    print("V1", compare(x.X[1,:,0], y.X[1,:,0]))
    print("V2", compare(frame(low)[:,0,:], aframe(alt)[:,0,:]))
    print("fixed", compare(frame(low), aframe(low)))
    print("prefix", compare(frame(low[prefix]), aframe(alt[prefix])))
    print("video1", compare(frame(low.query("video == 1")), aframe(alt.query("video == 1"))))

for right in (4.,20.):
    sparse = pd.DataFrame({0:[499.,501.], **{i:[2.,right] for i in range(1,9)},9:[1.,1.]})
    grid = np.array([499.,500.,501.])
    dense = interp.interpolate_dataframe(sparse, grid)
    print("interpolation", right, dense[1].tolist(),
          harmonizer.resample_physiology(dense).ecg.tolist(),
          harmonizer.resample_physiology(sparse).ecg.tolist())
```
