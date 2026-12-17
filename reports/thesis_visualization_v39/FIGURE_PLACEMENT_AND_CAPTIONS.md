# V3.9 placement and captions

Use full text width for multi-panel figures. Placement is provisional until the manuscript is available.

## case-distribution · Guarded CASE label coverage and movement

Main · RQ2/RQ3 · CASE-V2-GUARD

The 800 eligible keys represent 25 exposed participants and eight repeated stimuli. Density and movement weight eligible windows. VA uses raw joystick units divided by 26,225.

```latex
\caption{The 800 eligible keys represent 25 exposed participants and eight repeated stimuli. Density and movement weight eligible windows. VA uses raw joystick units divided by 26,225.}
\label{fig:case-distribution}
```

## case-strata · Label variability across stimuli and participants

Appendix · RQ2 · CASE-V2-GUARD

Boxplots pool eligible valence keys within familiar stimulus identities. Each point in the right panel summarizes 32 keys from one participant.

```latex
\caption{Boxplots pool eligible valence keys within familiar stimulus identities. Each point in the right panel summarizes 32 keys from one participant.}
\label{fig:case-strata}
```

## case-dynamics · How persistent are CASE emotion labels?

Appendix · RQ3 · Guarded CASE

Correlation is computed across eligible windows at each lead. Stable between-participant differences contribute to this pooled statistic. The right panel reports the fraction of windows exceeding two declared analytic thresholds in normalized VA units.

```latex
\caption{Correlation is computed across eligible windows at each lead. Stable between-participant differences contribute to this pooled statistic. The right panel reports the fraction of windows exceeding two declared analytic thresholds in normalized VA units.}
\label{fig:case-dynamics}
```

## omg-distribution · OMG annotation and cached-source coverage

Main · RQ2 · OMG native

Native distributions use finite train and validation utterance records before missing-media filtering. Cache counts summarize manifest entries with a declared feature dimension, irrespective of individual frame masks.

```latex
\caption{Native distributions use finite train and validation utterance records before missing-media filtering. Cache counts summarize manifest entries with a declared feature dimension, irrespective of individual frame masks.}
\label{fig:omg-distribution}
```

## omg-reconstruction · One utterance sequence under three target representations

Appendix · RQ3 · OMG native and reconstructed

Longest contiguous same-sequence run with 50 ms tolerance, ties by sorted source and sequence. The native labels are utterance ratings. End-release hold exposes each annotation at its endpoint. Midpoint PCHIP is a retrospective reconstruction and uses adjacent anchors.

```latex
\caption{Longest contiguous same-sequence run with 50 ms tolerance, ties by sorted source and sequence. The native labels are utterance ratings. End-release hold exposes each annotation at its endpoint. Midpoint PCHIP is a retrospective reconstruction and uses adjacent anchors.}
\label{fig:omg-reconstruction}
```

## omg-support · OMG coverage, target movement and feature support

Appendix · RQ2/RQ3 · Native OMG and matched reconstruction

Left and middle use native held windows before intersection. Feature mask fractions count valid history slots. Right uses the archived matched validation target diagnostics for native and reconstructed labels.

```latex
\caption{Left and middle use native held windows before intersection. Feature mask fractions count valid history slots. Right uses the archived matched validation target diagnostics for native and reconstructed labels.}
\label{fig:omg-support}
```

## candidate-screen · Dataset fit for the thesis tasks

Appendix · RQ2/RQ3 · Retrospective literature screening

Categorical literature review for the thesis task. Access describes the documented thesis situation. Physiology reflects a modality criterion. The display has no historical screening weights or implied ranking.

```latex
\caption{Categorical literature review for the thesis task. Access describes the documented thesis situation. Physiology reflects a modality criterion. The display has no historical screening weights or implied ranking.}
\label{fig:candidate-screen}
```

## architecture · Executed recognition and forecasting pathways

Main · RQ1/RQ2/RQ3 · CASE-V2-GUARD / native OMG

Source-derived conceptual view. Shapes use batch B, observed steps T, modality count M, embedding dimension D and forecast length F. Branches are evaluated independently. CASE H0 consumes no VA history. The optional GCA-12 adapter uses delayed out-of-participant teacher predictions. The diagram shows the guarded CASE joint MSE objective. The native OMG runs use the configured task weights and input masks.

```latex
\caption{Source-derived conceptual view. Shapes use batch B, observed steps T, modality count M, embedding dimension D and forecast length F. Branches are evaluated independently. CASE H0 consumes no VA history. The optional GCA-12 adapter uses delayed out-of-participant teacher predictions. The diagram shows the guarded CASE joint MSE objective. The native OMG runs use the configured task weights and input masks.}
\label{fig:architecture}
```

## fusion · Four executed modality-fusion mechanisms

Appendix · RQ1 · CASE and OMG families

Source-derived data flow. B3 uses a pooled PQC path. QSAL retains separate Q, K and V circuit paths before classical Gaussian attention and source pooling.

```latex
\caption{Source-derived data flow. B3 uses a pooled PQC path. QSAL retains separate Q, K and V circuit paths before classical Gaussian attention and source pooling.}
\label{fig:fusion}
```

## circuit-width · Analytic re-uploading and ring entanglement

Appendix · RQ1 · Production UnifiedPQC and guarded width worker

Input RY is followed by three blocks containing input RY, trainable RZ and RY, and q sequential ring CNOT gates. Z expectations are measured at the end. QSAL uses independent Q, K and V circuits. The illustration shows logical operations without hardware transpilation.

```latex
\caption{Input RY is followed by three blocks containing input RY, trainable RZ and RY, and q sequential ring CNOT gates. Z expectations are measured at the end. QSAL uses independent Q, K and V circuits. The illustration shows logical operations without hardware transpilation.}
\label{fig:circuit-width}
```

## epic-folds · Official EPiC Scenario 2 recognition across folds

Appendix · RQ2 · EPiC Scenario 2

Colored dots show official held-fold file-macro scores. Black diamonds average the folds. Scope is organizer recognition. Published external submissions are shown in the separate archived synthesis chart.

```latex
\caption{Colored dots show official held-fold file-macro scores. Black diamonds average the folds. Scope is organizer recognition. Published external submissions are shown in the separate archived synthesis chart.}
\label{fig:epic-folds}
```

## epic-paired · EPiC recognition compared with the fit mean

Appendix · RQ2 · EPiC Scenario 2

Archived paired participant-level 95% bootstrap intervals preserve the official folds. Positive differences indicate larger file-macro RMSE than the fit-mean reference.

```latex
\caption{Archived paired participant-level 95\% bootstrap intervals preserve the official folds. Positive differences indicate larger file-macro RMSE than the fit-mean reference.}
\label{fig:epic-paired}
```

## related-protocols · Closest CASE literature and evaluation scope

Appendix · RQ2/RQ3 · Published CASE related work

Protocol comparison from the curated literature matrix. Recognition scores, classification accuracy and prospective forecast metrics use distinct endpoints and are presented in their original studies.

```latex
\caption{Protocol comparison from the curated literature matrix. Recognition scores, classification accuracy and prospective forecast metrics use distinct endpoints and are presented in their original studies.}
\label{fig:related-protocols}
```

## case-leads · Forecast quality across all 20 lead times

Main · RQ3 · Guarded CASE H0 inner

Each lead uses the same 160 inner keys. Neural curves average metrics over three selected seeds. EDA hold repeats fit-only EDA ridge current predictions. CCC describes concordance and can remain near zero while RMSE changes.

```latex
\caption{Each lead uses the same 160 inner keys. Neural curves average metrics over three selected seeds. EDA hold repeats fit-only EDA ridge current predictions. CCC describes concordance and can remain near zero while RMSE changes.}
\label{fig:case-leads}
```

## case-recognition · CASE recognition across seeds

Appendix · RQ2 · Guarded CASE H0 inner

Point is the mean of selected-seed scores. Whiskers show the observed minimum and maximum across seeds. The cohort is shared across those seeds. VA metrics stay in the source protocol's normalized units.

```latex
\caption{Point is the mean of selected-seed scores. Whiskers show the observed minimum and maximum across seeds. The cohort is shared across those seeds. VA metrics stay in the source protocol's normalized units.}
\label{fig:case-recognition}
```

## omg-recognition · OMG recognition across seeds

Appendix · RQ2 · Native OMG held source

Point is the mean of selected-seed scores. Whiskers show the observed minimum and maximum across seeds. The cohort is shared across those seeds. VA metrics stay in the source protocol's normalized units.

```latex
\caption{Point is the mean of selected-seed scores. Whiskers show the observed minimum and maximum across seeds. The cohort is shared across those seeds. VA metrics stay in the source protocol's normalized units.}
\label{fig:omg-recognition}
```

## case-training · Guarded B2 full traversal training trajectories

Appendix · RQ2/RQ3 · Guarded B2 full traversal

Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.

```latex
\caption{Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.}
\label{fig:case-training}
```

## omg-training · Native OMG multiseed training trajectories

Appendix · RQ2/RQ3 · Native OMG multiseed

Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.

```latex
\caption{Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.}
\label{fig:omg-training}
```

## width-training · Guarded width and H2 training trajectories

Appendix · RQ2/RQ3 · Guarded width and H2

Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.

```latex
\caption{Connected markers are successive recorded scores from the declared visualization cohort. Fit and held scores use the reported task-specific objective. The four-method OMG view and the width/history view display seed 42. The CASE traversal view displays all available seeds.}
\label{fig:width-training}
```

## case-persistence · Does B2 improve on causal references?

Main · RQ3 · Guarded CASE previously inspected confirmation

Paired 95% participant-bootstrap intervals from the archived selected-checkpoint comparison. Positive values indicate higher error than the comparator. Five previously inspected confirmation participants condition the result.

```latex
\caption{Paired 95\% participant-bootstrap intervals from the archived selected-checkpoint comparison. Positive values indicate higher error than the comparator. Five previously inspected confirmation participants condition the result.}
\label{fig:case-persistence}
```

## case-generalization · Forecast error varies across held participants

Appendix · RQ3 · Guarded CASE confirmation

Each marker is one participant and seed. Seeds reuse the same five participants. Errors are normalized and pooled across the leads within participant.

```latex
\caption{Each marker is one participant and seed. Seeds reuse the same five participants. Errors are normalized and pooled across the leads within participant.}
\label{fig:case-generalization}
```

## case-trajectories · Forecasts at typical, high-motion and failure cutoffs

Main · RQ3 · Guarded CASE H0 replay

All four forecasts share the stored cutoff and target timestamps. The gray line is B2 predicted-current persistence. Columns were selected by movement or error from exposed inner keys. Normalized VA axes are shared within channel.

```latex
\caption{All four forecasts share the stored cutoff and target timestamps. The gray line is B2 predicted-current persistence. Columns were selected by movement or error from exposed inner keys. Normalized VA axes are shared within channel.}
\label{fig:case-trajectories}
```

## case-displacement · Predicted and observed ten-second emotion changes

Appendix · RQ3 · Guarded CASE H0 replay

Each marker is a cutoff in one of four illustrative neighborhoods. Predicted change subtracts the same model's current prediction. Horizontal zero represents predicted-current persistence. Overlapping cutoffs from two participants are descriptive.

```latex
\caption{Each marker is a cutoff in one of four illustrative neighborhoods. Predicted change subtracts the same model's current prediction. Horizontal zero represents predicted-current persistence. Overlapping cutoffs from two participants are descriptive.}
\label{fig:case-displacement}
```

## controlled-contrasts · Width and history contrasts on the held development cohort

Main · RQ1/RQ2/RQ3 · Guarded CASE

Paired 95% participant-bootstrap intervals condition on the five inner participants and the observed paired seeds. Width compares H0 QSAL. History compares B2 with cadence-matched teachers at 1:4 and a ridge-only ratio sweep. Negative favors the first arm.

```latex
\caption{Paired 95\% participant-bootstrap intervals condition on the five inner participants and the observed paired seeds. Width compares H0 QSAL. History compares B2 with cadence-matched teachers at 1:4 and a ridge-only ratio sweep. Negative favors the first arm.}
\label{fig:controlled-contrasts}
```

## h2-movement · History conditioning and emotion-change skill

Appendix · RQ3 · Guarded CASE B2 H2

Skill is one minus displacement MSE divided by zero-change MSE. Negative values favor zero change. Both seeds evaluate the same exposed inner group.

```latex
\caption{Skill is one minus displacement MSE divided by zero-change MSE. Negative values favor zero change. Both seeds evaluate the same exposed inner group.}
\label{fig:h2-movement}
```

## runtime-capacity · Model capacity and measured width trade-offs

Appendix · RQ1 · Guarded CASE

Parameter blocks use executed module counts. Time includes training and scoring. Full and MIG A100 allocations have distinct symbols. Scatter points are individual completed width runs, without a hardware-normalized speedup estimate.

```latex
\caption{Parameter blocks use executed module counts. Time includes training and scoring. Full and MIG A100 allocations have distinct symbols. Scatter points are individual completed width runs, without a hardware-normalized speedup estimate.}
\label{fig:runtime-capacity}
```

## omg-target-error · Forecast error depends on target construction

Appendix · RQ3 · Matched OMG native and reconstructed supervision

Points use the published held-key pooled RMSE. The two target constructions have different smoothness and label support. A lower score on reconstructed labels does not measure improved recovery of native within-utterance affect.

```latex
\caption{Points use the published held-key pooled RMSE. The two target constructions have different smoothness and label support. A lower score on reconstructed labels does not measure improved recovery of native within-utterance affect.}
\label{fig:omg-target-error}
```

## width-performance · Qubit width and recognition or forecast performance

Appendix · RQ1/RQ2/RQ3 · Guarded CASE H0 QSAL

Points show selected checkpoints from three paired seeds sharing the same exposed inner participants. Black marks give seed means. Forecast metrics pool the 20 leads.

```latex
\caption{Points show selected checkpoints from three paired seeds sharing the same exposed inner participants. Black marks give seed means. Forecast metrics pool the 20 leads.}
\label{fig:width-performance}
```

## compute-accounting · Classical MAC subtotal, measured peak memory and quantum state size

Appendix · RQ1 · Guarded CASE compute evidence

MACs count only executed linear and Conv1d operations from a single 120-frame synthetic-input audit. GPU allocation is measured during real training and differs across hardware. Quantum state size is the analytic base count, excluding batching, intermediates and gradients.

```latex
\caption{MACs count only executed linear and Conv1d operations from a single 120-frame synthetic-input audit. GPU allocation is measured during real training and differs across hardware. Quantum state size is the analytic base count, excluding batching, intermediates and gradients.}
\label{fig:compute-accounting}
```

## epic-official · EPiC official recognition and external submissions

Main · RQ2 · EPiC Scenario 2

Previously verified official file-macro RMSE. The original EPiC synthesis establishes organizer score parity and source restrictions.

```latex
\caption{Previously verified official file-macro RMSE. The original EPiC synthesis establishes organizer score parity and source restrictions.}
\label{fig:epic-official}
```
