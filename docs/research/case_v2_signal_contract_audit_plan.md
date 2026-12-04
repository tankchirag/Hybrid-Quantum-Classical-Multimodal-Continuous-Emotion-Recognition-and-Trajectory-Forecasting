# CASE-V2 — Signal preprocessing contract audit

## Objective

Verify source-level preprocessing contracts before modifying the
existing CASE-V2 dataset or training additional models.

## Inputs

- tools/case_v2/build.py
- datasets/preprocessing/case_interpolator.py
- datasets/preprocessing/case_harmonizer.py
- datasets/preprocessing/subject_normalizer.py

## Scientific questions

1. Is physiological waveform framing causal?
2. Are normalization statistics computed over full recordings?
3. Is the 2 Hz harmonizer using direct interpolation?
4. Is explicit anti-alias filtering present in those resampling methods?
5. What can and cannot be inferred about aliasing from source inspection?

## Method

Read-only source-contract checks and a synthetic aliasing demonstration.

The synthetic example is explanatory only. It does not evaluate the
frequency spectrum or timing of actual CASE raw recordings.

## Limitations

This audit does not establish upstream acquisition filtering, the
signal spectrum of real CASE waveforms, annotation response latency,
or the impact of preprocessing on model accuracy.

## Research decision

Preserve the current CASE-V1/V2 datasets and checkpoints.

Next: perform a raw-source and annotation fidelity audit where raw data
are available, and then a matched V1/V2 representation comparison.
