# Capacity and compute fairness audit

The original exposé requires matched trainable parameters and, for B1/QSAL, FLOPs differing by at most ±5%. The executed comparisons matched many conditions while permitting architecture-dependent parameter counts, source projections and simulator operations. Actual capacity is a measured property of each model and protocol.

| Guarded H0 GCA-06/10 | B1 | B2 | B3 | QSAL 4Q |
|---|---:|---:|---:|---:|
| Trainable total | 8025540 | 8123460 | 7838176 | 7886673 |
| Waveform extractors | 308992 | 308992 | 308992 | 308992 |
| Tokenizer | 164864 | 164864 | 0 | 0 |
| Fusion module | 41664 | 139584 | 19164 | 67661 |
| Temporal model | 7377920 | 7377920 | 7377920 | 7377920 |
| Recognition head | 66050 | 66050 | 66050 | 66050 |
| Forecast head | 66050 | 66050 | 66050 | 66050 |

The whole-model span is 285,284 parameters, about 3.64% of the smallest. QSAL has 138,867 fewer parameters than B1 (1.73% of B1), while its reported fusion module alone has 25,997 more parameters than B1, 62.4% of B1's fusion count. Tokenization differs across families. The shared temporal backbone dominates whole-model totals. Parameter proximity therefore supplies a useful but incomplete mechanism control. Frozen external backbones are absent from this guarded physiological capacity table. The audit records trainable module counts; a separate all-module frozen census for every historical CASE and OMG fit is unavailable.

The [editable capacity ledger](CAPACITY_TABLE.csv) reads the archived GCA-10 JSON. The measured Conv1d+Linear MAC subtotal per 120-frame synthetic-input forward is 1.0893G B1 and 1.0722G QSAL 4Q, within 1.6% of B1. This covers selected executed linear and convolution operations only. Counting multiply/add as two operations gives a scoped arithmetic conversion. Quantum-state evolution, attention products, normalization, activation, autograd and data movement require separate accounting. The original ±5% full FLOP commitment remains unverified.

## Executed controlled opportunity

GCA-06 has 480 fit windows, 160 inner, 160 previously exposed confirmation, eight 500-sample physiology channels, 120 history frames, 20 future steps, 256 temporal width, AdamW joint MSE, batch 8, seeds 42–44 and nine epochs (540 updates). The method-specific selections minimize noninitial inner joint MSE. Common optimization and objective controls are documented in the [historical H0/H2 worker report](../../docs/research/CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md). GCA-11 holds these sample keys, loss and batch size constant within three epochs and 180 updates for paired width seeds. Same-shaped parameters copy common initialization. GCA-12 uses B2, seeds 42/43, two teachers at ratio four, ridge ratios two/four/eight and H0. The width and history blocks test separate conditional effects.

4/6/8Q entail 16/64/256 complex amplitudes per analytic state, with depth-three re-uploading and 10q rotations, 3q sequential ring CNOT gates, q Z measurements per logical circuit. B3 uses one pooled circuit path; QSAL applies independent Q/K/V circuits per source token and follows them with classical Gaussian attention. Eight sources × 120 frames × three QSAL branches gives 2,880 logical circuit instances per window in the guarded contract, internally broadcast. Simulator dispatch counts differ from logical instances. GCA-11 uses analytically equivalent tensor simulation after value/gradient parity gates. The original runtime investigation and later analytic accelerator are distinct implementations.

## Runtime optimization evidence

The authoritative [runtime report section 4.3](../../docs/B3_QSAL_Runtime_Optimisation_Results_and_Thesis_Report.md) gives jobs 7934/7937, same A100 2g.20gb MIG, T=2 synthetic batch 8, 4Q depth three, fixed lightning.qubit/best backend. Forward median B3 89.054→67.642 ms (1.317×), QSAL 1717.533→1183.204 ms (1.452×). Maximum output difference zero, required-gradient max differences approximately 3.73e−9 and 5.59e−9. Python QNode dispatch count 16→1 for B3 and 384→3 for QSAL. This measured batching contrast supports a limited speed improvement. Historical reference runtime projections have inconsistent batch denominators; early QSAL had only one propagated modality. Job 8306 completed actual full A100 batch-8 one-epoch historical workload in 451 s B3 and 2164 s QSAL. Full-epoch controlled before/after speedup unavailable. The [existing compute figure](../thesis_visualization_v39/appendix/compute-accounting.pdf) and [width runtime figure](../thesis_visualization_v39/appendix/runtime-capacity.pdf) show measured mixed allocations separately. Do not divide different hardware times for a causal speedup.

## Copy-ready executed configuration

Exact keys from `configs/case_v2_causal_h0_h2_v1.json` in the integrated tree; original GCA-06 training workers c73f81c56f0dec764d4c1bc2a79319b7ba6a5b97 and cff4937114a76dbabb74d8a1d20362380219c65b. The full config and manifests are included in the repository.

```json
{
  "guard_ms": 5000,
  "windows_per_video": 4,
  "history_frames": 120,
  "forecast_frames": 20,
  "teacher_frames": 10,
  "ridge_alpha": 100.0,
  "fit": [11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],
  "inner": [6,7,8,9,10],
  "confirmation": [1,2,3,4,5],
  "methods": ["b1", "b2", "b3", "qsal"],
  "seeds": [42, 43, 44],
  "epochs": 9
}
```

The configuration freezes eligibility, partition, physical history, target length and teacher support. Each modality uses an executed encoder with 128-dimensional representation and shared 256-dimensional temporal stream. CASE waveform and OMG cached audio/video/text (768/512/384) shape differences are explicit. The [architecture](../thesis_visualization_v39/main/architecture.pdf), [fusion paths](../thesis_visualization_v39/appendix/fusion.pdf) and [circuit schematic](../thesis_visualization_v39/appendix/circuit-width.pdf) remain the authoritative visual summaries.
