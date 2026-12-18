# OMG native and reconstructed target evidence

The [OM-10 report](../../docs/research/OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md) defines native target ownership when exactly one eligible utterance owns the token endpoint in (start,end]. PCHIP uses EWE VA at utterance midpoints, splits support across invalid spans, overlaps and gaps above 0.5 s, and refuses extrapolation. Both target protocols use identical ten history and ten future ticks where matched. The native full-development split has 1517/345 windows across 50/14 sources. The matched subset retains 277/46 windows across 18/6 sources. The archived V3.9 [utterance representation figure](../thesis_visualization_v39/appendix/omg-reconstruction.pdf) shows a real contiguous sequence, native utterance annotations, end-release hold and midpoint reconstruction. End-release hold illustrates annotation availability and differs from retrospective native target ownership.

| Matched validation property | Native | Midpoint PCHIP |
|---|---:|---:|
| Constant future windows | 10/46 | 0/46 |
| Adjacent autocorrelation V/A | .9630/.8876 | .9988/.9955 |
| Mean absolute velocity per second V/A | .05189/.02315 | .03388/.01506 |
| Mean absolute acceleration per second squared V/A | .20465/.09096 | .00822/.00385 |
| Fit-mean forecast MSE V/A | .13793/.01334 | .12446/.01237 |
| Selected ridge recognition MSE V/A | .08056/.01681 | .07276/.01140 |
| Selected ridge forecast MSE V/A | .11079/.00693 | .10085/.00564 |
| First-future displacement skill V/A | +.1035/−.0969 | −.1083/−.7761 |

The source-held neural diagnostic used 192 fit keys from 12 sources and 85 inner keys from six other training sources, six epochs, width 16; the outer six validation sources had no training/selection role. The exact recognition-only, joint-level and joint-change records are exported in an editable table generated from the archived result JSON. Lower errors against PCHIP reflect a different target construction and may arise from smoother dynamics. The selected PCHIP ridge's change skill was negative in both channels. Source bootstrap intervals for paired P ridge versus fit mean crossed zero, conditional on six sources. [Original matched score table](../../reports/omg_target_protocol_and_quantum_controls_v1/pooled.csv)

**Traceability correction.** V3.9 used OM-10 on several PCHIP figures. The registry explicitly assigns OM-02 to target construction and OM-06 to matched target interventions. The original source tables and figure bytes remain valid. Cite OM-02/OM-06 for that evidence and OM-10 only for source breadth/order diagnostics.

The new [cached-clock view](appendix/omg-native-grid.pdf) verifies a genuinely cached source sequence, showing original utterance spans, native owner labels at actual cache ticks, end-release hold and bounded midpoint PCHIP. The selection rule uses the longest eligible nonoverlapping cached utterance run, first five shown. This illustrative operator view uses the cache clock and does not assert membership in the matched 46-window evaluation set.
