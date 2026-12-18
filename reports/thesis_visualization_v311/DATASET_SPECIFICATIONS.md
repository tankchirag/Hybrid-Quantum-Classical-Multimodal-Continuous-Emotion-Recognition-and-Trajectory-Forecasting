# Executed dataset specifications

| Property | CASE | OMG-Emotion |
|---|---|---|
| Origin | Sharma et al. (2019), Scientific Data, doi:10.1038/s41597-019-0209-0 | Barros et al. (2018), IJCNN, OMG-Emotion Behavior Dataset |
| Setting | 30 volunteers watch amusement, boredom, relaxation and fear videos, repeated twice | Expressive online monologues, original publication 567 videos averaging one minute |
| Recorded modalities | Eight peripheral physiology streams. Stimulus video is distinct from participant facial media | Participant audiovisual expression. Utterance text via local transcript enrichment |
| Actual usable subset | GCA-06 25 development participants, 800 eligible keys after guard; other historical splits differ | Canonical 3059 train/validation records across 148 source IDs before media filtering; cache 84 sequences; native 1517/345 windows across 50/14 source IDs |
| Raw/feature shape | 1 kHz DAQ in volts, pointwise calibration, eight × 500 samples per frame | Frozen DAN ResNet18 512-D, audio wav2vec2 768-D, text MiniLM 384-D at 2 Hz; masks carry availability |
| Annotation | Continuous joystick, nominal 20 Hz. Author [0.5,9.5] range, guarded normalized raw/26225 | Utterance EWE VA, valence [−1,1], arousal [0,1] |
| Model targets | Recognition at final 2 Hz decision, +0.5 to +10s; 120 history frames | Native unique utterance ownership at token end; 10 history and 10 future ticks; +0.5 to +5s |
| Group split | Participant-disjoint. GCA-06 11–25 fit, 6–10 inner, 1–5 confirmation; EPiC separately official | Original source-disjoint grouping, not guaranteed speaker-disjoint |
| Eligibility | Past-only same-frame support, age ≤10 ms, label age ≤250 ms, nominal 5s guard | Media/cache/transcript availability, ambiguous ownership, source conflicts and gaps. Native/PCHIP intersection retains 277/46 keys |
| Scientific limits | Previously exposed subjects, nominal stimulus alignment, historical full-record normalization | Sparse supervision, masks indicate extraction/availability rather than semantic sync, future-dependent retrospective targets can be invalid history inputs |

Source primary descriptors and licence are linked in [dataset decision evidence](DATASET_SELECTION_PENDING_EVIDENCE.md). Exact preprocessing and contrast contracts are detailed in [CASE](CASE_PREPROCESSING_COMPARISON.md) and [OMG](OMG_NATIVE_PCHIP_EVIDENCE.md). The native/PCHIP study is indexed under OM-02 and OM-06. Earlier visualization provenance used OM-10 for related native/reconstructed figures; OM-10 actually refers to source breadth/order controls in the experiment registry. Use the original report and source tables for the matched target study rather than the erroneous figure ID attribution.
