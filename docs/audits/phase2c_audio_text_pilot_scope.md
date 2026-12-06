# Phase 2C – Controlled audio/text-only engineering pilot

This incremental patch allows real wav2vec2/MiniLM offline inference while **video is intentionally disabled** because the approved AffectNet-pretrained facial model and face alignment remain unverified. It is an engineering validation, **not** a model benchmark, label evaluation, or replacement for the three-modality protocol.

- Central `configs/datasets/omg.yaml` is unchanged.
- `--pilot-modalities audio,text` is a CLI-only override; it never enables a new model architecture.
- Real extraction MUST supply a distinct `--output-dir`, ensuring these files cannot be mistaken for the full three-modality cache.
- Saved summary explicitly records `enabled_modalities` and `excluded_modalities`, and outputs remain pilot-only with no targets.
- Frozen wav2vec2 and MiniLM inference runs offline. Full utterance text becomes available only at utterance end. No retrospective PCHIP labels are features.
- Cached audio embeddings are a 2-second trailing-window mean over wav2vec2 frames (pilot policy only).
- Model-checkpoint revisions, audio context ablations, native recognition targets, final T/K/H, video face detection and final source splits remain separate validation gates.
- These pilot caches are not to be used in a B1/B2/B3/QSAL three-modality performance comparison.

Commands from repository root after applying:

```powershell
python -m unittest discover -s tests -p "test_omg_audio_text_pilot_scope.py" -v
python -m unittest discover -s tests -p "test_omg_offline_feature_cache.py" -v
python -m tools.preprocessing.build_omg_feature_cache --config configs/datasets/omg.yaml --enriched-csv reports/omg_canonical_metadata_with_transcripts.csv --eligibility-csv reports/omg_utterance_media_eligibility.csv --pilot-modalities audio,text --plan-only
python -m tools.preprocessing.build_omg_feature_cache --config configs/datasets/omg.yaml --enriched-csv reports/omg_canonical_metadata_with_transcripts.csv --eligibility-csv reports/omg_utterance_media_eligibility.csv --pilot-modalities audio,text --output-dir datasets/omg_feature_cache_audio_text_pilot
```
