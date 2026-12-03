# Phase 2C-0 encoder-alignment correction

## Source of truth
The repository's `docs/phases/phase2_omg.md` specifies a face-cropped **AffectNet-pretrained ResNet18** for visual features (approximately 500 ms temporal pooling), `facebook/wav2vec2-base-960h` for acoustics and SentenceTransformer `sentence-transformers/all-MiniLM-L6-v2` for text. Frozen 128-D features are a *proposed common representation*, not directly furnished by the underlying pretrained backbones. The current reviewed document marks these backbones as candidates pending checkpoint verification.

## Correction
- **Video**: Removed the misleading ImageNet whole-frame extractor from the callable production code path. It now fails closed with a specific error when a video extractor is requested, rather than silently implementing an alternative to the thesis' facial affect representation. Do **not** run full extraction until a real, documented AffectNet ResNet18 checkpoint, license, crop/alignment pipeline and 500 ms temporal pooling are validated and implemented. An ImageNet whole-frame *baseline* could be considered as a separately labeled ablation, never as the thesis-selected visual feature.
- **Text**: Kept the original `all-MiniLM-L6-v2`, which was already selected in section 3.4 of the thesis blueprint. An utterance's complete transcript is made available only from its end timestamp in this causal pilot.
- **Audio**: Kept the planned wav2vec2 family. The 2-second trailing audio context from the initial patch is a **pilot-only deviation** from the proposal's 500 ms segments. Its temporal design must be explicitly evaluated or restored before claiming protocol equivalence.
- **Testing**: `test_pilot_end_to_end_fake_backbones_no_raw_inference` now mocks the minimal OpenCV interface, so a synthetic unit test does not require OpenCV to be installed. The *real* video extraction still needs an appropriate video decoding backend when re-enabled.

## Current safe usage
1. Run `python -m unittest discover -s tests -p test_omg_offline_feature_cache.py -v`.
2. Run the existing CLI with `--plan-only` to validate identity joins and source-disjoint pilot choices. No model weights are used.
3. **Do not run the real cache generation command** while the video backbone remains unverified. It will now refuse visual extraction rather than using unapproved ImageNet weights.
4. Do not commit the first pilot's old visual-model identifier to the final experimental configuration; replace it only with a real, verifiable AffectNet checkpoint identifier and preprocessing contract. Keep all choices configurable in the existing OMG YAML; do not create new stage YAML files.

## Known limitations
This change is a safety correction, **not** an implementation of a face-cropped AffectNet encoder or the final model adapter. No actual pretrained model inference was performed in the synthetic tests. The full pipeline still needs approved visual weights and facial crop/temporal pooling implementation, a verified audio temporal protocol, a projected shared token width, window/target construction and same-data four-model forward checks.
