"""Reusable frozen raw-input extractors separate from trainable encoders."""
from .wav2vec2_extractor import Wav2Vec2Extractor
from .minilm_extractor import MiniLMExtractor
from .affectnet_resnet18_extractor import AffectNetResNet18Extractor


class FrozenBackbones:
    """Backward-compatible adapter for the OMG offline cache orchestration."""
    def __init__(self, models, device='cpu', enabled=('video','audio','text')):
        self.enabled = tuple(enabled)
        unknown = set(self.enabled) - {'video','audio','text'}
        if unknown:
            raise ValueError(f'Unsupported modalities: {sorted(unknown)}')
        self.models = {k: models[k] for k in self.enabled}
        self.extractors = {}
        # Visual checkpoint is strictly verified before inference.
        if 'video' in self.enabled:
            self.extractors['video'] = AffectNetResNet18Extractor(models['video'], device=device)
        if 'audio' in self.enabled:
            self.extractors['audio'] = Wav2Vec2Extractor(models['audio'], device=device)
        if 'text' in self.enabled:
            self.extractors['text'] = MiniLMExtractor(models['text'], device=device)
        self.dims = {k: value.dim for k, value in self.extractors.items()}

    def encode_video(self, frame_rgb):
        return self.extractors['video'].encode(frame_rgb)

    def encode_audio(self, samples, sample_rate):
        return self.extractors['audio'].encode(samples, sample_rate)

    def encode_text(self, text):
        return self.extractors['text'].encode(text)
