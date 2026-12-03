"""Reserved AffectNet facial extractor interface: intentionally fail closed.

Do NOT substitute an ImageNet full-frame ResNet18 or arbitrary DAN checkpoint.
A real adapter must specify checkpoint provenance/license, actual backbone,
face detector, crop/alignment, frame sampling/pooling and normalization.
"""

class AffectNetResNet18Extractor:
    modality = 'video'

    def __init__(self, model_id, device='cpu'):
        raise RuntimeError(
            'AffectNet ResNet18 visual features are not approved yet. '
            'Validate the checkpoint provenance, face alignment, preprocessing, '
            'and frame pooling before enabling video. Do not silently use ImageNet.'
        )
