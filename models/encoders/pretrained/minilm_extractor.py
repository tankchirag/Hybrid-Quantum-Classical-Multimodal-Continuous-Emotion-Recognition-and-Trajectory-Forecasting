"""Frozen sentence-level text encoder, dataset- and task-independent.

Temporal release (utterance available only when finished) belongs to dataset
preprocessing, *not* this reusable feature extractor.
"""
from __future__ import annotations

import numpy as np


class MiniLMExtractor:
    modality = 'text'

    def __init__(self, model_id, device='cpu'):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_id, device=str(device))
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def encode(self, text):
        vec = np.asarray(self.model.encode(text, convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
        if vec.shape != (self.dim,) or not np.isfinite(vec).all():
            raise RuntimeError('MiniLM produced invalid feature vector')
        return vec
