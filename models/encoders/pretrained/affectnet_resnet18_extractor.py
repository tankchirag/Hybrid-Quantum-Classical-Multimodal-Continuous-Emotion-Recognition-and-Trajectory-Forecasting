"""Frozen DAN AffectNet-7 ResNet18 backbone features; official DAN demo preprocessing.

This is NOT a generic ImageNet ResNet18. Strictly loads the `features.*` keys of
an externally supplied DAN checkpoint, while ignoring its task-specific heads.
The visual ROI uses the official DAN demo's OpenCV Haar frontal-face detector.
A missing face produces None; the cache orchestration must mask the token.
The output is 512-D global-average-pooled feature maps, NOT emotion logits.

Research pilot: one source-frame sample per 2-Hz token. Multi-frame temporal
pooling, face-tracking stability, and detector coverage need a separate audit.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


class AffectNetResNet18Extractor:
    modality = "video"
    dim = 512

    def __init__(self, model_id, device="cpu"):
        import cv2
        import torch
        from torch import nn
        from torchvision.models import resnet18

        path = Path(model_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"DAN AffectNet-7 checkpoint required, but missing: {path}. "
                "Set offline_features.models.video to a local checkpoint path."
            )
        self.checkpoint_sha256 = self._sha256(path)
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
            raise ValueError("Not an expected DAN checkpoint: model_state_dict missing")
        state = checkpoint["model_state_dict"]
        if "fc.weight" not in state or tuple(state["fc.weight"].shape) != (7, 512):
            raise ValueError("Not a DAN AffectNet-7 checkpoint: expected 7-class output")
        for head in range(4):
            if not any(k.startswith(f"cat_head{head}.") for k in state):
                raise ValueError("Expected four DAN attention heads in checkpoint")
        feature_state = {k[len("features."):]: v for k, v in state.items()
                         if k.startswith("features.")}
        if len(feature_state) != 120:
            raise ValueError(f"Expected 120 ResNet18 backbone tensors, got {len(feature_state)}")

        resnet = resnet18(weights=None)
        self.model = nn.Sequential(*list(resnet.children())[:-2])
        self.model.load_state_dict(feature_state, strict=True)
        self.model.eval().to(torch.device(device))
        self.device = torch.device(device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if detector.empty():
            raise RuntimeError("OpenCV frontal-face Haar cascade unavailable")
        self.detector = detector
        self.preprocessing = {
            "source": "yaoing/DAN official demo.py",
            "detector": "opencv_haar_frontalface_default",
            "face_selection": "largest_detected_face",
            "color": "RGB",
            "resize": [224, 224],
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "feature_layer": "resnet18_backbone_pre_attention_global_average_pool",
            "dimension": 512,
        }

    @staticmethod
    def _sha256(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    def encode(self, frame_rgb):
        """Return 512D float32 embedding, or None if no usable frontal face."""
        import cv2
        import torch
        from PIL import Image
        from torchvision import transforms

        image = np.asarray(frame_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("frame_rgb must be HxWx3 uint8 RGB")
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda a: int(a[2]) * int(a[3]))
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(image.shape[1], int(x+w)), min(image.shape[0], int(y+h))
        if x2 <= x1 or y2 <= y1:
            return None
        face = Image.fromarray(image[y1:y2, x1:x2], mode="RGB")
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tensor = transform(face).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            out = self.pool(self.model(tensor)).flatten(1)[0].float().cpu().numpy()
        if out.shape != (self.dim,) or not np.isfinite(out).all():
            raise RuntimeError("Invalid DAN ResNet18 facial representation")
        return np.asarray(out, dtype=np.float32)
