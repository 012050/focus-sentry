"""모델 로딩 + 실시간 프레임 인퍼런스.

모델 형식 (train.py 저장):
    torch.save({"arch": "mobilenet_v3_small", "classes": [...], "state_dict": ...})

입력 전처리: BGR 프레임 → RGB → Resize 224 → ToTensor → [-1, 1] 정규화
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image as PILImage
from torchvision import models, transforms

from config import CLASSES, IMG_SIZE, MODEL_DIR


class Inference:
    def __init__(self, model_path: str | None = None,
                 device: torch.device | None = None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        path = model_path or str(MODEL_DIR / "best.pt")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.classes: list[str] = ckpt["classes"]
        self.model = self._build(ckpt["arch"]).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        self.warmup()

    @staticmethod
    def _build(arch: str) -> nn.Module:
        backbone = models.mobilenet_v3_small(weights=None)
        children = list(backbone.classifier.children())
        in_features = children[-1].in_features
        backbone.classifier = nn.Sequential(
            *children[:-1],
            nn.Linear(in_features, len(CLASSES)),
        )
        return backbone

    def warmup(self, n: int = 10):
        """첫 프레임 지연(GPU 컴파일) 방지용 데미 인퍼런스."""
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=self.device)
        with torch.no_grad():
            for _ in range(n):
                self.model(dummy)

    @torch.no_grad()
    def frame(self, bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        """BGR 프레임 → (클래스명, 최고 확률, 확률 배열)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = self.tf(PILImage.fromarray(rgb)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        i = int(probs.argmax())
        return self.classes[i], float(probs[i]), probs
