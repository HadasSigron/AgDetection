# core/models/timm_classifier.py
from __future__ import annotations
import torch
import timm

class TimmClassifier:
    """
    Thin wrapper around a timm image classifier.
    Configure with model_name (e.g., 'resnet50', 'efficientnet_b0').
    Assumes inputs are already normalized (see dataset transforms).
    """

    def __init__(self, model_name: str, num_classes: int, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # pretrained=True loads ImageNet weights; head is adapted to num_classes
        self.model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def predict(self, batch: torch.Tensor):
        """
        Args:
            batch: Tensor [B, C, H, W] already normalized.
        Returns:
            preds: LongTensor [B]
            probs: FloatTensor [B, num_classes]
        """
        logits = self.model(batch.to(self.device))
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        return preds.cpu(), probs.cpu()
