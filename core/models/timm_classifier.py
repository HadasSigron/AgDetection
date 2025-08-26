# core/models/timm_classifier.py
from __future__ import annotations
import torch
import timm

class TimmClassifier:
    """
    Thin wrapper around a timm image classifier.
    - ImageNet-pretrained backbone, head adapted to `num_classes`.
    - Optional Test-Time Augmentation (TTA): horizontal/vertical flips and 90°/270° rotations.
    - Mixed-precision inference (AMP) on CUDA for speed/memory efficiency.

    Inputs to `predict` must already be normalized tensors: [B, C, H, W].
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        device: str | None = None,
        use_tta: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_tta = use_tta

        # Create model with ImageNet weights and replace classifier head
        self.model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        self.model.eval().to(self.device)

        # Define simple TTA variants operating on tensors (not PIL):
        # Each item is a pair of (augment_fn, deaugment_fn) so we can invert rotations for argmax.
        # For classification with global pooling, deaugment is unnecessary because we average probs.
        self._tta_variants = [
            lambda x: x,                                       # identity
            lambda x: torch.flip(x, dims=[-1]),               # horizontal flip
            lambda x: torch.flip(x, dims=[-2]),               # vertical flip
            lambda x: torch.rot90(x, k=1, dims=(-2, -1)),     # rot 90°
            lambda x: torch.rot90(x, k=3, dims=(-2, -1)),     # rot 270°
        ]

    @torch.inference_mode()
    def _forward_logits(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Forward a batch through the network with AMP on CUDA.
        Returns raw logits on the same device as the model.
        """
        with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
            return self.model(batch.to(self.device))

    @torch.inference_mode()
    def predict(self, batch: torch.Tensor):
        """
        Args:
            batch: Tensor [B, C, H, W], already normalized.
        Returns:
            preds: LongTensor [B]           – argmax over averaged probabilities
            probs: FloatTensor [B, K]       – averaged class probabilities
        """
        if not self.use_tta:
            logits = self._forward_logits(batch)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            return preds.cpu(), probs.cpu()

        # TTA path: run N augmented passes and average probabilities.
        # NOTE: this increases latency roughly xN, but often improves accuracy/F1.
        agg_probs = None
        for aug in self._tta_variants:
            aug_batch = aug(batch)
            logits = self._forward_logits(aug_batch)
            probs = torch.softmax(logits, dim=1)
            agg_probs = probs if agg_probs is None else (agg_probs + probs)

        probs_mean = agg_probs / len(self._tta_variants)
        preds = probs_mean.argmax(dim=1)
        return preds.cpu(), probs_mean.cpu()
