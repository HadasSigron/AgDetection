from __future__ import annotations
import torch
import timm


class TimmClassifier:
    """
    Thin wrapper around a timm image classifier.

    Features:
      - ImageNet-pretrained backbone (head adapted to `num_classes`).
      - Optional Test-Time Augmentation (TTA) with *levels*:
            'off'      → single pass
            'lite'     → identity + horizontal flip
            'standard' → identity + hflip + vflip + rot90 + rot270
            'heavy'    → identity + hflip + vflip + rot90 + rot180 + rot270
        Averaging is done over probabilities.
      - Mixed-precision inference (AMP) on CUDA.

    Inputs to `predict(batch)` must be normalized tensors [B, C, H, W].
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        device: str | None = None,
        use_tta: bool = False,
        tta_level: str = "off",   # 'off' | 'lite' | 'standard' | 'heavy'
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Normalize flags
        tta_level = (tta_level or "off").lower()
        if use_tta and tta_level == "off":
            tta_level = "standard"  # backward compatible with previous step
        self.tta_level = tta_level

        # Build model
        self.model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        self.model.eval().to(self.device)

        # Pre-build TTA variants according to level
        self._tta_variants = self._build_tta_variants(self.tta_level)

    # ---------- internals ----------

    @staticmethod
    def _build_tta_variants(level: str):
        """
        Returns a list of augmentation functions that map a tensor batch -> tensor batch.
        For classification with global pooling, de-augmentation is not required.
        """
        ident = lambda x: x
        hflip = lambda x: torch.flip(x, dims=[-1])
        vflip = lambda x: torch.flip(x, dims=[-2])
        r90   = lambda x: torch.rot90(x, k=1, dims=(-2, -1))
        r180  = lambda x: torch.rot90(x, k=2, dims=(-2, -1))
        r270  = lambda x: torch.rot90(x, k=3, dims=(-2, -1))

        if level == "lite":
            return [ident, hflip]
        if level == "standard":
            return [ident, hflip, vflip, r90, r270]
        if level == "heavy":
            return [ident, hflip, vflip, r90, r180, r270]
        # 'off' or unknown
        return [ident]

    @torch.inference_mode()
    def _forward_logits(self, batch: torch.Tensor) -> torch.Tensor:
        """
        Forward a batch through the net with AMP on CUDA; returns logits on model device.
        """
        with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
            return self.model(batch.to(self.device))

    # ---------- public API ----------

    @torch.inference_mode()
    def predict(self, batch: torch.Tensor):
        """
        Run a single or TTA-ensembled forward pass.

        Returns:
            preds: LongTensor [B]         – argmax over averaged probabilities
            probs: FloatTensor [B, K]     – averaged class probabilities
        """
        if len(self._tta_variants) == 1:
            logits = self._forward_logits(batch)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            return preds.cpu(), probs.cpu()

        agg_probs = None
        for aug in self._tta_variants:
            aug_batch = aug(batch)
            logits = self._forward_logits(aug_batch)
            probs = torch.softmax(logits, dim=1)
            agg_probs = probs if agg_probs is None else (agg_probs + probs)

        probs_mean = agg_probs / float(len(self._tta_variants))
        preds = probs_mean.argmax(dim=1)
        return preds.cpu(), probs_mean.cpu()
