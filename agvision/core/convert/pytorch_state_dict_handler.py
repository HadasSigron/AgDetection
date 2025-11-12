"""
Simple ExportHandler for torchvision-like PyTorch state_dict (.pth) files.
Supports exporting ResNet18 (or other architectures via 'arch' parameter) to ONNX.
This handler is designed for classification checkpoints like resnet18-*.pth.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import torch
from torchvision import models
import logging

# Optional: for ONNX simplification
try:
    import onnx
    import onnxsim
except ImportError:
    onnx = None
    onnxsim = None

logger = logging.getLogger(__name__)

# Define the ExportHandler interface
class ExportHandler:
    name: str
    def can_handle(self, weights: Path) -> bool: ...
    def export(self, weights: Path, out: Path, imgsz:int=224, opset:Optional[int]=None, simplify:bool=True, dynamic:bool=False, trusted:bool=False) -> Path: ...

class PyTorchStateDictHandler(ExportHandler):
    name = "pytorch_state_dict"

    def can_handle(self, weights: Path) -> bool:
        """
        Check if the file is a valid .pth or .pt state_dict.
        Attempts safe load first; falls back if needed.
        """
        sfx = weights.suffix.lower()
        if sfx not in {".pth", ".pt"}:
            return False
        try:
            # Safe probe with weights_only=True to avoid executing pickled code
            obj = torch.load(weights, map_location="cpu", weights_only=True)
        except TypeError:
            # Older torch versions may not support weights_only; attempt default load (risky)
            try:
                obj = torch.load(weights, map_location="cpu")
            except Exception:
                return False
        except Exception:
            # If safe load fails, return True to allow export() to handle with trusted flag
            return True

        return isinstance(obj, dict)

    def export(self, weights: Path, out: Path, imgsz: int = 224, opset: Optional[int] = None,
               simplify: bool = True, dynamic: bool = False, trusted: bool = False, arch: Optional[str] = "resnet18") -> Path:
        """
        Export the loaded state_dict to ONNX format.
        - Loads checkpoint safely (uses trusted flag for legacy loads).
        - Builds model architecture (defaults to ResNet18; can be overridden via arch).
        - Exports to ONNX with optional dynamic axes and simplification.
        - Raises on failure.
        """
        device = torch.device("cpu")
        try:
            ckpt = torch.load(weights, map_location=device, weights_only=True)
        except TypeError:
            # Fallback for older torch without weights_only support
            ckpt = torch.load(weights, map_location=device)
        except Exception:
            if trusted:
                # Last-resort: legacy load (potentially unsafe) if trusted=True
                ckpt = torch.load(weights, map_location=device, weights_only=False)
            else:
                raise RuntimeError("Checkpoint appears to be legacy/unsafe. Set trusted=True to allow legacy load.")

        # Build the model architecture (use arch if provided, else default to resnet18)
        if arch:
            model = getattr(models, arch)(pretrained=False)
        else:
            model = models.resnet18(pretrained=False)
        model.load_state_dict(ckpt)
        model.to(device)
        model.eval()

        # Prepare dummy input for export (batch=1, channels=3, height=imgsz, width=imgsz)
        input_tensor = torch.randn(1, 3, imgsz, imgsz, device=device)

        # Export to ONNX
        dynamic_axes = {'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} if dynamic else None
        torch.onnx.export(
            model,
            input_tensor,
            out,
            opset_version=opset or 13,  # Default to opset 13 if not specified
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes
        )

        # Optional: Simplify the ONNX model if requested and dependencies are available
        if simplify:
            if onnx is None or onnxsim is None:
                logger.warning("onnx or onnxsim not installed; skipping simplification.")
            else:
                try:
                    model_onnx = onnx.load(str(out))
                    model_onnx, check = onnxsim.simplify(model_onnx)
                    if check:
                        onnx.save(model_onnx, str(out))
                    else:
                        logger.warning("ONNX simplification failed; continuing without.")
                except Exception as e:
                    logger.warning(f"ONNX simplification error: {e}")

        return out