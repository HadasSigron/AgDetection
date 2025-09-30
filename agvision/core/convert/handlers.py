# core/convert/handlers.py
from __future__ import annotations
from pathlib import Path
from typing import Protocol, Optional, Dict, Any, List

class ExportHandler(Protocol):
    name: str

    def can_handle(self, weights: Path) -> bool:
        """Return True if this handler can attempt export on the given weights path."""
        ...

    def export(self,
               weights: Path,
               out: Path,
               imgsz: int = 640,
               opset: Optional[int] = None,
               simplify: bool = True,
               dynamic: bool = False,
               trusted: bool = False) -> Path:
        """
        Perform export and return onnx path.
        Must raise on failure.
        """
        ...

def discover_handlers() -> List[ExportHandler]:
    """
    Return handlers in preferred priority order.
    Add new handlers here as they are implemented.
    """
    from .pytorch_state_dict_handler import PyTorchStateDictHandler
    from .handlers_ultralytics import UltralyticsHandler
    from .handlers_torch import TorchHandler
    return [ PyTorchStateDictHandler(),UltralyticsHandler(), TorchHandler()]
