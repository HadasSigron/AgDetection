# core/convert/handlers_torch.py
from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
from .handlers import ExportHandler
from .utils import atomic_write_bytes
import tempfile
import os

class TorchHandler:
    name = "torch"

    def can_handle(self, weights: Path) -> bool:
        return weights.suffix.lower() in {".pt", ".pth", ".torch"}

    def _load_model_safe(self, weights: Path, trusted: bool):
        """
        Attempt a safe load strategy:
          1. Try weights_only=True (torch 2.6+) if available.
          2. If fails and trusted=True, use safe_globals to allowlist custom classes.
          3. Else fall back to normal torch.load (may fail).
        """
        try:
            import torch
        except Exception as e:
            raise RuntimeError("torch not installed") from e

        weights = str(weights)
        # Try weights_only=True if API supports it (PyTorch >= 2.6)
        try:
            # Some torch versions accept weights_only kwarg; try it
            model = torch.load(weights, map_location="cpu", weights_only=True)  # type: ignore
            return model
        except TypeError:
            # weights_only not supported — try standard load (may execute code)
            pass
        except Exception:
            # weights_only failed -> continue to next strategy
            pass

        if trusted:
            # If trusted: try to allowlist common globals (best-effort)
            try:
                import torch
                # Build a safe list that may include common packages — expand as necessary
                safe_list = []
                try:
                    import ultralytics.nn.tasks as utasks  # type: ignore
                    safe_list.append(utasks.DetectionModel)
                except Exception:
                    pass
                if safe_list:
                    with torch.serialization.safe_globals(safe_list):
                        model = torch.load(weights, map_location="cpu", weights_only=False)
                        return model
            except Exception:
                # fall back to normal load
                pass

        # Last resort: plain torch.load (may raise)
        model = torch.load(weights, map_location="cpu")
        return model

    def export(self,
               weights: Path,
               out: Path,
               imgsz: int = 640,
               opset: Optional[int] = None,
               simplify: bool = True,
               dynamic: bool = False,
               trusted: bool = False) -> Path:
        """
        Generic torch.onnx.export based exporter.
        This is best-effort: many state_dict-only checkpoints cannot be exported without model code.
        """
        try:
            import torch
        except Exception as e:
            raise RuntimeError("torch not installed") from e

        # load model (the returned object must be a nn.Module or callable)
        model_obj = self._load_model_safe(weights, trusted=trusted)

        # If we got a state_dict only (dict), we cannot export without model builder.
        if isinstance(model_obj, dict):
            raise RuntimeError("Checkpoint appears to be state_dict-only; cannot export generically without model class.")

        # Try to get a callable / module
        module = model_obj
        try:
            module.eval()
        except Exception:
            pass

        # Prepare dummy input
        import torch as _torch
        dummy = _torch.randn(1, 3, imgsz, imgsz, dtype=_torch.float32)

        # Perform export to temporary file then atomic move to out
        tmp = Path(tempfile.mktemp(suffix=".onnx"))
        try:
            export_kwargs = {"args": (dummy,), "f": str(tmp), "input_names": ["input"], "output_names": ["output"], "dynamic_axes": None}
            if dynamic:
                export_kwargs["dynamic_axes"] = {"input": {0: "batch"}, "output": {0: "batch"}}
            if opset is not None:
                export_kwargs["opset_version"] = opset
            # Use torch.onnx.export (module, args..., f=...)
            _torch.onnx.export(module, dummy, str(tmp), opset_version=opset or 11,
                               input_names=["input"], output_names=["output"],
                               dynamic_axes=export_kwargs.get("dynamic_axes", None))
            # Optionally simplify with onnxsim if available (we do not require)
            if simplify:
                try:
                    import onnx
                    from onnxsim import simplify as onnx_simplify  # type: ignore
                    model_onnx = onnx.load(str(tmp))
                    model_simp, check = onnx_simplify(model_onnx)
                    if check:
                        onnx.save(model_simp, str(tmp))
                except Exception:
                    # simplification optional; ignore failures
                    pass

            # Read bytes and atomic write to out
            data = tmp.read_bytes()
            atomic_write_bytes(out, data)
            return out
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
