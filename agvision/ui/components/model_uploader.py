from __future__ import annotations
from typing import Optional
from pathlib import Path
from PyQt6.QtCore import Qt
import re

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog, QCheckBox, QFormLayout, QLineEdit
)

from agvision.ui.state.app_state import AppState
from agvision.core.runners.api import RunnerAPI


class ModelUploader(QWidget):
    """Model selection panel with an Auto toggle for format/arch detection."""
    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        if not hasattr(self.state, "runner") or self.state.runner is None:
            self.state.runner = RunnerAPI()
        self._build()
        
    def _build(self) -> None:
        """
        Build the model uploader panel UI.
        Uses global QSS for visuals (objectName='panel', 'panelTitle').
        """
        self.setObjectName("panel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Model")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        btn = QPushButton("Upload model…")
        btn.clicked.connect(self._pick)
        layout.addWidget(btn)

        self.chk_auto = QCheckBox("Auto")
        self.chk_auto.setChecked(True)
        self.chk_auto.stateChanged.connect(self._on_auto_changed)
        layout.addWidget(self.chk_auto)

        form = QFormLayout()
        self.ed_format = QLineEdit()
        self.ed_arch = QLineEdit()
        form.addRow("Format:", self.ed_format)
        form.addRow("Arch:", self.ed_arch)
        layout.addLayout(form)

        self.lbl_info = QLabel("No model selected.")
        layout.addWidget(self.lbl_info)

        # Initial state
        self._on_auto_changed()


    def _on_auto_changed(self, _: int | None = None) -> None:
    # Enable/disable manual fields based on the "Auto" checkbox
        auto = self.chk_auto.isChecked()
        self.state.model_auto = auto
        self.ed_format.setEnabled(not auto)
        self.ed_arch.setEnabled(not auto)


    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select model file",
            "",
            "Models (*.onnx *.pt *.pth *.engine *.model);;All files (*)"
        )
        if not path:
            return
        p = Path(path)
        self.state.model_file = str(p)
        self.state.model_display = p.name

        self.state.model_size = p.stat().st_size if p.exists() else None
        self.state.model_mtime = p.stat().st_mtime if p.exists() else None

        # infer / capture format & arch
        if self.state.model_auto:
            fmt = self._canonical_format(self._guess_format(p.suffix.lower()))
            arch = self._guess_arch_from_name(p.stem)

            self.state.model_format = fmt
            self.state.model_arch = arch
            # Display friendly format names
            fmt_display = {
                "pytorch": "Torch/PyTorch",
                "grabcut": "GrabCut (Classical)",
                "onnx": "ONNX",
            }.get(fmt, fmt or "")
            self.ed_format.setText(fmt_display)
            self.ed_arch.setText(arch or "")
            self.lbl_info.setText(f"{p.name} • {self.state.model_size or '?'} bytes")
        else:
            fmt_manual = self._canonical_format(self.ed_format.text())
            self.state.model_format = fmt_manual
            self.state.model_arch = (self.ed_arch.text() or None)
            if fmt_manual == "pytorch":
                self.ed_format.setText("Torch/PyTorch")
            self.lbl_info.setText(f"{p.name} • {self.state.model_size or '?'} bytes")

    # -------------------- DB registration via RunnerAPI --------------------

    def _ensure_registered(self, weights_path: Path) -> str:
        """
        Ensure the selected model is present in the DB (via RunnerAPI), return UUID.
        """
        # Handle both enum and string for format
        fmt_raw = self.state.model_format or ""
        if hasattr(fmt_raw, "value"):
            fmt_str = str(fmt_raw.value).strip().lower() or None
        else:
            fmt_str = str(fmt_raw).strip().lower() or None if fmt_raw else None
        arch = self.state.model_arch or None
        name = arch or weights_path.stem
        if not name or not fmt_str:
            raise RuntimeError("Missing model metadata for DB registration (name/format).")

        dom_map = {"P1": "weed", "P2": "plant_disease", "P3": "fruit", "P4": "uav"}
        domain_val = dom_map.get(getattr(self.state, "domain", "P2"), "plant_disease")
        task_val = (getattr(self.state, "taskType", None) or "detection").lower()

        runner: RunnerAPI = getattr(self.state, "runner", None) or RunnerAPI()
        setattr(self.state, "runner", runner)

        model_id = runner.ensure_model_registered(
            name=name,
            format=fmt_str,
            task=task_val,
            domain=domain_val,
            weights_path=weights_path,
            extra_metadata={"source": "uploader", "arch": arch},
            arch=arch
        )

        try:
            self.state.model_id = model_id
        except Exception:
            pass

        return model_id

    # -------------------- helpers: format/arch inference --------------------

    @staticmethod
    def _canonical_format(s: Optional[str]) -> Optional[str]:
        if not s:
            return None
        m = {
            "torch/pytorch": "pytorch",
            "pytorch": "pytorch",
            "torch": "pytorch",
            "pt": "pytorch", 
            "script": "script",
            "ts": "torchscript",
            "torchscript": "torchscript",
            "onnx": "onnx",
            "tensorrt": "tensorrt",
            "timm": "timm",
            "grabcut": "grabcut",
        }
        return m.get(str(s).strip().lower())

    @staticmethod
    def _guess_format(suffix: str) -> Optional[str]:
        mapping = {
            ".pt": "pytorch",
            ".pth": "pytorch",
            ".onnx": "onnx",
            ".engine": "tensorrt",
            ".model": "grabcut",
        }
        return mapping.get(suffix)

    @staticmethod
    def _guess_arch_from_name(name: str) -> Optional[str]:
        n = name.lower()
        
        # Special case: GrabCut
        if "grabcut" in n:
            return "grabcut"
        
        m = re.search(r"(yolov[0-9]+[nxslmxy]?)", n)
        if m:
            arch = m.group(1)
            if "seg" in n and not arch.endswith("-seg"):
                arch += "-seg"
            return arch

        patterns = [
            r"(resnet\d+)",
            r"(efficientnet[-_]?b\d+)",
            r"(unet)",
            r"(u2net)",
            r"(vit[-_]?b?\d*)",
            r"(swin[-_]?t|swin[-_]?b|swin[-_]?l)",
            r"(mobilenetv2|mobilenetv3)",
            r"(deeplabv3\+?)",
            r"(fasterrcnn)",
            r"(maskrcnn)",
        ]
        for pat in patterns:
            m = re.search(pat, n)
            if m:
                return m.group(1)
        tokens = re.findall(r"[a-z][a-z0-9+\-]*", n)
        blacklist = {"model", "best", "final", "latest", "weights", "checkpoint", "ckpt"}
        for t in tokens:
            if t not in blacklist and not t.isdigit():
                return t
        return None
