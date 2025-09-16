# ui/widgets/model_uploader.py
from __future__ import annotations
from typing import Optional
from pathlib import Path
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog, QCheckBox, QFormLayout, QLineEdit
)

from ui.state.app_state import AppState
import re


class ModelUploader(QWidget):
    """Model picker with 'Auto' detection for format (by file suffix) and arch (by filename heuristics)."""
    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        # Ensure auto-mode has a default value
        if getattr(self.state, "model_auto", None) is None:
            self.state.model_auto = True
        self._build()

    # ---------------- UI ----------------
    def _build(self):
        self.setObjectName("panel")
        self.setStyleSheet("#panel{border:1px solid #ccc;border-radius:8px;padding:10px}")
        layout = QVBoxLayout(self)

        title = QLabel("Model")
        title.setStyleSheet("font-weight:600")
        layout.addWidget(title)

        btn = QPushButton("Upload model…")
        btn.clicked.connect(self._pick)
        layout.addWidget(btn)

        self.chk_auto = QCheckBox("Auto")
        self.chk_auto.setChecked(bool(self.state.model_auto))
        self.chk_auto.stateChanged.connect(self._on_auto_changed)
        layout.addWidget(self.chk_auto)

        form = QFormLayout()
        self.ed_format = QLineEdit()
        self.ed_format.setPlaceholderText("Format, e.g., Torch/ONNX/TensorRT…")
        self.ed_arch = QLineEdit()
        self.ed_arch.setPlaceholderText("Architecture, e.g., yolov8n/resnet50/unet…")
        # In auto mode, inputs are locked
        self.ed_format.setEnabled(not self.chk_auto.isChecked())
        self.ed_arch.setEnabled(not self.chk_auto.isChecked())
        form.addRow("Format:", self.ed_format)
        form.addRow("Arch:", self.ed_arch)
        layout.addLayout(form)

        self.lbl_info = QLabel("")
        self.lbl_info.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.lbl_info)

    def _on_auto_changed(self, _state: int):
        """Toggle manual/auto inputs when checkbox changes."""
        auto = self.chk_auto.isChecked()
        self.state.model_auto = auto
        self.ed_format.setEnabled(not auto)
        self.ed_arch.setEnabled(not auto)

    # --------------- logic ---------------
    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select model file",
            "",
            "Models (*.pt *.pth *.onnx *.engine *.xml);;All files (*)"
        )
        if not path:
            return

        p = Path(path)
        self.state.model_file = str(p)
        self.state.model_size = p.stat().st_size if p.exists() else None
        self.state.model_mtime = p.stat().st_mtime if p.exists() else None

        if self.state.model_auto:
            fmt = self._guess_format(p.suffix.lower())
            arch = self._guess_arch_from_name(p.stem)
            self.state.model_format = fmt
            self.state.model_arch = arch
            self.ed_format.setText(fmt or "?")
            self.ed_arch.setText(arch or "")
        else:
            self.state.model_format = self.ed_format.text() or None
            self.state.model_arch = self.ed_arch.text() or None

        size = self.state.model_size
        sz = f"{size/1_000_000:.2f} MB" if size else "?"
        self.lbl_info.setText(f"{p.name} • {sz}")

    @staticmethod
    def _guess_format(suffix: str) -> Optional[str]:
        """Infer model format from file extension. This is a simple heuristic."""
        return {
            ".pt": "Torch/PyTorch",
            ".pth": "Torch/PyTorch",
            ".onnx": "ONNX",
            ".engine": "TensorRT",
            ".xml": "OpenVINO",
        }.get(suffix)

    @staticmethod
    def _guess_arch_from_name(name: str) -> Optional[str]:
        """
        Heuristically infer architecture name from filename.
        This is NOT a true model-introspection; it only matches known patterns.

        Examples:
          - 'yolov8n.pt'               -> 'yolov8n'
          - 'yolov8n-seg.onnx'         -> 'yolov8n-seg'
          - 'my_resnet50_best.pth'     -> 'resnet50'
          - 'efficientnet-b0-cls.pt'   -> 'efficientnet-b0'
        """
        n = name.lower()

        # YOLO (v5/v8...) + optional "-seg"
        m = re.search(r"(yolov[0-9]+[nxslmxy]?)", n)
        if m:
            arch = m.group(1)
            if "seg" in n and not arch.endswith("-seg"):
                arch += "-seg"
            return arch

        # Common backbones/architectures
        patterns = [
            r"(resnet\d+)",
            r"(efficientnet[-_]?b\d+)",
            r"(unet)",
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

        # Fallback: try to pick a reasonable token (letters+digits) from filename
        tokens = re.findall(r"[a-z][a-z0-9+\-]*", n)
        # filter out very generic tokens
        blacklist = {"model", "best", "final", "latest", "weights", "checkpoint", "ckpt"}
        for t in tokens:
            if t not in blacklist and not t.isdigit():
                return t

        return None
