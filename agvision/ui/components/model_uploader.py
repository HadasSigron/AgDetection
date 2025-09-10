from __future__ import annotations
from typing import Optional
from pathlib import Path
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog, QCheckBox, QFormLayout, QLineEdit
)

from agvision.ui.state.app_state import AppState


class ModelUploader(QWidget):
    """Model selection panel with an Auto toggle for format/arch detection."""
    def __init__(self, state: AppState, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.state = state
        self._build()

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

        # Auto mode: lock inputs and fill from autodetection
        self.chk_auto = QCheckBox("Auto")
        self.chk_auto.setChecked(True)
        self.chk_auto.stateChanged.connect(self._on_auto_changed)
        layout.addWidget(self.chk_auto)

        form = QFormLayout()
        self.ed_format = QLineEdit()
        self.ed_format.setPlaceholderText("Format, e.g., ONNX/YOLO/timm…")
        self.ed_arch = QLineEdit()
        self.ed_arch.setPlaceholderText("Architecture, e.g., resnet50/unet/yolov8n…")
        self.ed_format.setEnabled(False)
        self.ed_arch.setEnabled(False)
        form.addRow("Format:", self.ed_format)
        form.addRow("Arch:", self.ed_arch)
        layout.addLayout(form)

        self.lbl_info = QLabel("")
        self.lbl_info.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.lbl_info)

    def _on_auto_changed(self, _):
        auto = self.chk_auto.isChecked()
        self.state.model_auto = auto
        # In auto mode, lock fields; in manual mode, unlock
        self.ed_format.setEnabled(not auto)
        self.ed_arch.setEnabled(not auto)

    def _pick(self):
        # Open file dialog and persist selection to AppState
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select model file",
            "",
            "Models (*.onnx *.pt *.pth *.engine);;All files (*)"
        )
        if not path:
            return
        p = Path(path)
        self.state.model_file = str(p)
        self.state.model_size = p.stat().st_size if p.exists() else None
        self.state.model_mtime = p.stat().st_mtime if p.exists() else None

        if self.state.model_auto:
            # TODO: replace with core.registry.autodetect(path) for robust detection
            fmt_guess = self._guess_format(p.suffix.lower())
            self.state.model_format = fmt_guess
            self.state.model_arch = None
            self.ed_format.setText(fmt_guess or "?")
            self.ed_arch.setText("")
        else:
            # Manual mode: read from inputs
            self.state.model_format = self.ed_format.text() or None
            self.state.model_arch = self.ed_arch.text() or None

        self.lbl_info.setText(f"{p.name} • {self.state.model_size or '?'} bytes")

    @staticmethod
    def _guess_format(suffix: str) -> Optional[str]:
        # Quick heuristic for MVP; will be replaced by autodetect
        return {
            ".onnx": "ONNX",
            ".pt": "Torch/PyTorch",
            ".pth": "Torch/PyTorch",
            ".engine": "TensorRT",
        }.get(suffix)
