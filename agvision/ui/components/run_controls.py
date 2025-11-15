# """Run/Stop controls; device/batch/metric preset (placeholder)."""


from __future__ import annotations
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QHBoxLayout, QComboBox, QSpinBox

from agvision.ui.state.app_state import AppState


class RunControls(QWidget):
    """Run/Stop/Continue controls + basic run configuration (device, batch size)."""
    run_requested = pyqtSignal()
    stop_requested = pyqtSignal()
    continue_requested = pyqtSignal()

    def __init__(self, state: AppState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        self._can_continue: bool = False 
        self._build()

    def _build(self) -> None:
        """
        Build the run controls panel (device, batch, Run/Stop buttons).
        Styled as a card via global QSS.
        """
        self.setObjectName("panel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Run")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        # Advanced controls (device, batch)
        row = QHBoxLayout()
        self.cmb_device = QComboBox(self)
        self.cmb_device.addItems(["Auto", "CPU", "GPU"])

        self.spn_batch = QSpinBox(self)
        self.spn_batch.setRange(1, 1024)
        self.spn_batch.setValue(8)

        row.addWidget(QLabel("Device:"))
        row.addWidget(self.cmb_device)
        row.addWidget(QLabel("Batch:"))
        row.addWidget(self.spn_batch)
        row.addStretch(1)
        layout.addLayout(row)



        # Action buttons
        row2 = QHBoxLayout()
        self.btn_run = QPushButton("Run")
        self.btn_stop = QPushButton("Stop")
        self.btn_continue = QPushButton("Continue")
        self.btn_stop.setEnabled(False)
        self.btn_continue.setEnabled(False)
        self.btn_run.clicked.connect(self._emit_run)
        self.btn_continue.clicked.connect(self._emit_continue)
        self.btn_stop.clicked.connect(self._emit_stop)
        row2.addWidget(self.btn_run)
        row2.addWidget(self.btn_continue)
        row2.addWidget(self.btn_stop)
        layout.addLayout(row2)

    def _emit_run(self):
        # Persist selected config to AppState and request a run
        self.state.device = self.cmb_device.currentText()
        self.state.batch_size = int(self.spn_batch.value())
        self.run_requested.emit()

    def _emit_continue(self):
        # Persist selected config to AppState and request a continue
        self.state.device = self.cmb_device.currentText()
        self.state.batch_size = int(self.spn_batch.value())
        self.continue_requested.emit()

    def _emit_stop(self):
        # Request a soft stop
        self.stop_requested.emit()

    def set_running(self, running: bool):
        # Toggle buttons based on run state
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_continue.setEnabled((not running) and self._can_continue)

    def set_can_continue(self, can: bool):
        self._can_continue = bool(can)
        if not self.btn_stop.isEnabled():
            self.btn_continue.setEnabled(self._can_continue)
