"""
main.py
~~~~~~~

Minimal GUI for Sprint 1:
- Buttons: Choose Model, Choose Dataset, Run, Stop, Continue
- Progress bar
- CPU/RAM monitoring with psutil (QTimer every 500ms)
- Background execution via QThreadPool + FruitDetectionRunner (signals)

Run:
  python -m ag_detection_p3.main
"""

from __future__ import annotations
import os
import sys

from PyQt6.QtCore import Qt, QThreadPool, QTimer
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QFileDialog, QLabel, QProgressBar, QMessageBox,
    QTableWidget, QTableWidgetItem
)
import psutil  # pip install psutil

from .runner import FruitDetectionRunner


# ---------- Human-friendly metric labels ----------
METRIC_LABELS = {
    "mAP_0.5:0.95": "Mean Average Precision (IoU = 0.50–0.95)",
    "mAP_0.5":      "Average Precision (IoU = 0.50)",
    "mAP_0.75":     "Average Precision (IoU = 0.75)",
    "AR@1":         "Average Recall (limit = 1 detection per image)",
    "AR@10":        "Average Recall (limit = 10 detections per image)",
    "AR@100":       "Average Recall (limit = 100 detections per image)",
    "ImagesTotal":  "Total Images Evaluated",
    "ImagesDone":   "Images Processed",
    "Cancelled":    "Was Cancelled",
    "mode":         "Mode (YOLO / ONNX / SIMULATE)"
}

METRIC_EXPLANATIONS = {
    "mAP_0.5:0.95": "COCO-standard mean AP across IoU thresholds from 0.50 to 0.95 (step 0.05). Higher is better.",
    "mAP_0.5":      "Average Precision when predicted boxes overlap ground-truth by at least 50%.",
    "mAP_0.75":     "Average Precision when predicted boxes overlap ground-truth by at least 75% (stricter).",
    "AR@1":         "Average Recall when only the single most confident detection per image is kept.",
    "AR@10":        "Average Recall when up to 10 detections per image are allowed.",
    "AR@100":       "Average Recall when up to 100 detections per image are allowed.",
    "ImagesTotal":  "The total number of images in the selected benchmark.",
    "ImagesDone":   "How many images were actually processed during this run.",
    "Cancelled":    "True if the run was stopped by the user.",
    "mode":         "Which inference path was used: native YOLO (.pt), ONNX, or SIMULATE."
}

METRIC_ORDER = [
    "mAP_0.5:0.95", "mAP_0.5", "mAP_0.75",
    "AR@1", "AR@10", "AR@100",
    "ImagesTotal", "ImagesDone", "Cancelled", "mode"
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AGDetection – P3 (Fruit) – Sprint 1")
        self.resize(980, 640)

        # --- State ---
        self.model_path: str | None = None
        self.dataset_path: str | None = None
        self.current_runner: FruitDetectionRunner | None = None
        self.pool = QThreadPool.globalInstance()

        # For Continue/resume behavior
        self._last_model_for_resume: str | None = None
        self._last_dataset_for_resume: str | None = None
        self._resume_active: bool = False  # when True, don't reset or allow progress to go backwards

        # --- UI ---
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # Row 1: model picker
        row1 = QHBoxLayout()
        self.btnChooseModel = QPushButton("Choose Model (.pt/.onnx)")
        self.lblModel = QLabel("No model selected")
        self.lblModel.setWordWrap(True)
        row1.addWidget(self.btnChooseModel)
        row1.addWidget(self.lblModel)

        # Row 2: dataset picker
        row2 = QHBoxLayout()
        self.btnChooseDataset = QPushButton("Choose Dataset (COCO)")
        self.lblDataset = QLabel("No dataset selected (images/ + annotations.json)")
        self.lblDataset.setWordWrap(True)
        row2.addWidget(self.btnChooseDataset)
        row2.addWidget(self.lblDataset)

        # Row 3: Run/Stop/Continue + progress
        row3 = QHBoxLayout()
        self.btnRun = QPushButton("Run")
        self.btnStop = QPushButton("Stop")
        self.btnStop.setEnabled(False)
        self.btnContinue = QPushButton("Continue")
        self.btnContinue.setEnabled(False)
        self.btnContinue.setToolTip("Resume the last run from where it stopped.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        row3.addWidget(self.btnRun)
        row3.addWidget(self.btnStop)
        row3.addWidget(self.btnContinue)
        row3.addWidget(self.progress)

        # System stats
        self.lblSys = QLabel("CPU: --% | RAM: --%")
        self.lblSys.setAlignment(Qt.AlignmentFlag.AlignLeft)

        # Metrics table (single source of truth)
        self.metricsTable = QTableWidget(self)
        self._setup_metrics_table()

        # Layout
        root.addLayout(row1)
        root.addLayout(row2)
        root.addLayout(row3)
        root.addWidget(self.lblSys)
        root.addWidget(self.metricsTable)

        # Connections
        self.btnChooseModel.clicked.connect(self._choose_model)
        self.btnChooseDataset.clicked.connect(self._choose_dataset)
        self.btnRun.clicked.connect(self._on_run_clicked)
        self.btnStop.clicked.connect(self._on_stop_clicked)
        self.btnContinue.clicked.connect(self._on_continue_clicked)

        # CPU/RAM timer
        self.sysTimer = QTimer(self)
        self.sysTimer.timeout.connect(self._update_sys_stats)
        self.sysTimer.start(500)

    # ---------- Metrics table ----------
    def _setup_metrics_table(self) -> None:
        """Create and configure the QTableWidget used to display evaluation metrics."""
        self.metricsTable.setColumnCount(3)
        self.metricsTable.setHorizontalHeaderLabels(["Metric", "Value", "Explanation"])
        self.metricsTable.horizontalHeader().setStretchLastSection(True)
        self.metricsTable.setAlternatingRowColors(True)
        self.metricsTable.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.metricsTable.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.metricsTable.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.metricsTable.setMinimumHeight(260)

    def _render_metrics_table(self, results: dict | None) -> None:
        """Render metrics into the table in a readable way."""
        if not results:
            self.metricsTable.setRowCount(0)
            return

        ordered_keys = [k for k in METRIC_ORDER if k in results] + \
                       [k for k in results.keys() if k not in METRIC_ORDER]
        self.metricsTable.setRowCount(len(ordered_keys))

        for row, key in enumerate(ordered_keys):
            label = METRIC_LABELS.get(key, key)
            expl = METRIC_EXPLANATIONS.get(key, "")
            val = results.get(key, "")
            if isinstance(val, float):
                val = f"{val:.4f}"
            elif isinstance(val, bool):
                val = "True" if val else "False"

            self.metricsTable.setItem(row, 0, QTableWidgetItem(label))
            v = QTableWidgetItem(str(val))
            v.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.metricsTable.setItem(row, 1, v)
            e = QTableWidgetItem(expl)
            e.setToolTip(expl)
            self.metricsTable.setItem(row, 2, e)

        self.metricsTable.resizeColumnsToContents()
        self.metricsTable.horizontalHeader().setStretchLastSection(True)

    # ---------- UI handlers ----------
    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Model", "", "Models (*.onnx *.pt);;All Files (*)"
        )
        if path:
            self.model_path = path
            self.lblModel.setText(path)

    def _choose_dataset(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Dataset Folder", "")
        if path:
            images_dir = os.path.join(path, "images")
            ann_file = os.path.join(path, "annotations.json")
            if not (os.path.isdir(images_dir) and os.path.isfile(ann_file)):
                QMessageBox.warning(
                    self, "Invalid dataset",
                    "Dataset must contain an 'images/' folder and 'annotations.json'."
                )
                return
            self.dataset_path = path
            self.lblDataset.setText(path)

    def _start_runner(self, *, resume: bool) -> None:
        """Start a background runner in fresh or resume mode."""
        # Do NOT clear progress or table on resume
        if not resume:
            self._render_metrics_table({})
            self.progress.setValue(0)

        self.btnRun.setEnabled(False)
        self.btnStop.setEnabled(True)
        self.btnContinue.setEnabled(False)
        self.btnChooseModel.setEnabled(False)
        self.btnChooseDataset.setEnabled(False)

        # Remember for future Continue and mark resume mode
        self._last_model_for_resume = self.model_path
        self._last_dataset_for_resume = self.dataset_path
        self._resume_active = resume

        self.current_runner = FruitDetectionRunner(self.model_path, self.dataset_path, resume=resume)
        self.current_runner.signals.progress.connect(self._on_progress)
        self.current_runner.signals.result.connect(self._on_result)
        self.current_runner.signals.finished.connect(self._on_finished)
        self.pool.start(self.current_runner)

    def _on_run_clicked(self) -> None:
        if not self.model_path:
            QMessageBox.information(self, "Missing model", "Please choose a model file first.")
            return
        if not self.dataset_path:
            QMessageBox.information(self, "Missing dataset", "Please choose a dataset folder first.")
            return
        if self.current_runner is not None:
            QMessageBox.information(self, "Already running", "A run is already in progress.")
            return
        self._start_runner(resume=False)

    def _on_continue_clicked(self) -> None:
        if self.current_runner is not None:
            return
        if self.model_path != self._last_model_for_resume or self.dataset_path != self._last_dataset_for_resume:
            QMessageBox.warning(
                self, "Cannot continue",
                "Model or dataset changed since the last run. Press 'Run' to start a fresh evaluation."
            )
            return
        self._start_runner(resume=True)

    def _on_stop_clicked(self) -> None:
        if self.current_runner is not None:
            self.current_runner.cancel()
            self.btnStop.setEnabled(False)

    def _on_progress(self, pct: int) -> None:
        """Keep progress monotonic during resume (never go backwards)."""
        pct = max(0, min(100, pct))
        if self._resume_active:
            pct = max(self.progress.value(), pct)
        self.progress.setValue(pct)

    def _on_result(self, metrics: dict) -> None:
        if "error" in metrics:
            QMessageBox.critical(self, "Error", str(metrics["error"]))
            self._render_metrics_table({})
            return
        self._render_metrics_table(metrics)

    def _on_finished(self) -> None:
        self.btnRun.setEnabled(True)
        self.btnStop.setEnabled(False)
        self.btnContinue.setEnabled(self._last_model_for_resume is not None)
        self.btnChooseModel.setEnabled(True)
        self.btnChooseDataset.setEnabled(True)
        self.current_runner = None
        self._resume_active = False  # leave resume mode

    # ---------- System stats ----------
    def _update_sys_stats(self) -> None:
        try:
            cpu = psutil.cpu_percent()
            ram = psutil.virtual_memory().percent
            self.lblSys.setText(f"CPU: {cpu:.1f}% | RAM: {ram:.1f}%")
        except Exception:
            self.lblSys.setText("CPU: --% | RAM: --%")


def main() -> int:
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
