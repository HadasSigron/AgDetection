import os, faulthandler

import pandas as pd

faulthandler.enable()
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import psutil
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QPushButton,
    QLabel,
    QProgressBar,
    QFileDialog,
    QTableWidget,
    QTableWidgetItem,
    QMessageBox,
)
from PyQt6.QtCore import QThreadPool, QTimer
from weed_bench.evaluator_cls import ClassificationEvaluator
from weed_bench.evaluator_det import DetectionEvaluator
from weed_bench.worker import EvalTask


class MainWin(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("WeedBench (Sprint 1)")
        self.setMinimumWidth(560)

        self.model_path = ""
        self.csv_path = ""
        self.images_dir = ""
        self.labels_dir = ""

        # Layout / widgets
        lay = QVBoxLayout(self)

        self.btn_model = QPushButton("Choose Model (.pt / .onnx)")
        self.btn_bench = QPushButton("Choose Benchmark CSV")
        self.btn_run = QPushButton("Run")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)

        self.lab_status = QLabel("Idle")
        self.prog = QProgressBar()
        self.lab_res = QLabel("Results: -")
        self.lab_res.setWordWrap(True)
        self.lab_res.setStyleSheet("QLabel { font-family: Consolas, monospace; }")

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Metric", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.setColumnWidth(0, 220)

        self.lab_sys = QLabel("CPU: --% | RAM: -- GB")

        lay.addWidget(self.btn_model)
        lay.addWidget(self.btn_bench)
        lay.addWidget(self.btn_run)
        lay.addWidget(self.btn_stop)
        lay.addWidget(self.prog)
        lay.addWidget(self.lab_status)
        lay.addWidget(self.table)
        lay.addWidget(self.lab_res)
        lay.addWidget(self.lab_sys)

        # Events
        self.btn_model.clicked.connect(self.choose_model)
        self.btn_bench.clicked.connect(self.choose_bench)
        self.btn_run.clicked.connect(self.on_run)
        self.btn_stop.clicked.connect(self.on_stop)

        # Background pool + cancel token
        self.pool = QThreadPool.globalInstance()
        self.cancel_token = {"stop": False}

        # System monitor (every 500ms)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.update_sys)
        self.timer.start()

    def choose_model(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Select model file", "", "Models (*.pt *.onnx);;All files (*)"
        )
        if fp:
            self.model_path = fp
            self.lab_status.setText(f"Model: {os.path.basename(fp)}")

    def choose_bench(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Select CSV file", "", "CSV (*.csv);;All files (*)"
        )
        if fp:
            self.csv_path = fp
            # Assumption for Sprint-1: images/ and labels/ live next to the CSV
            base = os.path.dirname(fp)
            img_dir = os.path.join(base, "images")
            lbl_dir = os.path.join(base, "labels")
            if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
                QMessageBox.warning(
                    self,
                    "Missing folders",
                    "Expected 'images/' and 'labels/' next to the CSV. "
                    "Please ensure the dataset layout matches.",
                )
            self.images_dir, self.labels_dir = img_dir, lbl_dir
            self.lab_status.setText(f"Benchmark: {os.path.basename(fp)}")

    def on_run(self):
        # basic path checks (labels_dir not mandatory for classification)
        if not (self.model_path and self.csv_path and self.images_dir):
            QMessageBox.warning(
                self, "Missing paths", "Please choose Model, CSV, and ensure images/ exist."
            )
            return

        # prepare UI + cancel token
        self.cancel_token["stop"] = False
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.prog.setValue(0)
        self.table.setRowCount(0)
        self.lab_res.setText("Results: running…")
        self.lab_status.setText("Running…")

        # detect CSV type (detection vs classification) by inspecting header
        try:
            df_head = pd.read_csv(self.csv_path, nrows=2)
        except Exception as e:
            QMessageBox.critical(self, "CSV error", f"Failed to read CSV:\n{e}")
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            return

        cols = [c.lower() for c in df_head.columns]
        # detection indicators: either normalized center or pixel coords
        is_detection = (
                {"x_center", "y_center", "width", "height"} <= set(cols)
                or {"xmin", "ymin", "xmax", "ymax"} <= set(cols)
                or {"x", "y", "w", "h"} <= set(cols)
        )

        # choose evaluator class and validate requirements
        if is_detection:
            # require labels_dir to exist (YOLO .txt or CSV-GT logic expects GT present)
            if not (self.labels_dir and os.path.isdir(self.labels_dir)):
                QMessageBox.warning(
                    self,
                    "Missing labels",
                    "Detection mode selected but 'labels/' folder not found. "
                    "Ensure labels/ (YOLO .txt or proper CSV GT) exists next to the CSV or set labels_dir.",
                )
                self.btn_run.setEnabled(True)
                self.btn_stop.setEnabled(False)
                return
            EvaluatorClass = DetectionEvaluator
        else:
            EvaluatorClass = ClassificationEvaluator

        # instantiate evaluator (catch init errors and show them)
        try:
            if EvaluatorClass is DetectionEvaluator:
                evaluator = DetectionEvaluator(
                    model_path=self.model_path,
                    csv_path=self.csv_path,
                    images_dir=self.images_dir,
                    labels_dir=self.labels_dir,
                    batch_size=8,
                    imgsz=512,  # smaller img size speeds up CPU runs; tweak if needed
                )
            else:  # classification
                evaluator = ClassificationEvaluator(
                    model_path=self.model_path,
                    csv_path=self.csv_path,
                    images_dir=self.images_dir,
                    labels_csv=None,
                    batch_size=16,
                )
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            QMessageBox.critical(self, "Initialization error", f"{e}\n\n{tb}")
            self.btn_run.setEnabled(True)
            self.btn_stop.setEnabled(False)
            return

        # start background task as before
        task = EvalTask(evaluator, self.cancel_token)
        task.signals.progress.connect(self.prog.setValue)
        task.signals.tick.connect(self.on_tick)
        task.signals.done.connect(self.on_done)
        task.signals.error.connect(self.on_error)
        self.pool.start(task)

    def on_stop(self):
        self.cancel_token["stop"] = True
        self.lab_status.setText("Stopping after current batch…")

    def on_tick(self, info: dict):
        self.lab_status.setText(
            f"Processed {info.get('processed', 0)}/{info.get('total', 0)} | run: {info.get('run_dir', '-')}"
        )

    def on_done(self, metrics: dict):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lab_status.setText("Done")
        self.lab_res.setText(str(metrics))

        # Fill table
        self.table.setRowCount(len(metrics))
        for r, (k, v) in enumerate(metrics.items()):
            self.table.setItem(r, 0, QTableWidgetItem(k))
            self.table.setItem(
                r, 1, QTableWidgetItem(f"{v:.4f}" if isinstance(v, float) else str(v))
            )

    def on_error(self, msg: str):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lab_status.setText("Error")
        QMessageBox.critical(self, "Error", msg)

    def update_sys(self):
        # Overall system CPU and used RAM (good enough for Sprint-1)
        mem_used_gb = psutil.virtual_memory().used / (1024 ** 3)
        self.lab_sys.setText(f"CPU: {psutil.cpu_percent(interval=None):.0f}% | RAM: {mem_used_gb:.1f} GB")


def main():
    import sys

    app = QApplication(sys.argv)
    w = MainWin()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
