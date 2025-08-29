from __future__ import annotations
import os, sys
from typing import Optional

import psutil
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QProgressBar, QTextEdit, QFileDialog, QTableWidget,
    QTableWidgetItem, QSpinBox, QDoubleSpinBox, QCheckBox
)

from worker import EvalWorker


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Weed Seg Eval — ONNX")

        self.onnx_path: Optional[str] = None
        self.images_dir: Optional[str] = None
        self.masks_dir: Optional[str] = None
        self.out_dir = os.path.abspath("runs")
        os.makedirs(self.out_dir, exist_ok=True)

        self.cancel_flag = {"cancel": False}
        self.worker: Optional[EvalWorker] = None

        # Keep the last run_dir to allow resume for the same run
        self.current_run_dir: Optional[str] = None

        root = QVBoxLayout()

        # row 1: pick files
        r1 = QHBoxLayout()
        self.btn_model = QPushButton("Choose ONNX model")
        self.btn_imgs  = QPushButton("Choose Images folder")
        self.btn_msks  = QPushButton("Choose Masks folder")
        r1.addWidget(self.btn_model); r1.addWidget(self.btn_imgs); r1.addWidget(self.btn_msks)
        root.addLayout(r1)

        # row 2: parameters
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Limit:"))
        self.sb_limit = QSpinBox(); self.sb_limit.setRange(0, 100000); self.sb_limit.setValue(30)
        r2.addWidget(self.sb_limit)

        r2.addWidget(QLabel("Input W,H:"))
        self.sb_w = QSpinBox(); self.sb_w.setRange(64, 2048); self.sb_w.setValue(512)
        self.sb_h = QSpinBox(); self.sb_h.setRange(64, 2048); self.sb_h.setValue(512)
        r2.addWidget(self.sb_w); r2.addWidget(self.sb_h)

        r2.addWidget(QLabel("Conf:"))
        self.sb_conf = QDoubleSpinBox(); self.sb_conf.setRange(0.0, 1.0); self.sb_conf.setSingleStep(0.05); self.sb_conf.setValue(0.25)
        r2.addWidget(self.sb_conf)

        # Resume checkbox
        self.chk_resume = QCheckBox("Resume (same run)")
        self.chk_resume.setChecked(True)
        r2.addWidget(self.chk_resume)

        root.addLayout(r2)

        # row 3: run/stop
        r3 = QHBoxLayout()
        self.btn_run = QPushButton("Run")
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setEnabled(False)
        r3.addWidget(self.btn_run); r3.addWidget(self.btn_stop)
        root.addLayout(r3)

        # status + progress
        self.lbl_status = QLabel("Idle")
        self.progress = QProgressBar(); self.progress.setRange(0, 100)
        root.addWidget(self.lbl_status); root.addWidget(self.progress)

        # resources usage
        self.lbl_resources = QLabel("CPU: — % | RAM: — %")
        root.addWidget(self.lbl_resources)

        # results table
        self.tbl = QTableWidget(0, 2)
        self.tbl.setHorizontalHeaderLabels(["Metric", "Value"])
        root.addWidget(self.tbl)

        # log
        self.log = QTextEdit(); self.log.setReadOnly(True)
        root.addWidget(self.log)

        self.setLayout(root)

        # signals
        self.btn_model.clicked.connect(self.pick_model)
        self.btn_imgs.clicked.connect(self.pick_imgs)
        self.btn_msks.clicked.connect(self.pick_msks)
        self.btn_run.clicked.connect(self.run_eval)
        self.btn_stop.clicked.connect(self.stop_eval)

        # resource timer
        t = QTimer(self); t.setInterval(500); t.timeout.connect(self.update_resources); t.start()

    # ---- UI handlers ----
    def pick_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose ONNX model", os.getcwd(), "ONNX (*.onnx);;All files (*)")
        if p:
            self.onnx_path = p
            self.log.append(f"Model: {p}")

    def pick_imgs(self):
        d = QFileDialog.getExistingDirectory(self, "Choose images folder", os.getcwd())
        if d:
            self.images_dir = d
            self.log.append(f"Images: {d}")

    def pick_msks(self):
        d = QFileDialog.getExistingDirectory(self, "Choose masks folder", os.getcwd())
        if d:
            self.masks_dir = d
            self.log.append(f"Masks: {d}")

    def run_eval(self):
        if not (self.onnx_path and self.images_dir and self.masks_dir):
            self.log.append("Please select model, images and masks first.")
            return

        self.cancel_flag["cancel"] = False
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)
        self.lbl_status.setText("Running…")
        self.log.append("Starting evaluation…")

        resume_dir = self.current_run_dir if self.chk_resume.isChecked() else None

        self.worker = EvalWorker(
            onnx_path=self.onnx_path,
            images_dir=self.images_dir,
            masks_dir=self.masks_dir,
            out_dir=self.out_dir,
            limit=self.sb_limit.value() or None,
            conf=self.sb_conf.value(),
            input_w=self.sb_w.value(),
            input_h=self.sb_h.value(),
            cancel_flag=self.cancel_flag,
            resume_run_dir=resume_dir
        )
        self.worker.status.connect(lambda s: (self.lbl_status.setText(s), self.log.append(s)))
        self.worker.progress.connect(self.progress.setValue)
        self.worker.partial.connect(self.on_partial)
        self.worker.finished.connect(self.on_finished)
        self.worker.start()

    def stop_eval(self):
        self.cancel_flag["cancel"] = True
        self.btn_stop.setEnabled(False)
        self.lbl_status.setText("Stopping…")

    def on_partial(self, row: dict):
        self.log.append(f"[{row.get('index')}/{row.get('total')}] IoU={row.get('iou'):.3f}  {os.path.basename(str(row.get('image')))}")

    def on_finished(self, summary: dict):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)

        stopped = summary.get("stopped", False)
        p = summary.get("progress_percent")

        if stopped:
            if p is not None:
                self.progress.setValue(p)
            self.lbl_status.setText("Stopped")
            self.log.append("Stopped.")
        else:
            self.progress.setValue(100)
            self.lbl_status.setText("Finished")

        arts = summary.get("artifacts", {})
        run_dir = arts.get("run_dir")
        if run_dir:
            # Save to allow resume for this run
            self.current_run_dir = run_dir
            self.log.append(f"Artifacts: {run_dir}")

        self.fill_table(summary)

    def fill_table(self, s: dict):
        self.tbl.setRowCount(0)
        # Show also the new metrics
        def add(k, v):
            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            self.tbl.setItem(r, 0, QTableWidgetItem(str(k)))
            self.tbl.setItem(r, 1, QTableWidgetItem("" if v is None else str(v)))
        add("run_id", s.get("run_id"))
        add("num_pairs (this pass)", s.get("num_pairs"))
        add("mIoU overall", s.get("miou"))
        add("elapsed_sec", s.get("elapsed_sec"))

        m = s.get("metrics", {})
        for k in [
            "mean_iou_overall", "mean_iou_this_pass",
            "pixel_acc_this_pass", "precision_this_pass",
            "recall_this_pass", "f1_this_pass", "dice_this_pass",
            "avg_infer_ms", "fps", "tp", "fp", "fn", "tn"
        ]:
            add(k, m.get(k))

    def update_resources(self):
        try:
            cpu = psutil.cpu_percent()
            ram = psutil.virtual_memory().percent
            self.lbl_resources.setText(f"CPU: {cpu:.1f}% | RAM: {ram:.1f}%")
        except Exception:
            pass


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(1100, 700)
    w.show()
    sys.exit(app.exec())
