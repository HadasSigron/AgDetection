import os
def test_main_window_basic_flow(tmp_path, monkeypatch):
    # Run in offscreen first
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    # Prepare files for file pickers
    model_path = tmp_path / "m.pt"; model_path.write_bytes(b"x")
    ds = tmp_path / "ds"; (ds / "images").mkdir(parents=True)
    (ds / "images" / "im.jpg").write_bytes(b"\x00")
    (ds / "annotations.json").write_text(
        '{"images":[{"id":1,"file_name":"im.jpg"}],"annotations":[],"categories":[{"id":1,"name":"apple"}]}',
        encoding="utf-8"
    )

    # Monkey-patch file dialogs
    from ag_detection_p3 import main as M
    monkeypatch.setattr(M.QFileDialog, "getOpenFileName", lambda *a, **k: (str(model_path), ""))
    monkeypatch.setattr(M.QFileDialog, "getExistingDirectory", lambda *a, **k: str(ds))

    # Fake psutil
    class V: 
        def __init__(self, p): self.percent = p
    monkeypatch.setattr(M.psutil, "cpu_percent", lambda : 12.3)
    monkeypatch.setattr(M.psutil, "virtual_memory", lambda : V(45.6))

    # Fake Runner that emits signals immediately
    from ag_detection_p3.runner import WorkerSignals
    class FakeRunner:
        def __init__(self, model_path, dataset_path, resume=False):
            self.signals = WorkerSignals()
        def run(self):
            self.signals.progress.emit(30)
            self.signals.result.emit({"mAP_0.5":0.1, "mode":"SIMULATE",
                                      "ImagesTotal":1, "ImagesDone":1, "Cancelled":False})
            self.signals.finished.emit()
        def cancel(self): pass

    monkeypatch.setattr(M, "FruitDetectionRunner", FakeRunner)

    # Create window and simulate run
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    w = M.MainWindow()

    # Choose files
    w._choose_model()
    w._choose_dataset()

    # Make pool.start run synchronously instead of using ThreadPool
    w.pool.start = lambda r: r.run()

    # Run
    w._on_run_clicked()
    # Verify the table was populated
    assert w.metricsTable.rowCount() > 0
    # Update system status
    w._update_sys_stats()
    assert "CPU:" in w.lblSys.text()
    # Finish
    w._on_finished()
