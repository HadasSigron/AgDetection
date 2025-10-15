from PyQt6.QtCore import QObject, pyqtSignal, QRunnable
class PreprocSignals(QObject):
    progress = pyqtSignal(int,int)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

class PreprocWorker(QRunnable):
    def __init__(self, alg, batch, config, cancel_token):
        super().__init__()
        self.alg = alg
        self.batch = batch
        self.config = config
        self.cancel_token = cancel_token
        self.signals = PreprocSignals()

    def run(self):
        try:
            res = self.alg.run(self.batch, self.config, self.cancel_token, progress_cb=lambda p,t: self.signals.progress.emit(p,t))
            self.signals.finished.emit(res)
        except Exception as e:
            self.signals.error.emit(str(e))
