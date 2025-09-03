from PyQt6.QtCore import QObject, pyqtSignal, QRunnable
import traceback


class EvalSignals(QObject):
    progress = pyqtSignal(int)   # percent [0..100]
    tick = pyqtSignal(dict)      # {"processed","total","run_dir"}
    done = pyqtSignal(dict)      # final metrics dict
    error = pyqtSignal(str)      # error message/traceback


class EvalTask(QRunnable):
    """
    QRunnable that drives the evaluator in the background.
    Exposes Qt signals for progress / partial updates / completion / errors.
    """

    def __init__(self, evaluator, cancel_token):
        super().__init__()
        self.evaluator = evaluator
        self.cancel_token = cancel_token
        self.signals = EvalSignals()

    def run(self):
        try:
            for info in self.evaluator.run_batches(self.cancel_token):
                # Emit progress percent if we know total
                total = max(1, info.get("total", 1))
                pct = int(info.get("processed", 0) * 100 / total)
                self.signals.progress.emit(pct)
                self.signals.tick.emit(info)

                if self.cancel_token.get("stop"):
                    break

            summary = self.evaluator.summarize()
            self.signals.done.emit(summary)

        except Exception as e:
            tb = traceback.format_exc()
            self.signals.error.emit(f"{e}\n{tb}")
