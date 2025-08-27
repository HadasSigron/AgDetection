from types import SimpleNamespace
from weed_bench.worker import EvalTask

class DummySignals:
    def __init__(self):
        self.emitted = {"progress": [], "tick": [], "done": [], "error": []}
        class E:
            def __init__(self, store, key):
                self.store = store
                self.key = key
            def emit(self, v):
                self.store[self.key].append(v)
        self.progress = E(self.emitted, "progress")
        self.tick = E(self.emitted, "tick")
        self.done = E(self.emitted, "done")
        self.error = E(self.emitted, "error")

def test_evaltask_run_happy_path(monkeypatch):
    # Arrange
    # evaluator that yields one batch info then returns a summary
    class DummyEvaluator:
        def run_batches(self, cancel_token):
            yield {"processed": 1, "total": 2, "run_dir": "/tmp"}
        def summarize(self):
            return {"accuracy": 0.9}
    ev = DummyEvaluator()
    task = object.__new__(EvalTask)
    task.evaluator = ev
    task.cancel_token = {"stop": False}
    signals = DummySignals()
    task.signals = signals

    # Act
    task.run()

    # Assert
    assert signals.emitted["progress"], "progress should be emitted"
    assert signals.emitted["tick"], "tick should be emitted"
    assert signals.emitted["done"] == [{"accuracy": 0.9}]
