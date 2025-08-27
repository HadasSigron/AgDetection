# tests/test_worker.py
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

def test_evaltask_run_happy_path():
    # Arrange
    class DummyEvaluator:
        def run_batches(self, cancel_token):
            yield {"processed": 1, "total": 2, "run_dir": "/tmp"}
        def summarize(self):
            return {"accuracy": 0.9}

    ev = DummyEvaluator()

    # create EvalTask instance without calling its __init__
    task = EvalTask.__new__(EvalTask)
    # provide the minimal state run() expects
    task.evaluator = ev
    task.cancel_token = {"stop": False}

    # create and assign the DummySignals instance (must be an instance, not a module)
    signals = DummySignals()
    task.signals = signals

    # Act
    task.run()

    # Assert
    assert signals.emitted["progress"], "progress should be emitted"
    assert signals.emitted["tick"], "tick should be emitted"
    assert signals.emitted["done"] == [{"accuracy": 0.9}]
