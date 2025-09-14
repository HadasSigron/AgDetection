import pathlib
import sys
import importlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agvision.core.preprocessors import registry
import agvision.core.preprocessors.identity as identity_mod

@pytest.fixture(autouse=True)
def clear_registry():
    registry._REGISTRY.clear()
    yield
    registry._REGISTRY.clear()

def make_batch(n=2):
    return [
        {"id": str(i), "image": np.zeros((8, 8, 3), dtype=np.uint8), "meta": {}}
        for i in range(n)
    ]

def test_identity_run_ok():
    alg = identity_mod.IdentityAlgorithm()
    batch = make_batch(3)
    progress = []
    def prog(processed, total):
        progress.append((processed, total))

    res = alg.run(batch, config={}, cancel_token=lambda: False, progress_cb=prog)
    assert res["status"] == "ok"
    assert res["metrics"]["processed_count"] == 3
    assert len(res["items"]) == 3
    assert res["errors"] is None
    assert progress == [(1, 3), (2, 3), (3, 3)]

def test_identity_cancelled_immediate():
    alg = identity_mod.IdentityAlgorithm()
    batch = make_batch(4)
    # cancel_token returns True immediately -> should return partial with CANCELLED
    res = alg.run(batch, config={}, cancel_token=lambda: True)
    assert res["status"] == "partial"
    assert res["errors"] is not None
    assert any(e.get("code") == "CANCELLED" for e in res["errors"])
    assert res["metrics"]["processed_count"] == 0

def test_import_registers_identity():
    # module identity registers itself on import (see identity.py). reload to ensure fresh run.
    importlib.reload(identity_mod)
    reg = registry.get_algorithm("identity")
    assert reg.name == "identity"
