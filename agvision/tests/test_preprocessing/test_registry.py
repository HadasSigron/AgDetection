import pathlib
import sys
import pytest

# ensure repo root is on sys.path when running pytest from project root
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agvision.core.preprocessing import registry

class DummyAlg:
    name = "dummy"
    version = "0.0"
    description = "dummy"

    def config_schema(self):
        return {}

    def run(self, batch, config, cancel_token, progress_cb=None):
        return {"metrics": {}, "artifacts": {}, "items": [], "status": "ok", "errors": None}

@pytest.fixture(autouse=True)
def clear_registry():
    # keep tests isolated: clean before and after each test
    registry._REGISTRY.clear()
    yield
    registry._REGISTRY.clear()

def test_register_get_list():
    a = DummyAlg()
    registry.register_algorithm(a)
    got = registry.get_algorithm("dummy")
    assert got is a
    listed = registry.list_algorithms()
    assert any(x["name"] == "dummy" for x in listed)

def test_overwrite_registration():
    class A:
        name = "same"
        version = "1"
        description = ""
        def config_schema(self): return {}
        def run(self, *a, **k): return {"metrics":{}, "artifacts":{}, "items":[], "status":"ok", "errors": None}

    class B:
        name = "same"
        version = "2"
        description = ""
        def config_schema(self): return {}
        def run(self, *a, **k): return {"metrics":{}, "artifacts":{}, "items":[], "status":"ok", "errors": None}

    registry.register_algorithm(A())
    registry.register_algorithm(B())
    assert registry.get_algorithm("same").version == "2"

def test_get_missing_raises_keyerror():
    with pytest.raises(KeyError):
        registry.get_algorithm("no-such")
