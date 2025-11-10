import pytest
from pathlib import Path
from agvision.core.convert.manager import ModelConverter
from agvision.core.convert import utils as utils_mod
from agvision.core.convert import verifier as verifier_mod


class DummyHandler:
    """Fake handler that simulates successful ONNX export."""
    name = "dummy"

    def can_handle(self, weights: Path) -> bool:
        return weights.suffix in (".pt", ".pth")

    def export(self, weights: Path, out: Path, **kwargs) -> Path:
        data = f"FAKE ONNX CONTENT for {weights.name}".encode()
        utils_mod.atomic_write_bytes(out, data)
        return out


@pytest.fixture(autouse=True)
def patch_handlers_and_verifier(monkeypatch):
    """Patch discover_handlers and Verifier for deterministic behavior."""
    monkeypatch.setattr("core.convert.handlers.discover_handlers", lambda: [DummyHandler()])

    class DummyVerifier:
        def smoke_run(self, onnx_path: Path, imgsz: int = 640, providers=None):
            if not Path(onnx_path).exists():
                raise RuntimeError("File not found")
            return {"num_outputs": 1}

    monkeypatch.setattr(verifier_mod, "Verifier", DummyVerifier)
    yield


@pytest.fixture
def tmp_weights(tmp_path: Path) -> Path:
    """Creates a dummy weight file for tests."""
    w = tmp_path / "model.pt"
    w.write_bytes(b"fakeweights")
    return w


@pytest.fixture
def converter() -> ModelConverter:
    """Provides a fresh ModelConverter instance."""
    return ModelConverter()
