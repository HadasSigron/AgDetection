# tests/test_ui/test_intent_flow.py
from __future__ import annotations
import types
import pytest

from PyQt6.QtWidgets import QMessageBox

pytestmark = pytest.mark.usefixtures("qapp")  # provided by pytest-qt


# --------- Helpers ---------
def make_state_with_mapping() -> "AppState":
    """
    Create an AppState with a minimal config object (SimpleNamespace)
    that mimics the YAML-loaded structure used by the UI.
    """
    from agvision.ui.state.app_state import AppState

    cfg = types.SimpleNamespace(
        nlp=types.SimpleNamespace(
            intent_threshold=0.55,
            intent_margin=0.07,
            intent_tab_map={
                "PLANT_DISEASE": "P2",
                "WEED_DETECTION": "P1",
                "FRUIT": "P3",
                "UAV_LOW_ALT": "P4",
            },
            benchmarks=[
                {"id": "plantdoc_cls",     "task": "Classification", "tab": "P2", "description": "Plant disease classification"},
                {"id": "weeds_yolo_coco",  "task": "Detection",      "tab": "P1", "description": "Weed detection"},
                {"id": "fruit_count_coco", "task": "Detection",      "tab": "P3", "description": "Fruit counting"},
                {"id": "uav_mono_seg",     "task": "Segmentation",   "tab": "P4", "description": "UAV mono segmentation"},
            ],
            intent_embed_model=None,
            intent_embed_clf_path="",
            intent_tfidf_clf_path="",
            task_clf_path="",
        )
    )
    s = AppState()
    s.config = cfg
    return s


def patch_intent_prediction(monkeypatch, intent_bar, *, task: str | None, conf: float | None):
    """
    Replace the read-only `prediction` property on the IntentBar class so that
    `screen.intent_bar.prediction` returns our stub object.
    """
    stub = types.SimpleNamespace(task=task, task_confidence=conf)
    # Patch the property on the class, not the instance
    cls = type(intent_bar)
    monkeypatch.setattr(cls, "prediction", property(lambda self: stub), raising=True)


@pytest.fixture(autouse=True)
def _stub_external_components(monkeypatch):
    """
    Remove heavyweight dependencies:
      - BenchmarkRouter: deterministic mapping by (task, tab).
      - IntentService.load: return a lightweight dummy object.
    """

    class _FakeRouter:
        def __init__(self, encoder_name_or_path=None, benchmarks_cfg=None):
            self.benchmarks = {}
            for b in benchmarks_cfg or []:
                if isinstance(b, dict) and "task" in b and "tab" in b and "id" in b:
                    self.benchmarks[(b["task"], b["tab"])] = b["id"]

        def choose_best(self, user_text: str, task: str, tab: str) -> str | None:
            return self.benchmarks.get((task, tab))

    monkeypatch.setattr(
        "agvision.ui.utils.benchmark_router.BenchmarkRouter",
        _FakeRouter,
        raising=True,
    )

    class _DummyIntentService:
        pass

    monkeypatch.setattr(
        "agvision.ui.utils.intent_service.IntentService.load",
        staticmethod(lambda **kwargs: _DummyIntentService()),
        raising=True,
    )

    yield


# ------------------------------ Test 1 ------------------------------
def test_intent_routing_updates_state_and_emits_continue(monkeypatch, qtbot):
    """
    Simulate an intent result in TaskSelectScreen and verify:
      1) AppState fields (taskType/domain/benchmark_id) are updated.
      2) The screen emits 'continue_requested' (navigation hook).
    """
    state = make_state_with_mapping()
    from agvision.ui.screens.screen_task_select import TaskSelectScreen

    screen = TaskSelectScreen(state)
    qtbot.addWidget(screen)

    # Avoid modal confirmation during tests
    screen._chk_confirm.setChecked(False)

    # Make IntentBar return a task prediction
    patch_intent_prediction(monkeypatch, screen.intent_bar, task="Classification", conf=0.88)

    with qtbot.waitSignal(screen.continue_requested, timeout=2000):
        screen._on_intent_resolved("PLANT_DISEASE", 0.91)

    assert state.taskType == "Classification"
    assert state.domain == "P2"
    assert state.benchmark_id == "plantdoc_cls"


# ------------------------------ Test 2 ------------------------------
def test_runner_sync_selects_domain_tab(qtbot):
    """
    Ensure RunnerScreen selects the correct tab according to state.domain.
    """
    state = make_state_with_mapping()
    state.domain = "P3"  # expect tab "P3"

    from agvision.ui.screens.screen_runner import RunnerScreen

    runner = RunnerScreen(state)
    qtbot.addWidget(runner)

    assert runner.tabs.count() == 4

    runner.sync_from_state()
    assert runner.tabs.tabText(runner.tabs.currentIndex()) == "P3"


# ------------------------------ Test 3 ------------------------------
def test_unmapped_tag_still_routes_with_current_domain(monkeypatch, qtbot):
    """
    When the tag is not mapped in intent_tab_map:
      - The code keeps the current state.domain.
      - A benchmark is still suggested (if any matches the (task, domain)).
      - The screen emits 'continue_requested'.
    """
    state = make_state_with_mapping()
    state.domain = "P1"  # current domain remains if tag is unmapped

    from agvision.ui.screens.screen_task_select import TaskSelectScreen
    screen = TaskSelectScreen(state)
    qtbot.addWidget(screen)

    screen._chk_confirm.setChecked(False)

    # Force a task prediction so router can pick by (task, current tab)
    patch_intent_prediction(monkeypatch, screen.intent_bar, task="Detection", conf=0.77)

    with qtbot.waitSignal(screen.continue_requested, timeout=2000):
        screen._on_intent_resolved("SOMETHING_UNKNOWN", 0.42)

    assert state.domain == "P1"               # unchanged
    assert state.taskType == "Detection"
    assert state.benchmark_id == "weeds_yolo_coco"  # (Detection,P1)


# ------------------------------ Test 4 ------------------------------
def test_runner_build_eval_params_includes_domain_override(qtbot):
    """
    Verify that _build_eval_params passes the correct 'domain' override
    derived from the selected tab (P1..P4).
    """
    state = make_state_with_mapping()
    state.domain = "P2"
    state.model_file = "C:/tmp/model.onnx"
    state.model_format = "onnx"

    from agvision.ui.screens.screen_runner import RunnerScreen
    runner = RunnerScreen(state)
    qtbot.addWidget(runner)

    auto_model, overrides = runner._build_eval_params(image_outputs=None)
    assert auto_model["format"] == "onnx"
    assert overrides["domain"] in {"plant_disease", "weeds", "fruit", "uav"}
    assert overrides["domain"] == "plant_disease"
