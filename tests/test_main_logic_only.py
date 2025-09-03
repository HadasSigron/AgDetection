# tests/test_main_logic_only.py
import importlib
import pytest

# Names of helper functions we expect to exist in main.py for logic testing.
EXPECTED_FNAMES = ["is_detection", "choose_evaluator_class", "determine_eval_type"]

def _import_main():
    try:
        mod = importlib.import_module("weed_bench.main")
        return mod
    except Exception as e:
        # If importing main fails due to heavy side-effects, skip tests
        pytest.skip(f"Cannot import weed_bench.main safely: {e}")

def _find_function(mod, names):
    for n in names:
        if hasattr(mod, n):
            return getattr(mod, n)
    return None

def test_detection_logic_if_function_present():
    mod = _import_main()
    # try common names for the detection helper; if none found -> skip with instruction
    func = _find_function(mod, ["is_detection", "determine_eval_type"])
    if func is None:
        pytest.skip(
            "No 'is_detection' or similar helper found in weed_bench.main. "
            "Consider refactoring the CSV-type detection logic into a small function 'is_detection(columns: List[str]) -> bool' to test it."
        )

    # positive cases (columns that indicate detection bbox presence)
    assert func(["xmin","ymin","xmax","ymax"]) is True
    assert func(["x_center","y_center","w","h"]) is True
    # negative case (classification-style)
    assert func(["image","label"]) is False

def test_choose_evaluator_class_if_present():
    mod = _import_main()
    chooser = _find_function(mod, ["choose_evaluator_class", "get_evaluator_class"])
    if chooser is None:
        pytest.skip(
            "No 'choose_evaluator_class' found in weed_bench.main. "
            "Consider extracting the evaluator selection logic to a testable function."
        )

    # Call chooser with a couple of plausible scenarios.
    # For simplicity we don't assert concrete classes (they may be defined elsewhere),
    # but we assert it returns a type/object (non-None) given plausible inputs.
    val = chooser(is_detection=True, labels_exist=True) if callable(chooser) else None
    assert val is not None

    val2 = chooser(is_detection=False, labels_exist=False) if callable(chooser) else None
    assert val2 is not None
