import sys, importlib
_pkg = importlib.import_module("agvision.ui")
sys.modules.setdefault("ui", _pkg)
