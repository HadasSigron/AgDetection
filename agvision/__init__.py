# Register short aliases so imports like `import ui...` and `import core...` work
import sys, importlib

def _alias(full_name: str, short_name: str):
    try:
        mod = importlib.import_module(full_name)
        # only set if not already set by something else
        sys.modules.setdefault(short_name, mod)
    except Exception:
        # don't crash package import if something isn't present yet
        pass

# Map short -> full
_alias("agvision.ui", "ui")
_alias("agvision.core", "core")

