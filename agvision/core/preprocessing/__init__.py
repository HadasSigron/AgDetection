"""Preprocessors package: exposes registry API and auto-imports plugin modules so they register on import."""

from .registry import register_algorithm, list_algorithms, get_algorithm

# auto-import all modules in this package so plugins run their registration code at import time
import importlib
import pkgutil
import logging

logger = logging.getLogger(__name__)

for finder, name, ispkg in pkgutil.iter_modules(__path__):
    # skip private modules if you want (e.g., name.startswith("_"))
    try:
        importlib.import_module(f"{__name__}.{name}")
    except Exception:
        logger.exception("Failed to import preprocessor module '%s'", name)
