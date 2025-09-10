from typing import Dict

from agvision.core.preprocessors.protocol import ImageAlgorithm

_REGISTRY: Dict[str, ImageAlgorithm] = {}

def register_algorithm(alg: ImageAlgorithm):
    _REGISTRY[alg.name] = alg

def get_algorithm(name: str) -> ImageAlgorithm:
    return _REGISTRY[name]

def list_algorithms():
    return [{"name": a.name, "version": a.version, "description": a.description} for a in _REGISTRY.values()]
