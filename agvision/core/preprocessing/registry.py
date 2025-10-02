from typing import Dict

from agvision.core.preprocessing.protocol import PreprocessingAlgorithm

_REGISTRY: Dict[str, PreprocessingAlgorithm] = {}

def register_algorithm(alg: PreprocessingAlgorithm):
    _REGISTRY[alg.name] = alg

def get_algorithm(name: str) -> PreprocessingAlgorithm:
    return _REGISTRY[name]

def list_algorithms():
    return [{"name": a.name, "version": a.version, "description": a.description} for a in _REGISTRY.values()]
