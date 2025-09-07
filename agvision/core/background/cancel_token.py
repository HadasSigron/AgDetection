"""Cancelable flag/event abstraction (placeholder)."""
class CancelToken:
    def __init__(self): self._value = False
    def set(self): self._value = True
    def is_set(self): return self._value
