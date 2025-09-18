"""Base dataset adapter with normalized loader API (placeholder)."""
from __future__ import annotations
from typing import Dict, Any

class BaseAdapter:
    @classmethod
    def build_from_config(cls, cfg) -> "BaseAdapter":
        """Build adapter from typed cfg (AppConfig)."""
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        """Paths/info for logging (keys like 'images','masks','ann')."""
        return {}
