# ─────────────────────────────
# 🧮 core/utils/resource_monitor.py
# ─────────────────────────────
import psutil, time
from dataclasses import dataclass


@dataclass
class ResourceSample:
    cpu_percent: float
    ram_percent: float


class ResourceMonitor:
    def sample(self) -> ResourceSample:
        return ResourceSample(cpu_percent=psutil.cpu_percent(interval=None),
                            ram_percent=psutil.virtual_memory().percent)
