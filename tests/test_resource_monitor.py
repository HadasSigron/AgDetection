from __future__ import annotations
from core.utils.resource_monitor import ResourceMonitor

def test_resource_monitor_sample_returns_fields():
    # Arrange
    mon = ResourceMonitor()
    # Act
    s = mon.sample()
    # Assert
    assert hasattr(s, "cpu_percent")
    assert hasattr(s, "ram_percent")
    assert 0.0 <= s.cpu_percent <= 100.0
    assert 0.0 <= s.ram_percent <= 100.0
