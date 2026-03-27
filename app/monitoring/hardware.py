"""Hardware health monitoring via psutil."""

import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

import psutil

_log = logging.getLogger("cvr.hardware")
_temp_warned = False


@dataclass
class HardwareMetrics:
    cpu_temp_celsius: Optional[float]
    cpu_usage_percent: float
    ram_usage_percent: float
    ram_available_mb: float
    disk_usage_percent: float
    disk_free_mb: float
    timestamp: str  # ISO 8601 UTC


class HardwareMonitor:
    """Collects system hardware metrics."""

    def __init__(self, disk_path: str = "C:\\"):
        self._disk_path = disk_path

    def collect(self) -> HardwareMetrics:
        global _temp_warned
        # CPU temperature
        cpu_temp = None
        try:
            temps = psutil.sensors_temperatures()
            if temps:
                # Take first available sensor's current temp
                for entries in temps.values():
                    if entries:
                        cpu_temp = entries[0].current
                        break
            elif not _temp_warned:
                _log.warning("CPU temperature sensors not available on this platform")
                _temp_warned = True
        except (AttributeError, OSError):
            if not _temp_warned:
                _log.warning("CPU temperature sensors not available on this platform")
                _temp_warned = True

        # CPU usage
        cpu_usage = psutil.cpu_percent(interval=1.0)

        # RAM
        mem = psutil.virtual_memory()

        # Disk
        disk = psutil.disk_usage(self._disk_path)

        return HardwareMetrics(
            cpu_temp_celsius=cpu_temp,
            cpu_usage_percent=cpu_usage,
            ram_usage_percent=mem.percent,
            ram_available_mb=round(mem.available / (1024 * 1024), 1),
            disk_usage_percent=disk.percent,
            disk_free_mb=round(disk.free / (1024 * 1024), 1),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict:
        return asdict(self.collect())
