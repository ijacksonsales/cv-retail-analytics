"""Tests for hardware monitoring (app/monitoring/hardware.py). MagicMock only."""

from unittest.mock import MagicMock, patch
from dataclasses import asdict

from app.monitoring.hardware import HardwareMonitor, HardwareMetrics


class TestHardwareMetrics:
    def test_dataclass_fields(self):
        m = HardwareMetrics(
            cpu_temp_celsius=45.0,
            cpu_usage_percent=23.5,
            ram_usage_percent=60.0,
            ram_available_mb=6400.0,
            disk_usage_percent=55.0,
            disk_free_mb=120000.0,
            timestamp="2026-03-23T12:00:00+00:00",
        )
        d = asdict(m)
        assert d["cpu_temp_celsius"] == 45.0
        assert d["ram_available_mb"] == 6400.0
        assert "timestamp" in d

    def test_none_temp_allowed(self):
        m = HardwareMetrics(
            cpu_temp_celsius=None,
            cpu_usage_percent=10.0,
            ram_usage_percent=50.0,
            ram_available_mb=8000.0,
            disk_usage_percent=40.0,
            disk_free_mb=200000.0,
            timestamp="2026-03-23T12:00:00+00:00",
        )
        assert m.cpu_temp_celsius is None


class TestHardwareMonitor:
    @patch("app.monitoring.hardware.psutil")
    def test_collect_with_temp(self, mock_psutil):
        mock_psutil.sensors_temperatures.return_value = {
            "coretemp": [MagicMock(current=55.0)]
        }
        mock_psutil.cpu_percent.return_value = 30.0
        mem = MagicMock()
        mem.percent = 62.5
        mem.available = 6 * 1024 * 1024 * 1024  # 6GB
        mock_psutil.virtual_memory.return_value = mem
        disk = MagicMock()
        disk.percent = 45.0
        disk.free = 100 * 1024 * 1024 * 1024  # 100GB
        mock_psutil.disk_usage.return_value = disk

        monitor = HardwareMonitor(disk_path="C:\\")
        metrics = monitor.collect()

        assert metrics.cpu_temp_celsius == 55.0
        assert metrics.cpu_usage_percent == 30.0
        assert metrics.ram_usage_percent == 62.5
        assert metrics.disk_usage_percent == 45.0
        assert metrics.timestamp is not None

    @patch("app.monitoring.hardware.psutil")
    def test_collect_no_temp_sensors(self, mock_psutil):
        import app.monitoring.hardware as hw_mod
        hw_mod._temp_warned = False  # reset global warning flag

        mock_psutil.sensors_temperatures.return_value = {}
        mock_psutil.cpu_percent.return_value = 20.0
        mem = MagicMock()
        mem.percent = 50.0
        mem.available = 8 * 1024 * 1024 * 1024
        mock_psutil.virtual_memory.return_value = mem
        disk = MagicMock()
        disk.percent = 30.0
        disk.free = 200 * 1024 * 1024 * 1024
        mock_psutil.disk_usage.return_value = disk

        monitor = HardwareMonitor()
        metrics = monitor.collect()

        assert metrics.cpu_temp_celsius is None

    @patch("app.monitoring.hardware.psutil")
    def test_to_dict(self, mock_psutil):
        mock_psutil.sensors_temperatures.return_value = {}
        mock_psutil.cpu_percent.return_value = 10.0
        mem = MagicMock()
        mem.percent = 40.0
        mem.available = 10 * 1024 * 1024 * 1024
        mock_psutil.virtual_memory.return_value = mem
        disk = MagicMock()
        disk.percent = 20.0
        disk.free = 300 * 1024 * 1024 * 1024
        mock_psutil.disk_usage.return_value = disk

        monitor = HardwareMonitor()
        result = monitor.to_dict()
        assert isinstance(result, dict)
        assert "cpu_usage_percent" in result
        assert "disk_free_mb" in result
