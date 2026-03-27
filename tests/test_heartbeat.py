"""Tests for heartbeat worker (app/monitoring/heartbeat.py). MagicMock only."""

import json
from unittest.mock import MagicMock, patch, PropertyMock

from app.monitoring.heartbeat import HeartbeatWorker


class TestHeartbeatPayload:
    def test_build_payload_structure(self):
        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="test-key",
            device_id="dev-001",
            interval=60,
        )
        payload = worker._build_payload()

        assert payload["device_id"] == "dev-001"
        assert "timestamp" in payload
        assert "uptime_seconds" in payload
        assert "os" in payload
        assert "model_version" in payload
        assert "hardware" in payload
        assert "components" in payload
        assert payload["last_crash"] is None

    def test_build_payload_with_hardware_monitor(self):
        mock_monitor = MagicMock()
        mock_monitor.to_dict.return_value = {
            "cpu_temp_celsius": None,
            "cpu_usage_percent": 30.0,
            "ram_usage_percent": 60.0,
            "ram_available_mb": 6000.0,
            "disk_usage_percent": 45.0,
            "disk_free_mb": 100000.0,
            "timestamp": "2026-03-23T12:00:00+00:00",
        }

        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="test-key",
            device_id="dev-001",
            hardware_monitor=mock_monitor,
        )
        payload = worker._build_payload()

        assert payload["hardware"]["cpu_usage_percent"] == 30.0

    def test_build_payload_with_health_checker(self):
        checker = MagicMock(return_value={"camera": True, "inference": True, "sync": True})
        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="test-key",
            device_id="dev-001",
            health_checker=checker,
        )
        payload = worker._build_payload()
        assert payload["components"] == {"camera": True, "inference": True, "sync": True}

    def test_report_crash(self):
        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="test-key",
            device_id="dev-001",
        )
        worker.report_crash("inference", "RuntimeError: model failed")
        payload = worker._build_payload()

        assert payload["last_crash"]["component"] == "inference"
        assert "RuntimeError" in payload["last_crash"]["error"]

    def test_set_model_version(self):
        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="test-key",
            device_id="dev-001",
        )
        worker.set_model_version("v_20260323_abc12345")
        payload = worker._build_payload()
        assert payload["model_version"] == "v_20260323_abc12345"


class TestHeartbeatNoStart:
    def test_no_start_on_empty_endpoint(self):
        worker = HeartbeatWorker(
            endpoint="",
            api_key="",
            device_id="dev-001",
        )
        worker.start()
        assert worker._thread is None

    def test_no_start_on_empty_api_key(self):
        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="",
            device_id="dev-001",
        )
        worker.start()
        assert worker._thread is None


class TestHeartbeatResilience:
    @patch("app.monitoring.heartbeat.httpx.Client")
    def test_post_failure_does_not_crash(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.post.side_effect = Exception("Network error")
        mock_client_cls.return_value = mock_client

        worker = HeartbeatWorker(
            endpoint="https://example.com/heartbeat",
            api_key="test-key",
            device_id="dev-001",
            interval=1,
        )
        worker._client = mock_client
        worker._stop_event.set()  # Will exit after one iteration

        # Simulate one loop iteration directly
        worker._loop()
        # Should not raise — just log warning
