"""Tests for orchestrator (app/orchestrator.py). MagicMock only."""

import sys
from unittest.mock import MagicMock, patch

# Mock third-party modules before importing orchestrator
if "ultralytics" not in sys.modules:
    sys.modules["ultralytics"] = MagicMock()
if "openvino" not in sys.modules:
    sys.modules["openvino"] = MagicMock()
if "openvino.runtime" not in sys.modules:
    sys.modules["openvino.runtime"] = MagicMock()

from app.orchestrator import Orchestrator  # noqa: E402
from app.config import Settings  # noqa: E402


class TestOrchestratorLifecycle:
    """Verify start/stop creates and tears down components."""

    @patch("app.orchestrator.CameraCapture")
    @patch("app.orchestrator.AttributeClassifier")
    @patch("app.orchestrator.YOLODetector")
    @patch("app.orchestrator.create_upload_fn")
    @patch("app.orchestrator.SyncSessionProxy")
    def test_start_creates_components(
        self, mock_proxy, mock_upload, mock_detector, mock_classifier, mock_camera
    ):
        settings = Settings()
        session_factory = MagicMock()

        orch = Orchestrator(settings, session_factory)
        orch.start()

        assert mock_detector.called
        assert mock_classifier.called
        assert mock_camera.called
        assert mock_camera.return_value.start.called

        orch.stop()

    @patch("app.orchestrator.CameraCapture")
    @patch("app.orchestrator.AttributeClassifier")
    @patch("app.orchestrator.YOLODetector")
    @patch("app.orchestrator.create_upload_fn")
    @patch("app.orchestrator.SyncSessionProxy")
    def test_stop_sets_event_and_stops_camera(
        self, mock_proxy, mock_upload, mock_detector, mock_classifier, mock_camera
    ):
        settings = Settings()
        session_factory = MagicMock()

        orch = Orchestrator(settings, session_factory)
        orch.start()
        orch.stop()

        assert orch._stop_event.is_set()
        assert mock_camera.return_value.stop.called


class TestOrchestratorDataFlow:
    """Verify single iteration of inference loop."""

    @patch("app.orchestrator.CameraCapture")
    @patch("app.orchestrator.AttributeClassifier")
    @patch("app.orchestrator.YOLODetector")
    @patch("app.orchestrator.create_upload_fn")
    @patch("app.orchestrator.SyncSessionProxy")
    def test_inference_processes_detection(
        self, mock_proxy, mock_upload, mock_detector_cls, mock_classifier_cls, mock_camera
    ):
        settings = Settings()
        session_factory = MagicMock()

        orch = Orchestrator(settings, session_factory)
        orch.start()

        # Inject frames into buffer to trigger pipeline stride
        for _ in range(5):
            orch._buffer.put(MagicMock())

        orch.stop()
