"""Tests for YOLO person detector (app/inference/detector.py). MagicMock only."""

import sys
from unittest.mock import MagicMock

import numpy as np

# Mock ultralytics before importing detector
_mock_ultralytics = MagicMock()
sys.modules["ultralytics"] = _mock_ultralytics

from app.inference.detector import YOLODetector  # noqa: E402


class TestYOLODetector:
    """Verify detector wraps YOLO correctly."""

    def test_returns_list_of_dicts(self):
        mock_model = MagicMock()
        _mock_ultralytics.YOLO.return_value = mock_model

        mock_box = MagicMock()
        mock_box.cls = [0]
        mock_box.id = [np.array(1)]
        mock_box.xyxy = [np.array([10.0, 20.0, 100.0, 200.0])]
        mock_box.conf = [np.array(0.85)]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model.track.return_value = [mock_result]

        detector = YOLODetector("yolov8n.pt")
        detections = detector(MagicMock())

        assert len(detections) == 1
        assert detections[0]["track_id"] == "1"
        assert "bbox" in detections[0]
        assert "confidence" in detections[0]

    def test_filters_non_person_classes(self):
        mock_model = MagicMock()
        _mock_ultralytics.YOLO.return_value = mock_model

        mock_box = MagicMock()
        mock_box.cls = [1]  # bicycle, not person
        mock_box.id = [np.array(2)]
        mock_box.xyxy = [np.array([0, 0, 50, 50])]
        mock_box.conf = [np.array(0.9)]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model.track.return_value = [mock_result]

        detector = YOLODetector("yolov8n.pt")
        detections = detector(MagicMock())

        assert len(detections) == 0

    def test_empty_results(self):
        mock_model = MagicMock()
        _mock_ultralytics.YOLO.return_value = mock_model

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model.track.return_value = [mock_result]

        detector = YOLODetector("yolov8n.pt")
        detections = detector(MagicMock())

        assert detections == []

    def test_skips_detection_without_track_id(self):
        mock_model = MagicMock()
        _mock_ultralytics.YOLO.return_value = mock_model

        mock_box = MagicMock()
        mock_box.cls = [0]
        mock_box.id = None
        mock_box.xyxy = [np.array([0, 0, 50, 50])]
        mock_box.conf = [np.array(0.9)]

        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_model.track.return_value = [mock_result]

        detector = YOLODetector("yolov8n.pt")
        detections = detector(MagicMock())

        assert len(detections) == 0

    def test_persist_tracking_enabled(self):
        mock_model = MagicMock()
        _mock_ultralytics.YOLO.return_value = mock_model
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model.track.return_value = [mock_result]

        detector = YOLODetector("yolov8n.pt")
        detector(MagicMock())

        call_kwargs = mock_model.track.call_args[1]
        assert call_kwargs["persist"] is True
