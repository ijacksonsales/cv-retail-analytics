"""Tests for camera capture (app/camera/capture.py). MagicMock only."""

from unittest.mock import MagicMock, patch, call

from app.camera.capture import CameraCapture


class TestCameraCaptureInit:
    """Verify source parsing."""

    def test_digit_source_converted_to_int(self):
        buffer = MagicMock()
        cam = CameraCapture("0", buffer)
        assert cam._source == 0

    def test_rtsp_source_kept_as_string(self):
        buffer = MagicMock()
        cam = CameraCapture("rtsp://192.168.1.10/stream", buffer)
        assert cam._source == "rtsp://192.168.1.10/stream"


class TestCameraCaptureLifecycle:
    """Verify start/stop lifecycle."""

    @patch("app.camera.capture.cv2.VideoCapture")
    def test_start_creates_daemon_thread(self, mock_vc_cls):
        mock_cap = MagicMock()
        mock_cap.read.return_value = (False, None)  # Stop immediately
        mock_vc_cls.return_value = mock_cap

        buffer = MagicMock()
        cam = CameraCapture("0", buffer)
        cam.start()
        assert cam._thread is not None
        assert cam._thread.daemon is True
        cam.stop()

    @patch("app.camera.capture.cv2.VideoCapture")
    def test_stop_sets_event_and_joins(self, mock_vc_cls):
        mock_cap = MagicMock()
        mock_cap.read.return_value = (False, None)
        mock_vc_cls.return_value = mock_cap

        buffer = MagicMock()
        cam = CameraCapture("0", buffer)
        cam.start()
        cam.stop()
        assert cam._stop_event.is_set()


class TestCameraCaptureFramePush:
    """Verify frames are pushed to buffer."""

    @patch("app.camera.capture.cv2.VideoCapture")
    def test_frames_pushed_to_buffer(self, mock_vc_cls):
        mock_frame = MagicMock()
        mock_cap = MagicMock()
        # Return 3 frames then stop
        mock_cap.read.side_effect = [
            (True, mock_frame),
            (True, mock_frame),
            (True, mock_frame),
            (False, None),
        ]
        mock_vc_cls.return_value = mock_cap

        buffer = MagicMock()
        cam = CameraCapture("0", buffer)
        cam.start()
        cam._thread.join(timeout=2.0)

        assert buffer.put.call_count == 3

    @patch("app.camera.capture.cv2.VideoCapture")
    def test_buffer_full_error_silenced(self, mock_vc_cls):
        from app.camera.buffer import BufferFullError

        mock_cap = MagicMock()
        mock_cap.read.side_effect = [
            (True, MagicMock()),
            (True, MagicMock()),
            (False, None),
        ]
        mock_vc_cls.return_value = mock_cap

        buffer = MagicMock()
        buffer.put.side_effect = BufferFullError("full")

        cam = CameraCapture("0", buffer)
        cam.start()
        cam._thread.join(timeout=2.0)
        # No exception raised — frames dropped silently
        assert buffer.put.call_count == 2
