import logging
import threading

import cv2

from app.camera.buffer import FrameBuffer, BufferFullError

_log = logging.getLogger("cvr.camera")


class CameraCapture:
    """
    Daemon thread wrapping cv2.VideoCapture.
    Pushes frames into a FrameBuffer. Catches BufferFullError silently.
    """

    def __init__(self, source: str, buffer: FrameBuffer, fps: int = 30):
        self._source = int(source) if source.isdigit() else source
        self._buffer = buffer
        self._fps = fps
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        _log.info("Camera capture started, source=%s", self._source)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        _log.info("Camera capture stopped")

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def _capture_loop(self) -> None:
        cap = cv2.VideoCapture(self._source)
        _log.info("VideoCapture opened, source=%s", self._source)
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    _log.warning("Camera read failed, exiting capture loop")
                    break
                try:
                    self._buffer.put(frame)
                except BufferFullError:
                    _log.debug("Frame dropped — buffer full")
        finally:
            cap.release()
            _log.info("VideoCapture released")
