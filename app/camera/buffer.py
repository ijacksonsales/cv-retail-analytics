import queue
from typing import Any


class BufferFullError(Exception):
    """Raised by FrameBuffer.put() when on_full='raise' and the buffer is at capacity."""


class FrameBuffer:
    """
    Thread-safe, bounded frame buffer between the camera capture thread
    and the inference consumer thread.

    Parameters
    ----------
    max_size : int
        Maximum number of frames held at any time.
    on_full : str
        Strategy when the buffer is full:
        - 'raise'       → raise BufferFullError  (fail-fast, default)
        - 'drop_oldest' → silently discard the oldest frame to make room
    """

    def __init__(self, max_size: int, on_full: str = "raise"):
        if on_full not in ("raise", "drop_oldest"):
            raise ValueError(f"on_full must be 'raise' or 'drop_oldest', got {on_full!r}")
        self._max_size = max_size
        self._on_full = on_full
        # queue.Queue with maxsize enforces the cap and is fully thread-safe
        self._queue: queue.Queue = queue.Queue(maxsize=max_size)

    def put(self, frame: Any) -> None:
        if self._on_full == "raise":
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                raise BufferFullError(
                    f"FrameBuffer is full (max_size={self._max_size}). "
                    "Inference is too slow for the current camera FPS."
                )
        else:  # drop_oldest
            if self._queue.full():
                try:
                    self._queue.get_nowait()  # evict oldest frame
                except queue.Empty:
                    pass
            self._queue.put_nowait(frame)

    def get(self, timeout: float = None) -> Any:
        """
        Remove and return the oldest frame.
        Blocks until a frame is available or `timeout` seconds elapse.
        Raises queue.Empty if the timeout is exceeded.
        """
        if timeout is not None:
            return self._queue.get(timeout=timeout)
        return self._queue.get()

    def size(self) -> int:
        return self._queue.qsize()

    def is_full(self) -> bool:
        return self._queue.full()

    def is_empty(self) -> bool:
        return self._queue.empty()
