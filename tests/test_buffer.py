"""
TEST 5 — Frame Buffer (overflow protection)
============================================

Context
-------
- Camera produces frames at 30 FPS  → 1 frame every ~33 ms.
- Inference runs every 5 frames     → 1 inference cycle every ~166 ms.
- If inference takes LONGER than 166 ms (e.g. 500 ms on an under-loaded N100),
  the producer (camera thread) keeps pushing while the consumer (inference thread)
  falls behind — the buffer grows without bound until the process is killed (OOM).

Rules under test
----------------
1. FrameBuffer must have a configurable max_size.
2. When the buffer is FULL and a new frame arrives, it must NOT silently
   allocate more memory. It must either:
     (a) raise  BufferFullError  (fail-fast), OR
     (b) drop the oldest frame to make room (ring-buffer / LRU behaviour).
   The test verifies the capacity is always  ≤ max_size  — never exceeded.
3. A simulated slow-consumer scenario (producer faster than consumer)
   must not cause the buffer to exceed its declared max_size.
4. The buffer must expose a  size()  method so the caller can monitor load.

Expected interface (to be implemented)
---------------------------------------
    from app.camera.buffer import FrameBuffer, BufferFullError

    buf = FrameBuffer(max_size=10)
    buf.put(frame)     → None   (may raise BufferFullError OR drop oldest)
    buf.get()          → frame  (blocking, raises queue.Empty if timeout exceeded)
    buf.size()         → int    (current number of frames waiting)
    buf.is_full()      → bool
    buf.is_empty()     → bool
"""

import threading
import time
from unittest.mock import MagicMock

import pytest

MAX_SIZE = 10
CAMERA_FPS = 30
INFERENCE_STRIDE = 5
# Max time budget per inference cycle at 30 FPS, stride=5
INFERENCE_BUDGET_SECONDS = (1 / CAMERA_FPS) * INFERENCE_STRIDE  # ≈ 0.166 s


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def buffer():
    from app.camera.buffer import FrameBuffer

    return FrameBuffer(max_size=MAX_SIZE)


def _make_frame(index: int = 0):
    """Lightweight stand-in for a real numpy frame."""
    frame = MagicMock(name=f"frame_{index}")
    frame.shape = (480, 640, 3)
    return frame


# ---------------------------------------------------------------------------
# Basic contract
# ---------------------------------------------------------------------------
class TestBasicBufferContract:
    """Sanity checks for the FrameBuffer interface."""

    def test_empty_buffer_has_size_zero(self, buffer):
        assert buffer.size() == 0

    def test_is_empty_returns_true_when_buffer_is_empty(self, buffer):
        assert buffer.is_empty() is True

    def test_size_increases_on_put(self, buffer):
        buffer.put(_make_frame(0))
        assert buffer.size() == 1

    def test_size_decreases_on_get(self, buffer):
        buffer.put(_make_frame(0))
        buffer.get()
        assert buffer.size() == 0

    def test_get_returns_frame_in_fifo_order(self, buffer):
        f0 = _make_frame(0)
        f1 = _make_frame(1)
        buffer.put(f0)
        buffer.put(f1)

        assert buffer.get() is f0, "Buffer must be FIFO — oldest frame first."
        assert buffer.get() is f1


# ---------------------------------------------------------------------------
# Capacity is never exceeded
# ---------------------------------------------------------------------------
class TestBufferCapacityIsNeverExceeded:
    """
    GIVEN  a buffer with max_size=10
    WHEN   50 frames are pushed (5× capacity)
    THEN   buffer.size() must never exceed 10 — either via exception or frame dropping.
    """

    def test_buffer_size_never_exceeds_max_size(self, buffer):
        from app.camera.buffer import FrameBuffer, BufferFullError

        for i in range(MAX_SIZE * 5):
            try:
                buffer.put(_make_frame(i))
            except BufferFullError:
                pass  # Fail-fast mode: exception is the valid contract

            assert buffer.size() <= MAX_SIZE, (
                f"Buffer exceeded max_size ({MAX_SIZE}) at frame #{i}. "
                f"Current size: {buffer.size()}. "
                "FrameBuffer must cap itself — not grow unboundedly."
            )

    def test_is_full_returns_true_at_max_capacity(self, buffer):
        for i in range(MAX_SIZE):
            buffer.put(_make_frame(i))

        assert buffer.is_full() is True, (
            f"is_full() should return True when buffer holds {MAX_SIZE} frames."
        )

    def test_is_full_returns_false_below_max_capacity(self, buffer):
        for i in range(MAX_SIZE - 1):
            buffer.put(_make_frame(i))

        assert buffer.is_full() is False


# ---------------------------------------------------------------------------
# Fail-fast mode — BufferFullError is raised when full
# ---------------------------------------------------------------------------
class TestBufferFullError:
    """
    When the buffer implements the fail-fast strategy, pushing onto a full
    buffer must raise BufferFullError (not a generic exception, not silent).
    """

    def test_buffer_full_error_raised_when_full(self):
        from app.camera.buffer import FrameBuffer, BufferFullError

        buf = FrameBuffer(max_size=3, on_full="raise")
        buf.put(_make_frame(0))
        buf.put(_make_frame(1))
        buf.put(_make_frame(2))

        with pytest.raises(BufferFullError):
            buf.put(_make_frame(3))

    def test_buffer_full_error_is_not_raised_while_not_full(self):
        from app.camera.buffer import FrameBuffer, BufferFullError

        buf = FrameBuffer(max_size=3, on_full="raise")

        try:
            buf.put(_make_frame(0))
            buf.put(_make_frame(1))
        except BufferFullError:
            pytest.fail(
                "BufferFullError raised before the buffer was actually full."
            )


# ---------------------------------------------------------------------------
# Drop-oldest (ring-buffer) mode
# ---------------------------------------------------------------------------
class TestDropOldestModeKeepsBufferBounded:
    """
    When the buffer implements the drop-oldest strategy, the buffer always
    holds at most max_size frames — the oldest frame is discarded silently.
    """

    def test_oldest_frame_is_dropped_when_full(self):
        from app.camera.buffer import FrameBuffer

        buf = FrameBuffer(max_size=3, on_full="drop_oldest")
        f0 = _make_frame(0)
        f1 = _make_frame(1)
        f2 = _make_frame(2)
        f3 = _make_frame(3)  # should evict f0

        buf.put(f0)
        buf.put(f1)
        buf.put(f2)
        buf.put(f3)  # f0 must be dropped

        assert buf.size() == 3
        assert buf.get() is f1, (
            "After dropping the oldest frame (f0), the next frame should be f1."
        )


# ---------------------------------------------------------------------------
# Slow-consumer simulation — the core "buffer explosion" scenario
# ---------------------------------------------------------------------------
class TestSlowConsumerDoesNotCauseUnboundedGrowth:
    """
    GIVEN  a camera producing at 30 FPS (producer thread)
    AND    an inference consumer that takes longer than the 5-frame budget
    WHEN   both run concurrently for a short burst
    THEN   the buffer must stay ≤ max_size at all times.

    This is the regression test for the "buffer explosion" described in the
    architecture document: if inference is slower than camera capture,
    the queue must not grow forever.
    """

    def test_buffer_does_not_explode_with_slow_consumer(self):
        from app.camera.buffer import FrameBuffer, BufferFullError

        buf = FrameBuffer(max_size=MAX_SIZE)
        max_observed_size = 0
        stop_event = threading.Event()
        errors = []

        def fast_producer():
            """Simulates the camera thread at 30 FPS for 0.5 seconds."""
            interval = 1 / CAMERA_FPS
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                try:
                    buf.put(_make_frame())
                except BufferFullError:
                    pass  # valid behaviour: fail-fast is acceptable
                time.sleep(interval)
            stop_event.set()

        def slow_consumer():
            """
            Simulates inference that takes 3× the allowed budget.
            Expected budget per cycle: ~166 ms; this consumer takes ~500 ms.
            """
            slow_inference_time = INFERENCE_BUDGET_SECONDS * 3  # ≈ 0.5 s
            nonlocal max_observed_size

            while not stop_event.is_set():
                try:
                    buf.get(timeout=0.1)
                except Exception:
                    pass
                time.sleep(slow_inference_time)
                current = buf.size()
                if current > max_observed_size:
                    max_observed_size = current

        producer_thread = threading.Thread(target=fast_producer, daemon=True)
        consumer_thread = threading.Thread(target=slow_consumer, daemon=True)

        consumer_thread.start()
        producer_thread.start()

        producer_thread.join(timeout=2.0)
        consumer_thread.join(timeout=2.0)

        assert max_observed_size <= MAX_SIZE, (
            f"Buffer exceeded max_size={MAX_SIZE} during slow-consumer simulation. "
            f"Peak observed size: {max_observed_size}. "
            "The FrameBuffer must cap its internal queue — "
            "unbounded growth risks OOM on the N100 MiniPC."
        )

    def test_buffer_size_reported_correctly_under_concurrent_access(self):
        """size() must be thread-safe — no torn reads under concurrent put/get."""
        from app.camera.buffer import FrameBuffer, BufferFullError

        buf = FrameBuffer(max_size=MAX_SIZE)
        size_violations = []

        def producer():
            for i in range(100):
                try:
                    buf.put(_make_frame(i))
                except BufferFullError:
                    pass
                if buf.size() > MAX_SIZE:
                    size_violations.append(buf.size())
                time.sleep(0.001)

        def consumer():
            for _ in range(100):
                try:
                    buf.get(timeout=0.01)
                except Exception:
                    pass
                time.sleep(0.003)

        threads = [
            threading.Thread(target=producer, daemon=True),
            threading.Thread(target=consumer, daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert not size_violations, (
            f"Buffer.size() exceeded max_size ({MAX_SIZE}) during concurrent access. "
            f"Violations (sizes observed): {size_violations}. "
            "size() and put() must be protected by a lock."
        )
