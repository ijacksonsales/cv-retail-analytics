"""
TEST 2 — Inference Gating (the "every 5 frames" rule)
=====================================================

Rules under test
----------------
- The pipeline receives raw frames from the camera one at a time.
- The YOLO inference function must be called exactly once every 5 frames.
- Intermediate frames (1-4, 6-9 …) are SKIPPED — inference is NOT triggered.
- The inference function itself is MOCKED; this test only counts call frequency.

Expected interface (to be implemented)
---------------------------------------
    from app.inference.pipeline import InferencePipeline

    pipeline = InferencePipeline(model=<callable>, frame_stride=5)
    pipeline.push_frame(frame) -> None
"""

from unittest.mock import MagicMock

import pytest


def _get_pipeline_class():
    try:
        from app.inference.pipeline import InferencePipeline
        return InferencePipeline
    except ImportError:
        pytest.fail(
            "Could not import app.inference.pipeline.InferencePipeline — implement the class to make this test pass."
        )


@pytest.fixture()
def mock_yolo_model():
    model = MagicMock(name="yolo_model")
    model.return_value = []
    return model


@pytest.fixture()
def pipeline(mock_yolo_model):
    InferencePipeline = _get_pipeline_class()
    return InferencePipeline(model=mock_yolo_model)


# ---------------------------------------------------------------------------
# RED TEST — 10 frames → model called exactly 2 times
# ---------------------------------------------------------------------------
class TestInferenceCalledEveryFiveFrames:

    def test_10_frames_triggers_exactly_2_inferences(
        self, pipeline, mock_yolo_model, fake_frame
    ):
        for _ in range(10):
            pipeline.push_frame(fake_frame)

        assert mock_yolo_model.call_count == 2, (
            f"Expected YOLO to be called 2 times for 10 frames (stride=5), "
            f"but it was called {mock_yolo_model.call_count} time(s)."
        )

    def test_5_frames_triggers_exactly_1_inference(
        self, pipeline, mock_yolo_model, fake_frame
    ):
        for _ in range(5):
            pipeline.push_frame(fake_frame)

        assert mock_yolo_model.call_count == 1, (
            f"Expected YOLO to be called 1 time for 5 frames (stride=5), "
            f"got {mock_yolo_model.call_count}."
        )

    def test_4_frames_triggers_zero_inferences(
        self, pipeline, mock_yolo_model, fake_frame
    ):
        for _ in range(4):
            pipeline.push_frame(fake_frame)

        assert mock_yolo_model.call_count == 0, (
            f"Expected YOLO to be called 0 times for 4 frames (stride=5), "
            f"got {mock_yolo_model.call_count}."
        )

    def test_inference_fires_on_frame_5_not_before(
        self, pipeline, mock_yolo_model, fake_frame
    ):
        """Frame-by-frame check: inference must fire exactly on push #5, #10."""
        call_counts = []

        for _ in range(10):
            pipeline.push_frame(fake_frame)
            call_counts.append(mock_yolo_model.call_count)

        expected = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2]

        assert call_counts == expected, (
            f"Cumulative call counts per frame mismatch.\n"
            f"  Expected : {expected}\n"
            f"  Got      : {call_counts}"
        )


# ---------------------------------------------------------------------------
# Configurable stride
# ---------------------------------------------------------------------------
class TestConfigurableStride:

    @pytest.mark.parametrize(
        "stride, total_frames, expected_calls",
        [
            (5, 10, 2),
            (5, 15, 3),
            (5,  7, 1),
            (5,  4, 0),
            (1,  5, 5),
            (10, 10, 1),
        ],
    )
    def test_stride_parametrized(
        self, stride, total_frames, expected_calls, fake_frame
    ):
        InferencePipeline = _get_pipeline_class()
        model = MagicMock(return_value=[])

        p = InferencePipeline(model=model, frame_stride=stride)
        for _ in range(total_frames):
            p.push_frame(fake_frame)

        assert model.call_count == expected_calls, (
            f"stride={stride}, frames={total_frames} → "
            f"expected {expected_calls} calls, got {model.call_count}."
        )


# ---------------------------------------------------------------------------
# Only the Nth frame is passed to the model, not intermediate ones
# ---------------------------------------------------------------------------
class TestSkippedFramesAreNeverSentToModel:

    def test_model_receives_only_the_nth_frame(self, fake_frame):
        InferencePipeline = _get_pipeline_class()
        model = MagicMock(return_value=[])

        frames = [MagicMock(name=f"frame_{i}") for i in range(10)]
        p = InferencePipeline(model=model)

        for f in frames:
            p.push_frame(f)

        called_with = [c.args[0] for c in model.call_args_list]

        assert frames[4] in called_with, "Model was not called with the 5th frame (index 4)."
        assert frames[9] in called_with, "Model was not called with the 10th frame (index 9)."
        assert len(called_with) == 2, (
            f"Model should have been called with exactly 2 frames, got {len(called_with)}."
        )
