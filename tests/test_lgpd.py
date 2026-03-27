"""
TEST 3 — LGPD / Data Security
==============================

Brazilian LGPD compliance rule:
    "The system NEVER stores the original frame — only event logs."

Rules under test
----------------
1. build_event_payload() must return a plain dict.
2. That dict must NOT contain any numpy.ndarray.
3. That dict must NOT contain any string ending in .jpg/.jpeg/.png/.bmp/.webp.
4. No image file must be written to disk as a side-effect.
5. The dict must be JSON-serialisable.

Expected interface (to be implemented)
---------------------------------------
    from app.inference.pipeline import InferencePipeline

    pipeline = InferencePipeline(model=<mocked>)
    payload: dict = pipeline.build_event_payload(detection, frame)
"""

import re
from unittest.mock import MagicMock

import numpy as np
import pytest

IMAGE_EXTENSIONS = re.compile(r"\.(jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)

_DETECTION = {
    "track_id": "obj-001",
    "bbox": [50, 60, 150, 200],
    "confidence": 0.87,
    "gender": "female",
    "age": 32,
    "emotion": "neutral",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _has_ndarray(obj, visited=None):
    if visited is None:
        visited = set()
    obj_id = id(obj)
    if obj_id in visited:
        return False
    visited.add(obj_id)
    if isinstance(obj, np.ndarray):
        return True
    if isinstance(obj, dict):
        return any(_has_ndarray(v, visited) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_ndarray(item, visited) for item in obj)
    return False


def _has_image_path(obj):
    if isinstance(obj, str) and IMAGE_EXTENSIONS.search(obj):
        return True
    if isinstance(obj, dict):
        return any(_has_image_path(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_image_path(item) for item in obj)
    return False


def _get_pipeline_class():
    try:
        from app.inference.pipeline import InferencePipeline
        return InferencePipeline
    except ImportError:
        pytest.fail(
            "Could not import app.inference.pipeline.InferencePipeline — implement the class to make this test pass."
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def real_frame():
    """Real numpy frame to simulate camera output."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture()
def pipeline():
    InferencePipeline = _get_pipeline_class()
    model = MagicMock(name="yolo_model", return_value=[_DETECTION])
    return InferencePipeline(model=model)


# ---------------------------------------------------------------------------
# RED TESTS
# ---------------------------------------------------------------------------
class TestPayloadIsCleanDict:

    def test_payload_is_a_dict(self, pipeline, real_frame):
        payload = pipeline.build_event_payload(_DETECTION, real_frame)

        assert isinstance(payload, dict), (
            f"build_event_payload() must return a dict, got {type(payload).__name__}."
        )

    def test_payload_contains_no_numpy_array(self, pipeline, real_frame):
        payload = pipeline.build_event_payload(_DETECTION, real_frame)

        assert not _has_ndarray(payload), (
            "LGPD VIOLATION: The event payload contains a numpy.ndarray. "
            "Raw image data must never reach the database layer."
        )

    def test_payload_contains_no_image_file_path(self, pipeline, real_frame):
        payload = pipeline.build_event_payload(_DETECTION, real_frame)

        assert not _has_image_path(payload), (
            "LGPD VIOLATION: The payload contains a string that looks like an image "
            "file path (.jpg/.png/…). Image paths must never reach the database layer."
        )

    def test_payload_is_json_serialisable(self, pipeline, real_frame):
        import json

        payload = pipeline.build_event_payload(_DETECTION, real_frame)

        try:
            json.dumps(payload)
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"build_event_payload() returned a non-JSON-serialisable dict. "
                f"This likely means it contains a non-primitive type (e.g. ndarray). "
                f"Error: {exc}"
            )


class TestNoImageWrittenToDisk:

    def test_no_image_file_created_on_disk(
        self, pipeline, real_frame, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)

        pipeline.build_event_payload(_DETECTION, real_frame)

        image_files = list(tmp_path.rglob("*.[jpJP][pnPN]*"))
        assert len(image_files) == 0, (
            f"LGPD VIOLATION: {len(image_files)} image file(s) were written to disk: "
            f"{image_files}"
        )


class TestPayloadContainsOnlyAllowedFields:

    FORBIDDEN_FIELD_NAMES = {"frame", "image", "img", "raw_frame", "snapshot"}

    def test_payload_has_no_forbidden_field_names(self, pipeline, real_frame):
        payload = pipeline.build_event_payload(_DETECTION, real_frame)

        present_forbidden = self.FORBIDDEN_FIELD_NAMES & payload.keys()
        assert not present_forbidden, (
            f"LGPD VIOLATION: The payload contains forbidden field(s): "
            f"{present_forbidden}. These suggest raw image data may be stored."
        )
