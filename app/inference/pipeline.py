from typing import Any, Callable, List


class InferencePipeline:
    """
    Receives raw camera frames one at a time and gates inference:
    the model is called exactly once every `frame_stride` frames.

    build_event_payload() strips all raw image data from the detection
    before it reaches the database layer (LGPD compliance).
    """

    def __init__(self, model: Callable, frame_stride: int = 5):
        self._model = model
        self._stride = frame_stride
        self._frame_count = 0

    def push_frame(self, frame: Any) -> List[dict]:
        self._frame_count += 1
        if self._frame_count % self._stride == 0:
            return self._model(frame)
        return []

    def build_event_payload(self, detection: dict, frame: Any) -> dict:
        """
        Return only anonymised, JSON-serialisable metadata.
        The `frame` argument is accepted so callers can pass it without
        modification, but it is deliberately NEVER included in the output.
        """
        return {
            "track_id":   detection.get("track_id"),
            "bbox":       detection.get("bbox"),       # list[int] — safe
            "confidence": detection.get("confidence"),
            "gender":     detection.get("gender"),
            "age":        detection.get("age"),
            "emotion":    detection.get("emotion"),
        }
