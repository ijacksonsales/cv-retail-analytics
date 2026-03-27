from typing import Any, List

from ultralytics import YOLO

COCO_PERSON_CLASS = 0

# OpenVINO uses uppercase device names (CPU, GPU, AUTO, NPU).
# PyTorch/YOLO uses lowercase (cpu) or GPU index (0).
_OPENVINO_TO_TORCH_DEVICE = {
    "CPU": "cpu",
    "AUTO": "cpu",   # fallback — no CUDA on N100
    "GPU": "0",
    "NPU": "cpu",    # YOLO doesn't support NPU natively
}


def _yolo_device(openvino_device: str) -> str:
    return _OPENVINO_TO_TORCH_DEVICE.get(openvino_device.upper(), "cpu")


class YOLODetector:
    """
    YOLO person detector with BoT-SORT tracking.
    __call__ signature makes it pluggable as InferencePipeline(model=detector).
    """

    def __init__(self, model_path: str, device: str = "CPU", confidence_threshold: float = 0.5):
        self._model = YOLO(model_path)
        self._device = _yolo_device(device)
        self._conf = confidence_threshold

    def __call__(self, frame: Any) -> List[dict]:
        results = self._model.track(
            frame,
            persist=True,
            device=self._device,
            conf=self._conf,
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id != COCO_PERSON_CLASS:
                    continue
                track_id = int(box.id[0]) if box.id is not None else None
                if track_id is None:
                    continue
                detections.append({
                    "track_id": str(track_id),
                    "bbox": box.xyxy[0].tolist(),
                    "confidence": float(box.conf[0]),
                })

        return detections
