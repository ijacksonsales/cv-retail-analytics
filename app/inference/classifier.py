from collections import Counter
from typing import Any, Dict, List

import cv2
import numpy as np
from openvino import Core

# Age bucket boundaries → label
_AGE_BUCKETS = [
    (0, 18,  "0-18"),
    (19, 26, "19-26"),
    (27, 36, "27-36"),
    (37, 54, "37-54"),
    (55, 999, ">54"),
]

EMOTION_LABELS = ["neutral", "happy", "sad", "surprise", "anger"]
GENDER_LABELS = ["female", "male"]


def _age_bucket(age: int) -> str:
    for lo, hi, label in _AGE_BUCKETS:
        if lo <= age <= hi:
            return label
    return ">54"


class AttributeClassifier:
    """
    Classifies person attributes using Intel Open Model Zoo IR models:

    - age-gender-recognition-retail-0013
        Input : data  [1, 3, 62, 62]
        Output: fc3_a [1, 1, 1, 1]  — age / 100
                prob  [1, 2, 1, 1]  — gender softmax [female, male]

    - emotions-recognition-retail-0003
        Input : data        [1, 3, 64, 64]
        Output: prob_emotion [1, 5, 1, 1] — softmax [neutral, happy, sad, surprise, anger]

    Frame/crop is NEVER stored to disk (LGPD compliance).
    """

    def __init__(
        self,
        age_gender_model_path: str,
        emotion_model_path: str,
        device: str = "CPU",
    ):
        core = Core()
        self._age_gender_model = core.compile_model(
            core.read_model(age_gender_model_path), device
        )
        self._emotion_model = core.compile_model(
            core.read_model(emotion_model_path), device
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _crop_person(self, frame: Any, bbox: List) -> Any:
        """Crop the person region from frame. Never stored to disk."""
        x1, y1, x2, y2 = [int(c) for c in bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _preprocess(crop: Any, target_h: int, target_w: int) -> np.ndarray:
        """Resize crop and convert HWC BGR → NCHW float32."""
        resized = cv2.resize(crop, (target_w, target_h))
        return np.expand_dims(resized.transpose(2, 0, 1), axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, frame: Any, bbox: List) -> Dict[str, Any]:
        """
        Run age-gender and emotion inference on a single frame crop.

        Returns:
            gender        : "female" | "male"
            age_raw       : estimated age as int
            age_group     : one of "0-18", "19-26", "27-36", "37-54", ">54"
            emotion       : dominant emotion label for this frame
            emotion_scores: dict mapping each label to its softmax probability
        """
        crop = self._crop_person(frame, bbox)

        # --- Age + Gender (same model) ---
        blob = self._preprocess(crop, 62, 62)
        result = self._age_gender_model({0: blob})

        # Access outputs by name
        age_raw = int(result[self._age_gender_model.output("fc3_a")].flatten()[0] * 100)
        gender_probs = result[self._age_gender_model.output("prob")].flatten()
        gender = GENDER_LABELS[int(np.argmax(gender_probs))]

        # --- Emotion ---
        blob = self._preprocess(crop, 64, 64)
        result = self._emotion_model({0: blob})
        emotion_probs = result[self._emotion_model.output("prob_emotion")].flatten()
        emotion = EMOTION_LABELS[int(np.argmax(emotion_probs))]
        emotion_scores = {label: float(emotion_probs[i]) for i, label in enumerate(EMOTION_LABELS)}

        return {
            "gender": gender,
            "age_raw": age_raw,
            "age_group": _age_bucket(age_raw),
            "emotion": emotion,
            "emotion_scores": emotion_scores,
        }


class EmotionAccumulator:
    """
    Tracks the dominant emotion for a person across multiple frames
    during their visit in the ROI.

    Usage:
        acc = EmotionAccumulator()
        for frame in visit:
            result = classifier.classify(frame, bbox)
            acc.update(result["emotion"])
        dominant = acc.dominant()   # most frequently observed emotion
    """

    def __init__(self):
        self._counter: Counter = Counter()

    def update(self, emotion: str) -> None:
        self._counter[emotion] += 1

    def dominant(self) -> str:
        if not self._counter:
            return "unknown"
        return self._counter.most_common(1)[0][0]

    def reset(self) -> None:
        self._counter.clear()
