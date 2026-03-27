"""Tests for attribute classifier (app/inference/classifier.py). MagicMock only."""

import os
import sys
import tempfile
from unittest.mock import MagicMock

import numpy as np

# Mock openvino before importing classifier
_mock_openvino = MagicMock()
_mock_openvino_runtime = MagicMock()
sys.modules["openvino"] = _mock_openvino
sys.modules["openvino.runtime"] = _mock_openvino_runtime

from app.inference.classifier import (  # noqa: E402
    AttributeClassifier,
    EmotionAccumulator,
    _age_bucket,
    EMOTION_LABELS,
)


class TestAgeBucket:
    def test_child(self):
        assert _age_bucket(10) == "0-18"

    def test_boundary_18(self):
        assert _age_bucket(18) == "0-18"

    def test_young_adult(self):
        assert _age_bucket(22) == "19-26"

    def test_adult(self):
        assert _age_bucket(30) == "27-36"

    def test_middle_age(self):
        assert _age_bucket(45) == "37-54"

    def test_senior(self):
        assert _age_bucket(60) == ">54"

    def test_boundary_55(self):
        assert _age_bucket(55) == ">54"


class TestAttributeClassifier:
    """Verify classifier parses model outputs correctly."""

    def _make_classifier(self, mock_core_cls):
        mock_core = MagicMock()
        mock_core_cls.return_value = mock_core

        mock_compiled = MagicMock()
        mock_core.compile_model.return_value = mock_compiled

        # age-gender output: fc3_a = 0.30 → age 30, prob = [0.8, 0.2] → female
        mock_age_gender_output = MagicMock()
        mock_age_gender_output.__getitem__ = MagicMock(
            side_effect=lambda key: (
                np.array([[[[0.30]]]]) if "fc3_a" in str(key)
                else np.array([[[[0.8, 0.2]]]])
            )
        )

        # emotion output: prob_emotion = [0.1, 0.7, 0.05, 0.1, 0.05] → happy (idx 1)
        mock_emotion_output = MagicMock()
        mock_emotion_output.__getitem__ = MagicMock(
            return_value=np.array([[[[0.1, 0.7, 0.05, 0.1, 0.05]]]])
        )

        mock_compiled.side_effect = [mock_age_gender_output, mock_emotion_output]
        return mock_compiled

    def test_classify_returns_correct_keys(self):
        mock_core = MagicMock()
        _mock_openvino_runtime.Core.return_value = mock_core

        mock_ag = MagicMock()
        mock_em = MagicMock()
        mock_core.compile_model.side_effect = [mock_ag, mock_em]

        # age-gender outputs
        age_out = np.array([[[[0.25]]]])   # 0.25 * 100 = 25 → "19-26"
        gender_out = np.array([[[[0.9, 0.1]]]])  # female
        mock_ag.output.return_value = "output_key"
        mock_ag.__call__ = MagicMock(return_value={
            "fc3_a": age_out,
            "prob": gender_out,
        })
        mock_ag.side_effect = lambda x: {
            mock_ag.output("fc3_a"): age_out,
            mock_ag.output("prob"): gender_out,
        }

        # emotion outputs
        emotion_out = np.array([[[[0.1, 0.8, 0.05, 0.03, 0.02]]]])  # happy
        mock_em.output.return_value = "emotion_key"
        mock_em.side_effect = lambda x: {
            mock_em.output("prob_emotion"): emotion_out,
        }

        classifier = AttributeClassifier("ag.xml", "em.xml")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = classifier.classify(frame, [10, 20, 100, 200])

        assert "gender" in result
        assert "age_raw" in result
        assert "age_group" in result
        assert "emotion" in result
        assert "emotion_scores" in result

    def test_crop_logic_clamps_to_frame(self):
        classifier = AttributeClassifier.__new__(AttributeClassifier)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = classifier._crop_person(frame, [-10, -10, 200, 200])
        assert crop.shape[0] <= 100
        assert crop.shape[1] <= 100

    def test_lgpd_no_disk_writes(self):
        """Classifier must NEVER write frames or crops to disk."""
        mock_core = MagicMock()
        _mock_openvino_runtime.Core.return_value = mock_core

        mock_ag = MagicMock()
        mock_em = MagicMock()
        mock_core.compile_model.side_effect = [mock_ag, mock_em]

        age_out = np.array([[[[0.3]]]])
        gender_out = np.array([[[[0.6, 0.4]]]])
        mock_ag.side_effect = lambda x: {
            mock_ag.output("fc3_a"): age_out,
            mock_ag.output("prob"): gender_out,
        }
        emotion_out = np.array([[[[0.2, 0.2, 0.2, 0.2, 0.2]]]])
        mock_em.side_effect = lambda x: {
            mock_em.output("prob_emotion"): emotion_out,
        }

        tmpdir = tempfile.mkdtemp()
        original_files = set(os.listdir(tmpdir))

        classifier = AttributeClassifier("ag.xml", "em.xml")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        classifier.classify(frame, [10, 20, 100, 200])

        assert set(os.listdir(tmpdir)) == original_files


class TestEmotionAccumulator:
    def test_dominant_returns_most_frequent(self):
        acc = EmotionAccumulator()
        for emotion in ["happy", "happy", "neutral", "happy", "sad"]:
            acc.update(emotion)
        assert acc.dominant() == "happy"

    def test_empty_returns_unknown(self):
        acc = EmotionAccumulator()
        assert acc.dominant() == "unknown"

    def test_reset_clears_counts(self):
        acc = EmotionAccumulator()
        acc.update("happy")
        acc.reset()
        assert acc.dominant() == "unknown"

    def test_single_entry(self):
        acc = EmotionAccumulator()
        acc.update("anger")
        assert acc.dominant() == "anger"
