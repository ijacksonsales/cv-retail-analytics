"""Tests for centralized settings (app/config.py)."""

from unittest.mock import patch, MagicMock

from app.config import Settings


class TestSettingsDefaults:
    """Verify default values tuned for N100 MiniPC (isolated from .env file)."""

    def _s(self):
        # Pass _env_file=None so the local .env doesn't override defaults
        return Settings(_env_file=None)

    def test_default_frame_stride(self):
        assert self._s().frame_stride == 5

    def test_default_buffer_max_size(self):
        assert self._s().buffer_max_size == 30

    def test_default_openvino_device(self):
        assert self._s().openvino_device == "CPU"

    def test_default_camera_url(self):
        assert self._s().camera_url == "0"

    def test_default_confidence_threshold(self):
        assert self._s().confidence_threshold == 0.5

    def test_default_sync_interval(self):
        assert self._s().sync_interval_seconds == 30


class TestSettingsEnvPrefix:
    """Verify CVR_ prefix is applied."""

    @patch.dict("os.environ", {"CVR_FRAME_STRIDE": "10"})
    def test_env_override_frame_stride(self):
        s = Settings()
        assert s.frame_stride == 10

    @patch.dict("os.environ", {"CVR_BUFFER_MAX_SIZE": "50"})
    def test_env_override_buffer_size(self):
        s = Settings()
        assert s.buffer_max_size == 50

    @patch.dict("os.environ", {"CVR_DATABASE_URL": "sqlite:///custom.db"})
    def test_env_override_database_url(self):
        s = Settings()
        assert s.database_url == "sqlite:///custom.db"


class TestSettingsKwargsOverride:
    """Verify constructor kwargs override defaults."""

    def test_kwargs_override(self):
        s = Settings(frame_stride=3, buffer_max_size=100)
        assert s.frame_stride == 3
        assert s.buffer_max_size == 100
