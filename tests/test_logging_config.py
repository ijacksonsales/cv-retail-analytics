"""Tests for structured JSON logging (app/logging_config.py). MagicMock only."""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest

from app.logging_config import JsonFormatter, setup_logging


@pytest.fixture(autouse=True)
def _clean_cvr_logger():
    """Save and restore cvr logger handlers around each test."""
    logger = logging.getLogger("cvr")
    original_handlers = logger.handlers[:]
    original_level = logger.level
    yield
    logger.handlers = original_handlers
    logger.level = original_level


class TestJsonFormatter:
    def test_format_produces_valid_json(self):
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="cvr.test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="hello world",
            args=(),
            exc_info=None,
        )
        result = formatter.format(record)
        parsed = json.loads(result)
        assert parsed["level"] == "INFO"
        assert parsed["component"] == "cvr.test"
        assert parsed["message"] == "hello world"
        assert "timestamp" in parsed

    def test_format_includes_exception(self):
        formatter = JsonFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys
            exc_info = sys.exc_info()
        record = logging.LogRecord(
            name="cvr.test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=1,
            msg="error happened",
            args=(),
            exc_info=exc_info,
        )
        result = formatter.format(record)
        parsed = json.loads(result)
        assert "exception" in parsed
        assert "boom" in parsed["exception"]

    def test_format_includes_extra_fields(self):
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="cvr.test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="detection",
            args=(),
            exc_info=None,
        )
        record.event_id = "abc-123"
        record.fps = 15.2
        result = formatter.format(record)
        parsed = json.loads(result)
        assert parsed["event_id"] == "abc-123"
        assert parsed["fps"] == 15.2


class TestSetupLogging:
    @patch("app.logging_config.RotatingFileHandler")
    @patch("app.logging_config.os.makedirs")
    def test_attaches_handlers(self, mock_makedirs, mock_rfh):
        settings = MagicMock()
        settings.log_level = "DEBUG"
        settings.log_dir = "logs"
        settings.log_max_bytes = 1024
        settings.log_backup_count = 2

        mock_rfh.return_value = MagicMock()

        setup_logging(settings)

        logger = logging.getLogger("cvr")
        assert logger.level == logging.DEBUG
        # Should have console + file handlers
        handler_types = [type(h).__name__ for h in logger.handlers]
        assert "StreamHandler" in handler_types

        mock_makedirs.assert_called_once_with("logs", exist_ok=True)
        mock_rfh.assert_called_once()

    @patch("app.logging_config.RotatingFileHandler")
    @patch("app.logging_config.os.makedirs")
    def test_clears_previous_handlers(self, mock_makedirs, mock_rfh):
        mock_rfh.return_value = MagicMock()
        settings = MagicMock()
        settings.log_level = "INFO"
        settings.log_dir = "logs"
        settings.log_max_bytes = 1024
        settings.log_backup_count = 2

        # Call twice — should not accumulate handlers
        setup_logging(settings)
        setup_logging(settings)

        logger = logging.getLogger("cvr")
        assert len(logger.handlers) == 2  # console + file
