"""Tests for cloud upload client (app/workers/cloud_client.py). MagicMock only."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import httpx

from app.workers.cloud_client import create_upload_fn, _to_dict


class TestToDict:
    def test_dict_input(self):
        data = {"track_id": "t1", "confidence": 0.9, "unknown_field": "x"}
        result = _to_dict(data)
        assert result["track_id"] == "t1"
        assert result["confidence"] == 0.9
        assert "unknown_field" not in result

    def test_object_input(self):
        obj = MagicMock()
        obj.track_id = "t2"
        obj.pending_sync = False
        result = _to_dict(obj)
        assert result["track_id"] == "t2"
        assert result["pending_sync"] is False


class TestNoopWhenUnconfigured:
    def test_empty_endpoint_raises_on_call(self):
        upload = create_upload_fn("", "")
        try:
            upload({"track_id": "t1"})
            assert False, "Expected RuntimeError"
        except RuntimeError:
            pass

    def test_missing_key_raises_on_call(self):
        upload = create_upload_fn("https://example.com", "")
        try:
            upload({"track_id": "t1"})
            assert False, "Expected RuntimeError"
        except RuntimeError:
            pass


class TestCreateUploadFn:
    @patch("app.workers.cloud_client.httpx.Client")
    def test_upload_sends_postgrest_headers(self, mock_client_cls):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        upload = create_upload_fn("https://api.example.com/rest/v1/tracking_events", "anon-key")
        upload({"track_id": "t1", "confidence": 0.8})

        headers = mock_client.post.call_args[1]["headers"]
        assert headers["apikey"] == "anon-key"
        assert headers["Authorization"] == "Bearer anon-key"
        assert "merge-duplicates" in headers["Prefer"]

    @patch("app.workers.cloud_client.httpx.Client")
    def test_pending_sync_excluded_from_payload(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.post.return_value = MagicMock()
        mock_client_cls.return_value = mock_client

        upload = create_upload_fn("https://api.example.com/rest/v1/tracking_events", "key")
        upload({"track_id": "t1", "pending_sync": True, "confidence": 0.9})

        payload = mock_client.post.call_args[1]["json"]
        assert "pending_sync" not in payload

    @patch("app.workers.cloud_client.httpx.Client")
    def test_upload_object_input(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.post.return_value = MagicMock()
        mock_client_cls.return_value = mock_client

        upload = create_upload_fn("https://api.example.com/rest/v1/tracking_events", "key")
        obj = MagicMock()
        obj.track_id = "t3"
        obj.pending_sync = True
        upload(obj)

        mock_client.post.assert_called_once()

    @patch("app.workers.cloud_client.httpx.Client")
    def test_http_error_propagates(self, mock_client_cls):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500", request=MagicMock(), response=MagicMock()
        )
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        upload = create_upload_fn("https://api.example.com/rest/v1/tracking_events", "key")
        try:
            upload({"track_id": "t1"})
            assert False, "Expected HTTPStatusError"
        except httpx.HTTPStatusError:
            pass

    @patch("app.workers.cloud_client.httpx.Client")
    def test_datetime_serialized_to_iso(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.post.return_value = MagicMock()
        mock_client_cls.return_value = mock_client

        upload = create_upload_fn("https://api.example.com/rest/v1/tracking_events", "key")
        dt = datetime(2026, 1, 1, 12, 0)
        upload({"track_id": "t1", "entry_time": dt})

        payload = mock_client.post.call_args[1]["json"]
        assert payload["entry_time"] == "2026-01-01T12:00:00"
