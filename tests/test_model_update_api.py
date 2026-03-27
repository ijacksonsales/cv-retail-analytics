"""Tests for model update API endpoints. MagicMock only."""

from unittest.mock import MagicMock, patch
from io import BytesIO

from fastapi.testclient import TestClient

from app.api.app import create_app
from app.api.routes import _get_session


def _make_client(mock_session=None, orchestrator=None):
    if mock_session is None:
        mock_session = MagicMock()
    session_factory = MagicMock()
    session_factory.return_value = mock_session
    mock_session.close = MagicMock()
    app = create_app(session_factory, orchestrator)
    return TestClient(app)


class TestModelUpdateEndpoint:
    @patch("app.api.routes.Settings")
    def test_rejects_invalid_api_key(self, mock_settings_cls):
        settings = MagicMock()
        settings.cloud_api_key = "real-key"
        settings.model_upload_max_size_mb = 100
        mock_settings_cls.return_value = settings

        client = _make_client()
        resp = client.post(
            "/models/update",
            headers={"X-API-Key": "wrong-key"},
            files={"file": ("model.pt", b"data", "application/octet-stream")},
        )
        assert resp.status_code == 403

    @patch("app.monitoring.model_manager.ModelManager")
    @patch("app.api.routes.Settings")
    def test_accepts_valid_upload(self, mock_settings_cls, mock_mm_cls):
        settings = MagicMock()
        settings.cloud_api_key = "valid-key"
        settings.model_upload_max_size_mb = 100
        settings.model_versions_to_keep = 3
        mock_settings_cls.return_value = settings

        mock_manager = MagicMock()
        mock_manager.save_uploaded_model.return_value = "v_20260323_abc.pt"
        mock_manager.activate_model.return_value = "models/yolov8n.pt"
        mock_mm_cls.return_value = mock_manager

        mock_orchestrator = MagicMock()
        client = _make_client(orchestrator=mock_orchestrator)

        resp = client.post(
            "/models/update",
            headers={"X-API-Key": "valid-key"},
            files={"file": ("model.pt", b"fake-model", "application/octet-stream")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == "v_20260323_abc.pt"
        mock_orchestrator.hot_swap_model.assert_called_once_with("models/yolov8n.pt")

    @patch("app.api.routes.Settings")
    def test_rejects_oversized_file(self, mock_settings_cls):
        settings = MagicMock()
        settings.cloud_api_key = "valid-key"
        settings.model_upload_max_size_mb = 0  # 0MB limit = reject everything
        mock_settings_cls.return_value = settings

        client = _make_client()
        resp = client.post(
            "/models/update",
            headers={"X-API-Key": "valid-key"},
            files={"file": ("model.pt", b"some-data", "application/octet-stream")},
        )
        assert resp.status_code == 413


class TestModelVersionEndpoint:
    @patch("app.monitoring.model_manager.ModelManager")
    def test_returns_version(self, mock_mm_cls):
        mock_manager = MagicMock()
        mock_manager.get_version.return_value = "v_20260323_abc.pt"
        mock_mm_cls.return_value = mock_manager

        client = _make_client()
        resp = client.get("/models/version")
        assert resp.status_code == 200
        assert resp.json()["version"] == "v_20260323_abc.pt"
