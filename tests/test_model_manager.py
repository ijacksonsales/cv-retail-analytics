"""Tests for model manager (app/monitoring/model_manager.py). MagicMock only."""

import os
from unittest.mock import MagicMock, patch, mock_open, call

from app.monitoring.model_manager import ModelManager


class TestSaveUploadedModel:
    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("builtins.open", new_callable=mock_open)
    def test_save_returns_version_name(self, mock_file, mock_makedirs):
        manager = ModelManager(models_dir="models", max_versions=3)
        version = manager.save_uploaded_model("yolov8n.pt", b"fake-model-bytes")

        assert version.startswith("v_")
        assert version.endswith(".pt")
        mock_file.assert_called_once()

    @patch("app.monitoring.model_manager.os.makedirs")
    def test_rejects_unsupported_extension(self, mock_makedirs):
        manager = ModelManager()
        try:
            manager.save_uploaded_model("model.txt", b"data")
            assert False, "Should have raised ValueError"
        except ValueError as e:
            assert "Unsupported extension" in str(e)

    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("builtins.open", new_callable=mock_open)
    def test_accepts_xml_extension(self, mock_file, mock_makedirs):
        manager = ModelManager()
        version = manager.save_uploaded_model("model.xml", b"data")
        assert version.endswith(".xml")

    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("builtins.open", new_callable=mock_open)
    def test_accepts_bin_extension(self, mock_file, mock_makedirs):
        manager = ModelManager()
        version = manager.save_uploaded_model("weights.bin", b"data")
        assert version.endswith(".bin")


class TestActivateModel:
    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("app.monitoring.model_manager.shutil.copy2")
    @patch("app.monitoring.model_manager.os.path.exists", return_value=True)
    def test_activate_backs_up_and_copies(self, mock_exists, mock_copy2, mock_makedirs):
        manager = ModelManager(models_dir="models")
        path = manager.activate_model("v_20260323_abc12345.pt", "yolov8n.pt")

        assert path == os.path.join("models", "yolov8n.pt")
        # Two copy2 calls: backup + activate
        assert mock_copy2.call_count == 2

    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("app.monitoring.model_manager.shutil.copy2")
    @patch("app.monitoring.model_manager.os.path.exists", return_value=False)
    def test_activate_no_backup_if_no_existing(self, mock_exists, mock_copy2, mock_makedirs):
        manager = ModelManager(models_dir="models")
        manager.activate_model("v_20260323_abc12345.pt", "yolov8n.pt")

        # Only one copy2 call (no backup needed)
        mock_copy2.assert_called_once()


class TestGetVersion:
    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("app.monitoring.model_manager.os.path.isdir", return_value=True)
    @patch("app.monitoring.model_manager.os.listdir", return_value=[
        "v_20260322_aaa11111.pt",
        "v_20260323_bbb22222.pt",
    ])
    def test_returns_latest_version(self, mock_listdir, mock_isdir, mock_makedirs):
        manager = ModelManager()
        version = manager.get_version()
        assert version == "v_20260323_bbb22222.pt"

    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("app.monitoring.model_manager.os.path.isdir", return_value=False)
    def test_returns_unknown_if_no_versions_dir(self, mock_isdir, mock_makedirs):
        manager = ModelManager()
        assert manager.get_version() == "unknown"


class TestCleanupOldVersions:
    @patch("app.monitoring.model_manager.os.makedirs")
    @patch("app.monitoring.model_manager.os.remove")
    @patch("app.monitoring.model_manager.os.path.isdir", return_value=True)
    @patch("app.monitoring.model_manager.os.listdir", return_value=[
        "v_20260323_ccc.pt",
        "v_20260322_bbb.pt",
        "v_20260321_aaa.pt",
        "v_20260320_old.pt",
    ])
    def test_removes_excess_versions(self, mock_listdir, mock_isdir, mock_remove, mock_makedirs):
        manager = ModelManager(max_versions=2)
        manager.cleanup_old_versions()

        # Should remove the 2 oldest (index 2 and 3 after sorting desc)
        assert mock_remove.call_count == 2
