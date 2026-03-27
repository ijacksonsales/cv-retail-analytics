"""Remote model management — upload, version, activate."""

import hashlib
import logging
import os
import shutil
from datetime import datetime, timezone

_log = logging.getLogger("cvr.models")

_ALLOWED_EXTENSIONS = {".pt", ".xml", ".bin"}


class ModelManager:
    """Manages model versions on the local filesystem."""

    def __init__(self, models_dir: str = "models", max_versions: int = 3):
        self._models_dir = models_dir
        self._versions_dir = os.path.join(models_dir, "versions")
        self._max_versions = max_versions
        os.makedirs(self._versions_dir, exist_ok=True)

    def save_uploaded_model(self, filename: str, content: bytes) -> str:
        """Save uploaded model to versions dir. Returns version filename."""
        ext = os.path.splitext(filename)[1].lower()
        if ext not in _ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported extension {ext}. Allowed: {_ALLOWED_EXTENSIONS}")

        # Build version name: v_YYYYMMDD_<hash8>.<ext>
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        file_hash = hashlib.sha256(content).hexdigest()[:8]
        version_name = f"v_{ts}_{file_hash}{ext}"

        version_path = os.path.join(self._versions_dir, version_name)
        with open(version_path, "wb") as f:
            f.write(content)

        _log.info("Model saved: %s (%d bytes)", version_name, len(content))
        return version_name

    def activate_model(self, version_filename: str, target_name: str) -> str:
        """Copy versioned model to the active model path. Returns active path."""
        version_path = os.path.join(self._versions_dir, version_filename)
        active_path = os.path.join(self._models_dir, target_name)

        # Backup current model if it exists
        if os.path.exists(active_path):
            backup_path = active_path + ".bak"
            shutil.copy2(active_path, backup_path)
            _log.info("Backed up current model to %s", backup_path)

        shutil.copy2(version_path, active_path)
        _log.info("Activated model: %s -> %s", version_filename, active_path)
        return active_path

    def get_version(self) -> str:
        """Return the latest version filename, or 'unknown'."""
        if not os.path.isdir(self._versions_dir):
            return "unknown"
        versions = sorted(os.listdir(self._versions_dir), reverse=True)
        return versions[0] if versions else "unknown"

    def cleanup_old_versions(self) -> None:
        """Keep only the latest max_versions files."""
        if not os.path.isdir(self._versions_dir):
            return
        versions = sorted(os.listdir(self._versions_dir), reverse=True)
        for old in versions[self._max_versions:]:
            path = os.path.join(self._versions_dir, old)
            os.remove(path)
            _log.info("Removed old model version: %s", old)
