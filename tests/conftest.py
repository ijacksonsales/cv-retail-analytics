"""
Shared fixtures for the computer vision retail test suite.
All data interactions are mocked — no real DB, no real models are needed.

Expected project layout that tests depend on:

    app/
      tracking/tracker.py      → Tracker class
      inference/pipeline.py    → InferencePipeline class
      models/event.py          → TrackingEvent dataclass / SQLAlchemy model
      workers/sync_worker.py   → SyncWorker class
      camera/buffer.py         → FrameBuffer class
"""

import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Mock DB session — reusable across all test modules
# ---------------------------------------------------------------------------
@pytest.fixture()
def mock_session():
    """
    SQLAlchemy session fully mocked.
    Use mock_session.add.call_args_list to inspect what was persisted.
    """
    session = MagicMock(name="db_session")
    session.add = MagicMock()
    session.commit = MagicMock()
    session.rollback = MagicMock()
    session.query = MagicMock()
    return session


# ---------------------------------------------------------------------------
# Minimal fake frame (avoids numpy dependency in non-LGPD tests)
# ---------------------------------------------------------------------------
@pytest.fixture()
def fake_frame():
    """A lightweight stand-in for a camera frame."""
    frame = MagicMock(name="frame")
    frame.shape = (480, 640, 3)
    return frame
