"""Tests for FastAPI endpoints (app/api/). MagicMock only."""

from datetime import datetime
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.api.app import create_app
from app.api.routes import _get_session
from app.database.models import TrackingEventRow


def _make_client(mock_session=None):
    """Create a TestClient with a mocked session."""
    if mock_session is None:
        mock_session = MagicMock()
    session_factory = MagicMock()
    session_factory.return_value = mock_session
    mock_session.close = MagicMock()
    app = create_app(session_factory)
    return TestClient(app), mock_session


class TestHealthEndpoint:
    def test_health_returns_ok(self):
        client, _ = _make_client()
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestEventsEndpoint:
    def test_list_events_returns_list(self):
        mock_session = MagicMock()
        mock_session.query.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = []
        client, _ = _make_client(mock_session)

        resp = client.get("/events")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_list_events_with_data(self):
        mock_row = MagicMock(spec=TrackingEventRow)
        mock_row.event_id = "e1"
        mock_row.track_id = "t1"
        mock_row.entry_time = datetime(2026, 1, 1, 12, 0)
        mock_row.last_seen = datetime(2026, 1, 1, 12, 1)
        mock_row.exit_time = None
        mock_row.pending_sync = False
        mock_row.bbox = "[10,20,100,200]"
        mock_row.confidence = 0.9
        mock_row.gender = "male"
        mock_row.age = 30
        mock_row.emotion = "happy"

        mock_session = MagicMock()
        mock_session.query.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = [mock_row]
        client, _ = _make_client(mock_session)

        resp = client.get("/events")
        data = resp.json()
        assert len(data) == 1
        assert data[0]["event_id"] == "e1"
        assert data[0]["gender"] == "male"

    def test_get_event_not_found(self):
        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.first.return_value = None
        client, _ = _make_client(mock_session)

        resp = client.get("/events/nonexistent")
        assert resp.status_code == 404

    def test_get_event_found(self):
        mock_row = MagicMock(spec=TrackingEventRow)
        mock_row.event_id = "e2"
        mock_row.track_id = "t2"
        mock_row.entry_time = datetime(2026, 1, 1, 12, 0)
        mock_row.last_seen = datetime(2026, 1, 1, 12, 0)
        mock_row.exit_time = None
        mock_row.pending_sync = False
        mock_row.bbox = None
        mock_row.confidence = 0.85
        mock_row.gender = "female"
        mock_row.age = 25
        mock_row.emotion = "neutral"

        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.first.return_value = mock_row
        client, _ = _make_client(mock_session)

        resp = client.get("/events/e2")
        assert resp.status_code == 200
        assert resp.json()["event_id"] == "e2"


class TestStatsEndpoint:
    def test_stats_returns_structure(self):
        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.scalar.return_value = 5
        mock_session.query.return_value.filter.return_value.group_by.return_value.all.return_value = []
        client, _ = _make_client(mock_session)

        resp = client.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert "visitors_today" in data
        assert "gender_distribution" in data
        assert "age_distribution" in data
        assert "emotion_distribution" in data
        assert "hourly_traffic" in data


class TestSyncTriggerEndpoint:
    def test_sync_trigger(self):
        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.count.return_value = 3
        client, _ = _make_client(mock_session)

        resp = client.post("/sync/trigger")
        assert resp.status_code == 200
        assert resp.json()["pending_count"] == 3


class TestLGPDCompliance:
    """Verify API responses never contain raw frame data."""

    def test_event_response_has_no_frame_fields(self):
        mock_row = MagicMock(spec=TrackingEventRow)
        mock_row.event_id = "e3"
        mock_row.track_id = "t3"
        mock_row.entry_time = datetime(2026, 1, 1)
        mock_row.last_seen = datetime(2026, 1, 1)
        mock_row.exit_time = None
        mock_row.pending_sync = False
        mock_row.bbox = None
        mock_row.confidence = 0.9
        mock_row.gender = "male"
        mock_row.age = 40
        mock_row.emotion = "neutral"

        mock_session = MagicMock()
        mock_session.query.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = [mock_row]
        client, _ = _make_client(mock_session)

        resp = client.get("/events")
        data = resp.json()[0]
        forbidden = {"frame", "image", "img", "raw_frame", "snapshot", "raw_data"}
        assert not forbidden.intersection(data.keys())
