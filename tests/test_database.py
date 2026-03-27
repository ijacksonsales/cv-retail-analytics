"""Tests for database proxy layer (app/database/models.py). MagicMock only."""

from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock

from app.models.event import TrackingEvent
from app.workers.sync_worker import EventRecord
from app.database.models import (
    SyncSessionProxy,
    TrackingEventRow,
    _RowProxy,
    _QueryProxy,
)


class TestSyncSessionProxyAdd:
    """Verify .add() converts domain objects to TrackingEventRow."""

    def test_add_tracking_event(self):
        real_session = MagicMock()
        proxy = SyncSessionProxy(real_session)

        event = TrackingEvent.create("t1", datetime(2026, 1, 1, 12, 0))
        proxy.add(event)

        real_session.add.assert_called_once()
        row = real_session.add.call_args[0][0]
        assert isinstance(row, TrackingEventRow)
        assert row.track_id == "t1"
        assert row.event_id == event.event_id

    def test_add_event_record(self):
        real_session = MagicMock()
        proxy = SyncSessionProxy(real_session)

        record = EventRecord(
            track_id="t2", pending_sync=True, confidence=0.9, gender="M"
        )
        proxy.add(record)

        # EventRecord uses merge() for upsert (Tracker + SyncWorker share DB, separate sessions)
        real_session.merge.assert_called_once()
        row = real_session.merge.call_args[0][0]
        assert isinstance(row, TrackingEventRow)
        assert row.track_id == "t2"
        assert row.pending_sync is True
        assert row.confidence == 0.9
        assert row.gender == "M"

    def test_add_unknown_type_forwarded(self):
        real_session = MagicMock()
        proxy = SyncSessionProxy(real_session)
        obj = MagicMock()
        proxy.add(obj)
        real_session.add.assert_called_once_with(obj)


class TestSyncSessionProxyQuery:
    """Verify .query() returns _QueryProxy."""

    def test_query_returns_query_proxy(self):
        real_session = MagicMock()
        proxy = SyncSessionProxy(real_session)
        result = proxy.query(EventRecord)
        assert isinstance(result, _QueryProxy)


class TestSyncSessionProxyCommitRollback:
    """Verify commit/rollback delegation."""

    def test_commit_delegated(self):
        real_session = MagicMock()
        proxy = SyncSessionProxy(real_session)
        proxy.commit()
        real_session.commit.assert_called_once()

    def test_rollback_delegated(self):
        real_session = MagicMock()
        proxy = SyncSessionProxy(real_session)
        proxy.rollback()
        real_session.rollback.assert_called_once()


class TestRowProxy:
    """Verify _RowProxy attribute forwarding."""

    def test_getattr(self):
        row = MagicMock(spec=TrackingEventRow)
        row.track_id = "t5"
        rp = _RowProxy(row)
        assert rp.track_id == "t5"

    def test_setattr_propagates(self):
        row = MagicMock(spec=TrackingEventRow)
        rp = _RowProxy(row)
        rp.pending_sync = False
        assert row.pending_sync is False


class TestQueryProxy:
    """Verify _QueryProxy intercepts filter and returns RowProxy wrappers."""

    def test_filter_and_all(self):
        mock_row = MagicMock(spec=TrackingEventRow)
        mock_row.track_id = "t3"

        real_session = MagicMock()
        real_session.query.return_value.filter.return_value.all.return_value = [
            mock_row
        ]

        qp = _QueryProxy(real_session)
        results = qp.filter(False).all()

        assert len(results) == 1
        assert results[0].track_id == "t3"
        assert isinstance(results[0], _RowProxy)
