"""
TEST 4 — Edge-to-Cloud Resilience
===================================

Rules under test
----------------
1. When cloud upload FAILS → SQLite record saved with pending_sync = True.
2. When upload SUCCEEDS    → record saved with pending_sync = False.
3. When sync worker runs and upload succeeds → pending records updated to pending_sync = False.
4. Partial sync failure: failed records remain pending, successful ones are cleared.

Expected interface (to be implemented)
---------------------------------------
    from app.workers.sync_worker import SyncWorker

    worker = SyncWorker(session=<mock>, upload_fn=<callable>)
    worker.save_event(event_dict: dict) -> None
    worker.sync_pending() -> int   # returns count of successfully synced records

All DB and network calls are mocked.
"""

from unittest.mock import MagicMock

import pytest

_SAMPLE_EVENT = {
    "event_id": "evt-abc-123",
    "track_id": "obj-001",
    "gender": "male",
    "age": 28,
    "emotion": "happy",
    "dwell_time_seconds": 45,
}


def _get_worker_class():
    try:
        from app.workers.sync_worker import SyncWorker
        return SyncWorker
    except ImportError:
        pytest.fail(
            "Could not import app.workers.sync_worker.SyncWorker — implement the class to make this test pass."
        )


def _make_pending_record(event_id: str) -> MagicMock:
    record = MagicMock(name=f"record_{event_id}")
    record.event_id = event_id
    record.pending_sync = True
    return record


@pytest.fixture()
def mock_upload_fn():
    return MagicMock(name="upload_fn")


@pytest.fixture()
def worker(mock_session, mock_upload_fn):
    SyncWorker = _get_worker_class()
    return SyncWorker(session=mock_session, upload_fn=mock_upload_fn)


# ---------------------------------------------------------------------------
# 1. Upload FAILS → record saved with pending_sync = True
# ---------------------------------------------------------------------------
class TestCloudFailureSetsRecordAsPending:

    def test_pending_sync_is_true_when_upload_raises(
        self, worker, mock_session, mock_upload_fn
    ):
        mock_upload_fn.side_effect = ConnectionError("Simulated network failure")

        worker.save_event(_SAMPLE_EVENT)

        assert mock_session.add.called, "session.add() was never called — event not saved locally."
        saved = mock_session.add.call_args.args[0]

        assert saved.pending_sync is True, (
            f"Expected pending_sync=True after upload failure, got {saved.pending_sync!r}."
        )

    def test_session_commit_called_even_after_upload_failure(
        self, worker, mock_session, mock_upload_fn
    ):
        mock_upload_fn.side_effect = ConnectionError("Simulated network failure")

        worker.save_event(_SAMPLE_EVENT)

        assert mock_session.commit.called, (
            "session.commit() was not called — event must be persisted locally "
            "even when the cloud is unreachable."
        )

    def test_upload_failure_does_not_propagate_to_caller(
        self, worker, mock_upload_fn
    ):
        mock_upload_fn.side_effect = ConnectionError("Simulated network failure")

        try:
            worker.save_event(_SAMPLE_EVENT)
        except Exception as exc:
            pytest.fail(
                f"save_event() must not propagate upload exceptions to the caller "
                f"(camera pipeline must never be interrupted by a network error). "
                f"Got: {exc!r}"
            )


# ---------------------------------------------------------------------------
# 2. Upload SUCCEEDS → record saved with pending_sync = False
# ---------------------------------------------------------------------------
class TestSuccessfulUploadSetsRecordAsNotPending:

    def test_pending_sync_is_false_when_upload_succeeds(
        self, worker, mock_session, mock_upload_fn
    ):
        mock_upload_fn.return_value = {"status": "ok"}

        worker.save_event(_SAMPLE_EVENT)

        saved = mock_session.add.call_args.args[0]

        assert saved.pending_sync is False, (
            f"Expected pending_sync=False after a successful upload, "
            f"got {saved.pending_sync!r}."
        )


# ---------------------------------------------------------------------------
# 3. Sync worker clears pending records when connection is restored
# ---------------------------------------------------------------------------
class TestSyncWorkerClearsPendingRecords:

    def test_pending_records_are_marked_synced(
        self, worker, mock_session, mock_upload_fn
    ):
        pending_a = _make_pending_record("evt-001")
        pending_b = _make_pending_record("evt-002")
        mock_session.query.return_value.filter.return_value.all.return_value = [
            pending_a, pending_b
        ]
        mock_upload_fn.return_value = {"status": "ok"}

        worker.sync_pending()

        assert pending_a.pending_sync is False
        assert pending_b.pending_sync is False

    def test_sync_pending_returns_count_of_synced_records(
        self, worker, mock_session, mock_upload_fn
    ):
        records = [_make_pending_record(f"evt-{i:03d}") for i in range(2)]
        mock_session.query.return_value.filter.return_value.all.return_value = records
        mock_upload_fn.return_value = {"status": "ok"}

        result = worker.sync_pending()

        assert result == 2, (
            f"sync_pending() should return 2 (records synced), got {result!r}."
        )

    def test_session_commit_called_after_syncing(
        self, worker, mock_session, mock_upload_fn
    ):
        mock_session.query.return_value.filter.return_value.all.return_value = [
            _make_pending_record("evt-001")
        ]
        mock_upload_fn.return_value = {"status": "ok"}

        worker.sync_pending()

        assert mock_session.commit.called

    def test_upload_called_once_per_pending_record(
        self, worker, mock_session, mock_upload_fn
    ):
        records = [_make_pending_record(f"evt-{i:03d}") for i in range(3)]
        mock_session.query.return_value.filter.return_value.all.return_value = records
        mock_upload_fn.return_value = {"status": "ok"}

        worker.sync_pending()

        assert mock_upload_fn.call_count == 3, (
            f"upload_fn should be called once per pending record (3), "
            f"got {mock_upload_fn.call_count}."
        )

    def test_partial_failure_does_not_lose_other_records(
        self, worker, mock_session, mock_upload_fn
    ):
        """Failed record stays pending; successful ones are cleared."""
        pending_a = _make_pending_record("evt-fail")
        pending_b = _make_pending_record("evt-ok-1")
        pending_c = _make_pending_record("evt-ok-2")
        mock_session.query.return_value.filter.return_value.all.return_value = [
            pending_a, pending_b, pending_c
        ]
        mock_upload_fn.side_effect = [
            ConnectionError("still down"),
            {"status": "ok"},
            {"status": "ok"},
        ]

        synced_count = worker.sync_pending()

        assert pending_a.pending_sync is True
        assert pending_b.pending_sync is False
        assert pending_c.pending_sync is False
        assert synced_count == 2

    def test_no_pending_records_returns_zero_without_calling_upload(
        self, worker, mock_session, mock_upload_fn
    ):
        mock_session.query.return_value.filter.return_value.all.return_value = []

        result = worker.sync_pending()

        assert result == 0
        mock_upload_fn.assert_not_called()
