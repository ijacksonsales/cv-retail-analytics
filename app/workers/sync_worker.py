from typing import Any, Callable


class EventRecord:
    """Minimal record object stored in SQLite by the sync worker."""

    # Class-level attribute so SQLAlchemy-style filter expressions don't raise
    # AttributeError (e.g. EventRecord.pending_sync == True).
    pending_sync = None

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class SyncWorker:
    """
    Saves detection events locally and synchronises them to the cloud.

    save_event(event_dict):
        1. Tries to upload immediately.
        2. On success  → persists with pending_sync = False.
        3. On failure  → persists with pending_sync = True.
        Upload exceptions are swallowed so the camera pipeline is never blocked.

    sync_pending():
        Finds all records with pending_sync = True, uploads each one,
        marks successful uploads as pending_sync = False, and returns
        the count of successfully synced records.
    """

    def __init__(self, session: Any, upload_fn: Callable):
        self._session = session
        self._upload_fn = upload_fn

    def save_event(self, event_dict: dict) -> None:
        record = EventRecord(**event_dict)

        try:
            self._upload_fn(event_dict)
            record.pending_sync = False
        except Exception:
            record.pending_sync = True

        self._session.add(record)
        self._session.commit()

    def sync_pending(self) -> int:
        pending = (
            self._session
            .query(EventRecord)
            .filter(EventRecord.pending_sync == True)
            .all()
        )

        synced = 0
        for record in pending:
            try:
                self._upload_fn(record)
                record.pending_sync = False
                synced += 1
            except Exception:
                pass

        if pending:
            self._session.commit()

        return synced
