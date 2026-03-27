import threading
from datetime import datetime
from typing import Any

from sqlalchemy import String, Float, Boolean, DateTime
from sqlalchemy.orm import Mapped, mapped_column

from app.database.engine import Base
from app.models.event import TrackingEvent
from app.workers.sync_worker import EventRecord


class TrackingEventRow(Base):
    """ORM model mapped to the tracking_events table."""

    __tablename__ = "tracking_events"

    event_id: Mapped[str] = mapped_column(String, primary_key=True)
    track_id: Mapped[str] = mapped_column(String, nullable=False)
    entry_time: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    exit_time: Mapped[datetime] = mapped_column(DateTime, nullable=True)
    pending_sync: Mapped[bool] = mapped_column(Boolean, default=False)
    bbox: Mapped[str] = mapped_column(String, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=True)
    gender: Mapped[str] = mapped_column(String, nullable=True)
    age: Mapped[str] = mapped_column(String, nullable=True)  # age group bucket e.g. "27-36"
    emotion: Mapped[str] = mapped_column(String, nullable=True)


class _RowProxy:
    """Wraps a TrackingEventRow so attribute writes propagate to the ORM row."""

    def __init__(self, row: TrackingEventRow):
        object.__setattr__(self, "_row", row)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_row"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_row"), name, value)


class _QueryProxy:
    """Intercepts query(EventRecord) and redirects to TrackingEventRow."""

    def __init__(self, real_session: Any):
        self._real_session = real_session

    def filter(self, *args: Any) -> "_QueryProxy":
        # EventRecord.pending_sync == True evaluates to False (since class attr is None).
        # We substitute the real ORM filter.
        self._query = self._real_session.query(TrackingEventRow).filter(
            TrackingEventRow.pending_sync == True  # noqa: E712
        )
        return self

    def all(self) -> list:
        return [_RowProxy(row) for row in self._query.all()]


class SyncSessionProxy:
    """
    Bridges frozen Tracker (uses TrackingEvent) and frozen SyncWorker
    (uses EventRecord) to a real SQLAlchemy session.

    Thread-safe via internal lock.
    """

    def __init__(self, real_session: Any):
        self._real_session = real_session
        self._lock = threading.Lock()

    def add(self, obj: Any) -> None:
        with self._lock:
            if isinstance(obj, TrackingEvent):
                row = TrackingEventRow(
                    event_id=obj.event_id,
                    track_id=obj.track_id,
                    entry_time=obj.entry_time,
                    last_seen=obj.last_seen,
                    exit_time=obj.exit_time,
                    pending_sync=obj.pending_sync,
                )
                self._real_session.add(row)
            elif isinstance(obj, EventRecord):
                row = TrackingEventRow(
                    event_id=getattr(obj, "event_id", None),
                    track_id=getattr(obj, "track_id", None),
                    entry_time=getattr(obj, "entry_time", None),
                    last_seen=getattr(obj, "last_seen", None),
                    exit_time=getattr(obj, "exit_time", None),
                    pending_sync=getattr(obj, "pending_sync", False),
                    bbox=str(getattr(obj, "bbox", None)) if getattr(obj, "bbox", None) is not None else None,
                    confidence=getattr(obj, "confidence", None),
                    gender=getattr(obj, "gender", None),
                    age=getattr(obj, "age", None),
                    emotion=getattr(obj, "emotion", None),
                )
                # merge = upsert: INSERT if new event_id, UPDATE if already exists
                # (Tracker and SyncWorker share the DB but use separate sessions)
                self._real_session.merge(row)
            else:
                self._real_session.add(obj)

    def query(self, model: Any) -> _QueryProxy:
        with self._lock:
            return _QueryProxy(self._real_session)

    def commit(self) -> None:
        with self._lock:
            try:
                self._real_session.commit()
            except Exception:
                self._real_session.rollback()
                raise

    def rollback(self) -> None:
        with self._lock:
            self._real_session.rollback()
