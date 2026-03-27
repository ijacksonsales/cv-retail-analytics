from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, File, Header
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.config import Settings
from app.database.models import TrackingEventRow
from app.monitoring.hardware import HardwareMonitor

router = APIRouter()


def _get_session():
    """Overridden at app creation time via dependency_overrides."""
    raise NotImplementedError


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/events")
def list_events(skip: int = 0, limit: int = 50, session: Session = Depends(_get_session)):
    rows = (
        session.query(TrackingEventRow)
        .order_by(TrackingEventRow.entry_time.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return [_row_to_dict(r) for r in rows]


@router.get("/events/{event_id}")
def get_event(event_id: str, session: Session = Depends(_get_session)):
    row = session.query(TrackingEventRow).filter(
        TrackingEventRow.event_id == event_id
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Event not found")
    return _row_to_dict(row)


@router.get("/stats")
def stats(session: Session = Depends(_get_session)):
    _sp = ZoneInfo("America/Sao_Paulo")
    today_start = datetime.now(_sp).replace(hour=0, minute=0, second=0, microsecond=0)

    base_q = session.query(TrackingEventRow).filter(
        TrackingEventRow.entry_time >= today_start,
        TrackingEventRow.entry_time.isnot(None),
    )

    visitors_today = base_q.count()

    gender_dist = (
        session.query(TrackingEventRow.gender, func.count())
        .filter(TrackingEventRow.entry_time >= today_start,
                TrackingEventRow.entry_time.isnot(None))
        .group_by(TrackingEventRow.gender)
        .all()
    )

    age_dist = (
        session.query(TrackingEventRow.age, func.count())
        .filter(TrackingEventRow.entry_time >= today_start,
                TrackingEventRow.entry_time.isnot(None))
        .group_by(TrackingEventRow.age)
        .all()
    )

    emotion_dist = (
        session.query(TrackingEventRow.emotion, func.count())
        .filter(TrackingEventRow.entry_time >= today_start,
                TrackingEventRow.entry_time.isnot(None))
        .group_by(TrackingEventRow.emotion)
        .all()
    )

    hourly = (
        session.query(
            func.extract(
                "hour",
                func.timezone("America/Sao_Paulo", TrackingEventRow.entry_time)
            ).label("hour"),
            func.count(),
        )
        .filter(TrackingEventRow.entry_time >= today_start,
                TrackingEventRow.entry_time.isnot(None))
        .group_by("hour")
        .all()
    )

    # Avg dwell time: use exit_time if closed, last_seen otherwise
    # Computed in Python to avoid SQLite datetime arithmetic complexity
    rows = base_q.all()
    dwell_times = []
    for r in rows:
        end = r.exit_time or r.last_seen
        if end and r.entry_time:
            dwell_times.append((end - r.entry_time).total_seconds())
    avg_dwell_seconds = round(sum(dwell_times) / len(dwell_times), 1) if dwell_times else 0

    return {
        "visitors_today": visitors_today,
        "avg_dwell_time_seconds": avg_dwell_seconds,
        "gender_distribution": {g: c for g, c in gender_dist if g is not None},
        "age_distribution": {a: c for a, c in age_dist if a is not None},
        "emotion_distribution": {e: c for e, c in emotion_dist if e is not None},
        "hourly_traffic": {h: c for h, c in hourly if h is not None},
    }


@router.post("/sync/trigger")
def trigger_sync(session: Session = Depends(_get_session)):
    from app.database.models import SyncSessionProxy
    from app.workers.sync_worker import SyncWorker

    proxy = SyncSessionProxy(session)
    # A no-op upload_fn since we just want to count pending
    # In practice, orchestrator's sync_worker handles real uploads
    pending = (
        session.query(TrackingEventRow)
        .filter(TrackingEventRow.pending_sync == True)  # noqa: E712
        .count()
    )
    return {"pending_count": pending, "message": "Sync check complete"}


@router.get("/metrics")
def metrics():
    settings = Settings()
    monitor = HardwareMonitor(disk_path=settings.hardware_disk_path)
    return monitor.to_dict()


@router.post("/models/update")
async def update_model(
    request: Request,
    file: UploadFile = File(...),
    x_api_key: str = Header(None),
):
    settings = Settings()
    if not settings.cloud_api_key or x_api_key != settings.cloud_api_key:
        raise HTTPException(status_code=403, detail="Invalid API key")

    max_bytes = settings.model_upload_max_size_mb * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.model_upload_max_size_mb}MB limit",
        )

    from app.monitoring.model_manager import ModelManager

    manager = ModelManager(
        models_dir="models",
        max_versions=settings.model_versions_to_keep,
    )
    version = manager.save_uploaded_model(file.filename, content)
    active_path = manager.activate_model(version, "yolov8n.pt")
    manager.cleanup_old_versions()

    orchestrator = getattr(request.app.state, "orchestrator", None)
    if orchestrator is not None:
        orchestrator.hot_swap_model(active_path)

    return {"version": version, "active_path": active_path}


@router.get("/models/version")
def model_version():
    from app.monitoring.model_manager import ModelManager

    manager = ModelManager(models_dir="models")
    return {"version": manager.get_version(), "model_dir": "models"}


def _row_to_dict(row: TrackingEventRow) -> dict:
    """Convert ORM row to LGPD-safe dict. No raw frame data ever included."""
    end = row.exit_time or row.last_seen
    dwell = round((end - row.entry_time).total_seconds(), 1) if (end and row.entry_time) else None
    return {
        "event_id": row.event_id,
        "track_id": row.track_id,
        "entry_time": row.entry_time.isoformat() if row.entry_time else None,
        "last_seen": row.last_seen.isoformat() if row.last_seen else None,
        "exit_time": row.exit_time.isoformat() if row.exit_time else None,
        "dwell_time_seconds": dwell,
        "pending_sync": row.pending_sync,
        "bbox": row.bbox,
        "confidence": row.confidence,
        "gender": row.gender,
        "age_group": row.age,
        "emotion": row.emotion,
    }
