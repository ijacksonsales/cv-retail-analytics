# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Computer vision retail analytics system for edge deployment on low-power hardware (Intel N100/16GB). Detects, tracks, and classifies (gender, age, emotions) people in a store using YOLO + OpenVINO, stores events in PostgreSQL, and syncs to the cloud. Complies with Brazilian LGPD (no raw frames stored).

## Architecture

### Technology Stack:
- Python as the main language
- FastAPI as the REST API framework
- PostgreSQL as the database for dashboard data
- OpenCV for frame capture
- YOLO as the main inference model
- OpenVINO (>=2024) for optimized inference on Intel N100 — import via `from openvino import Core`
- pydantic-settings for configuration
- httpx for cloud sync HTTP client

### Business Rules:

1. Abstraction Layer: Via OpenCV, supporting one camera per device
2. Inference Pipeline: Waterfall model to reduce CPU/GPU costs. Inference runs every 5 frames (configurable via `CVR_FRAME_STRIDE`).
3. LGPD (Brazilian General Data Protection Law): "The system never stores the original frame, only the event log." Enforced in `build_event_payload()` and all API responses.
4. Edge-to-Cloud: If the internet goes down, PostgreSQL stores data with `pending_sync=True`. The background sync worker retries when connectivity is restored.
5. Event Lifecycle: Each person in the ROI gets a unique UUID. Gap > 60s without detection closes the event and opens a new one (counts as a new visit).
6. Timestamps: All event timestamps are stored in UTC (`datetime.now(timezone.utc)`). The `/stats` endpoint uses `America/Sao_Paulo` (UTC-3) for day boundaries and hourly traffic grouping.

## Commands

```bash
# Run all tests
pytest

# Run a single test file
pytest tests/test_tracking.py

# Run a specific test class or method
pytest tests/test_tracking.py::TestReentryAfterTimeout::test_session_add_called_twice_after_reentry

# Run only fast tests (skip threading/timing tests)
pytest -m "not slow"

# Install all dependencies
pip install -r requirements.txt

# Install test-only dependencies
pip install -r requirements-test.txt

# Run the system (requires webcam or RTSP camera + YOLO/OpenVINO models)
python main.py
```

## File Structure

```
app/
  config.py                  # Centralized settings (CVR_ env prefix, .env support)
  orchestrator.py            # Pipeline orchestrator — owns all component lifecycle
  logging_config.py          # Structured JSON logging
  models/
    event.py                 # [FROZEN] TrackingEvent dataclass
  tracking/
    tracker.py               # [FROZEN] 60s gap-based tracker
  inference/
    pipeline.py              # [FROZEN] Frame stride gating + LGPD payload builder
    detector.py              # YOLODetector — COCO person filter + BoT-SORT tracking
    classifier.py            # AttributeClassifier — gender/age/emotion via OpenVINO
  workers/
    sync_worker.py           # [FROZEN] SyncWorker — save + cloud sync
    cloud_client.py          # create_upload_fn — httpx-based cloud upload closure
  camera/
    buffer.py                # [FROZEN] FrameBuffer — thread-safe bounded queue
    capture.py               # CameraCapture — cv2 daemon thread
  database/
    engine.py                # create_db_engine, create_session_factory, Base
    models.py                # TrackingEventRow ORM + SyncSessionProxy (critical bridge)
  monitoring/
    hardware.py              # HardwareMonitor — CPU, RAM, disk metrics via psutil
    heartbeat.py             # HeartbeatWorker — periodic cloud status POSTs
    watchdog.py              # ThreadWatchdog — auto-restart crashed threads
    model_manager.py         # ModelManager — upload, version, activate models
  api/
    app.py                   # create_app() FastAPI factory
    routes.py                # /health, /events, /stats, /sync/trigger, /metrics, /models/*
main.py                      # Entry point: settings -> engine -> orchestrator -> uvicorn
```

## Frozen Core (do-not-modify)

Five core modules with a strict **do-not-modify** constraint:

- **`app/models/event.py`** — `TrackingEvent` dataclass
- **`app/tracking/tracker.py`** — `Tracker(session)` with 60-second gap-based timeout
- **`app/inference/pipeline.py`** — `InferencePipeline(model, frame_stride=5)` with LGPD-safe payload builder
- **`app/workers/sync_worker.py`** — `SyncWorker(session, upload_fn)` with offline-first design
- **`app/camera/buffer.py`** — `FrameBuffer(max_size, on_full)` thread-safe bounded queue

**Data flow:** Camera thread -> FrameBuffer -> InferencePipeline (gated) -> Classifier -> Tracker -> SyncWorker -> DB + Cloud.

## Key Constraints

- **Never modify** the 5 frozen files listed above or any existing test files.
- **LGPD:** `build_event_payload()` must never include raw frames, numpy arrays, or image file paths. API responses also must never expose raw image data.
- **Tests use mocks only:** All DB sessions in tests are `unittest.mock.MagicMock`. Never use `sqlalchemy.create_engine("sqlite:///:memory:")` in test files.
- **Third-party mocking:** `ultralytics` and `openvino` are not installed in the test environment. Tests for `detector.py`, `classifier.py`, and `orchestrator.py` mock these via `sys.modules`.
- **Commit messages:** Do not append `Co-Authored-By` lines.
- **Thread safety:** `SyncSessionProxy` uses `threading.Lock`. `Tracker` and `SyncWorker` each get their own separate `SyncSessionProxy` + session instance.

## REST API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Status check |
| GET | `/events?skip=0&limit=50` | Paginated event list (LGPD-safe) |
| GET | `/events/{event_id}` | Single event or 404 |
| GET | `/stats` | Dashboard aggregates (visitors today, gender/age/emotion distributions, hourly traffic, dwell on ROI) |
| POST | `/sync/trigger` | Returns count of pending records |
| GET | `/metrics` | Hardware health metrics |
| POST | `/models/update` | Upload and hot-swap YOLO model |
| GET | `/models/version` | Current active model version |
