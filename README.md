# CV Retail Analytics

Real-time computer vision system for retail store analytics. Detects, tracks, and classifies visitors (gender, age, emotion) using edge AI inference, designed to run on low-power hardware like Intel N100 MiniPCs.

## Features

- **Real-time person detection & tracking** — YOLO + BoT-SORT for persistent person tracking across frames
- **Demographic classification** — Gender, age group, and emotion recognition via Intel OpenVINO models
- **Edge-first architecture** — Runs entirely on-device with cloud sync when connectivity is available
- **Privacy by design (LGPD compliant)** — No raw video frames are ever stored; only anonymized event metadata
- **Self-healing** — Thread watchdog with automatic restart, hardware monitoring, and heartbeat reporting
- **Hot-swappable models** — Upload and activate new YOLO models via REST API without downtime
- **REST API & dashboard data** — Real-time stats: visitor count, dwell time, demographic distributions, hourly traffic

## Architecture

```
Camera (RTSP/USB)
    |
    v
FrameBuffer (thread-safe bounded queue)
    |
    v
InferencePipeline (frame stride gating — process every Nth frame)
    |
    v
YOLODetector (person detection + BoT-SORT tracking)
    |
    v
AttributeClassifier (age/gender/emotion via OpenVINO IR models)
    |
    v
Tracker (60s gap-based session management)
    |
    v
SyncWorker ──> Local DB (PostgreSQL/SQLite)
    |
    └──> Cloud API (PostgREST-compatible, with offline retry)
```

### Key Design Decisions

- **Waterfall inference pipeline** — Classifier only runs on detected person crops, minimizing CPU load
- **Frame stride** — Only processes every 5th frame (configurable), reducing compute by 80%
- **Gap-based tracking** — 60-second timeout closes a visit session; re-detection opens a new one
- **Offline-first sync** — Events stored locally with `pending_sync=True` when cloud is unreachable; background worker retries automatically
- **Frozen core modules** — 5 battle-tested core modules with strict immutability constraints, ensuring stability as the system evolves

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Detection | YOLOv8 (Ultralytics) |
| Classification | Intel OpenVINO (age-gender-recognition-retail-0013, emotions-recognition-retail-0003) |
| Frame capture | OpenCV |
| API | FastAPI + Uvicorn |
| Database | PostgreSQL (production) / SQLite (development) |
| Cloud sync | httpx (PostgREST-compatible) |
| Configuration | pydantic-settings (.env support) |
| Monitoring | psutil (hardware), thread watchdog, heartbeat worker |

## Quick Start

### Prerequisites

- Python 3.11+
- Intel N100 or compatible CPU (for OpenVINO inference)
- USB webcam or RTSP IP camera

### Installation

```bash
# Clone the repository
git clone https://github.com/JacksonSales/cv-retail-analytics.git
cd cv-retail-analytics

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your camera URL, database, and cloud settings
```

### Running

```bash
python main.py
```

The API server starts at `http://localhost:8000`. Visit `/health` to verify, `/stats` for dashboard data.

### Running Tests

```bash
pip install -r requirements-test.txt
pytest
```

All 100 tests run with mocks only — no camera, database, or ML models required.

## REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Status check |
| `GET` | `/events?skip=0&limit=50` | Paginated event list (LGPD-safe) |
| `GET` | `/events/{event_id}` | Single event detail |
| `GET` | `/stats` | Dashboard aggregates — visitors today, avg dwell time, gender/age/emotion distributions, hourly traffic |
| `POST` | `/sync/trigger` | Count pending sync records |
| `GET` | `/metrics` | Hardware health (CPU, RAM, disk, temperature) |
| `POST` | `/models/update` | Upload and hot-swap YOLO model |
| `GET` | `/models/version` | Current active model version |

### Example `/stats` Response

```json
{
  "visitors_today": 142,
  "avg_dwell_time_seconds": 45.3,
  "gender_distribution": {"male": 78, "female": 64},
  "age_distribution": {"19-26": 35, "27-36": 52, "37-54": 40, ">54": 15},
  "emotion_distribution": {"neutral": 80, "happy": 42, "surprise": 12, "sad": 5, "anger": 3},
  "hourly_traffic": {"9": 12, "10": 25, "11": 31, "12": 28, "13": 20, "14": 26}
}
```

## Configuration

All settings use the `CVR_` environment prefix. See [`.env.example`](.env.example) for the full list.

| Variable | Default | Description |
|----------|---------|-------------|
| `CVR_CAMERA_URL` | `0` | Webcam index or RTSP URL |
| `CVR_FRAME_STRIDE` | `5` | Process every Nth frame |
| `CVR_CONFIDENCE_THRESHOLD` | `0.5` | YOLO detection threshold |
| `CVR_DATABASE_URL` | `sqlite:///data/events.db` | Database connection string |
| `CVR_SYNC_INTERVAL_SECONDS` | `30` | Cloud sync retry interval |
| `CVR_OPENVINO_DEVICE` | `CPU` | OpenVINO device (CPU, GPU, AUTO) |

## Project Structure

```
app/
  config.py              # Centralized settings (pydantic-settings)
  orchestrator.py        # Pipeline orchestrator — owns all component lifecycle
  logging_config.py      # Structured JSON logging
  models/event.py        # TrackingEvent dataclass
  tracking/tracker.py    # 60s gap-based session tracker
  inference/
    pipeline.py          # Frame stride gating + LGPD payload builder
    detector.py          # YOLO person detector + BoT-SORT
    classifier.py        # Age/gender/emotion via OpenVINO
  workers/
    sync_worker.py       # Offline-first event sync
    cloud_client.py      # HTTP cloud upload client
  camera/
    buffer.py            # Thread-safe bounded frame queue
    capture.py           # OpenCV camera daemon thread
  database/
    engine.py            # SQLAlchemy engine factory
    models.py            # ORM model + SyncSessionProxy bridge
  monitoring/
    hardware.py          # System health metrics (psutil)
    heartbeat.py         # Periodic cloud status reporting
    watchdog.py          # Thread auto-restart on crash
    model_manager.py     # Model versioning and hot-swap
  api/
    app.py               # FastAPI application factory
    routes.py            # REST API endpoints
main.py                  # Application entry point
tests/                   # 100 tests (all mock-based, no hardware needed)
```

## License

MIT
