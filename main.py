import uuid

import uvicorn

from app.config import Settings
from app.database.engine import Base, create_db_engine, create_session_factory
from app.logging_config import setup_logging
from app.monitoring.hardware import HardwareMonitor
from app.monitoring.heartbeat import HeartbeatWorker
from app.orchestrator import Orchestrator
from app.api.app import create_app


def main():
    settings = Settings()

    # Logging must be initialized before anything else
    setup_logging(settings)

    engine = create_db_engine(settings.database_url)
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)

    orchestrator = Orchestrator(settings, session_factory)
    app = create_app(session_factory, orchestrator)

    # Hardware monitor
    hw_monitor = HardwareMonitor(disk_path=settings.hardware_disk_path)

    # Heartbeat
    device_id = settings.device_id or str(uuid.uuid4())
    heartbeat = HeartbeatWorker(
        endpoint=settings.heartbeat_endpoint,
        api_key=settings.cloud_api_key,
        device_id=device_id,
        interval=settings.heartbeat_interval_seconds,
        hardware_monitor=hw_monitor,
        health_checker=orchestrator.component_health,
    )

    orchestrator.start()
    heartbeat.start()
    try:
        uvicorn.run(app, host=settings.api_host, port=settings.api_port)
    finally:
        heartbeat.stop()
        orchestrator.stop()


if __name__ == "__main__":
    main()
