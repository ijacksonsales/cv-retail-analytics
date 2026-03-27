from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Centralized configuration with env_prefix CVR_ and .env file support."""

    model_config = {"env_prefix": "CVR_", "env_file": ".env", "env_file_encoding": "utf-8"}

    # Camera
    camera_url: str = "0"
    buffer_max_size: int = 30
    buffer_on_full: str = "drop_oldest"
    frame_stride: int = 5

    # YOLO / Detection
    yolo_model_path: str = "models/yolov8n.pt"
    openvino_device: str = "CPU"
    confidence_threshold: float = 0.5

    # Classifier models (age-gender-recognition-retail-0013 handles both age and gender)
    age_gender_model_path: str = "models/intel/age-gender-recognition-retail-0013/FP32/age-gender-recognition-retail-0013.xml"
    emotion_model_path: str = "models/intel/emotions-recognition-retail-0003/FP32/emotions-recognition-retail-0003.xml"

    # Database
    database_url: str = "sqlite:///data/events.db"

    # Cloud sync
    cloud_endpoint: str = ""
    cloud_api_key: str = ""
    sync_interval_seconds: int = 30

    # Logging
    log_level: str = "INFO"
    log_dir: str = "logs"
    log_max_bytes: int = 10_485_760  # 10MB
    log_backup_count: int = 5

    # Hardware monitoring
    hardware_disk_path: str = "C:\\"

    # Heartbeat
    device_id: str = ""
    heartbeat_endpoint: str = ""
    heartbeat_interval_seconds: int = 60

    # Watchdog
    watchdog_check_interval: float = 10.0
    watchdog_max_restarts: int = 5

    # Model management
    model_upload_max_size_mb: int = 100
    model_versions_to_keep: int = 3

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
