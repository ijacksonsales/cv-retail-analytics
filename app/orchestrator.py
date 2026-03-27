import logging
import queue
import threading
import time
from datetime import datetime, timezone

from app.camera.buffer import FrameBuffer
from app.camera.capture import CameraCapture
from app.config import Settings
from app.database.models import SyncSessionProxy
from app.inference.classifier import AttributeClassifier, EmotionAccumulator
from app.inference.detector import YOLODetector
from app.inference.pipeline import InferencePipeline
from app.tracking.tracker import Tracker
from app.workers.cloud_client import create_upload_fn
from app.workers.sync_worker import SyncWorker

_log = logging.getLogger("cvr.orchestrator")


class Orchestrator:
    """Owns all component lifecycle. Wires the full data flow pipeline."""

    def __init__(self, settings: Settings, session_factory):
        self._settings = settings
        self._session_factory = session_factory
        self._stop_event = threading.Event()
        self._inference_stop = threading.Event()
        self._inference_thread = None
        self._sync_thread = None
        self._swapping = False
        self._watchdog = None

    def start(self) -> None:
        s = self._settings

        # Frame buffer
        self._buffer = FrameBuffer(
            max_size=s.buffer_max_size,
            on_full=s.buffer_on_full,
        )

        # Detector + pipeline
        self._detector = YOLODetector(
            model_path=s.yolo_model_path,
            device=s.openvino_device,
            confidence_threshold=s.confidence_threshold,
        )
        self._pipeline = InferencePipeline(
            model=self._detector,
            frame_stride=s.frame_stride,
        )

        # Classifier
        self._classifier = AttributeClassifier(
            age_gender_model_path=s.age_gender_model_path,
            emotion_model_path=s.emotion_model_path,
            device=s.openvino_device,
        )
        # Emotion accumulator — tracks dominant emotion per track_id across frames
        self._emotion_accumulators: dict[str, EmotionAccumulator] = {}

        # Tracker (own session)
        tracker_session = SyncSessionProxy(self._session_factory())
        self._tracker = Tracker(tracker_session)

        # SyncWorker (own session)
        upload_fn = create_upload_fn(s.cloud_endpoint, s.cloud_api_key)
        sync_session = SyncSessionProxy(self._session_factory())
        self._sync_worker = SyncWorker(sync_session, upload_fn)

        # Camera capture
        self._camera = CameraCapture(
            source=s.camera_url,
            buffer=self._buffer,
        )

        # Start threads
        self._stop_event.clear()
        self._inference_stop.clear()
        self._camera.start()

        self._inference_thread = self._start_inference_thread()
        self._sync_thread = self._start_sync_thread()

        # Watchdog
        from app.monitoring.watchdog import ThreadWatchdog

        self._watchdog = ThreadWatchdog(
            max_restarts=s.watchdog_max_restarts,
            check_interval=s.watchdog_check_interval,
            on_crash=self._on_thread_crash,
        )
        self._watchdog.register("camera", self._camera.thread, self._start_camera)
        self._watchdog.register("inference", self._inference_thread, self._start_inference_thread)
        self._watchdog.register("sync", self._sync_thread, self._start_sync_thread)
        self._watchdog.start()

        _log.info("Orchestrator started — all components running")

    def stop(self) -> None:
        if self._watchdog:
            self._watchdog.stop()
        self._stop_event.set()
        self._inference_stop.set()
        self._camera.stop()
        if self._inference_thread:
            self._inference_thread.join(timeout=5.0)
        if self._sync_thread:
            self._sync_thread.join(timeout=5.0)
        _log.info("Orchestrator stopped")

    def _start_inference_thread(self) -> threading.Thread:
        t = threading.Thread(target=self._inference_loop, daemon=True)
        t.start()
        return t

    def _start_sync_thread(self) -> threading.Thread:
        t = threading.Thread(target=self._sync_loop, daemon=True)
        t.start()
        return t

    def _start_camera(self) -> threading.Thread:
        self._camera.stop()
        self._camera.start()
        return self._camera.thread

    def _on_thread_crash(self, component: str, error: str) -> None:
        _log.error("Thread crash detected: component=%s error=%s", component, error)

    def component_health(self) -> dict:
        """Check liveness of all managed threads."""
        result = {}
        if self._camera and self._camera.thread:
            result["camera"] = self._camera.thread.is_alive()
        else:
            result["camera"] = False
        result["inference"] = self._inference_thread.is_alive() if self._inference_thread else False
        result["sync"] = self._sync_thread.is_alive() if self._sync_thread else False
        return result

    def hot_swap_model(self, new_model_path: str) -> None:
        """Replace the YOLO model and restart the inference thread."""
        _log.info("Hot-swapping model to %s", new_model_path)
        self._swapping = True
        try:
            # Stop inference thread
            self._inference_stop.set()
            if self._inference_thread:
                self._inference_thread.join(timeout=10.0)

            # Rebuild detector + pipeline
            self._detector = YOLODetector(
                model_path=new_model_path,
                device=self._settings.openvino_device,
                confidence_threshold=self._settings.confidence_threshold,
            )
            self._pipeline = InferencePipeline(
                model=self._detector,
                frame_stride=self._settings.frame_stride,
            )

            # Restart inference thread
            self._inference_stop.clear()
            self._inference_thread = self._start_inference_thread()

            # Re-register with watchdog
            if self._watchdog:
                self._watchdog.register("inference", self._inference_thread, self._start_inference_thread)

            _log.info("Model hot-swap complete")
        finally:
            self._swapping = False

    def _inference_loop(self) -> None:
        frame_count = 0
        t0 = time.monotonic()
        while not self._stop_event.is_set() and not self._inference_stop.is_set():
            try:
                frame = self._buffer.get(timeout=1.0)
            except queue.Empty:
                continue

            detections = self._pipeline.push_frame(frame)
            now = datetime.now(timezone.utc)
            frame_count += 1

            if detections:
                _log.debug("Frame detections: count=%d", len(detections))

            for detection in detections:
                track_id = detection["track_id"]
                attrs = self._classifier.classify(frame, detection["bbox"])

                # Accumulate emotion per track_id; use dominant as the stored value
                if track_id not in self._emotion_accumulators:
                    self._emotion_accumulators[track_id] = EmotionAccumulator()
                acc = self._emotion_accumulators[track_id]
                acc.update(attrs["emotion"])

                detection.update({
                    "gender": attrs["gender"],
                    "age": attrs["age_group"],       # store bucket, not raw int
                    "emotion": acc.dominant(),        # most frequent so far
                })
                payload = self._pipeline.build_event_payload(detection, frame)
                event = self._tracker.process(payload, now)

                # Attach PK and timing fields — SyncWorker needs these for the DB row
                payload["event_id"] = event.event_id
                payload["entry_time"] = event.entry_time
                payload["last_seen"] = event.last_seen
                payload["exit_time"] = event.exit_time

                # Clean up accumulator when event closes (exit_time set = new visit)
                if event.exit_time is not None:
                    self._emotion_accumulators.pop(track_id, None)

                self._sync_worker.save_event(payload)

            # Log FPS every 100 frames
            if frame_count % 100 == 0:
                elapsed = time.monotonic() - t0
                fps = frame_count / elapsed if elapsed > 0 else 0
                _log.info("Inference FPS=%.1f, frames_processed=%d", fps, frame_count)

    def _sync_loop(self) -> None:
        interval = self._settings.sync_interval_seconds
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=interval)
            if not self._stop_event.is_set():
                _log.debug("Running sync_pending cycle")
                self._sync_worker.sync_pending()
                _log.debug("Sync cycle complete")
