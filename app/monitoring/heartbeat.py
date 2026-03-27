"""Heartbeat worker — periodically POSTs device status to a cloud endpoint."""

import logging
import platform
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import httpx

_log = logging.getLogger("cvr.heartbeat")


class HeartbeatWorker:
    """Sends periodic heartbeat POSTs to a cloud endpoint."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        device_id: str,
        interval: int = 60,
        hardware_monitor=None,
        health_checker: Optional[Callable[[], dict]] = None,
    ):
        self._endpoint = endpoint
        self._api_key = api_key
        self._device_id = device_id
        self._interval = interval
        self._hardware_monitor = hardware_monitor
        self._health_checker = health_checker
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start_time = time.monotonic()
        self._model_version: str = "unknown"
        self._last_crash: Optional[dict] = None
        self._client: Optional[httpx.Client] = None

    def start(self) -> None:
        if not self._endpoint or not self._api_key:
            _log.info("Heartbeat disabled — no endpoint configured")
            return
        self._client = httpx.Client(timeout=10.0)
        self._stop_event.clear()
        self._start_time = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        _log.info("Heartbeat worker started, interval=%ds", self._interval)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._client:
            self._client.close()
        _log.info("Heartbeat worker stopped")

    def report_crash(self, component: str, error: str) -> None:
        self._last_crash = {
            "component": component,
            "error": error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def set_model_version(self, version: str) -> None:
        self._model_version = version

    def _build_payload(self) -> dict:
        payload = {
            "device_id": self._device_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "uptime_seconds": round(time.monotonic() - self._start_time, 1),
            "os": platform.platform(),
            "model_version": self._model_version,
            "hardware": {},
            "components": {},
            "last_crash": self._last_crash,
        }
        if self._hardware_monitor:
            payload["hardware"] = self._hardware_monitor.to_dict()
        if self._health_checker:
            payload["components"] = self._health_checker()
        return payload

    def _loop(self) -> None:
        headers = {
            "apikey": self._api_key,
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal,resolution=merge-duplicates",
        }
        while not self._stop_event.is_set():
            try:
                payload = self._build_payload()
                response = self._client.post(
                    self._endpoint, json=payload, headers=headers,
                )
                response.raise_for_status()
                _log.debug("Heartbeat sent successfully")
            except Exception as exc:
                _log.warning("Heartbeat POST failed: %s", exc)
            self._stop_event.wait(timeout=self._interval)
