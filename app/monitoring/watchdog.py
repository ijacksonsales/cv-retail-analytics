"""Thread watchdog — monitors and auto-restarts crashed threads."""

import logging
import threading
from typing import Callable, Optional

_log = logging.getLogger("cvr.watchdog")


class ThreadWatchdog:
    """Monitors registered threads and restarts them on failure."""

    def __init__(
        self,
        max_restarts: int = 5,
        check_interval: float = 10.0,
        on_crash: Optional[Callable[[str, str], None]] = None,
    ):
        self._max_restarts = max_restarts
        self._check_interval = check_interval
        self._on_crash = on_crash
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        # {name: {"thread": Thread, "restart_fn": callable, "restart_count": int}}
        self._watched: dict[str, dict] = {}

    def register(self, name: str, thread: threading.Thread, restart_fn: Callable) -> None:
        with self._lock:
            self._watched[name] = {
                "thread": thread,
                "restart_fn": restart_fn,
                "restart_count": 0,
            }

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        _log.info("Watchdog started, check_interval=%.1fs, max_restarts=%d",
                   self._check_interval, self._max_restarts)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        _log.info("Watchdog stopped")

    def get_status(self) -> dict:
        with self._lock:
            return {
                name: {
                    "alive": info["thread"].is_alive() if info["thread"] else False,
                    "restart_count": info["restart_count"],
                }
                for name, info in self._watched.items()
            }

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=self._check_interval)
            if self._stop_event.is_set():
                break
            self._monitor_loop_once()

    def _monitor_loop_once(self) -> None:
        """Single check cycle — also used by tests."""
        with self._lock:
            for name, info in self._watched.items():
                thread = info["thread"]
                if thread is not None and not thread.is_alive():
                    if info["restart_count"] >= self._max_restarts:
                        _log.error("Max restarts reached for %s (%d), not restarting",
                                   name, self._max_restarts)
                        continue
                    _log.warning("Thread %s is dead, restarting (attempt %d/%d)",
                                 name, info["restart_count"] + 1, self._max_restarts)
                    error_msg = f"Thread {name} died unexpectedly"
                    if self._on_crash:
                        self._on_crash(name, error_msg)
                    try:
                        new_thread = info["restart_fn"]()
                        info["thread"] = new_thread
                        info["restart_count"] += 1
                    except Exception as exc:
                        _log.error("Failed to restart %s: %s", name, exc)
