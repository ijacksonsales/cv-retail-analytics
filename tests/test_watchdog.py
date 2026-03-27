"""Tests for thread watchdog (app/monitoring/watchdog.py). MagicMock only."""

from unittest.mock import MagicMock, patch

from app.monitoring.watchdog import ThreadWatchdog


class TestWatchdogRestart:
    def test_restart_called_when_thread_dead(self):
        dead_thread = MagicMock()
        dead_thread.is_alive.return_value = False

        new_thread = MagicMock()
        new_thread.is_alive.return_value = True
        restart_fn = MagicMock(return_value=new_thread)

        watchdog = ThreadWatchdog(max_restarts=5, check_interval=1.0)
        watchdog.register("test_thread", dead_thread, restart_fn)

        # Simulate one check cycle
        watchdog._monitor_loop_once()

        restart_fn.assert_called_once()

    def test_max_restarts_enforced(self):
        dead_thread = MagicMock()
        dead_thread.is_alive.return_value = False
        restart_fn = MagicMock(return_value=dead_thread)

        watchdog = ThreadWatchdog(max_restarts=2, check_interval=1.0)
        watchdog.register("test_thread", dead_thread, restart_fn)
        watchdog._watched["test_thread"]["restart_count"] = 2

        # Simulate one check cycle — should NOT restart
        watchdog._monitor_loop_once()

        restart_fn.assert_not_called()

    def test_on_crash_callback_called(self):
        dead_thread = MagicMock()
        dead_thread.is_alive.return_value = False
        new_thread = MagicMock()
        restart_fn = MagicMock(return_value=new_thread)
        on_crash = MagicMock()

        watchdog = ThreadWatchdog(max_restarts=5, on_crash=on_crash)
        watchdog.register("inference", dead_thread, restart_fn)

        watchdog._monitor_loop_once()

        on_crash.assert_called_once()
        args = on_crash.call_args[0]
        assert args[0] == "inference"

    def test_alive_thread_not_restarted(self):
        alive_thread = MagicMock()
        alive_thread.is_alive.return_value = True
        restart_fn = MagicMock()

        watchdog = ThreadWatchdog(max_restarts=5)
        watchdog.register("test_thread", alive_thread, restart_fn)

        watchdog._monitor_loop_once()

        restart_fn.assert_not_called()


class TestWatchdogStatus:
    def test_get_status(self):
        thread = MagicMock()
        thread.is_alive.return_value = True

        watchdog = ThreadWatchdog()
        watchdog.register("camera", thread, MagicMock())

        status = watchdog.get_status()
        assert status["camera"]["alive"] is True
        assert status["camera"]["restart_count"] == 0
