"""
TEST 1 — Tracking Logic (the heart of the system)
==================================================

Rules under test
----------------
- Each person inside the ROI receives a unique event ID.
- The event lifecycle timeout is 60 seconds.
- If the SAME physical person is detected again MORE THAN 60 s after their
  last_seen timestamp, the system MUST treat it as a NEW entrance, calling
  session.add() with a brand-new TrackingEvent object.
- If detected within the 60 s window, the existing event is updated (no new add).

Expected interface (to be implemented)
---------------------------------------
    from app.tracking.tracker import Tracker

    tracker = Tracker(session=<mocked SQLAlchemy session>)
    event = tracker.process(detection: dict, timestamp: datetime)

    detection = {
        "track_id"  : str,
        "bbox"      : [x, y, w, h],
        "confidence": float,
    }

All DB interactions are mocked — no real SQLite is needed.
"""

from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest

TIMEOUT_SECONDS = 60

_BASE_DETECTION = {
    "track_id": "obj-001",
    "bbox": [100, 100, 200, 200],
    "confidence": 0.91,
}


def _at(base: datetime, offset_seconds: int) -> datetime:
    return base + timedelta(seconds=offset_seconds)


def _get_tracker_class():
    try:
        from app.tracking.tracker import Tracker
        return Tracker
    except ImportError:
        pytest.fail(
            "Could not import app.tracking.tracker.Tracker — implement the class to make this test pass."
        )


@pytest.fixture()
def tracker(mock_session):
    Tracker = _get_tracker_class()
    return Tracker(session=mock_session)


# ---------------------------------------------------------------------------
# RED TEST — re-entry after timeout must create a NEW record
# ---------------------------------------------------------------------------
class TestReentryAfterTimeout:
    """
    GIVEN  a person (track_id='obj-001') processed at t=0
    WHEN   the same track_id appears again at t=65 s  (> 60 s timeout)
    THEN   session.add() must have been called TWICE with DISTINCT event objects.
    """

    def test_session_add_called_twice_after_reentry(self, tracker, mock_session):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t65 = _at(t0, 65)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t65)

        assert mock_session.add.call_count == 2, (
            f"Expected session.add() to be called 2 times (one per entrance), "
            f"but it was called {mock_session.add.call_count} time(s)."
        )

    def test_two_distinct_event_ids_are_persisted(self, tracker, mock_session):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t65 = _at(t0, 65)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t65)

        calls = mock_session.add.call_args_list
        first_event = calls[0].args[0]
        second_event = calls[1].args[0]

        assert first_event.event_id != second_event.event_id, (
            "Both detections share the same event_id — "
            "the system did NOT treat the re-entry as a new person."
        )

    def test_first_event_receives_exit_time_before_new_one_opens(
        self, tracker, mock_session
    ):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t65 = _at(t0, 65)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t65)

        first_event = mock_session.add.call_args_list[0].args[0]

        assert first_event.exit_time is not None, (
            "The first event should have exit_time set "
            "when the same person re-enters after the timeout."
        )

    def test_new_event_entry_time_equals_reentry_timestamp(
        self, tracker, mock_session
    ):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t65 = _at(t0, 65)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t65)

        second_event = mock_session.add.call_args_list[1].args[0]

        assert second_event.entry_time == t65, (
            f"The new event's entry_time should be the re-entry timestamp ({t65}), "
            f"got {second_event.entry_time!r}."
        )


# ---------------------------------------------------------------------------
# GREEN path — continuous presence within 60 s must NOT add a new record
# ---------------------------------------------------------------------------
class TestContinuousPresenceWithinTimeout:
    """
    GIVEN  a person detected at t=0
    WHEN   the same person is detected at t=30 s and t=59 s (within 60 s window)
    THEN   session.add() must be called exactly ONCE (no new record created).
    """

    def test_session_add_called_only_once_for_continuous_presence(
        self, tracker, mock_session
    ):
        t0 = datetime(2024, 6, 1, 12, 0, 0)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=_at(t0, 30))
        tracker.process(_BASE_DETECTION, timestamp=_at(t0, 59))

        assert mock_session.add.call_count == 1, (
            f"Expected session.add() called once for continuous presence, "
            f"got {mock_session.add.call_count}."
        )

    def test_last_seen_is_updated_on_each_detection_within_window(
        self, tracker, mock_session
    ):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t30 = _at(t0, 30)

        event = tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t30)

        assert event.last_seen == t30, (
            f"last_seen should be updated to t=30 s, got {event.last_seen!r}."
        )


# ---------------------------------------------------------------------------
# Boundary condition — exactly at 60 s vs 61 s
# ---------------------------------------------------------------------------
class TestBoundaryCondition:
    """The timeout is STRICTLY > 60 s. Detection at exactly 60 s is still valid."""

    def test_detection_at_exactly_60s_does_not_create_new_event(
        self, tracker, mock_session
    ):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t60 = _at(t0, TIMEOUT_SECONDS)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t60)

        assert mock_session.add.call_count == 1, (
            "A detection at exactly the 60 s boundary should NOT create a new event."
        )

    def test_detection_at_61s_creates_new_event(self, tracker, mock_session):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t61 = _at(t0, TIMEOUT_SECONDS + 1)

        tracker.process(_BASE_DETECTION, timestamp=t0)
        tracker.process(_BASE_DETECTION, timestamp=t61)

        assert mock_session.add.call_count == 2, (
            "A detection 1 second past the timeout MUST create a new event."
        )


# ---------------------------------------------------------------------------
# Multiple independent people in the ROI at the same time
# ---------------------------------------------------------------------------
class TestMultiplePeopleSimultaneously:

    def test_each_person_gets_independent_event(self, tracker, mock_session):
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        person_a = {**_BASE_DETECTION, "track_id": "obj-001"}
        person_b = {**_BASE_DETECTION, "track_id": "obj-002"}

        tracker.process(person_a, timestamp=t0)
        tracker.process(person_b, timestamp=t0)

        assert mock_session.add.call_count == 2

        event_a = mock_session.add.call_args_list[0].args[0]
        event_b = mock_session.add.call_args_list[1].args[0]

        assert event_a.event_id != event_b.event_id, (
            "Two different track_ids must produce distinct event_ids."
        )

    def test_timeout_is_tracked_independently_per_person(
        self, tracker, mock_session
    ):
        """Person A timing out must not affect Person B's active event.

        B is detected at t0 and at t30 (continuously present).
        A is detected only at t0, then again at t65 (gap > 60 s → new event).
        At t65, B's last_seen is t30, so the gap is only 35 s — no new event for B.
        """
        t0 = datetime(2024, 6, 1, 12, 0, 0)
        t30 = _at(t0, 30)
        t65 = _at(t0, 65)

        person_a = {**_BASE_DETECTION, "track_id": "obj-001"}
        person_b = {**_BASE_DETECTION, "track_id": "obj-002"}

        tracker.process(person_a, timestamp=t0)
        tracker.process(person_b, timestamp=t0)
        tracker.process(person_b, timestamp=t30)  # B continuously present
        tracker.process(person_a, timestamp=t65)  # A: gap=65 s > 60 s → new entrance
        tracker.process(person_b, timestamp=t65)  # B: gap=35 s ≤ 60 s → still active

        # A: 2 events (add at t0 + add at t65); B: 1 event (add at t0) → total 3
        assert mock_session.add.call_count == 3, (
            f"Expected 3 session.add() calls (2 for A, 1 for B), "
            f"got {mock_session.add.call_count}."
        )
