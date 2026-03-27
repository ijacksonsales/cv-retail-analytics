from datetime import datetime
from typing import Dict

from app.models.event import TrackingEvent

TIMEOUT_SECONDS = 60


class Tracker:
    """
    Maintains one active TrackingEvent per track_id.

    Timeout rule (gap-based):
        If the gap between the last detection and the new one is STRICTLY
        greater than TIMEOUT_SECONDS, the current event is closed
        (exit_time set) and a new event is created.
        A gap of exactly TIMEOUT_SECONDS is still within the window.
    """

    def __init__(self, session):
        self._session = session
        self._active: Dict[str, TrackingEvent] = {}

    def process(self, detection: dict, timestamp: datetime) -> TrackingEvent:
        track_id = detection["track_id"]
        active = self._active.get(track_id)

        if active is not None:
            gap = (timestamp - active.last_seen).total_seconds()

            if gap > TIMEOUT_SECONDS:
                # Close the current event
                active.exit_time = timestamp

                # Open a new event
                new_event = TrackingEvent.create(track_id, timestamp)
                self._active[track_id] = new_event
                self._session.add(new_event)
                self._session.commit()
                return new_event

            # Still within the window — update last_seen in-place
            active.last_seen = timestamp
            return active

        # First detection for this track_id
        event = TrackingEvent.create(track_id, timestamp)
        self._active[track_id] = event
        self._session.add(event)
        self._session.commit()
        return event
