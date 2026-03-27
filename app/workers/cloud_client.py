import logging
from typing import Callable, Union

import httpx

_log = logging.getLogger("cvr.sync")

_KNOWN_FIELDS = (
    "event_id", "track_id", "entry_time", "last_seen", "exit_time",
    "pending_sync", "bbox", "confidence", "gender", "age", "emotion",
)

# PostgREST-compatible headers:
#   apikey        — required for all requests
#   Authorization — Bearer token (same key)
#   Prefer        — return=minimal avoids fetching the inserted row back
#                   resolution=merge-duplicates enables upsert on PK conflict
#                   (same event_id may be sent multiple times as last_seen updates)
_POSTGREST_PREFER = "return=minimal,resolution=merge-duplicates"


def _to_dict(data: Union[dict, object]) -> dict:
    """Extract known fields from a dict or attribute-bearing object."""
    if isinstance(data, dict):
        return {k: data[k] for k in _KNOWN_FIELDS if k in data}
    return {k: getattr(data, k) for k in _KNOWN_FIELDS if hasattr(data, k)}


def create_upload_fn(endpoint: str, api_key: str) -> Callable:
    """
    Return a closure that upserts an event row to a PostgREST-compatible API.

    endpoint : full REST table URL, e.g.
               https://your-api.example.com/rest/v1/tracking_events
    api_key  : API key for authentication (CVR_CLOUD_API_KEY)
    """
    if not endpoint or not api_key:
        # No cloud configured — return a no-op so offline mode works silently
        def _noop(data):
            raise RuntimeError("Cloud endpoint not configured")
        return _noop

    client = httpx.Client(timeout=10.0)
    headers = {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Prefer": _POSTGREST_PREFER,
    }

    def upload(data: Union[dict, object]) -> None:
        payload = _to_dict(data)
        # Serialize datetime → ISO 8601 string (PostgreSQL accepts this)
        for key, value in payload.items():
            if hasattr(value, "isoformat"):
                payload[key] = value.isoformat()
        # Remove pending_sync — internal field, not meaningful in cloud
        payload.pop("pending_sync", None)
        response = client.post(endpoint, json=payload, headers=headers)
        response.raise_for_status()
        _log.info("Cloud upload success, event_id=%s, status=%d",
                   payload.get("event_id"), response.status_code)

    return upload
