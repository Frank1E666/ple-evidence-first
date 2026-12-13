"""Admission control for model requests; no model or platform dependencies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestWindow:
    wrap_up: bool
    timeout: float


def request_window(
    seconds_left: float | None,
    *,
    wrap_up_seconds: float = 240,
    flush_seconds: float = 10,
    minimum_request_seconds: float = 5,
    maximum_request_seconds: float = 1800,
) -> RequestWindow | None:
    """Reserve time for final protocol messages, not for new tool work.

    A minimum request duration is an admission threshold, not a prediction that
    the model can finish. The platform's task deadline remains authoritative.
    """
    if seconds_left is None:
        return RequestWindow(False, maximum_request_seconds)
    if seconds_left < flush_seconds + minimum_request_seconds:
        return None
    wrap_up = seconds_left < wrap_up_seconds + minimum_request_seconds
    available = seconds_left - (flush_seconds if wrap_up else wrap_up_seconds)
    return RequestWindow(wrap_up, min(maximum_request_seconds, available))


def retry_wait(seconds_left: float | None, proposed_wait: float) -> float | None:
    """Leave 5 s for the next request and 10 s for protocol completion."""
    if seconds_left is None:
        return proposed_wait
    available = seconds_left - 15
    if available < 0:
        return None
    return min(proposed_wait, available)
