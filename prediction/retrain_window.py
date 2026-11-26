"""When a cached arrival model counts as fresh: age limit, or a nightly retraining window.

Without a window (MODEL_RETRAIN_WINDOW=off) a model is fresh while it is younger than
MODEL_MAX_AGE_HOURS, so it retrains at whatever time that age runs out (the old rule).
With a window such as "01:00-05:00" (store time) a model only goes stale inside the
window, when it has not been trained since the window opened. Outside the window it is
reused, unless it is older than the hard limit (for example the server was off at night).
No external dependencies, so it is importable by tests without the ML stack.
"""
from __future__ import annotations
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

_OFF = {"", "off", "none", "0", "false", "no"}


def parse_window(text):
    """'01:00-05:00' -> (time(1), time(5)); empty or 'off' -> None. May cross midnight."""
    text = (text or "").strip().lower()
    if text in _OFF:
        return None
    try:
        start, end = (time.fromisoformat(part.strip()) for part in text.split("-"))
    except ValueError:
        raise ValueError(f"MODEL_RETRAIN_WINDOW must look like 01:00-05:00, got {text!r}") from None
    if start == end:
        raise ValueError("MODEL_RETRAIN_WINDOW start and end must differ")
    return start, end


def window_start(now_local: datetime, window):
    """Start of the window that contains now_local (aware, store time), or None outside it."""
    start, end = window
    for day in (now_local.date(), now_local.date() - timedelta(days=1)):
        opened = datetime.combine(day, start, tzinfo=now_local.tzinfo)
        closed = datetime.combine(day if end > start else day + timedelta(days=1), end, tzinfo=now_local.tzinfo)
        if opened <= now_local < closed:
            return opened
    return None


def model_is_fresh(trained_ts: float, now_ts: float, max_age_hours: float, window=None,
                   hard_max_age_hours: float = 48, tz: str = "Europe/Paris") -> bool:
    age = now_ts - trained_ts
    if window is None:
        return age < max_age_hours * 3600
    if age >= hard_max_age_hours * 3600:
        return False
    opened = window_start(datetime.fromtimestamp(now_ts, ZoneInfo(tz)), window)
    return opened is None or trained_ts >= opened.timestamp()
