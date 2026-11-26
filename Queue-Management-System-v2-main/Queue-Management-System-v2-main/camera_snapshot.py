"""
camera_snapshot.py -- the checkout picture for the web app's Live tab.

The checkout detector (Head-Detector or Fisheye-Detector) saves a clean frame
(no overlays) from the stream it already reads, every few seconds, to
snapshots/latest_checkout_clean.jpg. This module serves that file, so the
picture comes from the same camera config as detection: no separate camera
address, login or vendor-specific URL. (Until Nov 2026 it fetched
https://<ip>/snap.jpg from the Bosch camera directly, with its own hardcoded
IP and login, which broke with an RTSP streamer, a new IP or another camera.)

The file is read again only when it changes, and every client shares that read.
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

CLEAN_SNAPSHOT_NAME = "latest_checkout_clean.jpg"

_lock = threading.Lock()
_cache = {"key": None, "bytes": None, "etag": None}


def get_snapshot(path: Path, now: float | None = None) -> dict:
    """Returns {"bytes": jpeg_bytes, "age_seconds": float, "etag": str}.
    "bytes" is None when the detector has not saved a picture yet (or it cannot be read).
    age_seconds is the age of the file, so a stopped detector shows up as an old picture."""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        with _lock:
            if _cache["key"] != key:
                data = path.read_bytes()
                _cache.update(key=key, bytes=data, etag=hashlib.sha1(data).hexdigest())
            data, etag = _cache["bytes"], _cache["etag"]
    except OSError:
        return {"bytes": None, "age_seconds": None, "etag": None}
    now = time.time() if now is None else now
    return {"bytes": data, "age_seconds": max(0.0, now - st.st_mtime), "etag": etag}
