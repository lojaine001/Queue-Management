"""Camera snapshots (checkout: live JPEG with ETag; entrance: last saved image)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

import camera_snapshot

from ..settings import SNAP_DIR

router = APIRouter()


@router.get("/snapshot/checkout")
def snapshot_checkout(request: Request, format: str = None):
    if format == "json":
        # Legacy JSON form, kept for IQMSManager compatibility until it is
        # updated to the new binary endpoint too.
        import base64
        p = SNAP_DIR / "latest_checkout.jpg"
        if not p.exists():
            return {"image": None}
        with open(str(p), "rb") as f:
            data = base64.b64encode(f.read()).decode()
        return {"image": f"data:image/jpeg;base64,{data}"}

    result = camera_snapshot.get_snapshot(SNAP_DIR / camera_snapshot.CLEAN_SNAPSHOT_NAME)
    if result["bytes"] is None:
        raise HTTPException(status_code=503, detail="Checkout camera unavailable")
    headers = {"ETag": result["etag"], "X-Snapshot-Age": str(round(result["age_seconds"], 1))}
    if request.headers.get("if-none-match") == result["etag"]:
        # The age goes on the 304 too: an unchanged picture is how a stopped detector looks.
        return Response(status_code=304, headers=headers)
    return Response(
        content=result["bytes"],
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache", **headers},
    )


@router.get("/snapshot/entrance")
def snapshot_entrance():
    import base64
    p = SNAP_DIR / "latest_entrance.jpg"
    if not p.exists():
        return {"image": None}
    with open(str(p), "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"image": f"data:image/jpeg;base64,{data}"}
