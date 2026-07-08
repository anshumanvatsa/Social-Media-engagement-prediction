"""
prediction_service.py
=====================
Flask bridge that calls the Phase 2 FastAPI microservice from inside DG-Social.
Drop this file into DG-Social's services/shared/ directory.

Location (this repo) : d:/dg-social/phase2/services/prediction_service.py
Location (in Deuglo) : dg-social/services/shared/prediction_service.py

Usage in DG-Social Flask routes:
    from services.shared.prediction_service import predict_engagement

    result = predict_engagement(
        platform      = "instagram",
        post_type     = "Video",
        post_hour     = 19,
        post_weekday  = 3,
        has_media     = 1,
        is_video      = 1,
        is_paid       = 0,
        caption_length= 45,
        hashtag_count = 12,
        follower_count= 45000,
    )
    # result = {"label": "HIGH", "confidence": 0.82, "reasons": [...], "recommendation": "..."}
    # On failure: result = None  (never raises — prediction failure must not block publishing)
"""

import os
import logging
import httpx

log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
PHASE2_API_URL = os.getenv("PHASE2_API_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{PHASE2_API_URL}/predict"
TIMEOUT_SECONDS  = 5.0   # must stay under 2s SRS requirement with buffer


def predict_engagement(
    platform:       str,
    post_type:      str,
    post_hour:      int,
    post_weekday:   int,
    has_media:      int  = 1,
    is_video:       int  = 0,
    is_paid:        int  = 0,
    caption_length: int  = 0,
    hashtag_count:  int  = 0,
    follower_count: int  = 0,
) -> dict | None:
    """
    Call the Phase 2 FastAPI prediction service.

    Returns:
        dict with keys: label, confidence, reasons, recommendation, engagement_class
        None if the service is unavailable (caller must handle gracefully)
    """
    payload = {
        "platform":       platform,
        "post_type":      post_type,
        "post_hour":      post_hour,
        "post_weekday":   post_weekday,
        "has_media":      has_media,
        "is_video":       is_video,
        "is_paid":        is_paid,
        "caption_length": caption_length,
        "hashtag_count":  hashtag_count,
        "follower_count": follower_count,
    }

    try:
        response = httpx.post(
            PREDICT_ENDPOINT,
            json    = payload,
            timeout = TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()

    except httpx.TimeoutException:
        log.warning("Phase 2 prediction service timed out — returning None")
        return None

    except httpx.HTTPStatusError as e:
        log.warning(f"Phase 2 service returned {e.response.status_code} — returning None")
        return None

    except Exception as e:
        log.error(f"Phase 2 prediction service error: {e} — returning None")
        return None


def get_service_status() -> dict:
    """Check if the Phase 2 API is healthy. Use for admin dashboard."""
    try:
        response = httpx.get(f"{PHASE2_API_URL}/status", timeout=3.0)
        return response.json()
    except Exception:
        return {"status": "unavailable"}
