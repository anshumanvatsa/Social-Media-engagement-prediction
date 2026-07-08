"""
schemas.py
==========
Pydantic v2 request and response models for the Phase 2 prediction API.
All fields use pre-publication inputs only — nothing that requires a post to be live.

Location : d:/dg-social/phase2/schemas.py
Used by  : prediction_api.py
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


# ════════════════════════════════════════════════════════════════
#  REQUEST MODELS
# ════════════════════════════════════════════════════════════════

class PredictRequest(BaseModel):
    """
    All fields a content manager knows BEFORE publishing a post.
    No post-publication metrics (views, likes, shares) are accepted.
    """
    platform: Literal["facebook", "instagram", "tiktok", "twitter", "youtube", "linkedin"] = Field(
        ..., description="Social media platform"
    )
    post_type: Literal["Photo", "Video", "Text", "Link", "Reel", "Status", "Short"] = Field(
        ..., description="Type of post content"
    )
    post_hour: int = Field(
        ..., ge=0, le=23, description="Hour of day the post is scheduled (0-23, 24h format)"
    )
    post_weekday: int = Field(
        ..., ge=1, le=7, description="Day of week (1=Monday, 7=Sunday)"
    )
    has_media: int = Field(
        ..., ge=0, le=1, description="1 if post contains image or video, 0 if text-only"
    )
    is_video: int = Field(
        ..., ge=0, le=1, description="1 if post is a video/reel, 0 otherwise"
    )
    is_paid: int = Field(
        0, ge=0, le=1, description="1 if paid promotion is enabled, 0 for organic (default: 0)"
    )
    caption_length: int = Field(
        0, ge=0, description="Word count of the post caption (0 if unknown)"
    )
    hashtag_count: int = Field(
        0, ge=0, description="Number of hashtags in the post"
    )
    follower_count: int = Field(
        0, ge=0, description="Page/account follower count at time of posting (0 if unknown)"
    )

    @field_validator("post_type")
    @classmethod
    def normalise_post_type(cls, v):
        # Reel and Short → Video for model consistency
        if v in ("Reel", "Short"):
            return "Video"
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "platform": "instagram",
                    "post_type": "Reel",
                    "post_hour": 19,
                    "post_weekday": 3,
                    "has_media": 1,
                    "is_video": 1,
                    "is_paid": 0,
                    "caption_length": 45,
                    "hashtag_count": 12,
                    "follower_count": 45000,
                }
            ]
        }
    }


# ════════════════════════════════════════════════════════════════
#  RESPONSE MODELS
# ════════════════════════════════════════════════════════════════

class PredictResponse(BaseModel):
    """Full prediction response returned to the client."""
    engagement_class: int = Field(..., description="0=LOW, 1=HIGH")
    label:            str = Field(..., description="'HIGH' or 'LOW'")
    confidence:       float = Field(..., description="Model confidence score (0.0–1.0)")
    reasons:          List[str] = Field(..., description="Top 3 SHAP-driven plain-English reasons")
    recommendation:   str = Field(..., description="Single actionable recommendation")
    platform:         str = Field(..., description="Platform echo for frontend routing")
    model_version:    str = Field("1.0-prepub", description="Model version identifier")


class ModelStatusResponse(BaseModel):
    """Response for GET /status endpoint."""
    status:         str
    model_name:     str
    model_version:  str
    feature_count:  int
    training_date:  Optional[str] = None
    test_f1:        Optional[float] = None
    test_auc:       Optional[float] = None
    note:           str = "Pre-publication features only. No post-publication data leakage."


class RetrainResponse(BaseModel):
    """Response for POST /retrain endpoint."""
    status:     str
    message:    str
    new_f1:     Optional[float] = None
    new_auc:    Optional[float] = None


class ErrorResponse(BaseModel):
    """Standard error response."""
    error:   str
    detail:  Optional[str] = None
    code:    int
