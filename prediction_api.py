"""
prediction_api.py
=================
FastAPI microservice for the DG-Social Phase 2 Pre-Publication Engagement Predictor.

Endpoints
---------
POST /predict          — predict engagement class for a draft post
GET  /status           — model health and metadata
POST /retrain          — retrain model on latest data (API-key protected)
GET  /                 — API info / health check

Location : d:/dg-social/phase2/prediction_api.py
Run      : uvicorn prediction_api:app --host 0.0.0.0 --port 8000 --reload
Docs     : http://localhost:8000/docs
"""

import os
import sys
import json
import time
import logging
import traceback
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import joblib
import shap
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    BEST_MODEL_PATH, MODEL_RESULTS_PATH,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    OUTPUTS_DIR, RANDOM_STATE,
)
from schemas import (
    PredictRequest, PredictResponse,
    ModelStatusResponse, RetrainResponse,
)
from reason_generator import build_full_explanation

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Environment ───────────────────────────────────────────────────────────────
RETRAIN_API_KEY = os.getenv("RETRAIN_API_KEY", "dg-social-retrain-secret")
MODEL_VERSION   = "1.0-prepub"


# ════════════════════════════════════════════════════════════════
#  APP SETUP
# ════════════════════════════════════════════════════════════════
app = FastAPI(
    title       = "DG-Social Engagement Predictor",
    description = (
        "Pre-publication engagement prediction for social media posts. "
        "Accepts only features available BEFORE a post goes live. "
        "Returns HIGH/LOW prediction, confidence, SHAP reasons, and one recommendation."
    ),
    version     = MODEL_VERSION,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],    # tighten in production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ════════════════════════════════════════════════════════════════
#  MODEL LOADING  (loaded once at startup)
# ════════════════════════════════════════════════════════════════
class ModelStore:
    pipeline:    Optional[object] = None
    explainer:   Optional[object] = None
    results:     Optional[dict]   = None
    loaded_at:   Optional[str]    = None
    feature_names: list           = []


store = ModelStore()


def _get_feature_names():
    engineered_num = [
        "log_follower_count", "log_caption_length",
        "video_x_peak", "paid_x_weekend", "media_x_hashtag",
    ]
    cat_cols = CATEGORICAL_FEATURES + ["hour_bin"]
    num_cols = NUMERICAL_FEATURES + engineered_num
    return cat_cols + num_cols


def load_model() -> bool:
    """Load pipeline and build SHAP explainer. Returns True if successful."""
    if not os.path.exists(BEST_MODEL_PATH):
        log.warning(f"Model file not found: {BEST_MODEL_PATH}")
        return False
    try:
        store.pipeline      = joblib.load(BEST_MODEL_PATH)
        store.feature_names = _get_feature_names()
        store.loaded_at     = datetime.utcnow().isoformat()

        # Build SHAP explainer from the classifier inside the pipeline
        clf                 = store.pipeline.named_steps["clf"]
        store.explainer     = shap.TreeExplainer(clf)
        log.info(f"Model loaded: {type(clf).__name__}")

        # Load results JSON if available
        if os.path.exists(MODEL_RESULTS_PATH):
            with open(MODEL_RESULTS_PATH) as f:
                store.results = json.load(f)
        return True
    except Exception as e:
        log.error(f"Model load failed: {e}")
        return False


@app.on_event("startup")
def startup():
    success = load_model()
    if success:
        log.info("Prediction API ready.")
    else:
        log.warning("API started WITHOUT a loaded model. /predict will return 503.")


# ════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING  (mirrors train.py exactly)
# ════════════════════════════════════════════════════════════════
PEAK_HOURS = set(range(8, 11)) | set(range(12, 15)) | set(range(18, 23))


def engineer_single_row(req: PredictRequest) -> pd.DataFrame:
    """Convert a PredictRequest into a feature-engineered single-row DataFrame."""
    hour = req.post_hour
    day  = req.post_weekday

    # Derived booleans
    is_weekend   = int(day in [6, 7])
    is_peak_hour = int(hour in PEAK_HOURS)

    # Hour bin
    if hour <= 5:
        hour_bin = "night"
    elif hour <= 11:
        hour_bin = "morning"
    elif hour <= 17:
        hour_bin = "afternoon"
    else:
        hour_bin = "evening"

    # Interaction features
    video_x_peak    = req.is_video  * is_peak_hour
    paid_x_weekend  = req.is_paid   * is_weekend
    media_x_hashtag = req.has_media * req.hashtag_count

    # Log transforms
    log_follower_count = np.log1p(req.follower_count)
    log_caption_length = np.log1p(req.caption_length)

    row = {
        # Categorical
        "platform":          req.platform,
        "post_type":         req.post_type,
        "hour_bin":          hour_bin,
        # Base numerical
        "post_hour":         hour,
        "post_weekday":      day,
        "is_weekend":        is_weekend,
        "is_peak_hour":      is_peak_hour,
        "has_media":         req.has_media,
        "is_video":          req.is_video,
        "is_paid":           req.is_paid,
        "caption_length":    req.caption_length,
        "hashtag_count":     req.hashtag_count,
        "follower_count":    req.follower_count,
        # Engineered numerical
        "log_follower_count": log_follower_count,
        "log_caption_length": log_caption_length,
        "video_x_peak":       video_x_peak,
        "paid_x_weekend":     paid_x_weekend,
        "media_x_hashtag":    media_x_hashtag,
    }
    return pd.DataFrame([row])[store.feature_names]


# ════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ════════════════════════════════════════════════════════════════

@app.get("/", tags=["Health"])
def root():
    return {
        "service":  "DG-Social Engagement Predictor",
        "version":  MODEL_VERSION,
        "status":   "ready" if store.pipeline else "model_not_loaded",
        "docs":     "/docs",
    }


@app.get("/status", response_model=ModelStatusResponse, tags=["Health"])
def get_status():
    if not store.pipeline:
        return ModelStatusResponse(
            status        = "unavailable",
            model_name    = "none",
            model_version = MODEL_VERSION,
            feature_count = 0,
            note          = "Model not loaded. Run train.py first.",
        )
    clf       = store.pipeline.named_steps["clf"]
    test_f1   = store.results.get("test_metrics", {}).get("f1")   if store.results else None
    test_auc  = store.results.get("test_metrics", {}).get("auc_roc") if store.results else None

    return ModelStatusResponse(
        status        = "ready",
        model_name    = type(clf).__name__,
        model_version = MODEL_VERSION,
        feature_count = len(store.feature_names),
        training_date = store.loaded_at,
        test_f1       = test_f1,
        test_auc      = test_auc,
        note          = "Pre-publication features only. No post-publication data leakage.",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    """
    Predict engagement class for a draft post using only pre-publication features.
    Returns: HIGH/LOW prediction, confidence score, 3 SHAP reasons, 1 recommendation.
    """
    if not store.pipeline:
        raise HTTPException(
            status_code = 503,
            detail      = "Model not loaded. Prediction service unavailable.",
        )

    try:
        t0      = time.time()

        # Build feature row
        X       = engineer_single_row(req)

        # Preprocess
        pre     = store.pipeline.named_steps["pre"]
        X_trans = pre.transform(X)

        # Predict
        clf          = store.pipeline.named_steps["clf"]
        pred_class   = int(clf.predict(X_trans)[0])
        proba        = clf.predict_proba(X_trans)[0]
        confidence   = float(proba[pred_class])

        # SHAP values for this single prediction
        shap_vals = store.explainer.shap_values(X_trans)
        # Normalise shape across model types
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]               # LightGBM: class 1
        elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]         # RandomForest: class 1 slice
        shap_row  = shap_vals[0] if len(shap_vals.shape) > 1 else shap_vals

        # Map feature names → SHAP values
        shap_dict = dict(zip(store.feature_names, shap_row.tolist()))

        # Build explanation
        explanation = build_full_explanation(
            shap_dict  = shap_dict,
            input_data = req.model_dump(),
            prediction = pred_class,
            confidence = confidence,
        )

        elapsed = round((time.time() - t0) * 1000, 1)
        log.info(
            f"Predicted {explanation['label']} ({confidence:.2%}) "
            f"for {req.platform}/{req.post_type} in {elapsed}ms"
        )

        return PredictResponse(
            engagement_class = pred_class,
            label            = explanation["label"],
            confidence       = explanation["confidence"],
            reasons          = explanation["reasons"],
            recommendation   = explanation["recommendation"],
            platform         = req.platform,
            model_version    = MODEL_VERSION,
        )

    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Prediction error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/retrain", response_model=RetrainResponse, tags=["Admin"])
def retrain(x_api_key: str = Header(...)):
    """
    Trigger model retraining. Protected by X-API-Key header.
    Uses the latest combined_dataset.csv automatically.
    """
    if x_api_key != RETRAIN_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")

    try:
        import subprocess
        result = subprocess.run(
            ["python", "train.py"],
            capture_output=True, text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            timeout=1800,    # 30 minute timeout
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-500:])

        # Reload model after training
        success = load_model()
        if not success:
            raise RuntimeError("Model reload failed after training")

        test_f1  = store.results.get("test_metrics", {}).get("f1")  if store.results else None
        test_auc = store.results.get("test_metrics", {}).get("auc_roc") if store.results else None

        return RetrainResponse(
            status  = "success",
            message = "Model retrained and reloaded successfully.",
            new_f1  = test_f1,
            new_auc = test_auc,
        )
    except Exception as e:
        log.error(f"Retrain failed: {e}")
        raise HTTPException(status_code=500, detail=f"Retrain failed: {str(e)}")


# ════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    from config import API_HOST, API_PORT
    uvicorn.run("prediction_api:app", host=API_HOST, port=API_PORT, reload=True)
