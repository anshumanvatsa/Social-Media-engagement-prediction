-- Migration 008: Predictions Table
-- DG-Social Phase 2 — Pre-Publication Engagement Predictor
-- Run this on your PostgreSQL instance before deploying the prediction API.
--
-- Location: d:/dg-social/phase2/migrations/008_predictions_table.sql

BEGIN;

-- ── predictions table ─────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS predictions (
    id                  SERIAL PRIMARY KEY,

    -- Link to the draft post (FK to your existing drafts table)
    draft_id            INTEGER NOT NULL,

    -- Platform and post metadata (echoed from request for auditability)
    platform            VARCHAR(20)     NOT NULL,
    post_type           VARCHAR(20)     NOT NULL,
    post_hour           SMALLINT        NOT NULL CHECK (post_hour BETWEEN 0 AND 23),
    post_weekday        SMALLINT        NOT NULL CHECK (post_weekday BETWEEN 1 AND 7),
    hashtag_count       SMALLINT        NOT NULL DEFAULT 0,
    has_media           BOOLEAN         NOT NULL DEFAULT FALSE,
    is_video            BOOLEAN         NOT NULL DEFAULT FALSE,
    is_paid             BOOLEAN         NOT NULL DEFAULT FALSE,
    caption_length      INTEGER         NOT NULL DEFAULT 0,
    follower_count      INTEGER         NOT NULL DEFAULT 0,

    -- Prediction output
    engagement_class    SMALLINT        NOT NULL CHECK (engagement_class IN (0, 1)),
    label               VARCHAR(4)      NOT NULL CHECK (label IN ('HIGH', 'LOW')),
    confidence          NUMERIC(5, 4)   NOT NULL,

    -- SHAP explanation (stored as JSON array of 3 strings)
    shap_reasons        JSONB           NOT NULL DEFAULT '[]',

    -- Plain-English recommendation
    recommendation      TEXT,

    -- Model metadata
    model_version       VARCHAR(20)     NOT NULL DEFAULT '1.0-prepub',

    -- Timestamps
    predicted_at        TIMESTAMP WITH TIME ZONE DEFAULT NOW(),

    -- Optional: was the prediction correct? (filled in post-publication for model monitoring)
    actual_class        SMALLINT        CHECK (actual_class IN (0, 1)),
    verified_at         TIMESTAMP WITH TIME ZONE
);

-- ── Indexes ──────────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_predictions_draft_id    ON predictions (draft_id);
CREATE INDEX IF NOT EXISTS idx_predictions_predicted_at ON predictions (predicted_at DESC);
CREATE INDEX IF NOT EXISTS idx_predictions_platform     ON predictions (platform);

-- ── Comments ─────────────────────────────────────────────────────────────────
COMMENT ON TABLE  predictions                   IS 'Phase 2: Pre-publication engagement predictions per draft post';
COMMENT ON COLUMN predictions.actual_class      IS 'Filled after post goes live — used for model monitoring and accuracy tracking';
COMMENT ON COLUMN predictions.shap_reasons      IS 'JSON array of 3 plain-English SHAP reason strings';
COMMENT ON COLUMN predictions.model_version     IS '1.0-prepub = pre-publication features only model';

COMMIT;
