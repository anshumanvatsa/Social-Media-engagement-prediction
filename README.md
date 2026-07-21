<h1 align="center">Social Media Engagement Predictor — Pre-Publication</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/Model-RandomForest-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/F1--Score-0.63_(pre--pub_honest)-brightgreen?style=flat-square" />
  <img src="https://img.shields.io/badge/AUC--ROC-0.64-green?style=flat-square" />
  <img src="https://img.shields.io/badge/Dataset-800K%20rows-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/Platforms-5-red?style=flat-square" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square" />
</p>

<p align="center">
  Pre-publication engagement predictor for social media posts — trained on 800K+ real posts,
  accepts only features known <strong>before posting</strong>, and explains predictions in plain English using SHAP.
</p>

<p align="center">
  👉 <strong><a href="https://engageiq-sk54.onrender.com/">Test the Live Production App Here</a></strong>
</p>

---

## What This Project Does

A content manager filling in a draft post can click **Predict Engagement** and receive:

- **HIGH or LOW** prediction with confidence score
- **3 SHAP-driven plain-English reasons** — *"Posting at 7pm is your peak audience window ↑"*
- **1 actionable recommendation** — *"Add 5 more hashtags to reach the optimal range of 8–15"*

All from features known **before** hitting publish: platform, post type, posting time, hashtag count, media type, follower count.

---

## Why F1=0.63 and not higher?

This is the **honest pre-publication score**. A version of this model trained with post-publication metrics (`total_views`, `total_likes`, `total_shares`) achieves F1=0.87 — but those features don't exist before a post goes live, making that model unusable for real pre-publication prediction.

This project deliberately drops all post-publication data:

> **F1=0.63 = genuinely useful. F1=0.87 with leakage = useless for the actual task.**

The gap (ΔF1=0.24) is itself a contribution — it quantifies exactly what data leakage costs in social media engagement prediction.

---

## Results

### Model Comparison — Pre-Publication Features Only (5-Fold CV)

| Model | CV F1 | CV AUC | Training Time |
|-------|-------|--------|--------------|
| Logistic Regression | 0.5712 ± 0.0025 | 0.5565 | 15s |
| **Random Forest ⭐** | **0.6299 ± 0.0014** | **0.6391** | 178s |
| Gradient Boosting | 0.6252 ± 0.0022 | 0.6223 | 341s |
| XGBoost | 0.6241 ± 0.0020 | 0.6299 | 35s |
| LightGBM | 0.6256 ± 0.0018 | 0.6351 | 33s |

### Test Set Performance (160,191 held-out rows)

| Metric | Score |
|--------|-------|
| F1-Score | **0.6273** |
| Accuracy | **59.25%** |
| AUC-ROC | **0.6388** |
| Precision (HIGH) | 0.58 |
| Recall (HIGH) | 0.69 |

### Top-5 SHAP Features (Pre-Publication, Mean |SHAP|)

| Rank | Feature | Mean \|SHAP\| | Controllable? |
|------|---------|-------------|--------------|
| 1 | post_hour | 0.0306 | ✅ Yes |
| 2 | hour_bin | 0.0283 | ✅ Yes |
| 3 | media_x_hashtag | 0.0161 | ✅ Yes |
| 4 | hashtag_count | 0.0153 | ✅ Yes |
| 5 | post_weekday | 0.0098 | ✅ Yes |

Every top SHAP feature is something a content manager can actually control. This is the point.

---

## Dataset Sources

| Platform | Dataset | Rows | Source | Type |
|----------|---------|------|--------|------|
| Facebook | UCI Facebook Metrics | 500 | [UCI ML Repository](https://archive.ics.uci.edu/dataset/368/facebook+metrics) | ✅ Real |
| TikTok | TikTok User Engagement Data | 19,382 | [Kaggle](https://www.kaggle.com/datasets/yakhyojon/tiktok) | ✅ Real |
| Twitter | DMO Social Media Engagement | 23,006 | [Kaggle](https://www.kaggle.com/datasets/jocelyndumlao/dmo-social-media-engagement-dataset) | ✅ Real |
| YouTube | Video Trends & Non-Trends | 390,043 | [Kaggle](https://www.kaggle.com/datasets/muhammedchreiki/youtube-video-trends-and-non-trends-dataset) | ✅ Real |
| YouTube | YouTube Trending (10 countries) | 375,942 | [Kaggle](https://www.kaggle.com/datasets/datasnaek/youtube-new) | ✅ Real |

**Total after cleaning:** 800,953 rows · **Perfect 50/50 class balance** (per-platform median split)

---

## SHAP Explainability Figures

> All 7 figures saved in `outputs/figures/` — no rerunning required.

| Figure | Description |
|--------|-------------|
| `shap_summary_beeswarm.png` | Feature impact distribution across all predictions |
| `shap_summary_bar.png` | Mean absolute SHAP — global feature ranking |
| `shap_waterfall_high.png` | Why a specific post was predicted HIGH |
| `shap_waterfall_low.png` | Why a specific post was predicted LOW |
| `shap_dependence_post_hour.png` | How posting hour shifts prediction |
| `shap_dependence_log_followers.png` | How follower count shifts prediction |
| `shap_platform_comparison.png` | What drives each platform differently |

---

## Project Structure

```
Social-Media-engagement-prediction/
│
├── normalise.py           # Loads 5 datasets → common schema → combined_dataset.csv
├── train.py               # ML pipeline: 5 models, 5-fold CV, saves best model
├── shap_analysis.py       # SHAP explainability: 7 figures + feature importance JSON
├── prediction_api.py      # FastAPI: POST /predict, GET /status, POST /retrain
├── reason_generator.py    # SHAP values → plain-English reasons + recommendations
├── schemas.py             # Pydantic v2 request/response models
├── config.py              # Paths, constants, feature lists (pre-pub only)
│
├── services/
│   └── prediction_service.py  # Flask bridge for Deuglo integration
│
├── migrations/
│   └── 008_predictions_table.sql  # PostgreSQL predictions table
│
├── frontend/
│   ├── index.html         # Standalone demo UI (open in browser)
│   ├── style.css          # Premium dark theme
│   └── app.js             # API calls + result rendering
│
├── data/
│   ├── dataset.csv                  # UCI Facebook (original)
│   └── combined_dataset.csv         # 800K combined (generate with normalise.py)
│
├── models/
│   └── best_model.joblib            # Trained RandomForest pipeline
│
├── outputs/
│   ├── model_results.json           # All CV and test scores
│   ├── shap_feature_importance.json # Mean |SHAP| per feature
│   └── figures/                     # 13 publication-ready figures
│
├── test_api.py            # End-to-end API test (3 test cases)
├── requirements.txt
└── .env.example
```

---

## How to Run

### 1. Clone and install

```bash
git clone https://github.com/anshumanvatsa/Social-Media-engagement-prediction.git
cd Social-Media-engagement-prediction
pip install -r requirements.txt
```

### 2. Download datasets

Download the 5 datasets from Kaggle and place in `data/raw_datasets/`:

```bash
pip install kaggle
# Place kaggle.json in ~/.kaggle/
kaggle datasets download -d yakhyojon/tiktok -p data/raw_datasets/tiktok --unzip
kaggle datasets download -d jocelyndumlao/dmo-social-media-engagement-dataset -p data/raw_datasets/twitter --unzip
kaggle datasets download -d muhammedchreiki/youtube-video-trends-and-non-trends-dataset -p data/raw_datasets/youtube_nontrends --unzip
kaggle datasets download -d datasnaek/youtube-new -p data/raw_datasets/youtube_trending --unzip
```

### 3. Build combined dataset

```bash
python normalise.py
# Output: data/combined_dataset.csv (800K rows, 5 platforms)
```

### 4. Train model

```bash
python train.py
# Output: models/best_model.joblib, outputs/model_results.json, outputs/figures/*.png
```

### 5. Run SHAP analysis

```bash
python shap_analysis.py
# Output: outputs/figures/shap_*.png, outputs/shap_feature_importance.json
```

### 6. Start the API

```bash
python -m uvicorn prediction_api:app --reload --host 0.0.0.0 --port 8000
# Docs: http://localhost:8000/docs
```

### 7. Open standalone demo

Open `frontend/index.html` directly in your browser — no server needed.

---

## API Usage

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "platform": "instagram",
    "post_type": "Video",
    "post_hour": 19,
    "post_weekday": 3,
    "has_media": 1,
    "is_video": 1,
    "is_paid": 0,
    "caption_length": 45,
    "hashtag_count": 12,
    "follower_count": 45000
  }'
```

Response:
```json
{
  "engagement_class": 1,
  "label": "HIGH",
  "confidence": 0.56,
  "reasons": [
    "↑  Posting time is well-timed for audience activity",
    "↑  Time of day is optimally matched to audience activity patterns",
    "↓  Adding more relevant hashtags to this media post would improve reach"
  ],
  "recommendation": "Post looks well-optimised. Engage with early comments in the first 30 minutes to sustain momentum.",
  "platform": "instagram",
  "model_version": "1.0-prepub"
}
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Framework | scikit-learn 1.5, RandomForest, LightGBM, XGBoost |
| Data | pandas 2.2, numpy 1.26 |
| Explainability | SHAP 0.45 (TreeExplainer) |
| Visualisation | matplotlib 3.9, seaborn 0.13 |
| API | FastAPI 0.111, uvicorn |
| Serialisation | joblib 1.4 |
| Validation | pydantic 2.7 |

---

## Honest Limitations

1. **Pre-publication ceiling** — Without post-publication signals, F1=0.63 is near the ceiling for tabular pre-publication features. Text embedding of actual caption content would add signal.

2. **YouTube dominates** (95% of rows). Per-platform binarisation corrects the target, but feature weights still reflect YouTube-scale patterns.

3. **No Instagram native data** — Instagram API restrictions mean no first-party Instagram dataset. TikTok Reels data partially proxies Instagram short-video behaviour.

4. **Post-publication model exists** — A separate model ([multi-platform-engagement-predictor](https://github.com/anshumanvatsa/multi-platform-engagement-predictor) repo) achieves F1=0.87 using `total_views`, but is intentionally excluded here.

---

## Methodology

### Pre-Publication Feature Set

Only features a content manager knows **before** hitting publish:

| Feature | Type | Description |
|---------|------|-------------|
| `platform` | Categorical | Social platform |
| `post_type` | Categorical | Video / Photo / Text / Link |
| `post_hour` | Numeric | Hour of posting (0–23) |
| `post_weekday` | Numeric | Day of week (1–7) |
| `is_weekend` | Binary | Weekend flag |
| `is_peak_hour` | Binary | Peak engagement hour flag |
| `has_media` | Binary | Image or video attached |
| `is_video` | Binary | Video content |
| `is_paid` | Binary | Paid promotion enabled |
| `caption_length` | Numeric | Word count of caption |
| `hashtag_count` | Numeric | Number of hashtags |
| `follower_count` | Numeric | Account follower count |
| `video_x_peak` | Interaction | Video × peak hour |
| `paid_x_weekend` | Interaction | Paid × weekend |
| `media_x_hashtag` | Interaction | Media × hashtag count |

### Per-Platform Binarisation

```python
for platform in df["platform"].unique():
    mask = df["platform"] == platform
    median = df.loc[mask, "engagement_score"].median()
    df.loc[mask & (df["engagement_score"] >= median), "engagement_class"] = 1
```

"HIGH" on Facebook (median=125 interactions) and "HIGH" on YouTube (median=11,574 views) are both genuinely high **for their platform**.

---

## Citation

```bibtex
@misc{mishra2026prepub,
  author  = {Anshuman Vatsa Mishra},
  title   = {Social Media Engagement Predictor — Pre-Publication},
  year    = {2026},
  url     = {https://github.com/anshumanvatsa/Social-Media-engagement-prediction}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">Pre-publication only. No data leakage. Honest scores.</p>
