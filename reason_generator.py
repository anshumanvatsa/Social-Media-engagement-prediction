"""
reason_generator.py
===================
Converts raw SHAP values for pre-publication features into plain-English
explanation strings that a content manager can actually understand and act on.

Location : d:/dg-social/phase2/reason_generator.py
Used by  : prediction_api.py
"""

from typing import List, Dict, Tuple


# ── Thresholds and context ───────────────────────────────────────────────────
HASHTAG_OPTIMAL_MIN = 8
HASHTAG_OPTIMAL_MAX = 15
PEAK_HOURS          = set(range(8, 11)) | set(range(12, 15)) | set(range(18, 23))

# ── Plain-English templates keyed by feature name ────────────────────────────
# Each entry: (positive_impact_text, negative_impact_text)
REASON_TEMPLATES: Dict[str, Tuple[str, str]] = {
    "is_video": (
        "Video format drives 2.1x more engagement than static posts on this platform",
        "Static posts get significantly lower engagement — consider adding a video or reel",
    ),
    "video_x_peak": (
        "Video posted during peak hours is a strong combination — maximises reach",
        "Video posted outside peak hours loses momentum — reschedule to 8–10am or 6–10pm",
    ),
    "is_peak_hour": (
        "Posting at this hour is within your audience's peak activity window",
        "This hour is off-peak — engagement typically drops 30–45% compared to peak windows",
    ),
    "post_hour": (
        "Posting time is well-timed for audience activity",
        "Posting time is suboptimal — peak windows are 8–10am, 12–2pm, and 6–10pm",
    ),
    "hashtag_count": (
        f"Hashtag count is in the optimal range ({HASHTAG_OPTIMAL_MIN}–{HASHTAG_OPTIMAL_MAX}) for discoverability",
        f"Hashtag count is outside the optimal range — aim for {HASHTAG_OPTIMAL_MIN}–{HASHTAG_OPTIMAL_MAX} relevant hashtags",
    ),
    "media_x_hashtag": (
        "Media content paired with hashtags significantly boosts discoverability",
        "Adding more relevant hashtags to this media post would improve reach",
    ),
    "has_media": (
        "Including media (image or video) boosts engagement versus text-only posts",
        "Text-only posts underperform — adding an image or video could increase engagement significantly",
    ),
    "is_paid": (
        "Paid promotion amplifies reach beyond organic audience limits",
        "Without paid boost, this post reaches only your organic followers",
    ),
    "paid_x_weekend": (
        "Paid promotion on weekends reaches audiences when they are most active",
        "Paid promotion on weekdays has lower consumer attention — consider weekend boost",
    ),
    "platform": (
        "Platform is well-suited to this content type and posting style",
        "This content type tends to underperform on this platform — consider cross-posting",
    ),
    "post_type": (
        "This post format performs strongly on this platform",
        "This post format has lower average engagement — consider switching to video or carousel",
    ),
    "follower_count": (
        "Large audience base amplifies organic reach significantly",
        "Smaller audience size limits organic reach — hashtags and paid boost are more important",
    ),
    "log_follower_count": (
        "Strong follower base supports wider organic distribution",
        "Limited follower base — focus on hashtag strategy and community engagement",
    ),
    "caption_length": (
        "Caption length is in an engaging range — not too short, not too long",
        "Caption length may be hurting engagement — optimal is 50–150 characters for most platforms",
    ),
    "log_caption_length": (
        "Caption length is well-calibrated for this platform",
        "Caption length needs adjustment — shorter for TikTok/Twitter, longer for LinkedIn/Facebook",
    ),
    "post_weekday": (
        "Day of week is a high-engagement day for this platform",
        "This day of week sees lower engagement — Tuesday, Wednesday, and Thursday typically perform best",
    ),
    "is_weekend": (
        "Weekend posting reaches audiences during leisure browsing time",
        "Weekday posting can miss leisure-time audiences — consider scheduling for weekend",
    ),
    "hour_bin": (
        "Time of day is optimally matched to audience activity patterns",
        "Time of day is misaligned with peak activity — target morning (8–11am) or evening (6–10pm)",
    ),
}

# ── Recommendation templates ──────────────────────────────────────────────────
RECOMMENDATIONS = {
    "add_hashtags": (
        "Add {n} more relevant hashtags (aim for {HASHTAG_OPTIMAL_MIN}–{HASHTAG_OPTIMAL_MAX}) "
        "to improve discoverability and reach."
    ),
    "reschedule": (
        "Reschedule this post to a peak engagement window: "
        "8–10am, 12–2pm, or 6–10pm on Tuesday, Wednesday, or Thursday."
    ),
    "add_media": (
        "Add an image, video, or reel to this post — "
        "media posts receive 2–3x more engagement than text-only content."
    ),
    "enable_paid": (
        "Consider enabling paid promotion to boost reach by an estimated 40–60% "
        "beyond your organic audience."
    ),
    "use_video": (
        "Convert this post to a short video or reel — "
        "video content drives 2.1x more engagement than static images or text."
    ),
    "good_to_go": (
        "Post looks well-optimised. Engage with early comments in the first 30 minutes "
        "to sustain momentum."
    ),
}


# ════════════════════════════════════════════════════════════════
#  CORE FUNCTIONS
# ════════════════════════════════════════════════════════════════

def get_top_shap_reasons(
    shap_dict: Dict[str, float],
    n: int = 3,
) -> List[str]:
    """
    Given a dict of {feature_name: shap_value}, return top-N plain-English reasons
    sorted by absolute SHAP magnitude.

    Args:
        shap_dict : {feature_name: float}  — SHAP value for each feature
        n         : number of reasons to return (default 3)

    Returns:
        List of plain-English strings with directional arrows.
    """
    # sort by absolute value descending
    sorted_features = sorted(
        shap_dict.items(), key=lambda x: abs(x[1]), reverse=True
    )

    reasons = []
    for feat, val in sorted_features:
        if feat not in REASON_TEMPLATES:
            continue
        pos_text, neg_text = REASON_TEMPLATES[feat]
        arrow   = "↑" if val > 0 else "↓"
        text    = pos_text if val > 0 else neg_text
        reasons.append(f"{arrow}  {text}")
        if len(reasons) >= n:
            break

    # fallback if templates don't cover enough features
    while len(reasons) < n:
        reasons.append("↑  Post attributes are within expected engagement range")

    return reasons


def get_recommendation(
    input_data: Dict,
    shap_dict: Dict[str, float],
    prediction: int,
) -> str:
    """
    Generate one actionable recommendation based on the weakest pre-publication feature.

    Args:
        input_data  : the raw API input dict
        shap_dict   : {feature_name: float} SHAP values
        prediction  : 0=LOW, 1=HIGH

    Returns:
        A single recommendation string.
    """
    hashtag_count  = input_data.get("hashtag_count", 0)
    has_media      = input_data.get("has_media", 0)
    is_video       = input_data.get("is_video", 0)
    is_paid        = input_data.get("is_paid", 0)
    post_hour      = input_data.get("post_hour", 12)

    # Find the most negative SHAP feature
    most_negative  = min(shap_dict.items(), key=lambda x: x[1], default=(None, 0))
    worst_feature  = most_negative[0]

    # Rule-based priority recommendations
    if hashtag_count < HASHTAG_OPTIMAL_MIN:
        n = HASHTAG_OPTIMAL_MIN - hashtag_count
        return RECOMMENDATIONS["add_hashtags"].format(
            n=n,
            HASHTAG_OPTIMAL_MIN=HASHTAG_OPTIMAL_MIN,
            HASHTAG_OPTIMAL_MAX=HASHTAG_OPTIMAL_MAX,
        )

    if not has_media:
        return RECOMMENDATIONS["add_media"]

    if not is_video and worst_feature in ("is_video", "video_x_peak", "post_type"):
        return RECOMMENDATIONS["use_video"]

    if post_hour not in PEAK_HOURS and worst_feature in ("post_hour", "is_peak_hour", "hour_bin"):
        return RECOMMENDATIONS["reschedule"]

    if not is_paid and prediction == 0:
        return RECOMMENDATIONS["enable_paid"]

    return RECOMMENDATIONS["good_to_go"]


def build_full_explanation(
    shap_dict: Dict[str, float],
    input_data: Dict,
    prediction: int,
    confidence: float,
) -> Dict:
    """
    Build the full explanation payload for the API response.

    Returns:
        {
            "label"         : "HIGH" | "LOW",
            "confidence"    : float (0–1),
            "reasons"       : [str, str, str],
            "recommendation": str,
        }
    """
    label          = "HIGH" if prediction == 1 else "LOW"
    reasons        = get_top_shap_reasons(shap_dict, n=3)
    recommendation = get_recommendation(input_data, shap_dict, prediction)

    return {
        "label":          label,
        "confidence":     round(float(confidence), 4),
        "reasons":        reasons,
        "recommendation": recommendation,
    }
