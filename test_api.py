import sys, httpx, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base = "http://localhost:8000"

# --- Status ---
r = httpx.get(base + "/status", timeout=5)
s = r.json()
print("=== API STATUS ===")
print("Model   :", s["model_name"])
print("F1      :", s["test_f1"])
print("AUC     :", s["test_auc"])
print("Features:", s["feature_count"])
print("Note    :", s["note"])

# --- Test 1: Optimised video post at peak hour ---
p1 = {
    "platform": "instagram", "post_type": "Video",
    "post_hour": 19, "post_weekday": 3,
    "has_media": 1, "is_video": 1, "is_paid": 0,
    "caption_length": 45, "hashtag_count": 12, "follower_count": 45000
}
r1 = httpx.post(base + "/predict", json=p1, timeout=10)
d1 = r1.json()
print("\n=== TEST 1: Optimised Instagram Reel (expect HIGH) ===")
print("Label     :", d1["label"], " | Confidence:", round(d1["confidence"] * 100), "%")
print("Reasons:")
for reason in d1["reasons"]:
    print(" ", reason)
print("Recommend :", d1["recommendation"])

# --- Test 2: Weak text post at 2am ---
p2 = {
    "platform": "twitter", "post_type": "Text",
    "post_hour": 2, "post_weekday": 1,
    "has_media": 0, "is_video": 0, "is_paid": 0,
    "caption_length": 5, "hashtag_count": 0, "follower_count": 200
}
r2 = httpx.post(base + "/predict", json=p2, timeout=10)
d2 = r2.json()
print("\n=== TEST 2: Weak Twitter Text at 2am (expect LOW) ===")
print("Label     :", d2["label"], " | Confidence:", round(d2["confidence"] * 100), "%")
print("Reasons:")
for reason in d2["reasons"]:
    print(" ", reason)
print("Recommend :", d2["recommendation"])

# --- Test 3: Facebook paid post on weekend ---
p3 = {
    "platform": "facebook", "post_type": "Photo",
    "post_hour": 10, "post_weekday": 6,
    "has_media": 1, "is_video": 0, "is_paid": 1,
    "caption_length": 80, "hashtag_count": 5, "follower_count": 12000
}
r3 = httpx.post(base + "/predict", json=p3, timeout=10)
d3 = r3.json()
print("\n=== TEST 3: Facebook Paid Photo Weekend ===")
print("Label     :", d3["label"], " | Confidence:", round(d3["confidence"] * 100), "%")
print("Reasons:")
for reason in d3["reasons"]:
    print(" ", reason)
print("Recommend :", d3["recommendation"])
