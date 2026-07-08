/**
 * app.js
 * EngageIQ — Standalone Demo Frontend
 * Calls the Phase 2 FastAPI prediction microservice and renders results.
 *
 * Location: d:/dg-social/phase2/frontend/app.js
 * API     : http://localhost:8000
 */

const API_BASE = "http://localhost:8000";

// ── DOM refs ─────────────────────────────────────────────────────────────────
const form          = document.getElementById("predictForm");
const predictBtn    = document.getElementById("predictBtn");
const btnText       = document.getElementById("btnText");
const btnSpinner    = document.getElementById("btnSpinner");

const emptyState    = document.getElementById("emptyState");
const resultContent = document.getElementById("resultContent");
const errorState    = document.getElementById("errorState");
const errorMsg      = document.getElementById("errorMsg");

const predBadge     = document.getElementById("predBadge");
const predLabel     = document.getElementById("predLabel");
const predConf      = document.getElementById("predConf");
const predPlatform  = document.getElementById("predPlatform");
const predType      = document.getElementById("predType");
const confBarFill   = document.getElementById("confBarFill");
const confBarLabel  = document.getElementById("confBarLabel");
const reasonsList   = document.getElementById("reasonsList");
const recBox        = document.getElementById("recommendationBox");

const repredictBtn  = document.getElementById("repredictBtn");
const retryBtn      = document.getElementById("retryBtn");
const statusDot     = document.querySelector(".status-dot");
const statusText    = document.getElementById("statusText");

// ── API Health Check ─────────────────────────────────────────────────────────
async function checkApiStatus() {
  try {
    const res = await fetch(`${API_BASE}/status`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      const data = await res.json();
      statusDot.classList.add("online");
      statusText.textContent = `API Online · ${data.model_name || "Model ready"}`;
    } else {
      throw new Error("non-200");
    }
  } catch {
    statusDot.classList.add("offline");
    statusText.textContent = "API Offline — run prediction_api.py";
  }
}
checkApiStatus();
setInterval(checkApiStatus, 30000);   // re-check every 30s

// ── UI State Helpers ─────────────────────────────────────────────────────────
function setLoading(loading) {
  predictBtn.disabled = loading;
  btnText.classList.toggle("hidden", loading);
  btnSpinner.classList.toggle("hidden", !loading);
}

function showPanel(panel) {
  emptyState.classList.add("hidden");
  resultContent.classList.add("hidden");
  errorState.classList.add("hidden");
  panel.classList.remove("hidden");
}

// ── Build Request Payload ────────────────────────────────────────────────────
function buildPayload() {
  const getValue = (id) => {
    const el = document.getElementById(id);
    return el ? el.value : "";
  };
  const getInt = (id, fallback = 0) => {
    const v = parseInt(getValue(id), 10);
    return isNaN(v) ? fallback : v;
  };
  const getCheck = (id) => document.getElementById(id)?.checked ? 1 : 0;

  return {
    platform:       getValue("platform"),
    post_type:      getValue("postType"),
    post_hour:      getInt("postHour", 12),
    post_weekday:   getInt("postWeekday", 3),
    has_media:      getCheck("hasMedia"),
    is_video:       getCheck("isVideo"),
    is_paid:        getCheck("isPaid"),
    caption_length: getInt("captionLength", 0),
    hashtag_count:  getInt("hashtagCount", 0),
    follower_count: getInt("followerCount", 0),
  };
}

// ── Validate Form ─────────────────────────────────────────────────────────────
function validate(payload) {
  if (!payload.platform)  return "Please select a platform.";
  if (!payload.post_type) return "Please select a post type.";
  if (payload.post_hour < 0 || payload.post_hour > 23)
    return "Post hour must be between 0 and 23.";
  if (payload.post_weekday < 1 || payload.post_weekday > 7)
    return "Weekday must be between 1 (Monday) and 7 (Sunday).";
  return null;
}

// ── Render Result ─────────────────────────────────────────────────────────────
function renderResult(data, payload) {
  const isHigh = data.label === "HIGH";
  const conf   = Math.round(data.confidence * 100);

  // Badge
  predLabel.textContent   = data.label;
  predLabel.className     = `pred-label ${isHigh ? "high" : "low"}`;
  predConf.textContent    = `${conf}% confidence`;
  predPlatform.textContent = payload.platform.toUpperCase();
  predType.textContent     = payload.post_type;

  // Set badge border colour
  predBadge.style.borderColor = isHigh
    ? "rgba(16,185,129,0.3)"
    : "rgba(245,158,11,0.3)";

  // Confidence bar — animate after paint
  requestAnimationFrame(() => {
    confBarFill.style.width = `${conf}%`;
    confBarLabel.textContent = `${conf}%`;
  });

  // SHAP Reasons
  reasonsList.innerHTML = "";
  (data.reasons || []).forEach((reason, i) => {
    const isUp  = reason.startsWith("↑");
    const arrow = reason.charAt(0);
    const text  = reason.slice(1).trim();

    const pill = document.createElement("div");
    pill.className = `reason-pill ${isUp ? "up" : "down"}`;
    pill.style.animationDelay = `${i * 0.08}s`;
    pill.innerHTML = `
      <span class="reason-arrow ${isUp ? "up" : "down"}">${arrow}</span>
      <span>${text}</span>
    `;
    reasonsList.appendChild(pill);
  });

  // Recommendation
  recBox.textContent = data.recommendation || "";

  showPanel(resultContent);
}

// ── Submit Handler ────────────────────────────────────────────────────────────
form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload  = buildPayload();
  const error    = validate(payload);
  if (error) {
    errorMsg.textContent = error;
    showPanel(errorState);
    return;
  }

  setLoading(true);

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload),
      signal:  AbortSignal.timeout(8000),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `Server error ${res.status}`);
    }

    const data = await res.json();
    renderResult(data, payload);

  } catch (err) {
    if (err.name === "TimeoutError") {
      errorMsg.textContent =
        "Request timed out. Make sure the API is running: uvicorn prediction_api:app --port 8000";
    } else {
      errorMsg.textContent =
        err.message || "Prediction failed. Check the API is running on port 8000.";
    }
    showPanel(errorState);
  } finally {
    setLoading(false);
  }
});

// ── Re-predict / Retry ────────────────────────────────────────────────────────
repredictBtn.addEventListener("click", () => {
  showPanel(emptyState);
  emptyState.classList.remove("hidden");
  resultContent.classList.add("hidden");
  // Animate scroll back to form
  document.querySelector(".form-card").scrollIntoView({ behavior: "smooth" });
});

retryBtn.addEventListener("click", () => {
  showPanel(emptyState);
});

// ── Post Type → Is Video auto-sync ───────────────────────────────────────────
document.getElementById("postType").addEventListener("change", (e) => {
  const isVideoType = ["Video"].includes(e.target.value);
  document.getElementById("isVideo").checked  = isVideoType;
  document.getElementById("hasMedia").checked = isVideoType || e.target.value === "Photo";
});
