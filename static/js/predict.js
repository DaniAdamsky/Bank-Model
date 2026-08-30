/**
 * predict.js - drives the Stage 3 loan-eligibility form.
 *
 * Flow: collect the seven feature values, POST them to `/model/predict`, and
 * render the green "Loan Approved" or red "Loan Not Approved" result.
 *
 * The values are sent exactly as typed. No scaling, no encoding, no
 * normalisation happens in the browser: the `StandardScaler` inside the saved
 * pipeline applies the means and variances it learned during training. Scaling
 * here would use different statistics and quietly produce wrong answers, which
 * is why the whole pipeline is pickled and not just the classifier.
 */

import { api, ApiError, escapeHtml, percent } from "./api.js";
import { initTheme } from "./theme.js";

/** @param {string} id Element id. @returns {HTMLElement} The element. */
const $ = (id) => document.getElementById(id);

/** Numeric fields, with the bounds the backend also enforces. */
const NUMERIC_FIELDS = [
  { name: "ApplicantIncome", label: "Applicant Income", min: 0, max: 1_000_000 },
  { name: "CoapplicantIncome", label: "Coapplicant Income", min: 0, max: 1_000_000 },
  { name: "LoanAmount", label: "Requested Loan Amount", min: 1, max: 100_000 },
  { name: "Loan_Amount_Term", label: "Loan Term", min: 1, max: 600 },
];

/** Fields sent as-is from a `<select>`. */
const SELECT_FIELDS = ["Credit_History", "Married", "Education"];

// ---------------------------------------------------------------------------
// Status banner
// ---------------------------------------------------------------------------
/**
 * Show a message in the status banner.
 *
 * @param {string} message Text to display.
 * @param {"info"|"warning"|"danger"} [tone="info"] Visual tone.
 * @param {string} [icon="⏳"] Leading icon.
 */
function showStatus(message, tone = "info", icon = "⏳") {
  const banner = $("status-banner");
  banner.className = "banner";
  if (tone !== "info") banner.classList.add(`banner--${tone}`);
  banner.hidden = false;
  banner.querySelector(".banner__icon").textContent = icon;
  $("status-text").textContent = message;
}

/** Hide the status banner. */
function hideStatus() {
  $("status-banner").hidden = true;
}

// ---------------------------------------------------------------------------
// Form handling
// ---------------------------------------------------------------------------
/** Clear any inline validation errors from a previous submission. */
function clearErrors() {
  document.querySelectorAll(".field--invalid").forEach((field) => {
    field.classList.remove("field--invalid");
  });
  document.querySelectorAll(".field__error").forEach((node) => node.remove());
}

/**
 * Mark one field as invalid and show a message under it.
 *
 * @param {string} name Field name (which is also its element id).
 * @param {string} message Message to display.
 */
function markInvalid(name, message) {
  const input = $(name);
  if (!input) return;
  const field = input.closest(".field");
  if (!field) return;
  field.classList.add("field--invalid");
  const error = document.createElement("p");
  error.className = "field__error";
  error.textContent = message;
  field.append(error);
}

/**
 * Read and validate the form.
 *
 * Client-side validation exists to give instant, field-anchored feedback - the
 * backend re-validates everything, so this is a convenience layer and never a
 * trust boundary.
 *
 * @returns {object|null} The payload, or null when a field is invalid (the
 *   offending field has been marked and focused).
 */
function collectPayload() {
  clearErrors();
  const payload = {};
  let firstInvalid = null;

  for (const field of NUMERIC_FIELDS) {
    const raw = $(field.name).value.trim();
    if (raw === "") {
      markInvalid(field.name, `${field.label} is required.`);
      firstInvalid = firstInvalid || field.name;
      continue;
    }
    const value = Number(raw);
    if (!Number.isFinite(value)) {
      markInvalid(field.name, `${field.label} must be a number.`);
      firstInvalid = firstInvalid || field.name;
      continue;
    }
    if (value < field.min || value > field.max) {
      markInvalid(
        field.name,
        `${field.label} must be between ${field.min.toLocaleString()} and ${field.max.toLocaleString()}.`,
      );
      firstInvalid = firstInvalid || field.name;
      continue;
    }
    payload[field.name] = value;
  }

  for (const name of SELECT_FIELDS) {
    payload[name] = $(name).value;
  }
  // The select stores "1"/"0" as strings; the API wants a number.
  payload.Credit_History = Number(payload.Credit_History);

  if (firstInvalid) {
    $(firstInvalid).focus();
    return null;
  }
  return payload;
}

// ---------------------------------------------------------------------------
// Result rendering
// ---------------------------------------------------------------------------
/**
 * Render a successful prediction.
 *
 * @param {object} result Payload from `POST /model/predict`.
 */
function renderResult(result) {
  const box = $("result");
  const approved = result.approved;

  const confidence =
    result.confidence !== null && result.confidence !== undefined
      ? percent(result.confidence, 1)
      : null;
  const confidenceWidth =
    result.confidence !== null && result.confidence !== undefined
      ? Math.round(result.confidence * 100)
      : 0;

  const meter = confidence
    ? `<div class="result__meter">
         <div class="result__meter-track">
           <div class="result__meter-fill" style="width: ${confidenceWidth}%"></div>
         </div>
         <div class="result__meter-labels">
           <span>Model confidence</span><span>${escapeHtml(confidence)}</span>
         </div>
       </div>`
    : "";

  // The signed distance from the hyperplane: sign gives the class, magnitude
  // gives how decisively. Values near zero are borderline cases.
  const distance = Math.abs(result.decision_value).toFixed(3);
  const strength =
    Math.abs(result.decision_value) < 0.35
      ? "Borderline"
      : Math.abs(result.decision_value) < 1
        ? "Moderate"
        : "Strong";

  box.className = `result result--${approved ? "approved" : "denied"}`;
  box.innerHTML = `
    <div class="result__headline">
      <span class="result__icon" aria-hidden="true">${approved ? "✅" : "❌"}</span>
      <span>${escapeHtml(result.label_text)}</span>
    </div>
    <p class="result__summary">
      ${
        approved
          ? "Based on the details provided, this application matches the profile of loans that were approved in the training data."
          : "Based on the details provided, this application matches the profile of loans that were declined in the training data."
      }
    </p>
    ${meter}
    <dl class="result__details">
      <div><dt>Predicted class</dt><dd>${escapeHtml(result.label)}</dd></div>
      <div><dt>Decision value</dt><dd>${escapeHtml(result.decision_value)}</dd></div>
      <div><dt>Distance from boundary</dt><dd>${escapeHtml(distance)} (${strength})</dd></div>
      <div><dt>Model version</dt><dd>v${escapeHtml(result.model_version)}</dd></div>
    </dl>
    <p class="result__disclaimer">
      This is a statistical estimate from a model trained on historical loan
      data, not a lending decision or financial advice.
    </p>`;
  box.hidden = false;
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/**
 * Render an error in the result area.
 *
 * @param {string} message Message to display.
 */
function renderError(message) {
  const box = $("result");
  box.className = "result result--error";
  box.innerHTML = `
    <div class="result__headline">
      <span class="result__icon" aria-hidden="true">⚠️</span>
      <span>Could not complete the check</span>
    </div>
    <p class="result__summary">${escapeHtml(message)}</p>`;
  box.hidden = false;
}

/**
 * Handle form submission.
 *
 * @param {SubmitEvent} event The submit event.
 */
async function onSubmit(event) {
  event.preventDefault();

  const payload = collectPayload();
  if (!payload) return;

  const button = $("submit-btn");
  const originalLabel = button.textContent;
  button.disabled = true;
  button.textContent = "Checking…";

  try {
    renderResult(await api.predict(payload));
  } catch (error) {
    if (error instanceof ApiError && error.isModelMissing) {
      // The model was deleted while the page was open.
      showStatus(error.message, "danger", "⚠️");
      renderError(error.message);
    } else if (error instanceof ApiError && error.status === 400) {
      // Backend validation caught something the client checks missed - anchor
      // it to the right field so the user can see what to change.
      if (error.payload && error.payload.field) {
        markInvalid(error.payload.field, error.message);
        $(error.payload.field)?.focus();
      }
      renderError(error.message);
    } else {
      renderError(
        error instanceof ApiError
          ? error.message
          : "An unexpected error occurred.",
      );
    }
  } finally {
    button.disabled = false;
    button.textContent = originalLabel;
  }
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
/** Initialise the page. */
async function main() {
  initTheme();
  showStatus("The system is initializing, please wait", "warning", "⏳");

  try {
    const health = await api.health();
    if (!health.model_available) {
      // The message comes from the backend so there is one source of truth
      // for it. The form stays hidden, there is nothing to predict with.
      showStatus(health.message, "danger", "⚠️");
      return;
    }
  } catch (error) {
    showStatus(
      error instanceof ApiError
        ? error.message
        : "Could not reach the server.",
      "danger",
      "⚠️",
    );
    return;
  }

  hideStatus();
  $("form-card").hidden = false;
  $("loan-form").addEventListener("submit", onSubmit);
}

main();
