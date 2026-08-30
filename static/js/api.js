/**
 * api.js - the single place where this frontend talks to the backend.
 *
 * Flask serves these pages and the REST API from the same address, so every
 * call here uses a relative path: no base URL to configure and no CORS.
 *
 * The one rule the rest of the frontend relies on: a non-2xx response becomes
 * a thrown `ApiError` carrying the server's own message and status. That lets
 * callers distinguish "no model trained yet" (503) from a real fault with a
 * single `err.status === 503` check, instead of parsing text.
 */

/** Error thrown for any non-2xx API response. */
export class ApiError extends Error {
  /**
   * @param {string} message Human-readable message, taken from the server's
   *   `error` field when it supplies one.
   * @param {number} status HTTP status code.
   * @param {object|null} payload The decoded response body, when it was JSON.
   */
  constructor(message, status, payload = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }

  /** @returns {boolean} True when the failure is "the model is not trained". */
  get isModelMissing() {
    return this.status === 503;
  }
}

/**
 * Perform a fetch and decode the JSON body, throwing `ApiError` on failure.
 *
 * @param {string} path Same-origin path, e.g. `/model/info`.
 * @param {RequestInit} [options] Extra fetch options.
 * @returns {Promise<any>} The decoded response body.
 * @throws {ApiError} On a non-2xx response, an unparseable body, or a network
 *   failure (surfaced as status 0).
 */
async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      headers: { Accept: "application/json", ...(options.headers || {}) },
      ...options,
    });
  } catch (networkError) {
    // fetch only rejects when the request never completed - the server is
    // down, or the browser is offline.
    throw new ApiError(
      "Could not reach the server. Is the Flask app running?",
      0,
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    // A body that is not JSON is only a problem if the request also failed;
    // a 204 with an empty body is perfectly fine.
    if (!response.ok) {
      throw new ApiError(
        `Request to ${path} failed (HTTP ${response.status}).`,
        response.status,
      );
    }
  }

  if (!response.ok) {
    throw new ApiError(
      (payload && payload.error) || `Request to ${path} failed.`,
      response.status,
      payload,
    );
  }

  return payload;
}

/** Thin, named wrappers around each endpoint - one per REST route. */
export const api = {
  /** @returns {Promise<any>} Liveness plus `model_available`. */
  health: () => request("/health"),
  /** @returns {Promise<any>} SVC hyper-parameters and artifact details. */
  info: () => request("/model/info"),
  /** @returns {Promise<any>} The selected features. */
  features: () => request("/model/features"),
  /** @returns {Promise<any>} Sample dataset rows. */
  samples: () => request("/model/samples"),
  /** @returns {Promise<any>} Hold-out scores and the confusion matrix. */
  metrics: () => request("/model/metrics"),
  /** @returns {Promise<any>} Support-vector counts. */
  supportVectors: () => request("/model/support_vectors"),
  /** @returns {Promise<any>} 2D projection of the decision boundary. */
  decisionBoundary: () => request("/model/decision_boundary"),
  /** @returns {Promise<any>} Margin-distribution histogram. */
  margins: () => request("/model/margins"),
  /** @returns {Promise<any>} The API's own endpoint catalogue. */
  endpoints: () => request("/model/endpoints"),

  /**
   * Request a loan-approval prediction.
   *
   * Values are sent raw and unscaled - the pipeline inside the saved `.pkl`
   * applies its own `StandardScaler` using the statistics learned at training
   * time. Scaling here would be both redundant and wrong.
   *
   * @param {object} payload The seven feature values.
   * @returns {Promise<any>} The prediction result.
   */
  predict: (payload) =>
    request("/model/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};

/**
 * Format a 0-1 ratio as a percentage string.
 *
 * @param {number|null|undefined} value Ratio to format.
 * @param {number} [digits=2] Decimal places.
 * @returns {string} e.g. `"89.47%"`, or an em dash when the value is missing.
 */
export function percent(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

/**
 * Format a number with thousands separators.
 *
 * @param {number|null|undefined} value Number to format.
 * @returns {string} e.g. `"1,248"`, or an em dash when the value is missing.
 */
export function number(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toLocaleString("en-US");
}

/**
 * Render an ISO timestamp as a readable date.
 *
 * @param {string|null|undefined} iso ISO-8601 timestamp.
 * @returns {string} e.g. `"May 20, 2025"`, or an em dash when unparseable.
 */
export function date(iso) {
  if (!iso) return "—";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return String(iso);
  return parsed.toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
  });
}

/**
 * Escape a value for safe interpolation into an HTML string.
 *
 * The dashboard builds markup with template literals, and some of the values
 * it interpolates (feature names, dataset cells, error messages) originate
 * outside this file. Routing them through here keeps that from becoming an
 * HTML-injection path.
 *
 * @param {unknown} value Value to escape.
 * @returns {string} The value with HTML metacharacters escaped.
 */
export function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
