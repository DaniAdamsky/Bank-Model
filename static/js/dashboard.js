/**
 * dashboard.js - drives the Stage 2 model-information page.
 *
 * The page ships as empty scaffolding; every value it shows comes from the
 * REST API at runtime. That is deliberate: nothing about the model is baked
 * into the HTML, so retraining and reloading is enough to update the page, and
 * the page cannot show anything the API does not expose - if a number appears
 * here, an endpoint served it.
 *
 * Load sequence:
 *   1. `GET /health` decides between the ready UI and the "model missing"
 *      banner. This runs first so a fresh checkout shows the required message
 *      instead of eight parallel 503s.
 *   2. Every other endpoint is fetched concurrently, and each card renders as
 *      its own data lands.
 */

import { api, ApiError, date, escapeHtml, number, percent } from "./api.js";
import { initTheme, cssVar } from "./theme.js";
import {
  renderDecisionBoundary,
  renderMarginHistogram,
  renderSparkline,
} from "./charts.js";

/** Cached payloads, so a theme change can redraw charts without refetching. */
const state = { boundary: null, margins: null, metrics: null };

/** @param {string} id Element id. @returns {HTMLElement} The element. */
const $ = (id) => document.getElementById(id);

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
  banner.className = `banner banner--${tone}`.replace("banner--info", "");
  banner.classList.add("banner");
  banner.hidden = false;
  banner.querySelector(".banner__icon").textContent = icon;
  $("status-text").textContent = message;
}

/** Hide the status banner once the page has loaded successfully. */
function hideStatus() {
  $("status-banner").hidden = true;
}

// ---------------------------------------------------------------------------
// Renderers - one per card
// ---------------------------------------------------------------------------
/**
 * Fill the hero header from `GET /model/info`.
 *
 * @param {object} info Model info payload.
 */
function renderHero(info) {
  $("hero").hidden = false;
  $("hero-algorithm").textContent = info.algorithm;
  $("hero-version").textContent = `v${info.model_version}`;

  const dataset = info.dataset || {};
  const facts = [
    ["Kernel", info.kernel],
    ["Features", info.n_features_selected || "—"],
    ["Training rows", number(dataset.train_rows)],
    ["Test rows", number(dataset.test_rows)],
    ["Trained on", date(info.trained_on)],
  ];
  $("hero-facts").innerHTML = facts
    .map(
      ([term, value]) =>
        `<div><dt>${escapeHtml(term)}</dt><dd>${escapeHtml(value)}</dd></div>`,
    )
    .join("");
}

/**
 * Render the five headline metric cards.
 *
 * @param {object} metrics Payload from `GET /model/metrics`.
 * @param {object} supportVectors Payload from `GET /model/support_vectors`.
 */
function renderMetrics(metrics, supportVectors) {
  const cards = [
    { key: "accuracy", label: "Accuracy", value: percent(metrics.accuracy), token: "--accent", note: "Correct decisions on the hold-out set" },
    { key: "precision", label: "Precision", value: percent(metrics.precision), token: "--cyan", note: "Of predicted approvals, how many were right" },
    { key: "recall", label: "Recall", value: percent(metrics.recall), token: "--success", note: "Of true approvals, how many were found" },
    { key: "f1", label: "F1 Score", value: percent(metrics.f1), token: "--warning", note: "Harmonic mean of precision and recall" },
  ];

  const html = cards
    .map(
      (card) => `
      <article class="card metric" style="--metric-color: var(${card.token})">
        <p class="metric__label">${escapeHtml(card.label)}</p>
        <p class="metric__value">${escapeHtml(card.value)}</p>
        <p class="metric__note">${escapeHtml(card.note)}</p>
        <div class="metric__spark" data-spark="${card.key}"></div>
      </article>`,
    )
    .join("");

  const ratio = supportVectors.ratio_of_training_set;
  const svCard = `
      <article class="card metric" style="--metric-color: var(--violet)">
        <p class="metric__label">Support Vectors</p>
        <p class="metric__value">${escapeHtml(number(supportVectors.total))}</p>
        <p class="metric__note">
          ${escapeHtml(
            ratio !== null && ratio !== undefined
              ? `${percent(ratio, 1)} of ${number(supportVectors.training_rows)} training rows`
              : "Rows defining the boundary",
          )}
        </p>
        <div class="metric__spark" data-spark="support"></div>
      </article>`;

  $("metrics-row").innerHTML = html + svCard;
  drawSparklines(metrics, supportVectors);
}

/**
 * Draw the decorative sparkline in each metric card.
 *
 * Split out from `renderMetrics` so a theme change can redraw them - the
 * stroke colour is read from CSS at draw time.
 *
 * @param {object} metrics Metrics payload.
 * @param {object} supportVectors Support-vector payload.
 */
function drawSparklines(metrics, supportVectors) {
  const values = {
    accuracy: [metrics.accuracy, "--accent"],
    precision: [metrics.precision, "--cyan"],
    recall: [metrics.recall, "--success"],
    f1: [metrics.f1, "--warning"],
    support: [supportVectors.ratio_of_training_set, "--violet"],
  };
  for (const [key, [value, token]] of Object.entries(values)) {
    const host = document.querySelector(`[data-spark="${key}"]`);
    if (host) renderSparkline(host, value, cssVar(token, "#818cf8"));
  }
}

/**
 * Render the "Selected Features" list.
 *
 * @param {object} payload Payload from `GET /model/features`.
 */
function renderFeatures(payload) {
  $("feature-count").textContent = `(${payload.count})`;
  $("feature-list").innerHTML = payload.features
    .map((feature) => {
      const icon = feature.kind === "categorical" ? "🏷️" : "📈";
      const detail =
        feature.kind === "categorical"
          ? `${feature.description} · ${feature.allowed_values.join(" / ")}`
          : feature.description;
      return `
        <li>
          <span class="badge" aria-hidden="true">${icon}</span>
          <span>
            <span class="name">${escapeHtml(feature.name)}</span><br />
            <span class="desc">${escapeHtml(detail)}</span>
          </span>
        </li>`;
    })
    .join("");
}

/**
 * Render the "Dataset Samples" table.
 *
 * @param {object} payload Payload from `GET /model/samples`.
 */
function renderSamples(payload) {
  const dataset = payload.dataset || {};
  $("samples-note").textContent = dataset.total_rows
    ? `${payload.count} of ${number(dataset.total_rows)} rows`
    : `${payload.count} rows`;

  const table = $("samples-table");
  // Long training column names would blow out the table width, so they get
  // short display headers while the data keys stay canonical.
  const headers = {
    ApplicantIncome: "ApplicantIncome",
    CoapplicantIncome: "CoappIncome",
    LoanAmount: "LoanAmount",
    Loan_Amount_Term: "LoanTerm",
    Credit_History: "CreditHistory",
    Married: "Married",
    Education: "Education",
    Loan_Status: "Loan_Status",
  };

  table.querySelector("thead").innerHTML =
    "<tr>" +
    payload.columns
      .map((column) => `<th>${escapeHtml(headers[column] || column)}</th>`)
      .join("") +
    "</tr>";

  table.querySelector("tbody").innerHTML = payload.rows
    .map((row) => {
      const cells = payload.columns
        .map((column) => {
          const value = row[column];
          if (column === payload.target) {
            const cls = value === "Y" ? "pill--yes" : "pill--no";
            return `<td><span class="pill ${cls}">${escapeHtml(value)}</span></td>`;
          }
          // Missing values are real in this dataset; showing an em dash makes
          // that visible rather than pretending the cell is empty.
          const text = value === null || value === undefined ? "—" : value;
          const numeric = typeof value === "number";
          return `<td class="${numeric ? "num" : ""}">${escapeHtml(text)}</td>`;
        })
        .join("");
      return `<tr>${cells}</tr>`;
    })
    .join("");
}

/**
 * Render the "Model Details" key/value table.
 *
 * @param {object} info Payload from `GET /model/info`.
 */
function renderDetails(info) {
  const rows = [
    ["Algorithm", info.algorithm],
    ["Kernel", info.kernel],
    ["C (Regularization)", info.C],
    ["Gamma", info.gamma],
    ["Probability", String(info.probability)],
    ["Class Weight", info.class_weight ?? "None"],
    ["Decision Function Shape", info.decision_function_shape],
    ["Classes", `[${info.classes.map((c) => `'${c}'`).join(", ")}]`],
    ["Pipeline", info.pipeline_steps.join(" → ")],
    // Spelled out so the page shows that scaling is part of the saved model
    // rather than something the caller has to do.
    ...(info.preprocessing || []).map((step, i) => [
      i === 0 ? "Preprocessing" : "",
      step,
    ]),
    // 7 raw features become 9 columns once the two categorical ones are
    // one-hot encoded; showing both keeps that from looking like a mismatch.
    ["Encoded columns", `${info.n_features_selected} → ${info.n_features_encoded}`],
    ["Model File", info.model_file],
    ["File Size", info.file_size],
    ["Trained On", date(info.trained_on)],
    ["scikit-learn", info.sklearn_version || "—"],
  ];

  $("details-table").innerHTML = rows
    .map(
      ([term, value]) =>
        `<tr><th>${escapeHtml(term)}</th><td>${escapeHtml(value)}</td></tr>`,
    )
    .join("");
}

/**
 * Render the "Model API Endpoints" card.
 *
 * @param {object} payload Payload from `GET /model/endpoints`.
 */
function renderEndpoints(payload) {
  $("base-url").textContent = `Base URL: ${payload.base_url}`;
  $("endpoint-list").innerHTML = payload.endpoints
    .map(
      (endpoint) => `
      <li>
        <span class="method method--${endpoint.method.toLowerCase()}">${escapeHtml(endpoint.method)}</span>
        <span>
          <span class="path">${escapeHtml(endpoint.path)}</span><br />
          <span class="desc">${escapeHtml(endpoint.description)}</span>
        </span>
      </li>`,
    )
    .join("");
}

/**
 * Render the "Model File" card.
 *
 * @param {object} info Payload from `GET /model/info`.
 */
function renderFileCard(info) {
  $("file-name").textContent = info.model_file;
  $("file-meta").textContent = `Pickle file · ${info.file_size} · joblib`;
  $("file-sha").textContent = info.sha256 || "unavailable";
}

/**
 * Render the confusion matrix with row, column and grand totals.
 *
 * @param {object} metrics Payload from `GET /model/metrics`.
 */
function renderConfusion(metrics) {
  const matrix = metrics.confusion_matrix;
  const labels = metrics.confusion_labels;
  if (!matrix) {
    $("confusion-table").innerHTML =
      '<tr><td class="chart-empty">No confusion matrix available.</td></tr>';
    return;
  }

  const names = labels.map((l) => (l === "Y" ? "Yes (Y)" : "No (N)"));
  const columnTotals = labels.map((_, col) =>
    matrix.reduce((sum, row) => sum + row[col], 0),
  );
  const grandTotal = columnTotals.reduce((a, b) => a + b, 0);

  const head =
    "<tr><th>Actual \\ Predicted</th>" +
    names.map((n) => `<th>${escapeHtml(n)}</th>`).join("") +
    '<th class="total">Total</th></tr>';

  const body = matrix
    .map((row, r) => {
      const cells = row
        .map(
          (value, c) =>
            // The diagonal is where predicted matches actual.
            `<td class="num ${r === c ? "diag" : ""}">${value}</td>`,
        )
        .join("");
      const rowTotal = row.reduce((a, b) => a + b, 0);
      return `<tr><th>${escapeHtml(names[r])}</th>${cells}<td class="num total">${rowTotal}</td></tr>`;
    })
    .join("");

  const footer =
    '<tr><th class="total">Total</th>' +
    columnTotals.map((t) => `<td class="num total">${t}</td>`).join("") +
    `<td class="num total">${grandTotal}</td></tr>`;

  $("confusion-table").innerHTML = head + body + footer;
}

/**
 * Render the per-class classification report.
 *
 * @param {object} metrics Payload from `GET /model/metrics`.
 */
function renderReport(metrics) {
  const report = metrics.classification_report;
  if (!report) {
    $("report-table").innerHTML =
      '<tr><td class="chart-empty">No classification report available.</td></tr>';
    return;
  }

  const display = {
    N: "No (N)",
    Y: "Yes (Y)",
    "macro avg": "Macro Avg",
    "weighted avg": "Weighted Avg",
  };

  const rows = ["N", "Y", "macro avg", "weighted avg"]
    .filter((key) => report[key])
    .map((key) => {
      const entry = report[key];
      return `<tr>
          <td><strong>${escapeHtml(display[key])}</strong></td>
          <td class="num">${entry.precision.toFixed(2)}</td>
          <td class="num">${entry.recall.toFixed(2)}</td>
          <td class="num">${entry["f1-score"].toFixed(2)}</td>
          <td class="num">${entry.support}</td>
        </tr>`;
    });

  // sklearn reports accuracy as a bare float, not a per-class object, so it
  // gets its own row with the precision/recall columns blanked.
  if (typeof report.accuracy === "number") {
    const support = report["macro avg"] ? report["macro avg"].support : "—";
    rows.splice(
      2,
      0,
      `<tr>
        <td><strong>Accuracy</strong></td>
        <td class="num">–</td>
        <td class="num">–</td>
        <td class="num">${report.accuracy.toFixed(2)}</td>
        <td class="num">${support}</td>
      </tr>`,
    );
  }

  $("report-table").innerHTML =
    "<tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>" +
    rows.join("");
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
/**
 * Load every card, tolerating individual endpoint failures.
 *
 * Each section is awaited independently so one broken card - a missing
 * metadata sidecar, say - cannot blank the rest of the page.
 */
async function loadDashboard() {
  /**
   * Run a renderer, reporting to the console rather than throwing if its
   * fetch fails, so one broken card cannot blank the rest of the page.
   *
   * @param {string} name Section name, for the console message.
   * @param {() => Promise<void>} task The load-and-render step.
   */
  const section = async (name, task) => {
    try {
      await task();
    } catch (error) {
      console.error(`Failed to load ${name}:`, error);
    }
  };

  await Promise.all([
    section("model info", async () => {
      const info = await api.info();
      renderHero(info);
      renderDetails(info);
      renderFileCard(info);
    }),
    section("metrics", async () => {
      const [metrics, supportVectors] = await Promise.all([
        api.metrics(),
        api.supportVectors(),
      ]);
      state.metrics = { metrics, supportVectors };
      renderMetrics(metrics, supportVectors);
      renderConfusion(metrics);
      renderReport(metrics);
    }),
    section("features", async () => renderFeatures(await api.features())),
    section("samples", async () => renderSamples(await api.samples())),
    section("endpoints", async () => renderEndpoints(await api.endpoints())),
    section("decision boundary", async () => {
      state.boundary = await api.decisionBoundary();
      renderDecisionBoundary($("boundary-chart"), state.boundary);
      if (state.boundary.note) $("boundary-note").textContent = state.boundary.note;
    }),
    section("margins", async () => {
      state.margins = await api.margins();
      renderMarginHistogram($("margin-chart"), state.margins);
      if (state.margins.mean !== undefined) {
        $("margin-note").textContent =
          `Hold-out margins range ${state.margins.min} to ${state.margins.max} ` +
          `(mean ${state.margins.mean}). Zero is the decision boundary.`;
      }
    }),
  ]);
}

/** Initialise the page. */
async function main() {
  initTheme();

  // Charts bake their colours in at draw time, so they must be redrawn when
  // the palette changes.
  document.addEventListener("themechange", () => {
    if (state.boundary) renderDecisionBoundary($("boundary-chart"), state.boundary);
    if (state.margins) renderMarginHistogram($("margin-chart"), state.margins);
    if (state.metrics) {
      drawSparklines(state.metrics.metrics, state.metrics.supportVectors);
    }
  });

  showStatus("The system is initializing, please wait", "warning", "⏳");

  try {
    const health = await api.health();
    if (!health.model_available) {
      // The message comes from the backend so it lives in one place only.
      showStatus(health.message, "danger", "⚠️");
      return;
    }
  } catch (error) {
    const message =
      error instanceof ApiError
        ? error.message
        : "Could not reach the server.";
    showStatus(message, "danger", "⚠️");
    return;
  }

  hideStatus();
  await loadDashboard();
}

main();
