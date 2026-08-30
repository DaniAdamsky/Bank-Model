/**
 * charts.js - the three SVG charts on the model-information page.
 *
 * Everything here is hand-built SVG. No charting library, no CDN: the course
 * material builds frontends from plain HTML, CSS and `fetch`, and a dependency
 * would also mean an external request that a strict deployment might block.
 *
 * All colours are resolved from CSS custom properties through `cssVar()`, so
 * a chart drawn after a theme switch simply picks up the new palette. The
 * dashboard re-invokes these functions on the `themechange` event.
 */

import { cssVar } from "./theme.js";

const SVG_NS = "http://www.w3.org/2000/svg";

/**
 * Create an SVG element with attributes applied.
 *
 * @param {string} tag SVG tag name.
 * @param {Record<string, string|number>} [attrs] Attributes to set.
 * @returns {SVGElement} The new element.
 */
function el(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    node.setAttribute(key, String(value));
  }
  return node;
}

/**
 * Build a root `<svg>` with a viewBox that scales to its container.
 *
 * @param {number} width Internal coordinate width.
 * @param {number} height Internal coordinate height.
 * @returns {SVGSVGElement} The root element.
 */
function createSvg(width, height) {
  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    width: "100%",
    height: "100%",
    preserveAspectRatio: "xMidYMid meet",
    role: "img",
  });
  svg.style.display = "block";
  return svg;
}

/**
 * Draw a text label.
 *
 * @param {number} x X position.
 * @param {number} y Y position.
 * @param {string} content Text content.
 * @param {object} [options] Presentation options.
 * @param {string} [options.anchor="middle"] `text-anchor` value.
 * @param {number} [options.size=11] Font size in user units.
 * @param {string} [options.fill] Fill colour; defaults to the muted token.
 * @param {number} [options.weight=400] Font weight.
 * @returns {SVGElement} The `<text>` node.
 */
function label(x, y, content, options = {}) {
  const {
    anchor = "middle",
    size = 11,
    fill = cssVar("--text-muted", "#94a3b8"),
    weight = 400,
  } = options;
  const node = el("text", {
    x,
    y,
    "text-anchor": anchor,
    "font-size": size,
    "font-weight": weight,
    fill,
  });
  node.textContent = content;
  return node;
}

/**
 * Trace one iso-contour of a scalar grid using the marching-squares algorithm.
 *
 * The backend ships `decision_function` values sampled on a regular grid. To
 * draw the boundary (level 0) and the two margins (levels -1 and +1) we walk
 * every grid cell, find where the requested level crosses each edge by linear
 * interpolation, and emit the resulting line segments. This is the same idea
 * behind matplotlib's `contour`, in about forty lines.
 *
 * @param {number[][]} grid Row-major scalar values, `grid[row][col]`.
 * @param {number} level Iso-level to trace.
 * @param {(col: number, row: number) => [number, number]} project Maps
 *   fractional grid coordinates to pixel coordinates.
 * @returns {Array<[number, number, number, number]>} `[x1, y1, x2, y2]` segments.
 */
function marchingSquares(grid, level, project) {
  const segments = [];
  const rows = grid.length;
  const cols = grid[0].length;

  /**
   * Interpolate the crossing point between two adjacent samples.
   *
   * @param {number} c1 First sample column.
   * @param {number} r1 First sample row.
   * @param {number} v1 First sample value.
   * @param {number} c2 Second sample column.
   * @param {number} r2 Second sample row.
   * @param {number} v2 Second sample value.
   * @returns {[number, number]} The pixel-space crossing point.
   */
  const crossing = (c1, r1, v1, c2, r2, v2) => {
    const span = v2 - v1;
    // Guard against a zero denominator on a perfectly flat edge.
    const t = Math.abs(span) < 1e-12 ? 0.5 : (level - v1) / span;
    return project(c1 + (c2 - c1) * t, r1 + (r2 - r1) * t);
  };

  for (let row = 0; row < rows - 1; row += 1) {
    for (let col = 0; col < cols - 1; col += 1) {
      // Corner values, clockwise from the top-left of this cell.
      const tl = grid[row][col];
      const tr = grid[row][col + 1];
      const br = grid[row + 1][col + 1];
      const bl = grid[row + 1][col];

      // Four bits: which corners sit above the level.
      const state =
        (tl > level ? 8 : 0) |
        (tr > level ? 4 : 0) |
        (br > level ? 2 : 0) |
        (bl > level ? 1 : 0);
      if (state === 0 || state === 15) continue; // Wholly above or below.

      const top = () => crossing(col, row, tl, col + 1, row, tr);
      const right = () => crossing(col + 1, row, tr, col + 1, row + 1, br);
      const bottom = () =>
        crossing(col + 1, row + 1, br, col, row + 1, bl);
      const left = () => crossing(col, row + 1, bl, col, row, tl);

      /**
       * Emit a segment between two edge crossings.
       *
       * @param {[number, number]} a First point.
       * @param {[number, number]} b Second point.
       */
      const push = (a, b) => segments.push([a[0], a[1], b[0], b[1]]);

      switch (state) {
        case 1:
        case 14:
          push(left(), bottom());
          break;
        case 2:
        case 13:
          push(bottom(), right());
          break;
        case 3:
        case 12:
          push(left(), right());
          break;
        case 4:
        case 11:
          push(top(), right());
          break;
        case 6:
        case 9:
          push(top(), bottom());
          break;
        case 7:
        case 8:
          push(left(), top());
          break;
        // The two saddle cases (5 and 10) are ambiguous; resolving them one
        // way produces two segments, and either resolution is visually
        // indistinguishable at this grid resolution.
        case 5:
          push(left(), top());
          push(bottom(), right());
          break;
        case 10:
          push(top(), right());
          push(left(), bottom());
          break;
        default:
          break;
      }
    }
  }
  return segments;
}

/**
 * Format an axis tick for a real feature value.
 *
 * Incomes run into the tens of thousands while loan amounts stay in the
 * hundreds, so a fixed number of decimals suits neither. This picks a
 * readable form from the magnitude.
 *
 * @param {number} value The tick value.
 * @returns {string} A short label, e.g. `"12.5k"` or `"360"`.
 */
function axisTick(value) {
  const magnitude = Math.abs(value);
  if (magnitude >= 10000) return `${(value / 1000).toFixed(0)}k`;
  if (magnitude >= 1000) return `${(value / 1000).toFixed(1)}k`;
  if (magnitude >= 10) return value.toFixed(0);
  return value.toFixed(1);
}

/**
 * Render the "SVM Decision Boundary" scatter chart.
 *
 * @param {HTMLElement} container Element to render into; cleared first.
 * @param {object} data Payload from `GET /model/decision_boundary`.
 */
export function renderDecisionBoundary(container, data) {
  container.textContent = "";
  if (!data || !data.points || !data.grid_values) {
    container.append(emptyState("No decision-boundary data available."));
    return;
  }

  const W = 720;
  const H = 430;
  const pad = { top: 18, right: 18, bottom: 44, left: 58 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const [xMin, xMax] = data.x_range;
  const [yMin, yMax] = data.y_range;
  const steps = data.grid_steps;

  const svg = createSvg(W, H);
  svg.setAttribute(
    "aria-label",
    `Scatter plot of the training set over ${data.x_feature} and ` +
      `${data.y_feature}, with the SVM decision boundary and margins.`,
  );

  /** @param {number} v Data-space x. @returns {number} Pixel x. */
  const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  /** @param {number} v Data-space y. @returns {number} Pixel y. */
  const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  // --- Grid lines and axis ticks ---
  // A 0/1 feature gets ticks only at 0 and 1; labelling it 0.0, 0.2, 0.4 …
  // would imply intermediate values the model was never trained on.
  const gridColor = cssVar("--grid-line", "rgba(148,163,184,0.18)");
  const xValues = data.x_binary
    ? [0, 1]
    : Array.from({ length: 9 }, (_, i) => xMin + ((xMax - xMin) * i) / 8);
  const yValues = data.y_binary
    ? [0, 1]
    : Array.from({ length: 9 }, (_, i) => yMin + ((yMax - yMin) * i) / 8);

  for (const value of xValues) {
    const gx = sx(value);
    svg.append(
      el("line", {
        x1: gx, y1: pad.top, x2: gx, y2: pad.top + plotH,
        stroke: gridColor, "stroke-width": 1,
      }),
      label(gx, pad.top + plotH + 18, axisTick(value), { size: 10 }),
    );
  }
  for (const value of yValues) {
    const gy = sy(value);
    svg.append(
      el("line", {
        x1: pad.left, y1: gy, x2: pad.left + plotW, y2: gy,
        stroke: gridColor, "stroke-width": 1,
      }),
      label(pad.left - 8, gy + 4, axisTick(value), { anchor: "end", size: 10 }),
    );
  }

  // --- Decision regions ---
  // A faint fill tinted by the decision value, drawn under everything else.
  // Contour lines alone only tell you where the boundary is; the fill shows
  // which side is which, and how confident the model is as you move away.
  // Every other cell is sampled to keep the node count to ~900.
  const stride = 2;
  const cellW = plotW / (steps - 1) * stride + 1;
  const cellH = plotH / (steps - 1) * stride + 1;
  const approveFill = cssVar("--series-yes", "#f472b6");
  const rejectFill = cssVar("--series-no", "#60a5fa");
  const regions = el("g");
  for (let row = 0; row < steps; row += stride) {
    for (let col = 0; col < steps; col += stride) {
      const value = data.grid_values[row][col];
      // Saturate at |1| - the margin - so the ramp spends its range where the
      // interesting variation is.
      const intensity = Math.min(Math.abs(value), 1) * 0.16;
      regions.append(
        el("rect", {
          x: sx(xMin + ((xMax - xMin) * col) / (steps - 1)) - cellW / 2,
          y: sy(yMin + ((yMax - yMin) * row) / (steps - 1)) - cellH / 2,
          width: cellW,
          height: cellH,
          fill: value >= 0 ? approveFill : rejectFill,
          "fill-opacity": intensity.toFixed(3),
        }),
      );
    }
  }
  svg.append(regions);

  // --- Contours: margins first so the boundary draws on top ---
  /** Maps fractional grid coordinates to pixels. */
  const project = (col, row) => [
    sx(xMin + ((xMax - xMin) * col) / (steps - 1)),
    sy(yMin + ((yMax - yMin) * row) / (steps - 1)),
  ];

  /**
   * Draw one iso-contour.
   *
   * @param {number} level Iso-level.
   * @param {string} stroke Stroke colour.
   * @param {string} dash `stroke-dasharray` value.
   * @param {number} width Stroke width.
   */
  const contour = (level, stroke, dash, width) => {
    const group = el("g", {
      stroke,
      "stroke-width": width,
      "stroke-dasharray": dash,
      "stroke-linecap": "round",
      fill: "none",
    });
    for (const [x1, y1, x2, y2] of marchingSquares(
      data.grid_values, level, project,
    )) {
      group.append(el("line", { x1, y1, x2, y2 }));
    }
    svg.append(group);
  };

  contour(-1, cssVar("--series-no", "#60a5fa"), "6 5", 1.4);
  contour(1, cssVar("--series-yes", "#f472b6"), "6 5", 1.4);
  contour(0, cssVar("--text", "#e2e8f0"), "0", 2.2);

  // --- Points ---
  const colourFor = (labelValue) =>
    labelValue === "Y"
      ? cssVar("--series-yes", "#f472b6")
      : cssVar("--series-no", "#60a5fa");

  const plain = el("g");
  const supports = el("g");
  for (const point of data.points) {
    const cx = sx(point.x);
    const cy = sy(point.y);
    const colour = colourFor(point.label);
    if (point.support) {
      // Support vectors get a ring so they stand out from ordinary rows -
      // they are the only points that actually shape the boundary.
      supports.append(
        el("circle", {
          cx, cy, r: 4.6, fill: colour, "fill-opacity": 0.85,
          stroke: cssVar("--text", "#e2e8f0"), "stroke-width": 1.2,
        }),
      );
    } else {
      plain.append(
        el("circle", { cx, cy, r: 2.9, fill: colour, "fill-opacity": 0.55 }),
      );
    }
  }
  svg.append(plain, supports);

  // --- Axis titles: the real feature names, not abstract components ---
  svg.append(
    label(pad.left + plotW / 2, H - 6, data.x_feature, {
      size: 11, weight: 600,
    }),
  );
  const yTitle = label(0, 0, data.y_feature, { size: 11, weight: 600 });
  yTitle.setAttribute(
    "transform",
    `translate(15, ${pad.top + plotH / 2}) rotate(-90)`,
  );
  svg.append(yTitle);

  container.append(svg);
}

/**
 * Render the "Margin Distribution" histogram.
 *
 * @param {HTMLElement} container Element to render into; cleared first.
 * @param {object} data Payload from `GET /model/margins`.
 */
export function renderMarginHistogram(container, data) {
  container.textContent = "";
  if (!data || !data.counts || !data.counts.length) {
    container.append(emptyState("No margin data available."));
    return;
  }

  const W = 560;
  const H = 300;
  const pad = { top: 16, right: 14, bottom: 40, left: 44 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const counts = data.counts;
  const edges = data.bin_edges;
  const maxCount = Math.max(...counts);
  const xMin = edges[0];
  const xMax = edges[edges.length - 1];

  const svg = createSvg(W, H);
  svg.setAttribute(
    "aria-label",
    "Histogram of signed distances from the SVM decision boundary.",
  );

  const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  const sy = (v) => pad.top + plotH - (v / maxCount) * plotH;

  // Horizontal guides with count labels.
  const gridColor = cssVar("--grid-line", "rgba(148,163,184,0.18)");
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i += 1) {
    const value = (maxCount * i) / yTicks;
    const y = sy(value);
    svg.append(
      el("line", {
        x1: pad.left, y1: y, x2: pad.left + plotW, y2: y,
        stroke: gridColor, "stroke-width": 1,
      }),
      label(pad.left - 8, y + 4, String(Math.round(value)), {
        anchor: "end", size: 10,
      }),
    );
  }

  // Bars, coloured by which side of the boundary the bin falls on: negative
  // margins are rejections, positive are approvals.
  const negative = cssVar("--series-no", "#60a5fa");
  const positive = cssVar("--series-yes", "#f472b6");
  for (let i = 0; i < counts.length; i += 1) {
    const x1 = sx(edges[i]);
    const x2 = sx(edges[i + 1]);
    const centre = (edges[i] + edges[i + 1]) / 2;
    const y = sy(counts[i]);
    svg.append(
      el("rect", {
        x: x1 + 0.5,
        y,
        width: Math.max(1, x2 - x1 - 1),
        height: pad.top + plotH - y,
        rx: 2,
        fill: centre < 0 ? negative : positive,
        "fill-opacity": 0.78,
      }),
    );
  }

  // The decision boundary itself sits at margin zero.
  const zeroX = sx(0);
  svg.append(
    el("line", {
      x1: zeroX, y1: pad.top, x2: zeroX, y2: pad.top + plotH,
      stroke: cssVar("--text", "#e2e8f0"),
      "stroke-width": 1.5, "stroke-dasharray": "5 4",
    }),
  );

  const xTicks = 6;
  for (let i = 0; i <= xTicks; i += 1) {
    const value = xMin + ((xMax - xMin) * i) / xTicks;
    svg.append(
      label(sx(value), pad.top + plotH + 18, value.toFixed(1), { size: 10 }),
    );
  }

  svg.append(
    label(pad.left + plotW / 2, H - 5, "Margin (decision function)", {
      size: 11, weight: 600,
    }),
  );
  const yTitle = label(0, 0, "Count", { size: 11, weight: 600 });
  yTitle.setAttribute(
    "transform",
    `translate(12, ${pad.top + plotH / 2}) rotate(-90)`,
  );
  svg.append(yTitle);

  container.append(svg);
}

/**
 * Render a small decorative sparkline inside a metric card.
 *
 * The backend stores one score per metric, not a history, so the curve is a
 * smooth ramp ending at the true value. It is decoration, never presented
 * as real trend data.
 *
 * @param {HTMLElement} container Element to render into; cleared first.
 * @param {number} value The metric, as a 0-1 ratio.
 * @param {string} colour Stroke colour.
 */
export function renderSparkline(container, value, colour) {
  container.textContent = "";
  if (value === null || value === undefined || Number.isNaN(value)) return;

  const W = 200;
  const H = 42;
  const svg = createSvg(W, H);
  svg.setAttribute("aria-hidden", "true");

  const steps = 22;
  const points = [];
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    // Ease-out ramp plus a small deterministic wobble, so the line reads as a
    // curve rather than a straight edge.
    const eased = value * (0.72 + 0.28 * (1 - Math.pow(1 - t, 2)));
    const wobble = Math.sin(t * 7.5) * 0.012 * value;
    const y = H - 5 - (eased + wobble) * (H - 12);
    points.push(`${(t * W).toFixed(1)},${y.toFixed(1)}`);
  }

  const gradientId = `spark-${Math.random().toString(36).slice(2, 9)}`;
  const defs = el("defs");
  const gradient = el("linearGradient", {
    id: gradientId, x1: "0", y1: "0", x2: "0", y2: "1",
  });
  gradient.append(
    el("stop", { offset: "0%", "stop-color": colour, "stop-opacity": "0.35" }),
    el("stop", { offset: "100%", "stop-color": colour, "stop-opacity": "0" }),
  );
  defs.append(gradient);
  svg.append(defs);

  svg.append(
    el("polygon", {
      points: `0,${H} ${points.join(" ")} ${W},${H}`,
      fill: `url(#${gradientId})`,
    }),
    el("polyline", {
      points: points.join(" "),
      fill: "none",
      stroke: colour,
      "stroke-width": 2,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    }),
  );

  container.append(svg);
}

/**
 * Build the placeholder shown when a chart has no data to draw.
 *
 * @param {string} message Text to display.
 * @returns {HTMLElement} The placeholder element.
 */
function emptyState(message) {
  const node = document.createElement("p");
  node.className = "chart-empty";
  node.textContent = message;
  return node;
}
