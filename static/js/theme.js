/**
 * theme.js - dark/light switching for both pages.
 *
 * The stored choice is applied to `<html data-theme>`, which is all the CSS
 * needs: `theme.css` defines both palettes against the same token names.
 *
 * Three states, deliberately:
 *   - no attribute  -> follow the operating system (`prefers-color-scheme`)
 *   - `dark`        -> forced dark
 *   - `light`       -> forced light
 *
 * Only an explicit user choice is persisted, so someone who never touches the
 * toggle keeps following their OS setting even if it changes later.
 */

const STORAGE_KEY = "loan-app-theme";

/**
 * Read the stored preference.
 *
 * @returns {"dark"|"light"|null} The saved choice, or null to follow the OS.
 */
function storedTheme() {
  try {
    const value = localStorage.getItem(STORAGE_KEY);
    return value === "dark" || value === "light" ? value : null;
  } catch {
    // Private-browsing modes can throw on localStorage access; falling back to
    // the OS preference is a perfectly good outcome.
    return null;
  }
}

/**
 * Resolve which palette is currently showing.
 *
 * @returns {"dark"|"light"} The effective theme.
 */
function effectiveTheme() {
  const stored = storedTheme();
  if (stored) return stored;
  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

/**
 * Apply a theme to the document and update every toggle button's label.
 *
 * @param {"dark"|"light"} theme Theme to apply.
 */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.querySelectorAll("[data-theme-toggle]").forEach((button) => {
    const nextLabel = theme === "dark" ? "light" : "dark";
    button.textContent = theme === "dark" ? "☀️" : "🌙";
    button.setAttribute("aria-label", `Switch to ${nextLabel} theme`);
    button.setAttribute("title", `Switch to ${nextLabel} theme`);
  });
  // Charts read their colours from CSS custom properties at draw time, so they
  // must be redrawn after a palette change. Pages listen for this event.
  document.dispatchEvent(new CustomEvent("themechange", { detail: { theme } }));
}

/**
 * Wire up the theme toggle and apply the initial palette.
 *
 * Safe to call on any page; pages without a toggle button simply get the
 * stored theme applied.
 */
export function initTheme() {
  applyTheme(effectiveTheme());

  document.querySelectorAll("[data-theme-toggle]").forEach((button) => {
    button.addEventListener("click", () => {
      const next =
        document.documentElement.getAttribute("data-theme") === "dark"
          ? "light"
          : "dark";
      try {
        localStorage.setItem(STORAGE_KEY, next);
      } catch {
        // Not persisting is acceptable; the switch still works for this visit.
      }
      applyTheme(next);
    });
  });

  // Follow the OS only while the visitor has made no explicit choice.
  window
    .matchMedia("(prefers-color-scheme: light)")
    .addEventListener("change", () => {
      if (!storedTheme()) applyTheme(effectiveTheme());
    });
}

/**
 * Read a CSS custom property from the document root.
 *
 * The SVG charts are drawn in JavaScript and need real colour values rather
 * than `var(...)` references, so they resolve tokens through this helper -
 * which also means they automatically pick up the current palette.
 *
 * @param {string} name Custom property name, e.g. `"--accent"`.
 * @param {string} [fallback=""] Value to return when the property is unset.
 * @returns {string} The resolved value.
 */
export function cssVar(name, fallback = "") {
  const value = getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
  return value || fallback;
}
