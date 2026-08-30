"""Numbers for the two charts on the model info page."""

import numpy as np
import pandas as pd

import config


def axis_range(X_train, column):
    """Range to draw one axis over. Returns (low, high, is_binary)."""
    values = X_train[column]
    if values.nunique() <= 2:
        return float(values.min()) - 0.15, float(values.max()) + 0.15, True
    return float(values.min()), float(values.quantile(0.98)), False


def decision_boundary(model, X_train, y_train, fill_values):
    """Grid of decision_function values so the page can draw the boundary."""
    x_column, y_column = config.BOUNDARY_FEATURES
    np.random.seed(config.RANDOM_STATE)

    x_min, x_max, x_binary = axis_range(X_train, x_column)
    y_min, y_max, y_binary = axis_range(X_train, y_column)

    steps = config.BOUNDARY_GRID_STEPS
    grid_x, grid_y = np.meshgrid(np.linspace(x_min, x_max, steps),
                                 np.linspace(y_min, y_max, steps))

    grid_rows = pd.DataFrame(fill_values, index=range(steps * steps))
    grid_rows[x_column] = grid_x.ravel()
    grid_rows[y_column] = grid_y.ravel()
    values = model.decision_function(grid_rows[config.FEATURE_COLUMNS])

    support_rows = list(model.named_steps["svc"].support_)

    points = []
    for i in range(len(X_train)):
        row = X_train.iloc[i]
        x = float(row[x_column])
        y = float(row[y_column])
        if x > x_max or y > y_max:
            continue
        # On a 0/1 axis all the dots would sit on two straight lines, so move
        # them a little sideways. Only the picture changes, not the model.
        if x_binary:
            x += np.random.uniform(-0.09, 0.09)
        if y_binary:
            y += np.random.uniform(-0.09, 0.09)
        points.append({
            "x": round(x, 3),
            "y": round(y, 3),
            "label": str(y_train.iloc[i]),
            "support": i in support_rows,
        })

    note = ("2D slice of the 7 feature model: " + x_column + " and " + y_column
            + " change, the other five are held at typical values.")
    if x_binary or y_binary:
        note += " Dots on a 0/1 axis are spread slightly so they do not overlap."

    return {
        "note": note,
        "x_feature": x_column,
        "y_feature": y_column,
        "x_binary": x_binary,
        "y_binary": y_binary,
        "x_range": [x_min, x_max],
        "y_range": [y_min, y_max],
        "grid_steps": steps,
        "grid_values": np.round(values.reshape(steps, steps), 4).tolist(),
        "points": points,
    }


def margin_histogram(model, X_test):
    """Spread of the decision_function values on the test set."""
    margins = model.decision_function(X_test)
    counts, edges = np.histogram(margins, bins=config.MARGIN_HISTOGRAM_BINS)

    return {
        "bin_edges": np.round(edges, 4).tolist(),
        "counts": counts.tolist(),
        "min": round(float(margins.min()), 4),
        "max": round(float(margins.max()), 4),
        "mean": round(float(margins.mean()), 4),
    }
