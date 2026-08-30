"""Stage 2 - the functions that read the saved model and describe it."""


import hashlib
import json
import os
from datetime import datetime

import joblib
import pandas as pd

import config

# Loaded once and kept in memory. We also remember when the file was last
# changed, so retraining while the server is running gets picked up.
_model = None
_metadata = {}
_loaded_time = None
_load_error = None


def is_ready():
    """True if the .pkl exists and loaded correctly."""
    global _model, _metadata, _loaded_time, _load_error

    if not os.path.exists(config.MODEL_PATH):
        _model = None
        _metadata = {}
        _loaded_time = None
        return False

    changed = os.path.getmtime(config.MODEL_PATH)
    if _model is not None and changed == _loaded_time:
        return True

    try:
        _model = joblib.load(config.MODEL_PATH)
        _loaded_time = changed
        _load_error = None
    except Exception as error:
        _model = None
        _load_error = "Could not load " + config.MODEL_FILENAME + ": " + str(error)
        return False

    _metadata = {}
    if os.path.exists(config.METADATA_PATH):
        try:
            with open(config.METADATA_PATH, encoding="utf-8") as f:
                _metadata = json.load(f)
        except Exception:
            # The model on its own is still enough to predict with, so a bad
            # metadata file only means the info page shows less.
            _metadata = {}
    return True


def get_load_error():
    """Message if the file is there but broken, otherwise None."""
    return _load_error


def get_svc():
    """The SVC step of the pipeline."""
    return _model.named_steps["svc"]


def get_model_info():
    """Everything on the Model Details card."""
    svc = get_svc()

    size = os.path.getsize(config.MODEL_PATH)
    with open(config.MODEL_PATH, "rb") as f:
        checksum = hashlib.sha256(f.read()).hexdigest()

    # The two steps of the ColumnTransformer, so the page can show that the
    # scaling is part of the saved model.
    preprocessing = []
    for name, step, columns in _model.named_steps["prep"].transformers_:
        preprocessing.append(name + ": " + type(step).__name__ + " on " + str(len(columns)) + " column(s)")

    return {
        "algorithm": _metadata.get("algorithm", "SVC (Support Vector Classifier)"),
        "model_version": _metadata.get("model_version", config.MODEL_VERSION),
        "sklearn_version": _metadata.get("sklearn_version"),
        "kernel": svc.kernel,
        "C": float(svc.C),
        "gamma": svc.gamma if isinstance(svc.gamma, str) else float(svc.gamma),
        "probability": bool(svc.probability),
        "class_weight": svc.class_weight,
        "decision_function_shape": svc.decision_function_shape,
        "classes": [str(c) for c in svc.classes_],
        # 7 features go in, and one hot encoding turns the 2 text ones into 4
        # columns, so the SVC itself sees 9.
        "n_features_selected": len(config.FEATURE_COLUMNS),
        "n_features_encoded": int(svc.n_features_in_),
        "pipeline_steps": [name for name, step in _model.steps],
        "preprocessing": preprocessing,
        "model_file": config.MODEL_FILENAME,
        "file_size": format(size / 1024.0, ".2f") + " KB",
        "sha256": checksum,
        "trained_on": _metadata.get("trained_at"),
        "dataset": _metadata.get("dataset", {}),
    }


def get_features():
    """The 7 features with their type and description."""
    descriptions = _metadata.get("features", {}).get(
        "descriptions", config.FEATURE_DESCRIPTIONS)

    features = []
    for name in config.FEATURE_COLUMNS:
        feature = {
            "name": name,
            "kind": "categorical" if name in config.CATEGORICAL_FEATURES else "numeric",
            "description": descriptions.get(name, ""),
        }
        if name in config.CATEGORICAL_FEATURES:
            feature["allowed_values"] = config.CATEGORY_VALUES[name]
        features.append(feature)

    return {
        "count": len(features),
        "features": features,
        "target": config.TARGET_COLUMN,
    }


def get_samples():
    """The example rows from the dataset."""
    rows = _metadata.get("samples", [])
    return {
        "count": len(rows),
        "columns": config.FEATURE_COLUMNS + [config.TARGET_COLUMN],
        "target": config.TARGET_COLUMN,
        "rows": rows,
        "dataset": _metadata.get("dataset", {}),
    }


def get_metrics():
    """Accuracy, precision, recall, F1 and the confusion matrix."""
    metrics = _metadata.get("metrics", {})
    return {
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "confusion_matrix": metrics.get("confusion_matrix"),
        "confusion_labels": metrics.get("confusion_labels", [config.NEGATIVE_LABEL, config.POSITIVE_LABEL]),
        "classification_report": metrics.get("classification_report"),
    }


def get_support_vectors():
    """How many support vectors the SVC ended up with."""
    svc = get_svc()
    saved = _metadata.get("support_vectors", {})

    per_class = {}
    for i in range(len(svc.classes_)):
        per_class[str(svc.classes_[i])] = int(svc.n_support_[i])

    return {
        "total": sum(per_class.values()),
        "per_class": per_class,
        "training_rows": saved.get("training_rows"),
        "ratio_of_training_set": saved.get("ratio_of_training_set"),
    }


def get_decision_boundary():
    """Chart data for the decision boundary."""
    return _metadata.get("decision_boundary", {})


def get_margins():
    """Chart data for the margin histogram."""
    return _metadata.get("margins", {})


# Stage 3: checking the form input and predicting

# Sensible limits, mostly to catch a typo like an extra zero.
NUMERIC_LIMITS = {
    "ApplicantIncome": (0, 1000000),
    "CoapplicantIncome": (0, 1000000),
    "LoanAmount": (1, 100000),      # in thousands, so 0 makes no sense
    "Loan_Amount_Term": (1, 600),
    "Credit_History": (0, 1),
}


def validate_request(data):
    """Check what the form sent us."""
    if not isinstance(data, dict):
        return None, {"error": "The request body must be a JSON object.", "field": None}

    record = {}

    for name in config.NUMERIC_FEATURES:
        value = data.get(name)
        if value is None or value == "":
            return None, {"error": "'" + name + "' is required.", "field": name}
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, {"error": "'" + name + "' must be a number.", "field": name}

        low, high = NUMERIC_LIMITS[name]
        if number < low or number > high:
            return None, {"error": "'" + name + "' must be between " + str(low) + " and " + str(high) + ".", "field": name}
        record[name] = number

    # The model only saw 0 and 1
    if record["Credit_History"] not in (0.0, 1.0):
        return None, {"error": "'Credit_History' must be 1 or 0.",
                      "field": "Credit_History"}

    for name in config.CATEGORICAL_FEATURES:
        value = data.get(name)
        allowed = config.CATEGORY_VALUES[name]
        if value is None or value == "":
            return None, {"error": "'" + name + "' is required.", "field": name}
        if str(value) not in allowed:
            # We check instead of letting it through, because the encoder is
            # set to ignore unknown values and a typo would turn into
            # a row of zeros.
            return None, {"error": "'" + name + "' must be one of: " + ", ".join(allowed) + ".", "field": name}
        record[name] = str(value)

    # Put the columns in the order the model was trained on.
    return {c: record[c] for c in config.FEATURE_COLUMNS}, None


def predict_loan(record):
    """Predict approved or not approved for one applicant."""
    row = pd.DataFrame([record], columns=config.FEATURE_COLUMNS)

    label = str(_model.predict(row)[0])
    approved = (label == config.POSITIVE_LABEL)

    # How far the applicant is from the boundary.
    decision_value = float(_model.decision_function(row)[0])

    probabilities = {}
    confidence = None
    svc = get_svc()
    if svc.probability:
        values = _model.predict_proba(row)[0]
        for i in range(len(svc.classes_)):
            probabilities[str(svc.classes_[i])] = round(float(values[i]), 4)
        confidence = probabilities.get(label)

    return {
        "approved": approved,
        "label": label,
        "label_text": "Loan Approved" if approved else "Loan Not Approved",
        "decision_value": round(decision_value, 4),
        "probabilities": probabilities,
        "confidence": confidence,
        "model_version": config.MODEL_VERSION,
    }
