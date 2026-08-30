""""""

import os

from flask import Flask
from flask import jsonify
from flask import request
from flask import send_file
from flask import send_from_directory

import config
import model_service

app = Flask(__name__, static_folder=config.STATIC_DIR, static_url_path="/static")


def model_missing():
    """The 503 answer every endpoint gives when there is no .pkl yet."""
    return jsonify({
        "error": config.MODEL_MISSING_MESSAGE,
        "model_available": False,
        # Only filled in if the file exists but will not load, which is a
        # different problem from not having trained yet.
        "detail": model_service.get_load_error(),
        "expected_path": config.MODEL_PATH,
    }), 503


# The two pages

@app.route("/")
def prediction_page():
    """Stage 3, the form."""
    return send_from_directory(config.STATIC_DIR, "index.html")


@app.route("/model-info")
def model_info_page():
    """Stage 2, the model information page."""
    return send_from_directory(config.STATIC_DIR, "model.html")


@app.route("/favicon.ico")
def favicon():
    """Both pages set their own icon, so there is no file to send."""
    return "", 204


# The API

@app.route("/health")
def health():
    """Says whether the app is up and whether a model is loaded."""
    ready = model_service.is_ready()
    return jsonify({
        "status": "ok",
        "model_available": ready,
        "message": None if ready else config.MODEL_MISSING_MESSAGE,
        "model_version": config.MODEL_VERSION if ready else None,
    })


@app.route("/model/info")
def model_info():
    """Kernel, C, gamma, classes, file name and size, training date."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_model_info())


@app.route("/model/features")
def model_features():
    """The 7 features we trained on."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_features())


@app.route("/model/samples")
def model_samples():
    """A few example rows from the dataset."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_samples())


@app.route("/model/metrics")
def model_metrics():
    """Accuracy, precision, recall, F1 and the confusion matrix."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_metrics())


@app.route("/model/support_vectors")
def model_support_vectors():
    """How many support vectors the SVC has."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_support_vectors())


@app.route("/model/decision_boundary")
def model_decision_boundary():
    """Chart data for the decision boundary."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_decision_boundary())


@app.route("/model/margins")
def model_margins():
    """Chart data for the margin histogram."""
    if not model_service.is_ready():
        return model_missing()
    return jsonify(model_service.get_margins())


@app.route("/model/download")
def model_download():
    """Sends the .pkl, for the download button on the info page."""
    if not model_service.is_ready():
        return model_missing()
    return send_file(config.MODEL_PATH, as_attachment=True,
                     download_name=config.MODEL_FILENAME)


@app.route("/model/endpoints")
def model_endpoints():
    """The list of endpoints, used to fill the API card on the info page."""
    endpoints = [
        ("GET", "/health", "Service status and model availability"),
        ("GET", "/model/info", "Get model information"),
        ("GET", "/model/features", "Get feature list"),
        ("GET", "/model/samples", "Get sample data"),
        ("GET", "/model/metrics", "Get model performance"),
        ("GET", "/model/support_vectors", "Get support vectors"),
        ("GET", "/model/decision_boundary", "Get decision boundary"),
        ("GET", "/model/margins", "Get margin distribution"),
        ("GET", "/model/download", "Download the trained .pkl"),
        ("POST", "/model/predict", "Make prediction"),
    ]
    return jsonify({
        # Whatever address actually served this request, so the card shows the
        # right base URL without us hard coding it.
        "base_url": request.host_url.rstrip("/"),
        "count": len(endpoints),
        "endpoints": [{"method": m, "path": p, "description": d}
                      for m, p, d in endpoints],
    })


@app.route("/model/predict", methods=["POST"])
def model_predict():
    """Stage 3 - predict approved or not approved for one applicant."""
    if not model_service.is_ready():
        return model_missing()

    # silent=True so a broken body gives our own message instead of Flask's
    # HTML error page, which the JavaScript could not read.
    record, error = model_service.validate_request(request.get_json(silent=True))
    if error:
        return jsonify(error), 400

    return jsonify(model_service.predict_loan(record))


# Errors as JSON
# Flask normally answers with an HTML page, which fetch cannot read, so the
# page would report a JSON error instead of the real problem.

@app.errorhandler(404)
def not_found(error):
    """Answer a wrong address with JSON instead of Flask's HTML page."""
    return jsonify({"error": "Not found",
                    "hint": "GET /model/endpoints lists all the routes."}), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """Answer a wrong method with JSON, usually a GET on /model/predict."""
    return jsonify({"error": "Wrong method for this endpoint."}), 405


if __name__ == "__main__":
    print("Prediction page : http://" + config.HOST + ":" + str(config.PORT) + "/")
    print("Model info page : http://" + config.HOST + ":" + str(config.PORT) + "/model-info")
    if not os.path.exists(config.MODEL_PATH):
        print("\n" + config.MODEL_MISSING_MESSAGE)
        print("Run:  python train_model.py")
    app.run(host=config.HOST, port=config.PORT, debug=False)
