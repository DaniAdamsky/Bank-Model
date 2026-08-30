"""Stage 1 - train the loan approval model and save it."""

import json
import os
import sys
import warnings
from datetime import datetime

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import chart_data
import config

# probability=True prints a deprecation warning on every fit, which would be
# 240 lines during the grid search. Hide that one message only.
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")


def download_dataset():
    """Download train.csv into the data folder."""
    import requests

    if not os.path.isdir(config.DATA_DIR):
        os.makedirs(config.DATA_DIR)

    for url in config.DATASET_URLS:
        try:
            print("  downloading " + url)
            text = requests.get(url, timeout=30).text
            if config.TARGET_COLUMN not in text.split("\n")[0]:
                raise ValueError("this is not the loan dataset")
            with open(config.DATASET_PATH, "w", encoding="utf-8") as f:
                f.write(text)
            return
        except Exception as error:
            print("failed: " + str(error))

    raise RuntimeError("Could not download the dataset.")


def load_data():
    """Read train.csv and split it into X (7 features) and y (Loan_Status)."""
    if not os.path.exists(config.DATASET_PATH):
        download_dataset()

    data = pd.read_csv(config.DATASET_PATH)
    print("  " + str(len(data)) + " rows, " + str(len(data.columns)) + " columns")

    # Rows with no Loan_Status cannot be used for training.
    data = data.dropna(subset=[config.TARGET_COLUMN])

    X = data[config.FEATURE_COLUMNS].copy()
    y = data[config.TARGET_COLUMN].copy()
    return data, X, y


def get_fill_values(X_train):
    """Values to use for the missing cells."""
    fill = {}
    for column in config.NUMERIC_FEATURES:
        if column == "Credit_History":
            fill[column] = float(X_train[column].mode()[0])
        else:
            fill[column] = float(X_train[column].median())
    for column in config.CATEGORICAL_FEATURES:
        fill[column] = str(X_train[column].mode()[0])
    return fill


def build_pipeline():
    """The pipeline: StandardScaler + OneHotEncoder, then SVC."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), config.NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), config.CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("prep", prep),
        ("svc", SVC(
            probability=True,# so we can show a confidence percentage
            class_weight="balanced",# there are twice as many Y as N
            random_state=config.RANDOM_STATE,
        )),
    ])


def evaluate(model, X_test, y_test):
    """Score the model on the rows it has not seen."""
    y_pred = model.predict(X_test)
    labels = [config.NEGATIVE_LABEL, config.POSITIVE_LABEL]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=config.POSITIVE_LABEL)
    recall = recall_score(y_test, y_pred, pos_label=config.POSITIVE_LABEL)
    f1 = f1_score(y_test, y_pred, pos_label=config.POSITIVE_LABEL)
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    print("  accuracy  : " + format(accuracy, ".4f"))
    print("  precision : " + format(precision, ".4f"))
    print("  recall    : " + format(recall, ".4f"))
    print("  f1-score  : " + format(f1, ".4f"))
    print("  confusion matrix (rows = real, columns = predicted, N then Y):")
    print("      N: " + str(matrix[0].tolist()))
    print("      Y: " + str(matrix[1].tolist()))

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "confusion_labels": labels,
        "classification_report": classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def count_support_vectors(model, n_train):
    """Count the support vectors, the rows that decide where the boundary is."""
    svc = model.named_steps["svc"]
    per_class = {}
    for i in range(len(svc.classes_)):
        per_class[str(svc.classes_[i])] = int(svc.n_support_[i])
    total = sum(per_class.values())

    print("  support vectors: " + str(total) + " of " + str(n_train)
          + " training rows " + str(per_class))

    return {
        "total": total,
        "per_class": per_class,
        "n_features": int(svc.support_vectors_.shape[1]),
        "training_rows": int(n_train),
        "ratio_of_training_set": round(float(total) / n_train, 4),
    }


def get_samples(data):
    """A few rows from the top of the CSV for the samples table."""
    columns = config.FEATURE_COLUMNS + [config.TARGET_COLUMN]
    rows = []
    for row in data[columns].head(config.N_SAMPLE_ROWS).to_dict("records"):
        clean = {}
        for key in row:
            value = row[key]
            if pd.isna(value):
                clean[key] = None # JSON has no NaN
            elif hasattr(value, "item"):
                clean[key] = value.item() # numpy number to python number
            else:
                clean[key] = value
        rows.append(clean)
    return rows


def main():
    """Run the whole training from start to finish."""
    print("Loan approval model, version " + config.MODEL_VERSION)

    print("\n1. Loading the data")
    try:
        data, X, y = load_data()
    except RuntimeError as error:
        print("ERROR: " + str(error), file=sys.stderr)
        return 1
    print("  features: " + ", ".join(config.FEATURE_COLUMNS))
    counts = y.value_counts()
    print("  target " + config.TARGET_COLUMN + ": "
          + ", ".join(label + "=" + str(int(counts[label])) for label in counts.index))

    print("\n2. Train / test split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y, # same mix of Y and N in both halves
    )
    fill_values = get_fill_values(X_train)
    X_train = X_train.fillna(fill_values)
    X_test = X_test.fillna(fill_values)
    print("  train " + str(len(X_train)) + " rows, test " + str(len(X_test)) + " rows")

    print("\n3. Grid search")
    grid = GridSearchCV(build_pipeline(), config.PARAM_GRID,
                        cv=config.CV_FOLDS, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)
    model = grid.best_estimator_
    print("  best: " + str(grid.best_params_))
    print("  cv score: " + format(grid.best_score_, ".4f"))

    print("\n4. Results on the test set")
    metrics = evaluate(model, X_test, y_test)
    support_vectors = count_support_vectors(model, len(X_train))

    print("\n5. Saving")
    if not os.path.isdir(config.MODEL_DIR):
        os.makedirs(config.MODEL_DIR)
    joblib.dump(model, config.MODEL_PATH)

    metadata = {
        "model_version": config.MODEL_VERSION,
        "algorithm": "SVC (Support Vector Classifier)",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "dataset": {
            "name": "Analytics Vidhya - Loan Prediction (Kaggle), train.csv",
            "source": ("https://www.kaggle.com/datasets/anmolkumar/"
                       "analytics-vidhya-loan-prediction"),
            "total_rows": int(len(data)),
            "total_columns": int(len(data.columns)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
        },
        "features": {
            "selected": config.FEATURE_COLUMNS,
            "numeric": config.NUMERIC_FEATURES,
            "categorical": config.CATEGORICAL_FEATURES,
            "descriptions": config.FEATURE_DESCRIPTIONS,
            "category_values": config.CATEGORY_VALUES,
            "target": config.TARGET_COLUMN,
        },
        "metrics": metrics,
        "support_vectors": support_vectors,
        "samples": get_samples(data),
        # Numbers for the two charts on the model info page.
        "decision_boundary": chart_data.decision_boundary(
            model, X_train, y_train, fill_values),
        "margins": chart_data.margin_histogram(model, X_test),
    }
    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("  " + config.MODEL_PATH)
    print("  " + config.METADATA_PATH)
    print("\nDone. Now run:  python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
