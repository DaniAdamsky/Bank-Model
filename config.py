"""Settings shared by train_model.py and the web app."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
STATIC_DIR = os.path.join(BASE_DIR, "static")

DATASET_PATH = os.path.join(DATA_DIR, "train.csv")

MODEL_VERSION = "1.0"
MODEL_FILENAME = "loan_svc_model_v" + MODEL_VERSION + ".pkl"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)

# Extra info for the model info page that we cannot read back out of the .pkl.
METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")

# Dataset: Analytics Vidhya "Loan Prediction" on Kaggle (614 rows, 13 columns)
# https://www.kaggle.com/datasets/anmolkumar/analytics-vidhya-loan-prediction
# Of the three files there we use train.csv, the only one with Loan_Status.
# Kaggle needs an API token to download, so we take the same file from GitHub.
DATASET_URLS = [
    "https://raw.githubusercontent.com/ASHOKKUMAR-K/Machine-Learning-Projects"
    "/master/02.Loan_Status_Prediction/data/train_u6lujuX_CVtuZ9i.csv",
    "https://raw.githubusercontent.com/limchiahooi/loan-approval-prediction"
    "/master/train_u6lujuX_CVtuZ9i.csv",
]

# 7 features + the target.
# These 5 are numbers. ApplicantIncome reaches 81000 while Credit_History is
# only 0 or 1, which is why they need StandardScaler.
NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]
# These 2 are text, so they get one hot encoded.
CATEGORICAL_FEATURES = ["Married", "Education"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Loan_Status"

CATEGORY_VALUES = {
    "Married": ["No", "Yes"],
    "Education": ["Not Graduate", "Graduate"],
}

# Y = approved. This is the class we measure precision and recall on.
POSITIVE_LABEL = "Y"
NEGATIVE_LABEL = "N"

FEATURE_DESCRIPTIONS = {
    "ApplicantIncome": "Primary applicant's monthly income",
    "CoapplicantIncome": "Co-applicant's monthly income",
    "LoanAmount": "Requested loan amount, in thousands",
    "Loan_Amount_Term": "Term of the loan, in months",
    "Credit_History": "Credit history meets guidelines (1 = yes, 0 = no)",
    "Married": "Marital status of the applicant",
    "Education": "Applicant education level",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# "svc__C" means the C of the step called svc in the pipeline.
PARAM_GRID = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
    "svc__kernel": ["rbf", "linear", "poly"],
}

N_SAMPLE_ROWS = 8

# The two features drawn on the decision boundary chart. Credit_History has to
# be one of them: if you hold it fixed and sweep two of the money columns, the
# decision value stays near +1 (or near -1) everywhere and the chart comes out
# with no boundary line on it at all.
BOUNDARY_FEATURES = ["Credit_History", "ApplicantIncome"]
BOUNDARY_GRID_STEPS = 60
MARGIN_HISTOGRAM_BINS = 30

# Shown on both pages when the model file is missing.
MODEL_MISSING_MESSAGE = (
    "The model file was not found. "
    "Please train the model and save it before running the app."
)

# 127.0.0.1 = only this computer can open the site.
HOST = "127.0.0.1"
PORT = 5000
