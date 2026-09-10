"""
Central configuration for the Heart Disease Classification project.

This module documents dataset semantics explicitly rather than leaving
column meanings implicit in code — important for a clinical dataset
where mis-encoding a variable (e.g. treating an ordinal as nominal)
can silently bias downstream models.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT_DIR / "data" / "raw" / "heart.csv"
FIGURES_DIR = ROOT_DIR / "results" / "figures"
TABLES_DIR = ROOT_DIR / "results" / "tables"
MODELS_DIR = ROOT_DIR / "results" / "models"

for d in (FIGURES_DIR, TABLES_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_OUTER_FOLDS = 5      # nested CV: outer loop for unbiased performance estimate
N_INNER_FOLDS = 3      # nested CV: inner loop for hyperparameter search
N_REPEATS = 2          # repeated stratified k-fold repeats for stability
TEST_SIZE = 0.20

TARGET = "target"

# ---------------------------------------------------------------------------
# Feature semantics
# ---------------------------------------------------------------------------
# True continuous features -> scale, treat as numeric
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Nominal (unordered) categorical features -> one-hot encode
NOMINAL_FEATURES = ["cp", "restecg", "thal"]

# Binary features -> already 0/1, passed through
BINARY_FEATURES = ["sex", "fbs", "exang"]

# Ordinal features -> kept as ordered integers (or one-hot, tested both ways)
ORDINAL_FEATURES = ["slope", "ca"]

ALL_FEATURES = CONTINUOUS_FEATURES + NOMINAL_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES

# Human-readable column descriptions (used in README/report generation)
COLUMN_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0: typical angina, 1: atypical angina, "
          "2: non-anginal pain, 3: asymptomatic)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    "restecg": "Resting electrocardiographic results (0: normal, "
               "1: ST-T abnormality, 2: probable/definite LV hypertrophy)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of the peak exercise ST segment (0: upsloping, "
             "1: flat, 2: downsloping)",
    "ca": "Number of major vessels (0-3) colored by fluoroscopy",
    "thal": "Thalassemia (1: normal, 2: fixed defect, 3: reversible defect)",
    "target": "Presence of heart disease (1 = disease, 0 = no disease)",
}

# Known data-quality caveat in the public Kaggle mirror of this dataset:
# `ca` (0-3) and `thal` (1-3 valid) contain out-of-range codes (4 and 0
# respectively) that are undocumented artifacts of a UCI re-upload, not
# genuine categories. We treat these as missing and impute them explicitly
# rather than silently modeling noise as signal.
KNOWN_INVALID_CODES = {"ca": [4], "thal": [0]}
