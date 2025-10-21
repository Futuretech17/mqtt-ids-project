# src/config.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # project root
DATA_DIR = ROOT / "dataset"                  # uses dataset/ folder inside repo
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

# dataset filename (we copied the cleaned csv into dataset/)
MQTTEEB_CSV = DATA_DIR / "MQTTEEB-D_cleaned_data.csv"

# Reproducibility and train/test split
SEED = 42
TEST_SIZE = 0.3

# SMOTE
SMOTE_RANDOM_STATE = 42

# Random Forest defaults
RF_DEFAULTS = {
    "n_estimators": 100,
    "max_depth": None,
    "max_features": "sqrt",
    "random_state": SEED,
    "n_jobs": -1
}
