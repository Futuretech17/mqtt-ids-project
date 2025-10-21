"""
baseline_ids.py
---------------
Train and evaluate a baseline Random Forest Intrusion Detection System (IDS)
on the MQTTEEB-D cleaned dataset. This version integrates a professional
preprocessing workflow from `preprocess_dataset.py`, ensuring robust data
handling and balanced training.

Saves:
    - Trained model to models/rf_baseline.joblib
    - Evaluation metrics printed to console

Author: Benjamin Isaac Macharia
Date: 2025-10-07
"""

from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os

# Import configuration and preprocessing module
from src.config import MQTTEEB_CSV, MODELS_DIR, SEED, TEST_SIZE, RF_DEFAULTS
from src.preprocess_dataset import load_and_preprocess_dataset


def train_random_forest(X_train, y_train, params=None):
    """
    Train a Random Forest classifier.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.
    params : dict, optional
        Parameters for RandomForestClassifier.

    Returns
    -------
    rf : RandomForestClassifier
        Trained random forest model.
    """
    params = params or {}
    print("Initializing Random Forest with parameters:", params)
    rf = RandomForestClassifier(**params)
    rf.fit(X_train, y_train)
    return rf


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model using accuracy, F1-score, and classification report.
    """
    print("Evaluating model performance...")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\n🧠 Model Evaluation Summary")
    print(f"---------------------------------")
    print(f"Accuracy: {acc:.4f}")
    print(f"Weighted F1-score: {f1:.4f}\n")
    print("Detailed classification report:\n")
    print(classification_report(y_test, y_pred))

    return acc, f1


def main():
    """
    Full baseline IDS training pipeline:
    1. Load and preprocess dataset (SMOTE applied)
    2. Split into train/test sets
    3. Train Random Forest classifier
    4. Evaluate and save model
    """

    print("===========================================")
    print("🚀 BASELINE RANDOM FOREST IDS - TRAINING RUN")
    print("===========================================\n")

    # -------------------------------------------------------
    # STEP 1: Load and preprocess the dataset
    # -------------------------------------------------------
    print(f"Loading dataset from: {MQTTEEB_CSV}")
    X, y = load_and_preprocess_dataset(MQTTEEB_CSV, label_col="Label", smote=True, random_state=SEED)

    print(f"\nDataset ready. Feature shape: {X.shape}, Label shape: {y.shape}")

    # -------------------------------------------------------
    # STEP 2: Train-test split
    # -------------------------------------------------------
    print("\nSplitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

    # -------------------------------------------------------
    # STEP 3: Train Random Forest model
    # -------------------------------------------------------
    print("\nTraining Random Forest model...")
    rf = train_random_forest(X_train, y_train, params=RF_DEFAULTS)

    # -------------------------------------------------------
    # STEP 4: Evaluate model
    # -------------------------------------------------------
    acc, f1 = evaluate_model(rf, X_test, y_test)

    # -------------------------------------------------------
    # STEP 5: Save trained model
    # -------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "rf_baseline.joblib"
    joblib.dump(rf, model_path)
    print(f"\n✅ Model training complete. Saved to: {model_path}")

    print("\nSummary:")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Baseline Random Forest IDS training finished successfully ✅")


if __name__ == "__main__":
    main()
