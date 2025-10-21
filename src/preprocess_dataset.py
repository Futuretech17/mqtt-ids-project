"""
preprocess_dataset.py
--------------------
Professional preprocessing module for MQTTEEB-D dataset.

This module handles:
- Loading dataset from CSV
- Cleaning columns with mixed data types
- Encoding categorical features
- Handling missing values
- Balancing classes with SMOTE
- Returning features (X) and labels (y) ready for model training

Author: Benjamin Isaac Macharia
Date: 2025-10-07
"""

import pandas as pd
from imblearn.over_sampling import SMOTE

def load_and_preprocess_dataset(
    path: str,
    label_col: str = "label",
    smote: bool = True,
    random_state: int = 42
):
    """
    Load and preprocess the MQTT dataset.

    Parameters
    ----------
    path : str
        Full path to the CSV dataset.
    label_col : str
        Name of the target/label column.
    smote : bool
        Whether to apply SMOTE for class balancing.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    X_res : pd.DataFrame
        Feature matrix (all numeric).
    y_res : pd.Series
        Target labels (numeric, balanced if SMOTE applied).
    """

    print(f"📥 Loading dataset from: {path}")
    df = pd.read_csv(path, low_memory=False)  # Avoid dtype warning
    print("📊 Initial dataset shape:", df.shape)

    # -------------------------------
    # 1. Separate features and target
    # -------------------------------
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in dataset.")

    X = df.drop(columns=[label_col])
    y = df[label_col]

    print("🧹 Preprocessing features...")

    # ------------------------------------
    # 2. Convert object columns to numeric
    # ------------------------------------
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.to_numeric(X[col], errors='coerce')

    # ---------------------------------
    # 3. Handle missing values (NaNs)
    # ---------------------------------
    X = X.fillna(0)

    # -------------------------------
    # 4. Encode target labels numerically
    # -------------------------------
    if y.dtype == 'object':
        y = pd.Categorical(y).codes

    # -------------------------------
    # 5. Apply SMOTE for class imbalance
    # -------------------------------
    if smote:
        print("⚖️ Applying SMOTE to balance classes...")
        sm = SMOTE(random_state=random_state)
        X_res, y_res = sm.fit_resample(X, y)
        print("✅ After SMOTE, feature shape:", X_res.shape)
    else:
        X_res, y_res = X, y
        print("ℹ️ SMOTE not applied. Returning original dataset.")

    return X_res, y_res


if __name__ == "__main__":
    # Quick test when running this script directly
    dataset_path = "dataset/MQTTEEB-D_cleaned_data.csv"
    X, y = load_and_preprocess_dataset(dataset_path)
    print("🚀 Preprocessing complete. Ready for model training.")
