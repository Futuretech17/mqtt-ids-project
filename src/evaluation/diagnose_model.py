# src/evaluation/eval_adversarial_fixed.py
"""
Fixed evaluation script that handles label mapping between model and test data.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, classification_report

# ---- CONFIG ----
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_best_1759917437.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.joblib")
TEST_CSV = os.path.join(BASE_DIR, "data", "test_split_10pct.csv")
ADV_DIR = os.path.join(BASE_DIR, "results", "fgsm")
# ----------------


def load_model_and_scaler():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    return model, scaler


def prepare_features(df, model, scaler=None):
    """Prepare features for model prediction."""
    expected_features = list(model.feature_names_in_)
    feature_cols = [col for col in expected_features if col not in ['label_encoded', 'label', 'binary_label']]
    
    # Add missing features as zeros
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    
    X = df[feature_cols].copy()
    
    # Convert hex strings
    def hex_to_float(val):
        try:
            if isinstance(val, str):
                val = val.strip()
                if val.startswith("0x") or val.startswith("0X"):
                    return float(int(val, 16))
            return float(val)
        except:
            return 0.0
    
    X = X.map(hex_to_float)
    
    # Apply scaler
    if scaler:
        try:
            X = pd.DataFrame(scaler.transform(X), columns=feature_cols)
        except Exception as e:
            print(f"[WARNING] Scaling failed: {e}")
    
    return X


def map_labels(y_true, model_classes):
    """Map string labels to model's expected format."""
    if isinstance(model_classes[0], (int, np.integer)) and isinstance(y_true.iloc[0] if hasattr(y_true, 'iloc') else y_true[0], str):
        # Model outputs numeric, we have string labels - need mapping
        unique_labels = np.unique(y_true)
        
        if len(model_classes) == 2 and len(unique_labels) > 2:
            # Binary classification on multi-class data
            legitimate_labels = ['legitimate']
            attack_labels = ['slowite', 'dos', 'malformed', 'bruteforce', 'flood']
            
            y_mapped = []
            for label in y_true:
                if label in legitimate_labels:
                    y_mapped.append(0)
                elif label in attack_labels:
                    y_mapped.append(1)
                else:
                    y_mapped.append(1)  # default to attack for unknown
            return np.array(y_mapped)
        else:
            # Create direct mapping
            label_to_num = {label: i for i, label in enumerate(unique_labels)}
            return np.array([label_to_num[label] for label in y_true])
    
    return y_true


def main():
    model, scaler = load_model_and_scaler()
    
    print("=== MODEL INFO ===")
    print(f"Model classes: {model.classes_}")
    print(f"Model feature names: {list(model.feature_names_in_)}")
    
    # Load clean test data
    df_test = pd.read_csv(TEST_CSV)
    X_clean = prepare_features(df_test, model, scaler)
    y_true_clean = df_test['label']
    
    # Map labels to model's expected format
    y_true_mapped = map_labels(y_true_clean, model.classes_)
    
    # Get clean predictions
    y_pred_clean = model.predict(X_clean)
    
    # Calculate clean accuracy
    clean_acc = accuracy_score(y_true_mapped, y_pred_clean)
    print(f"\n=== CLEAN TEST RESULTS ===")
    print(f"Clean Accuracy: {clean_acc:.4f}")
    
    if len(model.classes_) == 2:
        print("\nClean Classification Report (Binary):")
        print(classification_report(y_true_mapped, y_pred_clean, target_names=['legitimate', 'attack']))
    
    # Evaluate adversarial examples
    print(f"\n=== ADVERSARIAL EVALUATION ===")
    
    for file in sorted(os.listdir(ADV_DIR)):
        if not file.startswith("adv_eps") or not file.endswith(".csv"):
            continue
        
        eps = file.split("_")[-1].replace(".csv", "")
        adv_path = os.path.join(ADV_DIR, file)
        
        df_adv = pd.read_csv(adv_path)
        X_adv = prepare_features(df_adv, model, scaler)
        
        # Get original labels from adversarial file
        if 'original_label' in df_adv.columns:
            y_true_adv = df_adv['original_label']
        else:
            y_true_adv = df_adv['label']
        
        y_true_adv_mapped = map_labels(y_true_adv, model.classes_)
        y_pred_adv = model.predict(X_adv)
        
        adv_acc = accuracy_score(y_true_adv_mapped, y_pred_adv)
        
        # Calculate metrics
        correctly_classified_clean = (y_pred_clean == y_true_mapped)
        changed_predictions = (y_pred_clean != y_pred_adv)
        
        esr = np.sum(correctly_classified_clean & changed_predictions) / np.sum(correctly_classified_clean) if np.sum(correctly_classified_clean) > 0 else 0
        pvr = np.mean(changed_predictions)
        
        print(f"\n--- FGSM eps={eps} ---")
        print(f"Adversarial Accuracy: {adv_acc:.4f}")
        print(f"Evasion Success Rate (ESR): {esr:.4f}")
        print(f"Prediction Variation Rate (PVR): {pvr:.4f}")
        
        if len(model.classes_) == 2:
            print(f"Attack Success: {1 - adv_acc:.4f}")

if __name__ == "__main__":
    main()