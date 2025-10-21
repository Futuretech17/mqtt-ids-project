"""
train_model.py
---------------
This module handles the training and evaluation of machine learning models
on the preprocessed MQTTEEB-D MQTT intrusion detection dataset.

Features:
- Loads preprocessed dataset from preprocess_dataset.py
- Splits data into training and test sets
- Trains a Random Forest classifier (can be extended with other models)
- Evaluates model using accuracy, precision, recall, F1-score
- Generates and displays confusion matrix
- Saves the trained model for later use (e.g., adversarial testing)

Author: Benjamin Isaac Macharia
Date: 2025-10-08
"""

import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from preprocess_dataset import load_and_preprocess_dataset  # import your function

# -----------------------------------------------------
# 1. Load and preprocess dataset
# -----------------------------------------------------
print("Loading and preprocessing dataset...")
dataset_path = "dataset/MQTTEEB-D_cleaned_data.csv"
X, y = load_and_preprocess_dataset(dataset_path)

# -----------------------------------------------------
# 2. Train-test split
# -----------------------------------------------------
print("Splitting dataset into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")

# -----------------------------------------------------
# 3. Initialize and train the model
# -----------------------------------------------------
print("Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,        # Number of trees
    max_depth=None,         # Let trees grow fully
    random_state=42,
    n_jobs=-1               # Use all CPU cores for speed
)
model.fit(X_train, y_train)
print("✅ Model training complete.")

# -----------------------------------------------------
# 4. Evaluate the model
# -----------------------------------------------------
print("Evaluating model on test set...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
conf_matrix = confusion_matrix(y_test, y_pred)

print("\n📊 Evaluation Results:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(conf_matrix)

# -----------------------------------------------------
# 5. Save the trained model
# -----------------------------------------------------
model_path = "models/random_forest_mqtt_ids.joblib"

# Make sure model folder exists
import os
os.makedirs("models", exist_ok=True)

joblib.dump(model, model_path)
print(f"💾 Model saved successfully at: {model_path}")
