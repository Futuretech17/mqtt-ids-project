# src/save_scaler.py
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

DATA_READY = "dataset/MQTTEEB-D_ready.csv"
SCALER_PATH = "models/scaler.joblib"

# Load preprocessed dataset
df = pd.read_csv(DATA_READY, low_memory=False)

# Separate features and label
X = df.drop(columns=['label'])

# Convert all columns to numeric, invalid parsing will be set to 0
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

# Fit scaler on features
scaler = StandardScaler()
scaler.fit(X)

# Ensure models directory exists
os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)

# Save scaler
joblib.dump(scaler, SCALER_PATH)
print("Scaler saved to:", SCALER_PATH)
