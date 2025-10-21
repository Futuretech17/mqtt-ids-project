"""
data_preprocessing.py

This script loads and preprocesses the MQTTEEB-D_cleaned_data.csv dataset 
for use in machine learning-based intrusion detection experiments.
It demonstrates how to:
    1. Load the dataset using pandas.
    2. Inspect and handle missing or inconsistent values.
    3. Encode categorical labels for ML models.
    4. Save the cleaned dataset for further use.
"""

# =========================
# 1. Import dependencies
# =========================
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# =========================
# 2. Load dataset
# =========================
DATA_PATH = "dataset/MQTTEEB-D_cleaned_data.csv"

print(f"📂 Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH, low_memory=False)

print(f"✅ Dataset loaded successfully with {df.shape[0]} rows and {df.shape[1]} columns.\n")

# =========================
# 3. Inspect the dataset
# =========================
print("🔍 Preview of the first 5 rows:")
print(df.head(), "\n")

print("📊 Column summary:")
print(df.info(), "\n")

# =========================
# 4. Handle missing values
# =========================
missing = df.isnull().sum()
print("⚠️ Missing values per column:\n", missing, "\n")

# Example: Drop or fill missing values (if any)
df = df.dropna()

# =========================
# 5. Encode categorical labels
# =========================
if 'label' in df.columns:
    encoder = LabelEncoder()
    df['label_encoded'] = encoder.fit_transform(df['label'])
    print("🎯 Encoded labels:", dict(zip(encoder.classes_, encoder.transform(encoder.classes_))), "\n")

# =========================
# 6. Save cleaned version
# =========================
OUTPUT_PATH = "dataset/MQTTEEB-D_ready.csv"
df.to_csv(OUTPUT_PATH, index=False)
print(f"💾 Cleaned and encoded dataset saved to: {OUTPUT_PATH}")
