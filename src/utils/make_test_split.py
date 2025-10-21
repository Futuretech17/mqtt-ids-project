import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Paths
dataset_path = "dataset/MQTTEEB-D_cleaned_data.csv"
output_path = "data/test_split_10pct.csv"

# Load dataset
df = pd.read_csv(dataset_path, low_memory=False)
print("Original dataset shape:", df.shape)

# Drop rows with NaN labels
df = df.dropna(subset=["label"])
print("After dropping NaN labels:", df.shape)

# Optional: Reset index
df = df.reset_index(drop=True)

# Train-test split (stratified)
_, test_df = train_test_split(
    df,
    test_size=0.1,
    random_state=42,
    stratify=df["label"]
)
print("Test split shape:", test_df.shape)

# Ensure the 'data' folder exists
os.makedirs("data", exist_ok=True)

# Save test split
test_df.to_csv(output_path, index=False)
print(f"✅ Test split saved to {output_path}")
