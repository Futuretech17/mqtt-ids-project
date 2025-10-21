# src/attacks/run_fgsm_on_test.py
"""
Generate FGSM adversarial examples for the test set.
Ensures numeric conversion, label encoding, and full sample coverage.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch import nn

# ---- CONFIG ----
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
TEST_CSV = os.path.join(BASE_DIR, "data", "test_split_10pct.csv")
ADV_DIR = os.path.join(BASE_DIR, "results/fgsm")
SURROGATE_MODEL_PATH = os.path.join(BASE_DIR, "models", "surrogate_mlp.pt")
EPSILONS = [0.01, 0.05, 0.1, 0.15, 0.25, 0.5]
FEATURES = [
    'timestamp', 'tcp_flags', 'tcp_time_delta', 'tcp_len',
    'mqtt_conack_flags', 'mqtt_conflag_cleansess', 'mqtt_conflags',
    'mqtt_dupflag', 'mqtt_hdrflags', 'mqtt_kalive', 'mqtt_msg', 'mqtt_qos'
]
BATCH_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ----------------

os.makedirs(ADV_DIR, exist_ok=True)

# --- Helper function to convert hex/str to float ---
def hex_to_float(val):
    try:
        if isinstance(val, str):
            val = val.strip()
            if val.startswith("0x") or val.startswith("0X"):
                return float(int(val, 16))
        return float(val)
    except:
        return 0.0

# --- Load and preprocess test CSV ---
df = pd.read_csv(TEST_CSV, low_memory=False)

print(f"[INFO] Original columns in test CSV: {list(df.columns)}")
print(f"[INFO] Test CSV shape: {df.shape}")

# Ensure all expected features exist
for f in FEATURES:
    if f not in df.columns:
        df[f] = 0

# Convert hex/str features to float
df[FEATURES] = df[FEATURES].map(hex_to_float)

# --- Load surrogate model to check its configuration ---
surrogate_ckpt = torch.load(SURROGATE_MODEL_PATH, map_location=DEVICE)

# Reconstruct surrogate network from checkpoint info
class SurrogateMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)

input_dim = surrogate_ckpt["n_features"]
output_dim = surrogate_ckpt["n_classes"]
surrogate = SurrogateMLP(input_dim, output_dim).to(DEVICE)
surrogate.load_state_dict(surrogate_ckpt["model_state_dict"])
surrogate.eval()
print(f"[INFO] Loaded surrogate model: input_dim={input_dim}, output_dim={output_dim}")

# --- Filter test data based on surrogate model capabilities ---
print(f"[INFO] Original test set labels: {df['label'].unique()}")

if output_dim == 2:
    # Binary classification - map to legitimate vs attacks
    print("[INFO] Surrogate model is binary. Mapping to legitimate vs attacks.")
    
    # Define legitimate and attack classes
    legitimate_class = 'legitimate'
    attack_classes = ['slowite', 'dos', 'malformed', 'bruteforce', 'flood']
    
    # Filter out any labels that don't match our expected classes
    valid_labels = [legitimate_class] + attack_classes
    df_filtered = df[df['label'].isin(valid_labels)].copy()
    
    # Create binary labels
    df_filtered['binary_label'] = df_filtered['label'].apply(
        lambda x: 0 if x == legitimate_class else 1
    )
    
    X_test = df_filtered[FEATURES].to_numpy(dtype=float)
    y_test = df_filtered['binary_label'].to_numpy(dtype=int)
    
    print(f"[INFO] Filtered test set: {X_test.shape[0]} samples (removed {len(df) - len(df_filtered)} unmatched samples)")
    print(f"[INFO] Binary label distribution:")
    label_counts = pd.Series(y_test).value_counts().sort_index()
    for label, count in label_counts.items():
        label_name = 'legitimate' if label == 0 else 'attack'
        print(f"  {label} ({label_name}): {count} samples")

elif output_dim == 6:
    # Multi-class classification - use all 6 classes
    print("[INFO] Surrogate model supports 6 classes. Using all attack types.")
    
    X_test = df[FEATURES].to_numpy(dtype=float)
    y_test, label_mapping = pd.factorize(df['label'])
    y_test = y_test.astype(int)
    
    print(f"[INFO] Using full test set: {X_test.shape[0]} samples")
    print(f"[INFO] Label mapping: {dict(enumerate(label_mapping))}")

else:
    raise ValueError(f"Surrogate model has unexpected output dimension: {output_dim}")

# --- Adjust X_test to match surrogate input_dim ---
# Create extended feature names to handle padding
extended_features = FEATURES.copy()

if X_test.shape[1] < input_dim:
    pad_width = input_dim - X_test.shape[1]
    X_test = np.hstack([X_test, np.zeros((X_test.shape[0], pad_width))])
    # Add names for padded features
    for i in range(pad_width):
        extended_features.append(f'padded_feature_{i+1}')
    print(f"[INFO] Padded X_test with {pad_width} zeros")
elif X_test.shape[1] > input_dim:
    X_test = X_test[:, :input_dim]
    extended_features = extended_features[:input_dim]
    print(f"[INFO] Trimmed X_test to first {input_dim} features")
print(f"[INFO] Final X_test shape: {X_test.shape}")
print(f"[INFO] Using {len(extended_features)} feature columns")

# Convert to torch tensor
X_tensor = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
X_tensor.requires_grad = True

# --- FGSM attack ---
loss_fn = nn.CrossEntropyLoss()

for eps in EPSILONS:
    print(f"[INFO] Generating adversarial examples with eps={eps:.3f}")
    
    # Create a fresh tensor that requires gradients
    X_adv = X_tensor.clone().detach().requires_grad_(True)
    labels_tensor = torch.tensor(y_test, dtype=torch.long, device=DEVICE)

    # Forward pass
    outputs = surrogate(X_adv)
    loss = loss_fn(outputs, labels_tensor)
    
    # Backward pass to compute gradients
    surrogate.zero_grad()
    loss.backward()

    # FGSM perturbation
    with torch.no_grad():
        perturbation = eps * X_adv.grad.sign()
        X_adv = X_adv + perturbation

    # Detach and convert back to numpy
    X_adv_np = X_adv.detach().cpu().numpy()

    # Create adversarial DataFrame with correct column names
    df_adv = pd.DataFrame(X_adv_np, columns=extended_features)
    
    # Add metadata columns - check if 'id' column exists
    if output_dim == 2:
        # For binary case, use the filtered dataframe
        if 'id' in df_filtered.columns:
            df_adv["id"] = df_filtered["id"].values
        else:
            # Create sequential IDs if 'id' column doesn't exist
            df_adv["id"] = range(len(df_adv))
            print("[INFO] 'id' column not found, created sequential IDs")
        
        df_adv["original_label"] = df_filtered["label"].values
        df_adv["binary_label"] = df_filtered["binary_label"].values
        df_adv["adversarial_label"] = "adversarial"  # Mark as adversarial
        
    else:
        # For multi-class case, use original dataframe
        if 'id' in df.columns:
            df_adv["id"] = df["id"].values
        else:
            # Create sequential IDs if 'id' column doesn't exist
            df_adv["id"] = range(len(df_adv))
            print("[INFO] 'id' column not found, created sequential IDs")
        
        df_adv["original_label"] = df["label"].values
        df_adv["adversarial_label"] = "adversarial"  # Mark as adversarial

    # Save to CSV
    save_path = os.path.join(ADV_DIR, f"adv_eps_{eps:.3f}.csv")
    df_adv.to_csv(save_path, index=False)
    print(f"[INFO] Saved adversarial CSV for eps={eps:.3f} -> {save_path}")
    print(f"[INFO] Adversarial dataset shape: {df_adv.shape}")
    print(f"[INFO] Adversarial dataset columns: {list(df_adv.columns)}")

print("[INFO] FGSM attack completed successfully!")