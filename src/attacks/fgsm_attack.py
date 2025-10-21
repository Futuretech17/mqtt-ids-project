"""
fgsm_attack.py
Feature-space FGSM adversarial generator for the MQTT IDS pipeline.

- Automatically adapts input vector size to match surrogate model expected input dimension.
- Produces FGSM perturbed feature vectors and saves them as CSV for later evaluation.

Assumptions:
- surrogate model is a PyTorch model saved at models/surrogate_mlp.pt
- feature_encoder implements:
    - encode(sample_dict) -> numpy array (1D)
- RF model evaluation is done elsewhere.

Outputs:
- results/fgsm/adv_eps_{eps:.3f}.csv
"""

import os
import json
from typing import List, Dict, Any
import numpy as np
import torch
import torch.nn.functional as F

RESULTS_DIR = "results/fgsm"

# -----------------------------
# Utility functions
# -----------------------------
from src.models.surrogate_arch import SurrogateMLP

def load_surrogate(path="models/surrogate_mlp.pt", device="cpu"):
    """
    Load the surrogate model, handling both raw state_dict and checkpoint dict formats.
    """
    checkpoint = torch.load(path, map_location=device)

    # Initialize model with correct input dim (adjust if needed)
    model = SurrogateMLP(input_dim=13)

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        # Directly loaded model object
        model = checkpoint

    model.to(device)
    model.eval()
    return model


def get_expected_input_dim(model):
    """Infer expected input dimension from the first Linear layer of the MLP."""
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            return module.in_features
    raise ValueError("Could not infer input dimension from surrogate model.")


def to_tensor(x: np.ndarray, device="cpu"):
    return torch.tensor(x, dtype=torch.float32, device=device, requires_grad=True)


def from_tensor(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


# -----------------------------
# FGSM core functions
# -----------------------------
def generate_fgsm_for_vector(x_np: np.ndarray, surrogate, eps: float, device="cpu") -> np.ndarray:
    x = to_tensor(x_np, device)
    x.requires_grad = True

    out = surrogate(x.unsqueeze(0))

    # Simple heuristic: minimize benign log-prob
    if out.ndim == 2 and out.shape[1] >= 2:
        probs = F.softmax(out, dim=1)
        benign_idx = 0
        loss = -torch.log(probs[0, benign_idx] + 1e-12)
    else:
        loss = -out.sum()

    surrogate.zero_grad()
    loss.backward()
    grad = x.grad.detach()

    x_adv = x.detach() + eps * torch.sign(grad)
    return from_tensor(x_adv)


def generate_fgsm_batch(vectors: np.ndarray, surrogate, eps: float, device="cpu", batch_size: int = 256) -> np.ndarray:
    advs = []
    N = vectors.shape[0]
    for i in range(0, N, batch_size):
        batch = vectors[i : i + batch_size]
        batch_adv = [generate_fgsm_for_vector(x, surrogate, eps, device=device) for x in batch]
        advs.append(np.stack(batch_adv))
    return np.vstack(advs)


# -----------------------------
# Input adaptation
# -----------------------------
def adapt_vector_length(vec: np.ndarray, expected_dim: int) -> np.ndarray:
    """
    Pad with zeros or truncate to match expected_dim.
    """
    if len(vec) == expected_dim:
        return vec
    elif len(vec) < expected_dim:
        padded = np.zeros(expected_dim, dtype=float)
        padded[:len(vec)] = vec
        return padded
    else:
        return vec[:expected_dim]


# -----------------------------
# Save results
# -----------------------------
def save_adversarial_vectors(sample_ids: List[Any], orig_vectors: np.ndarray, adv_vectors: np.ndarray, eps: float, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"adv_eps_{eps:.3f}.csv")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("sample_id,eps,orig_vec,adv_vec\n")
        for sid, orig, adv in zip(sample_ids, orig_vectors, adv_vectors):
            fh.write(f"{sid},{eps},{json.dumps(orig.tolist())},{json.dumps(adv.tolist())}\n")
    return out_path


# -----------------------------
# Smoke / main test
# -----------------------------
def main_smoke_test(sample_rows: List[Dict[str, Any]], feature_encoder, surrogate_path="models/surrogate_mlp.pt", epsilons=[0.01, 0.05], device="cpu"):
    surrogate = load_surrogate(surrogate_path, device=device)
    expected_dim = get_expected_input_dim(surrogate)

    sample_ids = []
    orig_vectors = []
    for row in sample_rows:
        sample_ids.append(row["id"])
        vec = feature_encoder.encode(row)
        vec = adapt_vector_length(vec, expected_dim)
        orig_vectors.append(vec)
    orig_vectors = np.vstack(orig_vectors)

    for eps in epsilons:
        adv_vectors = generate_fgsm_batch(orig_vectors, surrogate, eps, device=device)
        out_path = save_adversarial_vectors(sample_ids, orig_vectors, adv_vectors, eps)
        print(f"✅ Saved FGSM adv vectors for eps={eps} -> {out_path}")


# -----------------------------
# Standalone run
# -----------------------------
if __name__ == "__main__":
    # Dummy encoder for local smoke test only.
    class DummyEncoder:
        def encode(self, s):
            return np.array(s.get("features", []), dtype=float)

    samples = [
        {"id": "s1", "features": [0.1, 0.2, 0.3]},
        {"id": "s2", "features": [0.5, 0.1, -0.2]},
    ]
    fe = DummyEncoder()

    try:
        main_smoke_test(samples, fe, surrogate_path="models/surrogate_mlp.pt", epsilons=[0.01])
    except Exception as e:
        print("Smoke run failed (expected if surrogate model missing or incompatible). Error:", e)
