import json
import numpy as np
from joblib import load

# ✅ Replace with your actual model path
model_path = "models/rf_best_1759917437.joblib"
best_params_path = "models/best_params_1759917437.json"

# Load the tuned model
rf_best = load(model_path)

# Extract best params
best_params = rf_best.get_params()

# Convert numpy.int64 (and similar) to native Python types
best_params_clean = {
    k: (int(v) if isinstance(v, np.integer)
        else float(v) if isinstance(v, np.floating)
        else v)
    for k, v in best_params.items()
}

# Save clean JSON
with open(best_params_path, "w") as fh:
    json.dump(best_params_clean, fh, indent=2)

print(f"✅ Best parameters successfully saved to {best_params_path}")
