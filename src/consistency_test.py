# src/consistency_test.py
"""
Consistency test to compare FGSM and Protocol-Aware on the SAME data and model.
"""

import os
import pandas as pd
import numpy as np
import joblib
from attacks.protocol_aware_generator_enhanced import ProtocolAwareGeneratorFixed
from attacks.feature_extractor import MQTTFeatureExtractor, RF_FEATURES

def run_consistent_test():
    print("=== RUNNING CONSISTENT COMPARISON ===")
    
    # Load the SAME model and data for both methods
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_best_1759917437.joblib")
    TEST_CSV = os.path.join(BASE_DIR, "data", "test_split_10pct.csv")
    
    print(f"Loading model from: {MODEL_PATH}")
    print(f"Loading test data from: {TEST_CSV}")
    
    model = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_CSV)
    
    # Use the SAME 76 samples for both methods
    malicious_data = test_data[test_data['label'] != 'legitimate'].head(76)
    print(f"Using {len(malicious_data)} malicious samples for both methods")
    
    # Test 1: Protocol-Aware on these 76 samples
    print("\n--- Testing Protocol-Aware Attacks ---")
    feature_extractor = MQTTFeatureExtractor(RF_FEATURES)
    protocol_generator = ProtocolAwareGeneratorFixed(feature_extractor, model)
    
    protocol_success = 0
    for i, (idx, sample) in enumerate(malicious_data.iterrows()):
        if i % 10 == 0:
            print(f"  Processing sample {i+1}/{len(malicious_data)}...")
            
        packet_dict = sample.to_dict()
        original_features = feature_extractor(packet_dict)
        original_features_df = pd.DataFrame([original_features], columns=RF_FEATURES)
        original_pred = model.predict(original_features_df)[0]
        
        # Skip if already benign (class 1)
        if original_pred == 1:
            continue
            
        result = protocol_generator.generate(packet_dict, budget_B=2.0)
        if result:
            adversarial_features = feature_extractor(result['trace'])
            adversarial_features_df = pd.DataFrame([adversarial_features], columns=RF_FEATURES)
            adversarial_pred = model.predict(adversarial_features_df)[0]
            if adversarial_pred == 1:  # Successfully evaded to benign
                protocol_success += 1
                print(f"    ✅ Evasion success #{protocol_success}")
    
    protocol_esr = protocol_success / len(malicious_data)
    print(f"Protocol-Aware ESR on {len(malicious_data)} samples: {protocol_esr:.2%} ({protocol_success}/{len(malicious_data)})")
    
    # Test 2: We'll add FGSM on the same samples next
    print("\n--- Testing FGSM on Same Samples ---")
    print("Need to adapt FGSM code for direct comparison...")
    
    # For now, let's just get the baseline accuracy on these samples
    correct_predictions = 0
    for i, (idx, sample) in enumerate(malicious_data.iterrows()):
        packet_dict = sample.to_dict()
        features = feature_extractor(packet_dict)
        features_df = pd.DataFrame([features], columns=RF_FEATURES)
        pred = model.predict(features_df)[0]
        
        # In multi-class, we consider it "correct" if it predicts attack (not benign)
        # since all these samples are malicious
        if pred != 1:  # Not predicted as benign
            correct_predictions += 1
    
    baseline_accuracy = correct_predictions / len(malicious_data)
    print(f"Baseline detection on {len(malicious_data)} malicious samples: {baseline_accuracy:.2%}")
    
    print(f"\n=== INTERIM RESULTS ===")
    print(f"Sample size: {len(malicious_data)} malicious samples")
    print(f"Protocol-Aware ESR: {protocol_esr:.2%}")
    print(f"Baseline detection rate: {baseline_accuracy:.2%}")
    print(f"Note: FGSM comparison pending adaptation")

if __name__ == "__main__":
    run_consistent_test()