# src/attacks/run_protocol_aware.py
"""
Main experiment runner for protocol-aware adversarial generation.
"""

import os
import pandas as pd
import numpy as np
import joblib

# Import our components
from protocol_aware_generator import ProtocolAwareGenerator
from feature_extractor import MQTTFeatureExtractor, RF_FEATURES

def main():
    print("Starting Protocol-Aware Adversarial Generation Experiment...")
    
    # Load your actual model and data
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_best_1759917437.joblib")
    TEST_CSV = os.path.join(BASE_DIR, "data", "test_split_10pct.csv")
    
    print("Loading model and data...")
    model = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_CSV)
    
    # Test on malicious samples only
    malicious_data = test_data[test_data['label'] != 'legitimate']
    print(f"Testing on {len(malicious_data.head(3))} malicious samples")
    
    # Create feature extractor and generator
    feature_extractor = MQTTFeatureExtractor(RF_FEATURES)
    generator = ProtocolAwareGenerator(feature_extractor, model, 'legitimate')
    
    # Run experiment
    results = []
    for i, (idx, sample) in enumerate(malicious_data.head(3).iterrows()):
        print(f"\n--- Sample {i+1} ---")
        
        packet_dict = sample.to_dict()
        result = generator.generate(packet_dict, budget_B=0.3)
        
        if result:
            print(f"✓ Generated adversarial example")
            print(f"  Original QoS: {packet_dict.get('mqtt_qos')}")
            print(f"  Adversarial QoS: {result['trace'].get('mqtt_qos')}")
        else:
            print("✗ No adversarial example generated")
    
    print("\n✅ Protocol-aware generator test completed!")

if __name__ == "__main__":
    main()