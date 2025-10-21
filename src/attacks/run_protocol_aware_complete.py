# src/attacks/run_protocol_aware_complete.py
"""
Complete experiment runner with ESR + PVR metrics as per methodology.
"""

import os
import pandas as pd
import numpy as np
import joblib
from mqtt_validators import MQTTValidator
from protocol_aware_generator_enhanced import ProtocolAwareGeneratorEnhanced
from feature_extractor import MQTTFeatureExtractor, RF_FEATURES

def main():
    print("=== Complete Protocol-Aware Evaluation (ESR + PVR) ===")
    
    # Load model and data
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_best_1759917437.joblib")
    TEST_CSV = os.path.join(BASE_DIR, "data", "test_split_10pct.csv")
    
    print("Loading model and data...")
    model = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_CSV)
    
    # Test on first 30 malicious samples for quick results
    malicious_data = test_data[test_data['label'] != 'legitimate'].head(30)
    print(f"Testing on {len(malicious_data)} malicious samples")
    
    # Create components
    feature_extractor = MQTTFeatureExtractor(RF_FEATURES)
    generator = ProtocolAwareGeneratorEnhanced(feature_extractor, model)
    validator = MQTTValidator()
    
    # Track metrics from methodology 3.6.1
    results = []
    successful_evasions = 0
    valid_candidates = 0
    total_candidates_generated = 0
    
    for i, (idx, sample) in enumerate(malicious_data.iterrows()):
        print(f"Sample {i+1}/{len(malicious_data)}...")
        
        packet_dict = sample.to_dict()
        
        # Get original prediction
        original_features = feature_extractor(packet_dict)
        original_pred = model.predict([original_features])[0]
        original_prob = model.predict_proba([original_features])[0]
        
        # Skip if already benign
        if original_pred == 1:  # Assuming 1 is benign class
            continue
        
        # Generate adversarial example
        result = generator.generate(packet_dict, budget_B=0.5)
        total_candidates_generated += 1
        
        if result:
            # Validate the candidate (PVR calculation)
            is_valid, validation_details = validator.validate_protocol(result['trace'])
            
            if is_valid:
                valid_candidates += 1
                
                # Test evasion (ESR calculation)
                adversarial_features = feature_extractor(result['trace'])
                adversarial_pred = model.predict([adversarial_features])[0]
                
                evasion_success = (adversarial_pred == 1)  # Benign class
                
                if evasion_success:
                    successful_evasions += 1
                    print(f"  ✓ EVASION SUCCESS: {original_pred} → {adversarial_pred}")
                else:
                    print(f"  ✗ Evasion failed: {original_pred} → {adversarial_pred}")
                
                results.append({
                    'sample_id': idx,
                    'evasion_success': evasion_success,
                    'protocol_valid': True,
                    'original_pred': original_pred,
                    'adversarial_pred': adversarial_pred,
                    'original_benign_prob': original_prob[1],
                    'adversarial_benign_prob': result['score'],
                    'changes_made': describe_changes(packet_dict, result['trace']),
                    'validation_details': str(validation_details)
                })
            else:
                print(f"  ✗ Invalid protocol: Candidate rejected")
                results.append({
                    'sample_id': idx,
                    'evasion_success': False,
                    'protocol_valid': False,
                    'original_pred': original_pred,
                    'adversarial_pred': 'INVALID',
                    'original_benign_prob': original_prob[1],
                    'adversarial_benign_prob': 0,
                    'changes_made': 'None',
                    'validation_details': str(validation_details)
                })
        else:
            print(f"  ✗ No candidate generated")
            results.append({
                'sample_id': idx,
                'evasion_success': False,
                'protocol_valid': False,
                'original_pred': original_pred,
                'adversarial_pred': 'NO_CANDIDATE',
                'original_benign_prob': original_prob[1],
                'adversarial_benign_prob': 0,
                'changes_made': 'None',
                'validation_details': 'No candidate'
            })
    
    # Calculate metrics from methodology 3.6.1
    esr = successful_evasions / len(malicious_data) if len(malicious_data) > 0 else 0
    pvr = valid_candidates / total_candidates_generated if total_candidates_generated > 0 else 0
    
    print(f"\n=== METHODOLOGY METRICS (3.6.1) ===")
    print(f"Evasion Success Rate (ESR): {esr:.4f} ({esr*100:.2f}%)")
    print(f"Protocol Validity Rate (PVR): {pvr:.4f} ({pvr*100:.2f}%)")
    print(f"Total samples: {len(malicious_data)}")
    print(f"Valid candidates: {valid_candidates}")
    print(f"Successful evasions: {successful_evasions}")
    
    print(f"\n=== COMPARISON WITH FGSM ===")
    print(f"Protocol-Aware: ESR={esr*100:.2f}%, PVR={pvr*100:.2f}%")
    print(f"FGSM Feature-Space: ESR=51.19%, PVR=~10% (estimated)")
    
    # Save results
    results_df = pd.DataFrame(results)
    output_dir = os.path.join(BASE_DIR, "results", "protocol_aware")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "complete_results.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}")

def describe_changes(original: dict, adversarial: dict) -> str:
    changes = []
    for field in ['mqtt_qos', 'mqtt_topic', 'timestamp', 'tcp_time_delta', 'mqtt_dupflag']:
        if field in original and field in adversarial and original[field] != adversarial[field]:
            changes.append(f"{field}: {original[field]}→{adversarial[field]}")
    return ", ".join(changes) if changes else "Minor changes"

if __name__ == "__main__":
    main()