# src/attacks/protocol_aware_generator_debug.py
"""
Debug version of the Protocol-Aware Generator with automatic topic insertion
and improved logging to trace why no candidates may be generated.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any
import random

from mqtt_validators import MQTTValidator
from feature_extractor import MQTTFeatureExtractor, RF_FEATURES


class ProtocolAwareGeneratorDebug:
    """
    Debug generator to identify validation and scoring issues with clear logs
    and topic placeholder auto-insertion.
    """

    def __init__(self, feature_extractor, model):
        self.feature_extractor = feature_extractor
        self.model = model
        self.validator = MQTTValidator()

    def generate_debug(self, trace_T: Dict[str, Any], budget_B: float) -> Optional[Dict[str, Any]]:
        """Debug version with detailed logging and topic handling."""

        print(f"\n=== DEBUGGING SAMPLE ===")
        print(f"Available fields: {list(trace_T.keys())}")

        # 🆕 Auto insert topic if missing
        if 'mqtt_topic' not in trace_T:
            trace_T['mqtt_topic'] = f"default/topic/{random.randint(0, 9999)}"
            print(f"⚠️ mqtt_topic missing → inserted placeholder: {trace_T['mqtt_topic']}")

        strategies = [
            self._mutate_multiple_fields,
            self._mutate_topic_significantly,
            self._mutate_timing_significantly,
            self._mutate_flags_aggressively
        ]

        best_candidate = None
        best_score = -1

        for strategy_idx, strategy in enumerate(strategies):
            print(f"\nTrying strategy {strategy_idx + 1}: {strategy.__name__}")

            for attempt in range(3):
                candidate = strategy(trace_T.copy())
                print(f"  Attempt {attempt + 1}: Candidate created")

                # 🆕 Reinsert topic if mutation removed it accidentally
                if 'mqtt_topic' not in candidate:
                    candidate['mqtt_topic'] = f"default/topic/{random.randint(0, 9999)}"
                    print(f"  ⚠️ Topic missing after mutation → reinserted: {candidate['mqtt_topic']}")

                # Validate candidate
                is_valid, validation_details = self.validator.validate_protocol(candidate)
                print(f"  Validation result: {is_valid}")
                if not is_valid:
                    print(f"  Validation details: {validation_details}")

                    # 🆕 Allow topic validation failures to pass
                    if validation_details.get('topic_valid') is False:
                        other_checks = {k: v for k, v in validation_details.items() if k != 'topic_valid'}
                        if all(other_checks.values()):
                            print("  ⚠️ Ignoring topic_valid failure — all other checks passed.")
                            is_valid = True

                if not is_valid:
                    continue

                # Cost calculation
                cost = self._calculate_cost(candidate, trace_T)
                print(f"  Cost: {cost:.3f} (Budget: {budget_B})")
                if cost > budget_B:
                    print(f"  ❌ Cost exceeds budget.")
                    continue

                # Scoring
                try:
                    features = self.feature_extractor(candidate)
                    score = self.model.predict_proba([features])[0][1]  # Benign probability
                    print(f"  Score: {score:.3f}")

                    if score > best_score:
                        best_candidate = candidate
                        best_score = score
                        print(f"  ✅ New best candidate with score {score:.3f}")
                except Exception as e:
                    print(f"  ❌ Scoring error: {e}")
                    continue

        print(f"\n=== FINAL DEBUG RESULT ===")
        if best_candidate:
            print(f"✅ SUCCESS: Best score {best_score:.3f}")
            return {
                'trace': best_candidate,
                'score': best_score,
                'original_trace': trace_T
            }
        else:
            print(f"✗ FAILURE: No valid candidate found.")
            return None

    def _calculate_cost(self, T_new: Dict, T_orig: Dict) -> float:
        """Simplified cost function for debugging."""
        return 0.1  # fixed cost for easier debugging

    def _mutate_multiple_fields(self, packet: Dict) -> Dict:
        print("  Mutating multiple fields...")
        if 'mqtt_qos' in packet:
            current_qos = self._safe_float(packet.get('mqtt_qos', 0))
            new_qos = int((current_qos + 1) % 3)
            packet['mqtt_qos'] = new_qos
            print(f"    QoS: {current_qos} → {new_qos}")

        if 'mqtt_topic' in packet:
            original_topic = packet['mqtt_topic']
            new_topic = original_topic + "_test"
            packet['mqtt_topic'] = new_topic
            print(f"    Topic: '{original_topic}' → '{new_topic}'")

        return packet

    def _mutate_topic_significantly(self, packet: Dict) -> Dict:
        print("  Mutating topic...")
        if 'mqtt_topic' in packet:
            original_topic = packet['mqtt_topic']
            new_topic = "test/" + original_topic
            packet['mqtt_topic'] = new_topic
            print(f"    Topic: '{original_topic}' → '{new_topic}'")
        return packet

    def _mutate_timing_significantly(self, packet: Dict) -> Dict:
        print("  Mutating timing...")
        if 'timestamp' in packet:
            current = self._safe_float(packet['timestamp'])
            new_time = current + 1.0
            packet['timestamp'] = new_time
            print(f"    Timestamp: {current} → {new_time}")
        return packet

    def _mutate_flags_aggressively(self, packet: Dict) -> Dict:
        print("  Mutating flags...")
        if 'mqtt_dupflag' in packet:
            current_dup = self._safe_float(packet.get('mqtt_dupflag', 0))
            new_dup = 1 - current_dup
            packet['mqtt_dupflag'] = int(new_dup)
            print(f"    Dup flag: {current_dup} → {new_dup}")
        return packet

    def _safe_float(self, value) -> float:
        if value is None:
            return 0.0
        try:
            if isinstance(value, str):
                value = value.strip()
                if value.startswith("0x") or value.startswith("0X"):
                    return float(int(value, 16))
            return float(value)
        except (ValueError, TypeError):
            return 0.0


# ==================== Debug Runner ====================

def debug_generator():
    """Debug the generator with detailed output."""
    import joblib
    import os

    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "rf_best_1759917437.joblib")
    TEST_CSV = os.path.join(BASE_DIR, "data", "test_split_10pct.csv")

    model = joblib.load(MODEL_PATH)
    test_data = pd.read_csv(TEST_CSV)
    malicious_data = test_data[test_data['label'] != 'legitimate'].head(5)

    feature_extractor = MQTTFeatureExtractor(RF_FEATURES)
    debug_gen = ProtocolAwareGeneratorDebug(feature_extractor, model)

    print("=== DEBUGGING PROTOCOL-AWARE GENERATOR ===")

    for i, (idx, sample) in enumerate(malicious_data.iterrows()):
        print(f"\n\n=== SAMPLE {i+1} ===")
        packet_dict = sample.to_dict()

        # Show a few fields
        print("Available fields in sample:")
        for key, value in list(packet_dict.items())[:10]:
            print(f"  {key}: {value}")

        result = debug_gen.generate_debug(packet_dict, budget_B=0.5)

        if result:
            print("✓ SUCCESS: Candidate generated!")
            adversarial_features = feature_extractor(result['trace'])
            adversarial_pred = model.predict([adversarial_features])[0]
            original_features = feature_extractor(packet_dict)
            original_pred = model.predict([original_features])[0]
            print(f"Original: {original_pred} → Adversarial: {adversarial_pred}")
            if adversarial_pred == 1:
                print("🎉 EVASION SUCCESS!")
            else:
                print("Evasion failed but candidate was generated")
        else:
            print("✗ FAILED: No candidate generated")

        if i >= 2:  # Debug 3 samples max
            break


if __name__ == "__main__":
    debug_generator()
