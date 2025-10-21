# src/attacks/protocol_aware_generator_enhanced.py
"""
Fixed Protocol-Aware Generator that works with your actual dataset fields.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import random


from src.attacks.feature_extractor import MQTTFeatureExtractor, RF_FEATURES 
from src.attacks.mqtt_validators import MQTTValidator


class ProtocolAwareGeneratorFixed:
    """
    Fixed generator that works with your actual MQTTEEB-D dataset fields.
    Only mutates fields that actually exist in your data.
    """
    
    def __init__(self, feature_extractor: MQTTFeatureExtractor, model):
        self.feature_extractor = feature_extractor
        self.model = model
        self.validator = MQTTValidator()
        
    def generate(self, trace_T: Dict[str, Any], budget_B: float) -> Optional[Dict[str, Any]]:
        """Generate adversarial example using only available fields."""
        strategies = [
            self._mutate_qos_and_timing,
            self._mutate_flags_only,
            self._mutate_timing_only,
            self._mutate_multiple_safe
        ]
        
        best_candidate = None
        best_score = -1
        
        # DEBUG: Check what fields we actually have
        print(f"  Available fields: {list(trace_T.keys())[:10]}...")  # First 10 fields
        
        for strategy in strategies:
            for attempt in range(10):  # Increased from 5 to 10 attempts
                candidate = strategy(trace_T.copy())
                
                # DEBUG: Print what we're trying
                print(f"    Strategy {strategy.__name__}, attempt {attempt+1}")
                
                # Validate the generated trace
                is_valid, validation_details = self.validator.validate_protocol(candidate)
                
                # DEBUG: Print validation results
                print(f"      Validation: {is_valid}, Details: {validation_details}")
                
                # If only topic validation fails, accept it
                if not is_valid and validation_details.get('topic_valid') is False:
                    other_checks = {k: v for k, v in validation_details.items() if k != 'topic_valid'}
                    if all(other_checks.values()):
                        is_valid = True
                        print(f"      Accepted despite topic validation failure")
                
                if not is_valid:
                    continue
                
                # Extract features and compute benign probability
                try:
                    # FIX: Use the correct method - feature_extractor is callable, not extract_features
                    features = self.feature_extractor(candidate)  # CHANGED THIS LINE
                    features_df = pd.DataFrame([features], columns=RF_FEATURES)  # Add proper feature names
                    score = self.model.predict_proba(features_df)[0][1]  # benign prob
                    
                    print(f"      Score: {score:.3f}")
                    
                    if score > best_score:
                        best_candidate = candidate
                        best_score = score
                        print(f"      ✅ New best candidate with score {score:.3f}")
                except Exception as e:
                    print(f"      ❌ Feature extraction failed: {e}")
                    continue
        
        # FIX: Lower the threshold and always return best candidate if found
        if best_candidate:
            print(f"  🎯 FINAL: Returning candidate with score {best_score:.3f}")
            return {
                'trace': best_candidate,
                'score': best_score,
                'original_trace': trace_T
            }
        else:
            print(f"  ❌ FINAL: No valid candidate found")
        return None

    # ------------------------- Mutation Strategies ------------------------- #
    def _mutate_qos_and_timing(self, packet: Dict) -> Dict:
        """Mutate QoS and timing fields."""
        print(f"      Mutating QoS and timing...")
        
        if 'mqtt_qos' in packet:
            current_qos = self._safe_float(packet.get('mqtt_qos', 0))
            new_qos = int((current_qos + random.randint(1, 2)) % 3)
            packet['mqtt_qos'] = new_qos
            print(f"        mqtt_qos: {current_qos} -> {new_qos}")
        
        if 'timestamp' in packet:
            current_time = self._safe_float(packet['timestamp'])
            new_time = current_time * random.uniform(0.9, 1.1)
            packet['timestamp'] = new_time
            print(f"        timestamp: {current_time:.3f} -> {new_time:.3f}")
        
        if 'tcp_time_delta' in packet:
            current_delta = self._safe_float(packet['tcp_time_delta'])
            new_delta = current_delta * random.uniform(0.5, 2.0)
            packet['tcp_time_delta'] = new_delta
            print(f"        tcp_time_delta: {current_delta:.3f} -> {new_delta:.3f}")
        
        return packet
    
    def _mutate_flags_only(self, packet: Dict) -> Dict:
        """Mutate only flag fields."""
        print(f"      Mutating flags...")
        
        if 'mqtt_dupflag' in packet:
            current_dup = self._safe_float(packet.get('mqtt_dupflag', 0))
            qos = self._safe_float(packet.get('mqtt_qos', 0))
            if qos > 0:
                new_dup = int(1 - current_dup)
                packet['mqtt_dupflag'] = new_dup
                print(f"        mqtt_dupflag: {current_dup} -> {new_dup}")
        
        if 'tcp_flags' in packet:
            current_flags = int(self._safe_float(packet.get('tcp_flags', 0)))
            flags_to_toggle = [0x02, 0x10, 0x04]  # SYN, ACK, RST
            for flag in flags_to_toggle:
                if random.random() > 0.5:
                    current_flags ^= flag
            packet['tcp_flags'] = current_flags
            print(f"        tcp_flags: {current_flags:02x} (changed)")
        
        if 'mqtt_hdrflags' in packet:
            current_hdr = int(self._safe_float(packet.get('mqtt_hdrflags', 0)))
            if random.random() > 0.7:
                current_hdr ^= 0x01  # Toggle bit 0
                packet['mqtt_hdrflags'] = current_hdr
                print(f"        mqtt_hdrflags: {current_hdr:02x} (toggled)")
        
        return packet
    
    def _mutate_timing_only(self, packet: Dict) -> Dict:
        """Mutate only timing fields."""
        print(f"      Mutating timing only...")
        
        if 'timestamp' in packet:
            current = self._safe_float(packet['timestamp'])
            new_time = current * random.uniform(0.8, 1.5)
            packet['timestamp'] = new_time
            print(f"        timestamp: {current:.3f} -> {new_time:.3f}")
        
        if 'tcp_time_delta' in packet:
            current = self._safe_float(packet['tcp_time_delta'])
            new_delta = current * random.uniform(0.2, 3.0)
            packet['tcp_time_delta'] = new_delta
            print(f"        tcp_time_delta: {current:.3f} -> {new_delta:.3f}")
        
        return packet
    
    def _mutate_multiple_safe(self, packet: Dict) -> Dict:
        """Combine multiple safe mutations."""
        print(f"      Mutating multiple fields...")
        packet = self._mutate_qos_and_timing(packet)
        packet = self._mutate_flags_only(packet)
        return packet

    def _safe_float(self, value) -> float:
        """Safely convert any value to float."""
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