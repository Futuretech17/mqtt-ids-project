# src/attacks/protocol_aware_generator.py
"""
Protocol-Aware Adversarial Generator - Fixed imports.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple

# Fixed import - no relative import
from mqtt_validators import MQTTValidator

class ProtocolAwareGenerator:
    """
    Generates protocol-aware adversarial MQTT traces.
    """
    
    def __init__(self, feature_extractor, model, benign_label: str = 'legitimate', 
                 weights: Dict[str, float] = None, max_repair_attempts: int = 3):
        self.feature_extractor = feature_extractor
        self.model = model
        self.benign_label = benign_label
        self.validator = MQTTValidator()
        self.max_repair_attempts = max_repair_attempts
        
        self.weights = weights or {
            'w_t': 0.4, 'w_q': 0.15, 'w_p': 0.35, 'w_tau': 0.10
        }
    
    def generate(self, trace_T: Dict[str, Any], budget_B: float, 
                packet_sequence: List[Dict] = None) -> Optional[Dict[str, Any]]:
        """Main generation algorithm."""
        print(f"Generating adversarial example with budget B={budget_B}")
        
        # Simple implementation for testing
        candidate = self._create_candidate(trace_T)
        
        if candidate:
            return {
                'trace': candidate,
                'score': 0.7,  # Mock score
                'cost': 0.2,   # Mock cost
                'original_trace': trace_T
            }
        return None
    
    def _create_candidate(self, original: Dict) -> Dict:
        """Create a simple valid candidate."""
        candidate = original.copy()
        
        # Apply simple mutations that maintain validity
        if 'mqtt_qos' in candidate:
            candidate['mqtt_qos'] = (candidate['mqtt_qos'] + 1) % 3
        
        if 'mqtt_topic' in candidate:
            candidate['mqtt_topic'] = candidate['mqtt_topic'] + "_mod"
        
        return candidate

# No test code at the bottom - we'll test via the experiment runner