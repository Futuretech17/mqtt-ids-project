# src/attacks/feature_extractor.py
"""
Feature extractor for MQTT packets - matches your RF model expectations.
"""

import numpy as np

class MQTTFeatureExtractor:
    def __init__(self, feature_columns):
        self.feature_columns = feature_columns
    
    def __call__(self, packet: dict) -> np.ndarray:
        """Convert MQTT packet to feature vector."""
        features = []
        
        for col in self.feature_columns:
            value = packet.get(col, 0)
            
            # Handle hex strings
            if isinstance(value, str):
                value = value.strip()
                if value.startswith("0x") or value.startswith("0X"):
                    try:
                        value = float(int(value, 16))
                    except:
                        value = 0.0
                else:
                    try:
                        value = float(value)
                    except:
                        value = 0.0
            
            features.append(float(value))
        
        return np.array(features)

# Your model's expected features
RF_FEATURES = [
    'timestamp', 'tcp_flags', 'tcp_time_delta', 'tcp_len',
    'mqtt_conack_flags', 'mqtt_conflag_cleansess', 'mqtt_conflags',
    'mqtt_dupflag', 'mqtt_hdrflags', 'mqtt_kalive', 'mqtt_msg', 'mqtt_qos'
]