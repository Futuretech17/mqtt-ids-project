# src/attacks/mqtt_validators.py
"""
MQTT Protocol Validators based on OASIS MQTT 5.0 specification.
Implements protocol constraints for protocol-aware adversarial generation.
"""

import re
from typing import Dict, List, Tuple, Any


class MQTTValidator:
    """
    Validates MQTT packets against OASIS MQTT 5.0 specification rules.
    Ensures protocol-aware adversarial examples maintain syntactic and semantic validity.
    """
    
    def __init__(self, mqtt_version: str = '5.0'):
        self.mqtt_version = mqtt_version
        self.setup_protocol_rules()
    
    def setup_protocol_rules(self):
        """Initialize MQTT protocol rules based on specification."""
        # Valid value ranges from OASIS MQTT 5.0 spec
        self.valid_ranges = {
            'qos': {0, 1, 2},  # QoS can only be 0, 1, or 2
            'packet_type': set(range(1, 15)),  # MQTT control packet types
            'dup_flag': {0, 1},
            'retain_flag': {0, 1},
            'connect_flags': set(range(0, 256)),  # Will be validated specifically
        }
        
        # Topic name constraints (OASIS MQTT 5.0 §4.7)
        self.topic_pattern = re.compile(r'^[^#+\000]+$')  # No wildcards, no null chars
        self.max_topic_length = 65535  # Maximum topic length
        
        # Payload constraints
        self.max_payload_length = 268435455  # ~256MB max payload
        
        # Rate limiting thresholds (empirical from MQTTEEB-D dataset)
        self.rate_limits = {
            'min_publish_interval': 0.001,  # 1ms minimum between publishes
            'max_publish_rate': 1000,       # 1000 messages/second maximum
        }
    
    def validate_protocol(self, packet: Dict[str, Any], packet_sequence: List[Dict] = None) -> Tuple[bool, Dict[str, str]]:
        """
        Validate MQTT packet against protocol constraints.
        
        Args:
            packet: Dictionary containing MQTT packet fields
            packet_sequence: List of previous packets in the flow for state validation
            
        Returns:
            Tuple of (is_valid, validation_details)
        """
        validation_results = {}
        
        # 1. Field domain validation (OASIS MQTT 5.0 §2.1.1)
        validation_results['qos_valid'] = self._validate_qos(packet.get('mqtt_qos'))
        validation_results['flags_valid'] = self._validate_flags(packet)
        validation_results['packet_type_valid'] = self._validate_packet_type(packet.get('mqtt_msg_type'))
        
        # 2. Topic validation (OASIS MQTT 5.0 §4.7)
        validation_results['topic_valid'] = self._validate_topic(packet.get('mqtt_topic', ''))
        
        # 3. Payload consistency
        validation_results['payload_length_valid'] = self._validate_payload_length(packet)
        
        # 4. State transition validation (if sequence provided)
        if packet_sequence:
            validation_results['state_transition_valid'] = self._validate_state_transition(packet, packet_sequence)
        
        # 5. Rate constraints (empirical flow constraints)
        validation_results['rate_valid'] = self._validate_rate_constraints(packet, packet_sequence)
        
        # 6. Header consistency
        validation_results['header_consistent'] = self._validate_header_consistency(packet)
        
        # Overall validity
        is_valid = all(validation_results.values())
        
        return is_valid, validation_results
    
    def _validate_qos(self, qos_value) -> bool:
        """Validate QoS field (0, 1, or 2 only)."""
        if qos_value is None:
            return True  # QoS might be optional for some packet types
        
        try:
            qos = int(float(qos_value))  # Handle both int and float inputs
            return qos in self.valid_ranges['qos']
        except (ValueError, TypeError):
            return False
    
    def _validate_flags(self, packet: Dict[str, Any]) -> bool:
        """Validate MQTT header flags."""
        flags_valid = True
        
        # Dup flag validation
        dup_flag = packet.get('mqtt_dupflag')
        if dup_flag is not None:
            try:
                dup_val = int(float(dup_flag))
                flags_valid &= dup_val in self.valid_ranges['dup_flag']
            except (ValueError, TypeError):
                flags_valid = False
        
        # Retain flag validation
        retain_flag = packet.get('mqtt_retain_flag')  # Note: field name might differ
        if retain_flag is not None:
            try:
                retain_val = int(float(retain_flag))
                flags_valid &= retain_val in self.valid_ranges['retain_flag']
            except (ValueError, TypeError):
                flags_valid = False
        
        return flags_valid
    
    def _validate_packet_type(self, packet_type) -> bool:
        """Validate MQTT control packet type."""
        if packet_type is None:
            return True
        
        try:
            ptype = int(float(packet_type))
            return ptype in self.valid_ranges['packet_type']
        except (ValueError, TypeError):
            return False
    
    def _validate_topic(self, topic: str) -> bool:
        """Validate MQTT topic name (OASIS MQTT 5.0 §4.7)."""
        if not topic:  # Empty topic might be invalid for PUBLISH
            return False
        
        if len(topic) > self.max_topic_length:
            return False
        
        # Check for invalid characters and wildcards
        if not self.topic_pattern.match(topic):
            return False
        
        # Check for UTF-8 validity (simplified)
        try:
            topic.encode('utf-8')
            return True
        except UnicodeEncodeError:
            return False
    
    def _validate_payload_length(self, packet: Dict[str, Any]) -> bool:
        """Validate that payload length matches header information."""
        payload = packet.get('mqtt_payload', '')
        payload_len_header = packet.get('tcp_len')  # Using TCP length as proxy
        
        if payload_len_header is None:
            return True  # Can't validate without header length
        
        try:
            header_len = int(float(payload_len_header))
            actual_len = len(str(payload)) if payload else 0
            
            # Allow some tolerance for header overhead
            return actual_len <= header_len <= self.max_payload_length
        except (ValueError, TypeError):
            return False
    
    def _validate_state_transition(self, packet: Dict, packet_sequence: List[Dict]) -> bool:
        """Validate packet sequence makes sense (e.g., CONNECT before PUBLISH)."""
        if not packet_sequence:
            return True
        
        current_type = packet.get('mqtt_msg_type')
        
        # Basic state machine validation
        if current_type == 14:  # PUBLISH
            # Should have CONNECT (1) somewhere in sequence
            has_connect = any(p.get('mqtt_msg_type') == 1 for p in packet_sequence)
            if not has_connect:
                return False
        
        # Add more state transition rules as needed
        return True
    
    def _validate_rate_constraints(self, packet: Dict, packet_sequence: List[Dict]) -> bool:
        """Validate rate constraints to avoid trivially detectable floods."""
        if not packet_sequence:
            return True
        
        # Check inter-packet timing
        current_time = packet.get('timestamp')
        if current_time and len(packet_sequence) > 0:
            last_packet = packet_sequence[-1]
            last_time = last_packet.get('timestamp')
            
            if current_time and last_time:
                try:
                    time_delta = float(current_time) - float(last_time)
                    if time_delta < self.rate_limits['min_publish_interval']:
                        return False
                except (ValueError, TypeError):
                    pass
        
        return True
    
    def _validate_header_consistency(self, packet: Dict[str, Any]) -> bool:
        """Validate header field consistency."""
        # Example: If QoS is 0, DUP flag should be 0
        qos = packet.get('mqtt_qos')
        dup = packet.get('mqtt_dupflag')
        
        if qos is not None and dup is not None:
            try:
                qos_val = int(float(qos))
                dup_val = int(float(dup))
                if qos_val == 0 and dup_val == 1:
                    return False  # DUP flag invalid for QoS 0
            except (ValueError, TypeError):
                pass
        
        return True
    
    def get_validation_report(self, packet: Dict[str, Any], packet_sequence: List[Dict] = None) -> str:
        """Generate detailed validation report."""
        is_valid, details = self.validate_protocol(packet, packet_sequence)
        
        report = f"MQTT Protocol Validation Report\n"
        report += f"Overall Validity: {'PASS' if is_valid else 'FAIL'}\n"
        report += "Detailed Results:\n"
        
        for check, result in details.items():
            report += f"  {check}: {'PASS' if result else 'FAIL'}\n"
        
        return report


# Example usage and testing
if __name__ == "__main__":
    # Test the validator
    validator = MQTTValidator()
    
    # Test valid packet
    valid_packet = {
        'mqtt_qos': 1,
        'mqtt_dupflag': 0,
        'mqtt_topic': 'sensors/temperature/room1',
        'tcp_len': 100,
        'mqtt_payload': '25.5',
        'timestamp': 1635724800.0,
        'mqtt_msg_type': 14  # PUBLISH
    }
    
    is_valid, details = validator.validate_protocol(valid_packet)
    print(f"Valid packet: {is_valid}")
    print(f"Details: {details}")
    
    # Test invalid packet
    invalid_packet = {
        'mqtt_qos': 3,  # Invalid QoS
        'mqtt_dupflag': 1,
        'mqtt_topic': 'sensors/temperature/#',  # Invalid wildcard
        'tcp_len': 50,
        'mqtt_payload': 'test',
        'timestamp': 1635724800.0
    }
    
    is_valid, details = validator.validate_protocol(invalid_packet)
    print(f"Invalid packet: {is_valid}")
    print(f"Details: {details}")