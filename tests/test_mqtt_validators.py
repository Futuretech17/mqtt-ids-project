import pytest
from src.attacks import mqtt_validators as mv

def make_msg(packet_type="PUBLISH", topic="sensors/hr/room1", qos=1,
             payload=b"{}", payload_len=None, retain=False, dup=False, ts=0.0):
    if payload_len is None:
        payload_len = len(payload)
    return {
        "packet_type": packet_type,
        "topic": topic,
        "qos": qos,
        "payload": payload,
        "payload_len": payload_len,
        "retain": retain,
        "dup": dup,
        "client_id": "cid123",
        "timestamp": ts
    }

def test_field_domain_check_ok():
    msg = make_msg()
    ok, reason = mv.field_domain_check(msg)
    assert ok

def test_field_domain_invalid_qos():
    msg = make_msg(qos=9)
    ok, reason = mv.field_domain_check(msg)
    assert not ok
    assert "Invalid QoS" in reason

def test_payload_length_exact_match():
    msg = make_msg(payload=b"hello", payload_len=5)
    ok, reason = mv.payload_length_check(msg, tolerance=0)
    assert ok

def test_payload_length_mismatch():
    msg = make_msg(payload=b"hello", payload_len=10)
    ok, reason = mv.payload_length_check(msg, tolerance=0)
    assert not ok

def test_state_transition_fail_publish_first():
    trace = [ make_msg(packet_type="PUBLISH", ts=0.0) ]
    ok, reasons = mv.ValidateProtocol(trace)
    assert not ok
    assert any("state_fail" in r for r in reasons)

def test_state_transition_ok_connect_then_publish():
    trace = [ make_msg(packet_type="CONNECT", ts=0.0),
              make_msg(packet_type="PUBLISH", ts=0.1) ]
    ok, repairs = mv.ValidateProtocol(trace)
    assert ok

def test_rate_check_violation():
    # many publishes within same second
    trace = [ make_msg(ts=1.0+i*0.01) for i in range(0, 60) ]
    ok, reasons = mv.ValidateProtocol(trace, n_rep=1)
    assert not ok

def test_validate_repair_payload_len():
    # declared payload_len is wrong but validator should repair
    msg = make_msg(payload=b"abc", payload_len=10)
    trace = [ make_msg(packet_type="CONNECT", ts=0.0), msg ]
    ok, repairs = mv.ValidateProtocol(trace, n_rep=1)
    assert ok
    assert any("repair_payload_len_to" in r for r in repairs)
