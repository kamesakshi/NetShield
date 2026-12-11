"""Tests: rule-based detection (normal records, attack records, thresholds, errors)."""
import pandas as pd
import pytest

from src.rule_engine import RuleEngine, default_rules
from tests.conftest import make_record

# Sample records. Each attack record is synthetic and only sets the fields the rule looks at.
NORMAL = make_record()
SYN_FLOOD = make_record(flag="S0", serror_rate=1.0, srv_serror_rate=1.0, count=200, srv_count=200)
SMURF = make_record(protocol_type="icmp", service="ecr_i", srv_count=511, count=511, src_bytes=1032)
LAND = make_record(land=1)
TEARDROP = make_record(protocol_type="udp", wrong_fragment=3)
PORT_SCAN = make_record(diff_srv_rate=0.9, count=40, flag="REJ", rerror_rate=1.0)
BRUTE_FORCE = make_record(num_failed_logins=3, logged_in=0)
ROOT_SHELL = make_record(root_shell=1, num_root=2)


def detect(*records, **engine_kwargs):
    return RuleEngine(**engine_kwargs).detect(pd.DataFrame(list(records)))


def test_normal_record_triggers_nothing():
    out = detect(NORMAL)
    assert out.loc[0, "rule_result"] == "Normal" and out.loc[0, "triggered_rules"] == ""


@pytest.mark.parametrize("record, expected_rule", [
    (SYN_FLOOD, "SYN_FLOOD_SUSPECT"), (SMURF, "ICMP_ECHO_FLOOD"), (LAND, "LAND_ATTACK"),
    (TEARDROP, "MALFORMED_PACKET"), (PORT_SCAN, "PORT_SCAN_SUSPECT"),
    (BRUTE_FORCE, "FAILED_LOGIN_ATTEMPTS"), (ROOT_SHELL, "PRIVILEGE_ESCALATION_INDICATORS"),
])
def test_attack_records_trigger_the_expected_rule(record, expected_rule):
    out = detect(record)
    assert out.loc[0, "rule_result"] == "Attack"
    assert expected_rule in out.loc[0, "triggered_rules"].split("; ")


def test_port_scan_record_also_records_second_rule_name():
    names = detect(PORT_SCAN).loc[0, "triggered_rules"].split("; ")
    assert "REJECTED_CONNECTION_BURST" in names and len(names) == 2


def test_batch_results_keep_order():
    out = detect(NORMAL, SYN_FLOOD, NORMAL)
    assert out["rule_result"].tolist() == ["Normal", "Attack", "Normal"]


def test_threshold_is_configurable():
    borderline = make_record(serror_rate=0.5, count=30)
    assert detect(borderline).loc[0, "rule_result"] == "Normal"
    relaxed = detect(borderline, overrides={"SYN_FLOOD_SUSPECT": {"min_serror_rate": 0.4}})
    assert relaxed.loc[0, "rule_result"] == "Attack"


def test_rule_can_be_disabled():
    out = detect(LAND, disabled=["LAND_ATTACK"])
    assert out.loc[0, "rule_result"] == "Normal"


def test_every_rule_is_documented():
    for rule in default_rules():
        assert rule.name and rule.description and rule.condition and rule.assumption


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        RuleEngine(overrides={"NO_SUCH_RULE": {"x": 1}})
    with pytest.raises(ValueError):
        RuleEngine(overrides={"SYN_FLOOD_SUSPECT": {"bad_param": 1}})
    with pytest.raises(ValueError):
        RuleEngine(disabled=["NO_SUCH_RULE"])


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        RuleEngine().detect(pd.DataFrame([{"count": 1}]))
