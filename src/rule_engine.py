"""
rule_engine.py - the traditional, signature/threshold-based detector.

Each rule is a plain "IF condition THEN suspicious" statement over NSL-KDD
features. Rules are:
  * named and documented (what they detect, condition, assumption),
  * configurable (thresholds live in `params` and can be overridden),
  * recorded (every result lists WHICH rules fired).

HONESTY NOTE (assumptions): a high SYN-error rate is a *typical sign* of a SYN
flood, not proof. Thresholds below were chosen by inspecting the TRAINING file
only (never the test file) and they are only reasonable defaults. Rules can be
wrong - the comparison on the test set shows how often.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS


@dataclass
class Rule:
    name: str
    description: str          # what it detects, in words
    condition: str            # the trigger condition, in words
    assumption: str           # why we believe this feature pattern is suspicious
    targets: str              # attack family it is aimed at
    params: dict              # configurable thresholds
    func: Callable            # (df, params) -> boolean Series
    enabled: bool = True


# --- rule functions: each returns a True/False value per record -------------
def _syn_flood(df, p):
    return (df["serror_rate"] >= p["min_serror_rate"]) & (df["count"] >= p["min_count"])


def _port_scan(df, p):
    return (df["diff_srv_rate"] >= p["min_diff_srv_rate"]) & (df["count"] >= p["min_count"])


def _reject_burst(df, p):
    return (df["rerror_rate"] >= p["min_rerror_rate"]) & (df["count"] >= p["min_count"])


def _icmp_flood(df, p):
    return ((df["protocol_type"] == "icmp") & (df["service"] == "ecr_i")
            & (df["srv_count"] >= p["min_srv_count"]))


def _land(df, p):
    return df["land"] == 1


def _malformed(df, p):
    return (df["wrong_fragment"] >= p["min_wrong_fragment"]) | (df["urgent"] >= p["min_urgent"])


def _failed_logins(df, p):
    return df["num_failed_logins"] >= p["min_failed_logins"]


def _privilege(df, p):
    return ((df["root_shell"] >= 1) | (df["su_attempted"] >= p["min_su_attempted"])
            | (df["num_shells"] >= p["min_num_shells"]))


def default_rules() -> list[Rule]:
    """Fresh copy of the rule set (new dicts each call, so edits never leak)."""
    return [
        Rule("SYN_FLOOD_SUSPECT",
             "Many half-open (SYN-error) connections to one host in a short time.",
             "serror_rate >= 0.8 AND count >= 20",
             "A flood of SYN packets that never complete the handshake produces a very "
             "high SYN-error rate together with a high connection count (typical of Neptune).",
             "DoS", {"min_serror_rate": 0.8, "min_count": 20}, _syn_flood),
        Rule("ICMP_ECHO_FLOOD",
             "A burst of ICMP echo-reply traffic (ecr_i) towards a service.",
             "protocol_type = icmp AND service = ecr_i AND srv_count >= 100",
             "Smurf-style amplification attacks send many ICMP echo replies to a victim.",
             "DoS", {"min_srv_count": 100}, _icmp_flood),
        Rule("LAND_ATTACK",
             "Packet whose source and destination address/port are identical.",
             "land = 1",
             "A packet 'from the host to itself' is abnormal and used by the LAND attack.",
             "DoS", {}, _land),
        Rule("MALFORMED_PACKET",
             "Connections containing wrong fragments or urgent packets.",
             "wrong_fragment >= 1 OR urgent >= 1",
             "Fragment errors appear in teardrop-style attacks; urgent packets are rare in normal use.",
             "DoS", {"min_wrong_fragment": 1, "min_urgent": 1}, _malformed),
        Rule("PORT_SCAN_SUSPECT",
             "One source touching many different services in a short time window.",
             "diff_srv_rate >= 0.5 AND count >= 5",
             "Scanners probe many services/ports, so a large share of recent connections goes to different services.",
             "Probe", {"min_diff_srv_rate": 0.5, "min_count": 5}, _port_scan),
        Rule("REJECTED_CONNECTION_BURST",
             "Repeated connection attempts that get rejected (REJ errors).",
             "rerror_rate >= 0.8 AND count >= 5",
             "Probing closed ports repeatedly causes rejected connections.",
             "Probe", {"min_rerror_rate": 0.8, "min_count": 5}, _reject_burst),
        Rule("FAILED_LOGIN_ATTEMPTS",
             "Connection with failed login attempts (possible password guessing).",
             "num_failed_logins >= 1",
             "Password-guessing attacks create failed logins. WEAK rule: normal users also mistype passwords.",
             "R2L", {"min_failed_logins": 1}, _failed_logins),
        Rule("PRIVILEGE_ESCALATION_INDICATORS",
             "Signs of a root shell, an 'su root' attempt or spawned shells.",
             "root_shell = 1 OR su_attempted >= 1 OR num_shells >= 1",
             "U2R attacks end with the attacker obtaining a root shell. WEAK rule: admins do this legitimately.",
             "U2R", {"min_su_attempted": 1, "min_num_shells": 1}, _privilege),
    ]


class RuleEngine:
    """Applies all enabled rules to a DataFrame of NSL-KDD records."""

    def __init__(self, overrides: dict | None = None, disabled: set | list | None = None):
        """
        overrides: {"RULE_NAME": {"param": new_value}} to change thresholds.
        disabled : rule names to switch off.
        """
        self.rules = default_rules()
        names = {r.name for r in self.rules}
        for rule_name, new_params in (overrides or {}).items():
            if rule_name not in names:
                raise ValueError(f"Unknown rule '{rule_name}'. Known rules: {sorted(names)}")
            rule = next(r for r in self.rules if r.name == rule_name)
            for key, value in new_params.items():
                if key not in rule.params:
                    raise ValueError(f"Rule {rule_name} has no parameter '{key}'.")
                rule.params[key] = float(value)
        for rule_name in disabled or []:
            if rule_name not in names:
                raise ValueError(f"Unknown rule '{rule_name}'.")
            next(r for r in self.rules if r.name == rule_name).enabled = False

    # -- running the rules ----------------------------------------------------
    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a True/False table: one column per enabled rule."""
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for rule evaluation: {', '.join(missing[:5])}")
        data = df.reset_index(drop=True)
        fired = {}
        for rule in self.rules:
            if rule.enabled:
                fired[rule.name] = rule.func(data, rule.params).fillna(False).astype(bool)
        return pd.DataFrame(fired, index=data.index)

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return rule_result ('Attack'/'Normal') and the names of the triggered rules."""
        fired = self.evaluate(df)
        any_fired = fired.any(axis=1) if fired.shape[1] else pd.Series(False, index=fired.index)
        # Join names of the rules that fired, e.g. "SYN_FLOOD_SUSPECT; MALFORMED_PACKET"
        # (built column by column = fast, no Python loop over rows)
        names = pd.Series("", index=fired.index, dtype=object)
        for rule_name in fired.columns:
            names = names + np.where(fired[rule_name], rule_name + "; ", "")
        names = names.str.rstrip("; ")
        return pd.DataFrame({
            "rule_result": any_fired.map({True: "Attack", False: "Normal"}),
            "triggered_rules": names,
            "rules_triggered_count": fired.sum(axis=1) if fired.shape[1] else 0,
        })

    # -- documentation helpers ---------------------------------------------------
    def describe(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "Rule": r.name, "Aimed at": r.targets, "Detects": r.description,
            "Condition": r.condition, "Assumption": r.assumption,
            "Thresholds": ", ".join(f"{k}={v:g}" for k, v in r.params.items()) or "-",
            "Enabled": r.enabled,
        } for r in self.rules])
