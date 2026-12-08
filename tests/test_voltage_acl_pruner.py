"""Unit tests for voltage_acl_pruner."""

from __future__ import annotations

import unittest

from traction_power_rag.voltage_acl_pruner import (
    AclClauseInput,
    AclRule,
    OperatorCredential,
    VoltageAclPrunerService,
)


def _sample_rules() -> list[AclRule]:
    return [
        AclRule("ACL-ALLOW-DC", "DC_1500V", ("GENERAL_AUX", "DC_1500V"), "ALLOW", 60, "QUALIFIED_DC"),
        AclRule("ACL-DENY-DC-HIGH", "DC_1500V", ("AC_35KV", "MAIN_110KV"), "DENY", 90, "VOLTAGE_INSUFFICIENT"),
        AclRule("ACL-ALLOW-AC35", "AC_35KV", ("GENERAL_AUX", "DC_1500V", "AC_35KV"), "ALLOW", 70, "QUALIFIED_AC35"),
        AclRule("ACL-DENY-AC35-110", "AC_35KV", ("MAIN_110KV",), "DENY", 95, "MAIN_110KV_REQUIRED"),
        AclRule("ACL-ALLOW-TRAINEE-AUX", "TRAINEE_OBSERVER", ("GENERAL_AUX",), "ALLOW", 40, "TRAINEE_AUX"),
        AclRule("ACL-DENY-TRAINEE-HV", "TRAINEE_OBSERVER", ("DC_1500V", "AC_35KV", "MAIN_110KV"), "DENY", 100, "TRAINEE_LOCKOUT"),
        AclRule("ACL-LOCKOUT-BAY", "*", ("LOCKED_TEST_BAY",), "DENY", 120, "BAY_LOCKOUT"),
    ]


def _sample_clauses() -> list[AclClauseInput]:
    return [
        AclClauseInput("SOP-AUX-1", "CL-AUX", "GENERAL_AUX", "400V站用屏巡视"),
        AclClauseInput("SOP-1500V-1", "CL-DC", "DC_1500V", "1500V馈线211"),
        AclClauseInput("SOP-35KV-1", "CL-AC35", "AC_35KV", "35kV母联400"),
        AclClauseInput("SOP-110KV-1", "CL-MAIN110", "MAIN_110KV", "110kV主变1号"),
    ]


class TestVoltageAclPruner(unittest.TestCase):
    def test_rule_shuffling_produces_identical_acl_decisions_and_conflict_flags(self) -> None:
        rules = _sample_rules() + [
            AclRule("ACL-TIE-ALLOW", "DC_1500V", ("AC_35KV",), "ALLOW", 90, "TEMP_CONFLICT_ALLOW")
        ]
        svc_a = VoltageAclPrunerService(rules=rules, config_hash="hash-v1")
        svc_b = VoltageAclPrunerService(rules=list(reversed(rules)), config_hash="hash-v1")

        op = OperatorCredential("OP-10", "DC_1500V")
        clauses = _sample_clauses()
        rep_a = svc_a.prune_clauses(op, clauses)
        rep_b = svc_b.prune_clauses(op, clauses)

        self.assertEqual(rep_a.admitted_rev_ids, rep_b.admitted_rev_ids)
        self.assertEqual(rep_a.blocked_decisions, rep_b.blocked_decisions)
        ac35_block = next(d for d in rep_a.blocked_decisions if d.rev_id == "SOP-35KV-1")
        self.assertFalse(ac35_block.allowed)
        self.assertTrue(ac35_block.conflict_detected)
        self.assertEqual(ac35_block.winning_rule_id, "ACL-DENY-DC-HIGH")

    def test_pre_retrieval_pruning_filters_higher_voltage_clauses_by_role(self) -> None:
        svc = VoltageAclPrunerService(rules=_sample_rules(), config_hash="cfg-1")
        op = OperatorCredential("OP-DC", "DC_1500V")
        rep = svc.prune_clauses(op, _sample_clauses())

        self.assertEqual(rep.admitted_rev_ids, ("SOP-1500V-1", "SOP-AUX-1"))
        blocked_ids = {d.rev_id for d in rep.blocked_decisions}
        self.assertEqual(blocked_ids, {"SOP-35KV-1", "SOP-110KV-1"})

    def test_query_targeting_unauthorized_voltage_flags_all_denied(self) -> None:
        svc = VoltageAclPrunerService(rules=_sample_rules(), config_hash="cfg-1")
        op = OperatorCredential("OP-AC35", "AC_35KV")
        rep = svc.prune_clauses(op, _sample_clauses(), query_voltages=("MAIN_110KV",))

        self.assertEqual(rep.denied_query_voltages, ("MAIN_110KV",))
        self.assertTrue(rep.all_denied)

    def test_trainee_observer_denied_all_traction_voltages(self) -> None:
        svc = VoltageAclPrunerService(rules=_sample_rules(), config_hash="cfg-1")
        op = OperatorCredential("OP-TRN", "TRAINEE_OBSERVER")
        rep = svc.prune_clauses(op, _sample_clauses(), query_voltages=("DC_1500V",))
        self.assertTrue(rep.all_denied)
        self.assertEqual(rep.admitted_rev_ids, ("SOP-AUX-1",))

    def test_config_hash_cache_hit_and_invalidation_clears_stale_entries(self) -> None:
        svc = VoltageAclPrunerService(rules=_sample_rules(), config_hash="hash-1")
        op = OperatorCredential("OP-35", "AC_35KV")
        clauses = _sample_clauses()

        r1 = svc.prune_clauses(op, clauses, config_hash="hash-1")
        r2 = svc.prune_clauses(op, clauses, config_hash="hash-1")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertEqual(svc.cache_hits, 1)

        svc.invalidate("hash-2")
        r3 = svc.prune_clauses(op, clauses, config_hash="hash-2")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(svc.invalidation_count, 1)
        self.assertEqual(r3.config_hash, "hash-2")

    def test_invalid_operator_role_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            OperatorCredential("OP-BAD", "UNKNOWN_500KV")
