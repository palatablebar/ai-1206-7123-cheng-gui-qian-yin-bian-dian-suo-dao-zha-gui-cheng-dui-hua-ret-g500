"""Unit tests for traction_edition_vault."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from traction_power_rag.breaker_cite_ledger import BreakerCiteLedgerService
from traction_power_rag.switch_rev_resolver import SwitchRevResolverService
from traction_power_rag.traction_edition_vault import (
    EditionPublishRequest,
    EditionRevokeRequest,
    TractionEditionVaultService,
)
from traction_power_rag.traction_wal_db import (
    StaleEditionVersionError,
    TractionWalDatabase,
)
from traction_power_rag.voltage_acl_pruner import AclRule, VoltageAclPrunerService


def _load_configs() -> tuple[dict, list[dict]]:
    root = Path(__file__).resolve().parents[1]
    policy = json.loads((root / "configs" / "traction_rag_policy.json").read_text(encoding="utf-8"))
    seed = json.loads((root / "configs" / "substation_sop_seed.json").read_text(encoding="utf-8"))
    return policy, seed["revisions"]


class TestTractionEditionVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "vault_test.sqlite3"
        self.policy, self.seed_revs = _load_configs()
        self.db = TractionWalDatabase(self.db_path)
        self.vault = TractionEditionVaultService(self.db, self.policy, self.seed_revs)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_bootstrap_initializes_wal_state_and_revisions_idempotently(self) -> None:
        state1 = self.vault.get_state()
        vault2 = TractionEditionVaultService(self.db, self.policy, self.seed_revs)
        state2 = vault2.get_state()
        self.assertEqual(state1.active_version, 1)
        self.assertEqual(state1.config_hash, state2.config_hash)
        self.assertEqual(len(state1.revisions), len(self.seed_revs))

    def test_publish_increments_version_updates_hash_and_supersedes_old_revision(self) -> None:
        state_before = self.vault.get_state()
        res = self.vault.publish_revision(
            EditionPublishRequest(
                expected_version=state_before.active_version,
                rev_id="SOP-35KV-BT-2026R3",
                clause_id="CL-35KV-BUSTIE",
                version_num=3,
                title="35kV母联开关400倒闸操作细则(第3版)",
                voltage_level="AC_35KV",
                equipment_code="35kV母联开关400",
                effective_start_utc="2026-06-01T00:00:00Z",
                effective_end_utc="2027-06-01T00:00:00Z",
                supersedes_rev_id="SOP-35KV-BT-2026R2",
                requires_rev_ids=("SOP-35KV-GIS-LOCK-2026R1",),
                content="新版细则：先核对两段母线电压并退出备自投压板后再断开400断路器。",
            )
        )
        self.assertEqual(res.previous_version, 1)
        self.assertEqual(res.active_version, 2)
        self.assertNotEqual(res.config_hash, state_before.config_hash)

        state_after = self.vault.get_state()
        rev_map = {r["rev_id"]: r for r in state_after.revisions}
        self.assertEqual(rev_map["SOP-35KV-BT-2026R2"]["status"], "SUPERSEDED")
        self.assertEqual(rev_map["SOP-35KV-BT-2026R3"]["status"], "ACTIVE")

    def test_stale_expected_version_rejected_without_mutating_state(self) -> None:
        s1 = self.vault.get_state()
        self.vault.revoke_revision(
            EditionRevokeRequest(
                expected_version=s1.active_version,
                rev_id="SOP-AUX-400V-2026R1",
                reason="Update trainee SOP",
            )
        )
        s2 = self.vault.get_state()
        with self.assertRaises(StaleEditionVersionError) as ctx:
            self.vault.revoke_revision(
                EditionRevokeRequest(
                    expected_version=s1.active_version,
                    rev_id="SOP-1500V-FDR-2026R1",
                    reason="Stale concurrent commit",
                )
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)

        s3 = self.vault.get_state()
        self.assertEqual(s3.active_version, s2.active_version)
        self.assertEqual(s3.config_hash, s2.config_hash)
        rev_map = {r["rev_id"]: r for r in s3.revisions}
        self.assertEqual(rev_map["SOP-1500V-FDR-2026R1"]["status"], "ACTIVE")

    def test_publish_and_revoke_broadcast_invalidation_to_three_downstream_modules(self) -> None:
        state0 = self.vault.get_state()
        rules = [AclRule.from_dict(r) for r in self.policy["acl_rules"]]
        acl_pruner = VoltageAclPrunerService(rules=rules, config_hash=state0.config_hash)
        rev_resolver = SwitchRevResolverService(config_hash=state0.config_hash)
        cite_ledger = BreakerCiteLedgerService(self.db, config_hash=state0.config_hash)

        self.vault.register_invalidation_target("voltage_acl_pruner", acl_pruner)
        self.vault.register_invalidation_target("switch_rev_resolver", rev_resolver)
        self.vault.register_invalidation_target("breaker_cite_ledger", cite_ledger)

        res = self.vault.revoke_revision(
            EditionRevokeRequest(
                expected_version=state0.active_version,
                rev_id="SOP-35KV-GIS-LOCK-2026R1",
                reason="Superseded GIS lock notice",
            )
        )
        self.assertEqual(
            set(res.invalidated_targets),
            {"voltage_acl_pruner", "switch_rev_resolver", "breaker_cite_ledger"},
        )
        self.assertEqual(acl_pruner.config_hash, res.config_hash)
        self.assertEqual(rev_resolver.config_hash, res.config_hash)
        self.assertEqual(cite_ledger.config_hash, res.config_hash)
        self.assertGreaterEqual(acl_pruner.invalidation_count, 1)
        self.assertGreaterEqual(rev_resolver.invalidation_count, 1)
        self.assertGreaterEqual(cite_ledger.invalidation_count, 1)

    def test_publish_rejects_cyclic_dependency_before_mutation(self) -> None:
        state0 = self.vault.get_state()
        with self.assertRaises(ValueError):
            self.vault.publish_revision(
                EditionPublishRequest(
                    expected_version=state0.active_version,
                    rev_id="SOP-SELF-LOOP",
                    clause_id="CL-LOOP",
                    version_num=1,
                    title="Self cycle",
                    voltage_level="AC_35KV",
                    equipment_code="35kV",
                    effective_start_utc="2026-06-01T00:00:00Z",
                    effective_end_utc=None,
                    supersedes_rev_id="SOP-SELF-LOOP",
                    requires_rev_ids=(),
                    content="Invalid self loop",
                )
            )
        self.assertEqual(self.vault.get_state().active_version, state0.active_version)

    def test_duplicate_rev_id_rejected_and_rolled_back(self) -> None:
        state0 = self.vault.get_state()
        with self.assertRaises(Exception):
            self.vault.publish_revision(
                EditionPublishRequest(
                    expected_version=state0.active_version,
                    rev_id="SOP-35KV-BT-2026R2",
                    clause_id="CL-35KV-BUSTIE",
                    version_num=9,
                    title="Duplicate ID",
                    voltage_level="AC_35KV",
                    equipment_code="35kV",
                    effective_start_utc="2026-06-01T00:00:00Z",
                    effective_end_utc=None,
                    supersedes_rev_id=None,
                    requires_rev_ids=(),
                    content="Should fail duplicate rev_id",
                )
            )
        self.assertEqual(self.vault.get_state().active_version, state0.active_version)
