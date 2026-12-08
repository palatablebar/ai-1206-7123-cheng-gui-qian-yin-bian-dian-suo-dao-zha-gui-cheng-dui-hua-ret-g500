"""Unit tests for breaker_cite_ledger."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from traction_power_rag.breaker_cite_ledger import (
    BreakerCiteLedgerService,
    LedgerAppendRequest,
    StaleLedgerConfigError,
)
from traction_power_rag.traction_wal_db import TractionWalDatabase


class TestBreakerCiteLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "ledger_test.sqlite3"
        self.db = TractionWalDatabase(self.db_path)
        self.ledger = BreakerCiteLedgerService(self.db, config_hash="cfg-hash-1")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_sha256_hash_chain_links_from_genesis_and_verifies_intact(self) -> None:
        e1 = self.ledger.append_checklist(
            LedgerAppendRequest(
                query_id="Q-1",
                operator_id="OP-01",
                role_level="AC_35KV",
                decision="ANSWER",
                abstain_code=None,
                cited_rev_ids=("SOP-35KV-BT-2026R2",),
                blocked_rev_ids=("SOP-110KV-XFMR-2026R1",),
                config_hash="cfg-hash-1",
                payload={"confidence": 0.92},
            )
        )
        e2 = self.ledger.append_checklist(
            LedgerAppendRequest(
                query_id="Q-2",
                operator_id="OP-02",
                role_level="DC_1500V",
                decision="ABSTAIN",
                abstain_code="ACL_DENIED",
                cited_rev_ids=(),
                blocked_rev_ids=("SOP-110KV-XFMR-2026R1",),
                config_hash="cfg-hash-1",
                payload={"confidence": 0.0},
            )
        )
        self.assertEqual(e1.prev_hash, "GENESIS")
        self.assertEqual(e2.prev_hash, e1.entry_hash)

        report = self.ledger.verify_chain()
        self.assertTrue(report.intact)
        self.assertEqual(report.checked_count, 2)
        self.assertEqual(report.head_hash, e2.entry_hash)

    def test_tampering_database_row_breaks_sha256_verification(self) -> None:
        self.ledger.append_checklist(
            LedgerAppendRequest(
                query_id="Q-10",
                operator_id="OP-10",
                role_level="AC_35KV",
                decision="ANSWER",
                abstain_code=None,
                cited_rev_ids=("SOP-35KV-BT-2026R2",),
                blocked_rev_ids=(),
                config_hash="cfg-hash-1",
            )
        )
        conn = self.db.connect()
        try:
            conn.execute("UPDATE cite_ledger_entries SET decision = 'ABSTAIN' WHERE seq = 1")
        finally:
            conn.close()

        report = self.ledger.verify_chain()
        self.assertFalse(report.intact)
        self.assertEqual(report.broken_seq, 1)
        self.assertEqual(report.reason, "ENTRY_HASH_TAMPERED")

    def test_stale_config_hash_write_rejected_after_invalidation(self) -> None:
        self.ledger.invalidate("cfg-hash-2")
        with self.assertRaises(StaleLedgerConfigError):
            self.ledger.append_checklist(
                LedgerAppendRequest(
                    query_id="Q-STALE",
                    operator_id="OP-01",
                    role_level="AC_35KV",
                    decision="ANSWER",
                    abstain_code=None,
                    cited_rev_ids=("SOP-35KV-BT-2026R2",),
                    blocked_rev_ids=(),
                    config_hash="cfg-hash-1",
                )
            )

    def test_atomic_json_export_writes_valid_complete_file_without_leftover_tmp(self) -> None:
        self.ledger.append_checklist(
            LedgerAppendRequest(
                query_id="Q-EXP",
                operator_id="OP-09",
                role_level="MAIN_110KV",
                decision="ANSWER",
                abstain_code=None,
                cited_rev_ids=("SOP-110KV-XFMR-2026R1",),
                blocked_rev_ids=(),
                config_hash="cfg-hash-1",
            )
        )
        out_path = Path(self.tmp_dir.name) / "exports" / "ledger.json"
        meta = self.ledger.export_atomic_json(out_path)
        self.assertTrue(out_path.is_file())
        self.assertTrue(meta["intact"])
        self.assertEqual(meta["entry_count"], 1)

        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["entries"][0]["query_id"], "Q-EXP")
        leftover_tmp = [p for p in out_path.parent.iterdir() if ".tmp." in p.name]
        self.assertEqual(leftover_tmp, [])

    def test_summary_cache_hits_and_clears_on_config_hash_invalidation(self) -> None:
        s1 = self.ledger.get_summary()
        s2 = self.ledger.get_summary()
        self.assertEqual(self.ledger.cache_misses, 1)
        self.assertEqual(self.ledger.cache_hits, 1)
        self.assertEqual(s1.config_hash, s2.config_hash)

        self.ledger.invalidate("cfg-hash-3")
        s3 = self.ledger.get_summary()
        self.assertEqual(self.ledger.cache_misses, 2)
        self.assertEqual(s3.config_hash, "cfg-hash-3")

    def test_empty_chain_verifies_with_genesis_head(self) -> None:
        report = self.ledger.verify_chain()
        self.assertTrue(report.intact)
        self.assertEqual(report.head_hash, "GENESIS")
        self.assertEqual(report.reason, "EMPTY_CHAIN")
