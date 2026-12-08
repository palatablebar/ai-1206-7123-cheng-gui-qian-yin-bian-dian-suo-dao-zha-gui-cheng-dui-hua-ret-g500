"""End-to-end integration tests covering coordinator, CLI, and HTTP JSON API."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from traction_power_rag.cli import main as cli_main
from traction_power_rag.rag_coordinator import TractionRagCoordinator
from traction_power_rag.server import create_server


class TestTractionRagEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e_traction.sqlite3"
        self.coord = TractionRagCoordinator(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _http_call(self, base_url: str, method: str, path: str, body: dict | str | None = None) -> tuple[int, dict]:
        data_bytes = None
        headers = {}
        if body is not None:
            if isinstance(body, str):
                data_bytes = body.encode("utf-8")
            else:
                data_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{base_url}{path}", data=data_bytes, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_multiturn_rag_pipeline_blocks_unauthorized_and_cites_valid_revision(self) -> None:
        # Authorized 35kV query with dirty BOM, zero-width chars, full-width symbols, and coreference
        ok_res = self.coord.ask_switching_sop(
            {
                "query_id": "E2E-35KV-OK",
                "operator_id": "OP-35KV",
                "role_level": "AC_35KV",
                "query_utc": "2026-06-15T08:30:00+08:00",
                "history": ["准备操作３５ｋＶ母联开关４００转冷备用"],
                "utterance": "\ufeff刚才那个\u200b３５ｋＶ母联开关退出备自投压板拉开隔离刀闸后合接地刀闸吗？",
            }
        )
        self.assertEqual(ok_res["grounding"]["decision"], "ANSWER")
        self.assertIn("SOP-35KV-BT-2026R2", ok_res["grounding"]["cited_rev_ids"])
        self.assertNotIn("SOP-35KV-BT-2025R1", ok_res["revision_resolution"]["active_rev_ids"])
        self.assertIn("SOP-110KV-XFMR-2026R1", [b["rev_id"] for b in ok_res["acl_prune"]["blocked_decisions"]])

        # Unauthorized 110kV query by DC_1500V operator
        denied_res = self.coord.ask_switching_sop(
            {
                "query_id": "E2E-ACL-BLOCK",
                "operator_id": "OP-1500V",
                "role_level": "DC_1500V",
                "query_utc": "2026-06-15T01:00:00Z",
                "utterance": "110kV主变1号停电倒闸前怎么合中性点接地刀闸？",
            }
        )
        self.assertEqual(denied_res["grounding"]["decision"], "ABSTAIN")
        self.assertEqual(denied_res["grounding"]["abstain_code"], "ACL_DENIED")

        chain = self.coord.get_ledger_chain()
        self.assertTrue(chain["verification"]["intact"])
        self.assertEqual(chain["verification"]["checked_count"], 2)

    def test_edition_publish_propagates_config_hash_and_invalidates_three_caches(self) -> None:
        # Warm caches
        self.coord.ask_switching_sop(
            {
                "query_id": "E2E-WARM",
                "operator_id": "OP-35KV",
                "role_level": "AC_35KV",
                "query_utc": "2026-06-15T01:00:00Z",
                "utterance": "35kV母联开关400怎么操作？",
            }
        )
        self.coord.get_ledger_chain()
        state1 = self.coord.get_edition_state()

        pub_res = self.coord.publish_edition(
            {
                "expected_version": state1["active_version"],
                "rev_id": "SOP-35KV-BT-2026R3",
                "clause_id": "CL-35KV-BUSTIE",
                "version_num": 3,
                "title": "35kV母联开关400第3版倒闸细则",
                "voltage_level": "AC_35KV",
                "equipment_code": "35kV母联开关400",
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2027-06-01T00:00:00Z",
                "supersedes_rev_id": "SOP-35KV-BT-2026R2",
                "requires_rev_ids": ["SOP-35KV-GIS-LOCK-2026R1"],
                "content": "第3版倒闸细则：退出备自投压板后确认400断路器分闸再拉开隔离刀闸。",
            }
        )
        new_hash = pub_res["config_hash"]
        self.assertEqual(self.coord.acl_pruner.config_hash, new_hash)
        self.assertEqual(self.coord.rev_resolver.config_hash, new_hash)
        self.assertEqual(self.coord.ledger.config_hash, new_hash)

        after_res = self.coord.ask_switching_sop(
            {
                "query_id": "E2E-AFTER-PUB",
                "operator_id": "OP-35KV",
                "role_level": "AC_35KV",
                "query_utc": "2026-06-15T01:00:00Z",
                "utterance": "35kV母联开关400退出备自投压板拉开隔离刀闸",
            }
        )
        self.assertEqual(after_res["grounding"]["cited_rev_ids"], ["SOP-35KV-BT-2026R3"])
        self.assertNotIn("SOP-35KV-BT-2026R2", after_res["revision_resolution"]["active_rev_ids"])

    def test_offline_eval_on_sample_cases_achieves_clean_metrics(self) -> None:
        eval_report = self.coord.evaluate_rag({"top_k": 3})
        self.assertEqual(eval_report["status_code"], "EVAL_OK")
        self.assertEqual(eval_report["rankable_cases"], 3)
        self.assertEqual(eval_report["empty_positive_cases"], 1)
        self.assertEqual(eval_report["empty_acl_pool_cases"], 1)
        self.assertAlmostEqual(eval_report["recall_at_k"], 1.0)
        self.assertAlmostEqual(eval_report["ood_abstain_accuracy"], 1.0)
        self.assertAlmostEqual(eval_report["acl_abstain_accuracy"], 1.0)

    def test_http_server_routes_and_invalid_400_handling(self) -> None:
        server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            code, health = self._http_call(base_url, "GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = self._http_call(base_url, "GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 10)

            code, ask_res = self._http_call(
                base_url,
                "POST",
                "/api/rag/ask",
                {
                    "operator_id": "OP-HTTP",
                    "role_level": "DC_1500V",
                    "query_utc": "2026-06-15T01:00:00Z",
                    "utterance": "1500V直流馈线断路器211分闸摇至试验位置后如何验电挂接地线？",
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(ask_res["grounding"]["decision"], "ANSWER")

            code, acl_res = self._http_call(
                base_url,
                "POST",
                "/api/rag/acl-prune",
                {"operator_id": "OP-TRN", "role_level": "TRAINEE_OBSERVER"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(acl_res["admitted_rev_ids"], ["SOP-AUX-400V-2026R1"])

            code, ground_res = self._http_call(
                base_url,
                "POST",
                "/api/rag/ground",
                {"query_text": "无关域外查询", "candidates": [], "no_active_editions": True},
            )
            self.assertEqual(code, 200)
            self.assertEqual(ground_res["abstain_code"], "ABSTAIN_INSUFFICIENT_EVIDENCE")

            code, eval_res = self._http_call(base_url, "POST", "/api/eval/rag", {"top_k": 3})
            self.assertEqual(code, 200)
            self.assertEqual(eval_res["status_code"], "EVAL_OK")

            code, state_res = self._http_call(base_url, "GET", "/api/editions/state")
            self.assertEqual(code, 200)
            ver = state_res["active_version"]

            # Stale version revoke -> 400 JSON
            code, err_res = self._http_call(
                base_url,
                "POST",
                "/api/editions/revoke",
                {"expected_version": ver + 99, "rev_id": "SOP-AUX-400V-2026R1"},
            )
            self.assertEqual(code, 400)
            self.assertEqual(err_res["code"], "StaleEditionVersionError")

            # Valid revoke -> 200
            code, rev_res = self._http_call(
                base_url,
                "POST",
                "/api/editions/revoke",
                {"expected_version": ver, "rev_id": "SOP-AUX-400V-2026R1"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rev_res["active_version"], ver + 1)

            # Malformed JSON -> 400 JSON
            code, bad_json = self._http_call(base_url, "POST", "/api/rag/ask", "{bad-json")
            self.assertEqual(code, 400)
            self.assertIn("error", bad_json)

            # Missing required role_level -> 400 JSON
            code, bad_req = self._http_call(base_url, "POST", "/api/rag/ask", {"utterance": "35kV母联"})
            self.assertEqual(code, 400)
            self.assertIn("error", bad_req)

            code, chain_res = self._http_call(base_url, "GET", "/api/ledger/chain")
            self.assertEqual(code, 200)
            self.assertTrue(chain_res["verification"]["intact"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_degraded_and_eval_subcommands_exit_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["--db", str(self.db_path), "demo"]), 0)
            self.assertEqual(cli_main(["--db", str(self.db_path), "degraded"]), 0)
            self.assertEqual(cli_main(["--db", str(self.db_path), "eval"]), 0)
            self.assertEqual(cli_main(["--db", str(self.db_path), "edition", "state"]), 0)
        self.assertIn("DLG-35KV-MULTITURN-01", buf.getvalue())
