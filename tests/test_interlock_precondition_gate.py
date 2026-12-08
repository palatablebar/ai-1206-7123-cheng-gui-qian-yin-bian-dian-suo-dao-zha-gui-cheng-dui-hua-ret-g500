"""Tests for interlock precondition gating of switching checklist issuance.

Covers the 联锁前置细则 (interlock precondition) requirements:
- checklist issuance is gated on interlock precondition rules;
- after a precondition re-versioning the system judges per case whether the
  original SOP may still issue (no blanket halt, no blind adoption of the new
  edition);
- revoked or out-of-authority preconditions block dependent operations;
- a pre-release successor that is not yet effective keeps the current edition
  retrievable;
- blocked checklists explain the reason without leaking the id or content of
  out-of-authority rules;
- batch re-checks stay consistent and bounded in time/peak memory.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import tracemalloc
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from traction_power_rag.interlock_precondition_gate import (
    PRECONDITION_ACL_DENIED,
    PRECONDITION_MISSING,
    PRECONDITION_REVOKED,
    PRECONDITION_SATISFIED,
    PRECONDITION_SUPERSEDED,
    InterlockPreconditionGateService,
)
from traction_power_rag.rag_coordinator import TractionRagCoordinator
from traction_power_rag.relay_ground_check import (
    ABSTAIN_PRECONDITION_BLOCKED,
    GroundingRequest,
    RelayGroundCheckService,
)
from traction_power_rag.server import create_server
from traction_power_rag.switch_rev_resolver import (
    SopRevisionNode,
    SwitchRevResolverService,
)
from traction_power_rag.voltage_acl_pruner import AclRule, VoltageAclPrunerService


QUERY_UTC = "2026-06-15T01:00:00Z"


def _make_node(
    rev_id: str,
    clause_id: str = "CL-DEP",
    version_num: int = 1,
    voltage_level: str = "AC_35KV",
    start: str = "2026-01-01T00:00:00Z",
    end: str | None = "2027-01-01T00:00:00Z",
    supersedes: str | None = None,
    requires: tuple[str, ...] = (),
    status: str = "ACTIVE",
) -> SopRevisionNode:
    return SopRevisionNode(
        rev_id=rev_id,
        clause_id=clause_id,
        version_num=version_num,
        title=f"Title {rev_id}",
        voltage_level=voltage_level,
        equipment_code="35kV开关柜",
        effective_start_utc=start,
        effective_end_utc=end,
        supersedes_rev_id=supersedes,
        requires_rev_ids=requires,
        status=status,
        content=f"Content for {rev_id}",
    )


def _load_acl_pruner() -> VoltageAclPrunerService:
    root = Path(__file__).resolve().parents[1]
    policy = json.loads((root / "configs" / "traction_rag_policy.json").read_text(encoding="utf-8"))
    return VoltageAclPrunerService(
        rules=[AclRule.from_dict(r) for r in policy["acl_rules"]],
        config_hash="cfg-gate-test",
    )


def _strip_keys(obj: Any, keys: frozenset[str]) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip_keys(v, keys) for v in obj]
    return obj


def _decision_view(res: dict[str, Any]) -> dict[str, Any]:
    """Mutation-insensitive view of the operator-facing decision sections."""
    view = {
        "lex": res["lex"],
        "acl_admitted_rev_ids": res["acl_prune"]["admitted_rev_ids"],
        "acl_denied_query_voltages": res["acl_prune"]["denied_query_voltages"],
        "acl_all_denied": res["acl_prune"]["all_denied"],
        "precondition_gate": res["precondition_gate"],
        "fusion_candidates": res["fusion_candidates"],
        "grounding": res["grounding"],
    }
    return _strip_keys(view, frozenset({"cache_hit", "config_hash"}))


class TestPrereleaseSuccessorResolution(unittest.TestCase):
    """预发版未生效时，现行版仍可检索 (resolver-level)."""

    def setUp(self) -> None:
        self.service = SwitchRevResolverService(config_hash="cfg-pre")

    def test_prerelease_successor_keeps_current_edition_retrievable(self) -> None:
        current = _make_node("REV-CUR", version_num=1, status="SUPERSEDED")
        prerelease = _make_node(
            "REV-PRE",
            version_num=2,
            supersedes="REV-CUR",
            start="2027-01-01T00:00:00Z",
            end="2028-01-01T00:00:00Z",
        )
        report = self.service.resolve_active([current, prerelease], QUERY_UTC)
        self.assertEqual([r.rev_id for r in report.active_revisions], ["REV-CUR"])
        excluded = {e.rev_id: e.reason_code for e in report.excluded_revisions}
        self.assertEqual(excluded["REV-PRE"], "NOT_YET_EFFECTIVE")

    def test_effective_successor_supersedes_current_edition(self) -> None:
        current = _make_node("REV-CUR", version_num=1, status="SUPERSEDED")
        successor = _make_node(
            "REV-NEW",
            version_num=2,
            supersedes="REV-CUR",
            start="2026-06-01T00:00:00Z",
            end="2027-06-01T00:00:00Z",
        )
        report = self.service.resolve_active([current, successor], QUERY_UTC)
        self.assertEqual([r.rev_id for r in report.active_revisions], ["REV-NEW"])
        excluded = {e.rev_id: e.reason_code for e in report.excluded_revisions}
        self.assertEqual(excluded["REV-CUR"], "REV_STATUS_SUPERSEDED")

    def test_superseded_without_successor_in_corpus_stays_excluded(self) -> None:
        orphan = _make_node("REV-ORPHAN", version_num=1, status="SUPERSEDED")
        report = self.service.resolve_active([orphan], QUERY_UTC)
        self.assertEqual([r.rev_id for r in report.active_revisions], [])
        excluded = {e.rev_id: e.reason_code for e in report.excluded_revisions}
        self.assertEqual(excluded["REV-ORPHAN"], "REV_STATUS_SUPERSEDED")


class TestInterlockPreconditionGateUnit(unittest.TestCase):
    """Gate decision matrix: satisfied / revoked / missing / superseded / ACL-denied."""

    def setUp(self) -> None:
        self.resolver = SwitchRevResolverService(config_hash="cfg-gate")
        self.gate = InterlockPreconditionGateService(_load_acl_pruner())

    def test_gate_decision_matrix_and_acl_masking(self) -> None:
        revisions = [
            _make_node("DEP-A", requires=("PRE-OK",)),
            _make_node("DEP-B", requires=("PRE-REVOKED",)),
            _make_node("DEP-C", requires=("PRE-GHOST",)),
            _make_node("DEP-D", requires=("PRE-110KV",)),
            _make_node("DEP-E", requires=("PRE-OLD",)),
            _make_node("DEP-F", requires=("PRE-CURRENT",)),
            _make_node("PRE-OK", clause_id="CL-PRE-OK"),
            _make_node("PRE-REVOKED", clause_id="CL-PRE-REV", status="REVOKED"),
            _make_node("PRE-110KV", clause_id="CL-PRE-110", voltage_level="MAIN_110KV"),
            _make_node("PRE-OLD", clause_id="CL-PRE-OLD", status="SUPERSEDED"),
            _make_node(
                "PRE-NEW",
                clause_id="CL-PRE-NEW",
                version_num=2,
                supersedes="PRE-OLD",
                start="2026-06-01T00:00:00Z",
                end="2027-06-01T00:00:00Z",
            ),
            _make_node("PRE-CURRENT", clause_id="CL-PRE-CUR", status="SUPERSEDED"),
            _make_node(
                "PRE-PRERELEASE",
                clause_id="CL-PRE-PRE",
                version_num=2,
                supersedes="PRE-CURRENT",
                start="2027-01-01T00:00:00Z",
                end="2028-01-01T00:00:00Z",
            ),
        ]
        resolution = self.resolver.resolve_active(revisions, QUERY_UTC)
        admitted = ["DEP-A", "DEP-B", "DEP-C", "DEP-D", "DEP-E", "DEP-F"]
        report = self.gate.evaluate(revisions, resolution, admitted, "AC_35KV")

        self.assertEqual(report.issuable_rev_ids, ("DEP-A", "DEP-F"))
        self.assertEqual(report.blocked_rev_ids, ("DEP-B", "DEP-C", "DEP-D", "DEP-E"))

        by_dep: dict[str, list[dict[str, Any]]] = {}
        for check in report.checks:
            by_dep.setdefault(check.dependent_rev_id, []).append(check.to_dict())

        self.assertEqual(by_dep["DEP-A"][0]["reason_code"], PRECONDITION_SATISFIED)
        self.assertEqual(by_dep["DEP-B"][0]["reason_code"], PRECONDITION_REVOKED)
        self.assertEqual(by_dep["DEP-B"][0]["precondition_rev_id"], "PRE-REVOKED")
        self.assertEqual(by_dep["DEP-C"][0]["reason_code"], PRECONDITION_MISSING)
        self.assertEqual(by_dep["DEP-D"][0]["reason_code"], PRECONDITION_ACL_DENIED)
        self.assertIsNone(by_dep["DEP-D"][0]["precondition_rev_id"])
        self.assertTrue(by_dep["DEP-D"][0]["masked"])
        self.assertEqual(by_dep["DEP-E"][0]["reason_code"], PRECONDITION_SUPERSEDED)
        # Pre-release successor not yet effective: original precondition still counts.
        self.assertEqual(by_dep["DEP-F"][0]["reason_code"], PRECONDITION_SATISFIED)

        # The out-of-authority precondition id must not appear anywhere in the report.
        self.assertNotIn("PRE-110KV", json.dumps(report.to_dict(), ensure_ascii=False))
        self.assertEqual(
            report.blocking_reasons_for("DEP-D"), (PRECONDITION_ACL_DENIED,)
        )


class TestGroundingPreconditionBranch(unittest.TestCase):
    def test_precondition_blocked_abstain_is_leak_safe(self) -> None:
        grounder = RelayGroundCheckService()
        decision = grounder.verify_grounding(
            GroundingRequest(
                query_text="35kV母联开关400怎么操作？",
                candidates=(),
                precondition_blocked=True,
                precondition_reason_codes=("PRECONDITION_REVOKED", "PRECONDITION_ACL_DENIED"),
            )
        )
        self.assertEqual(decision.decision, "ABSTAIN")
        self.assertEqual(decision.abstain_code, ABSTAIN_PRECONDITION_BLOCKED)
        self.assertIn("PRECONDITION_REVOKED", decision.abstain_reasons)
        self.assertIn("PRECONDITION_ACL_DENIED", decision.abstain_reasons)
        self.assertIn("作废", decision.checklist_answer)
        self.assertIn("权限", decision.checklist_answer)
        self.assertIn("不予出单", decision.checklist_answer)
        self.assertNotIn("SOP-", decision.checklist_answer)
        self.assertEqual(decision.cited_rev_ids, ())


class TestPreconditionGateIntegration(unittest.TestCase):
    """Coordinator-level 换版/作废/越权 scenarios."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.coord = TractionRagCoordinator(db_path=Path(self.tmp_dir.name) / "gate.sqlite3")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _ask_35kv_bustie(self, operator: str = "OP-35KV", role: str = "AC_35KV") -> dict[str, Any]:
        return self.coord.ask_switching_sop(
            {
                "query_id": f"Q-{operator}",
                "operator_id": operator,
                "role_level": role,
                "query_utc": QUERY_UTC,
                "utterance": "35kV母联开关400退出备自投压板拉开隔离刀闸怎么操作？",
            }
        )

    def _publish(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = dict(payload)
        payload["expected_version"] = self.coord.get_edition_state()["active_version"]
        return self.coord.publish_edition(payload)

    def test_revoked_precondition_blocks_dependent_checklist_but_not_unrelated_ops(self) -> None:
        state = self.coord.get_edition_state()
        self.coord.revoke_edition(
            {
                "expected_version": state["active_version"],
                "rev_id": "SOP-35KV-GIS-LOCK-2026R1",
                "reason": "联锁检查规范作废",
            }
        )

        res = self._ask_35kv_bustie()
        grounding = res["grounding"]
        self.assertEqual(grounding["decision"], "ABSTAIN")
        self.assertEqual(grounding["abstain_code"], "PRECONDITION_BLOCKED")
        self.assertIn("PRECONDITION_REVOKED", grounding["abstain_reasons"])
        self.assertIn("作废", grounding["checklist_answer"])
        self.assertEqual(grounding["cited_rev_ids"], [])

        gate = res["precondition_gate"]
        self.assertEqual(gate["blocked_rev_ids"], ["SOP-35KV-BT-2026R2"])
        check = next(c for c in gate["checks"] if c["dependent_rev_id"] == "SOP-35KV-BT-2026R2")
        self.assertEqual(check["precondition_rev_id"], "SOP-35KV-GIS-LOCK-2026R1")
        self.assertEqual(check["reason_code"], "PRECONDITION_REVOKED")
        self.assertFalse(check["masked"])

        # Ledger chain stays intact and records the blocked checklist.
        chain = self.coord.get_ledger_chain()
        self.assertTrue(chain["verification"]["intact"])
        last = chain["entries"][-1]
        self.assertEqual(last["abstain_code"], "PRECONDITION_BLOCKED")
        self.assertEqual(last["payload"]["precondition_blocked_rev_ids"], ["SOP-35KV-BT-2026R2"])

        # 停发会拖住合规操作：unrelated compliant operations must still issue.
        unrelated = self.coord.ask_switching_sop(
            {
                "query_id": "Q-UNRELATED-1500V",
                "operator_id": "OP-1500V",
                "role_level": "DC_1500V",
                "query_utc": QUERY_UTC,
                "utterance": "1500V直流馈线断路器211分闸摇至试验位置后如何验电挂接地线？",
            }
        )
        self.assertEqual(unrelated["grounding"]["decision"], "ANSWER")
        self.assertEqual(unrelated["grounding"]["cited_rev_ids"], ["SOP-1500V-FDR-2026R1"])

    def test_prerelease_precondition_keeps_issuing_and_current_edition_retrievable(self) -> None:
        self._publish(
            {
                "rev_id": "SOP-35KV-GIS-LOCK-2026R2",
                "clause_id": "CL-35KV-GIS-LOCK",
                "version_num": 2,
                "title": "35kV GIS开关柜五防机械联锁检查规范(预发版)",
                "voltage_level": "AC_35KV",
                "equipment_code": "35kV GIS开关柜",
                "effective_start_utc": "2027-01-01T00:00:00Z",
                "effective_end_utc": "2028-01-01T00:00:00Z",
                "supersedes_rev_id": "SOP-35KV-GIS-LOCK-2026R1",
                "requires_rev_ids": [],
                "content": "预发版：操作前增加核对五防闭锁电源与SF6气压双确认步骤。",
            }
        )

        res = self._ask_35kv_bustie()
        # 预发版未生效：现行版仍可检索，原规程继续出单。
        self.assertIn("SOP-35KV-GIS-LOCK-2026R1", res["revision_resolution"]["active_rev_ids"])
        self.assertNotIn("SOP-35KV-GIS-LOCK-2026R2", res["revision_resolution"]["active_rev_ids"])
        self.assertTrue(res["precondition_gate"]["all_clear"])
        self.assertEqual(res["grounding"]["decision"], "ANSWER")
        self.assertEqual(res["grounding"]["cited_rev_ids"], ["SOP-35KV-BT-2026R2"])

    def test_effective_successor_blocks_pending_revalidation(self) -> None:
        self._publish(
            {
                "rev_id": "SOP-35KV-GIS-LOCK-2026R2",
                "clause_id": "CL-35KV-GIS-LOCK",
                "version_num": 2,
                "title": "35kV GIS开关柜五防机械联锁检查规范(2026第2版)",
                "voltage_level": "AC_35KV",
                "equipment_code": "35kV GIS开关柜",
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2027-06-01T00:00:00Z",
                "supersedes_rev_id": "SOP-35KV-GIS-LOCK-2026R1",
                "requires_rev_ids": [],
                "content": "新版联锁检查规范：操作前核对五防闭锁电源、SF6气压及机械闭锁位置。",
            }
        )

        res = self._ask_35kv_bustie()
        # 直接沿用新版可能漏查联锁：换版生效后原规程不得继续出单，待重新核验。
        self.assertEqual(res["grounding"]["decision"], "ABSTAIN")
        self.assertEqual(res["grounding"]["abstain_code"], "PRECONDITION_BLOCKED")
        self.assertIn("PRECONDITION_SUPERSEDED", res["grounding"]["abstain_reasons"])
        self.assertIn("换版", res["grounding"]["checklist_answer"])
        excluded = {
            e["rev_id"]: e["reason_code"] for e in res["revision_resolution"]["excluded_revisions"]
        }
        self.assertEqual(excluded["SOP-35KV-GIS-LOCK-2026R1"], "REV_STATUS_SUPERSEDED")

    def test_acl_denied_precondition_blocks_without_leaking_id_or_content(self) -> None:
        self._publish(
            {
                "rev_id": "SOP-35KV-BT-2026R4",
                "clause_id": "CL-35KV-BUSTIE",
                "version_num": 4,
                "title": "35kV母联开关400热备用转冷备用操作细则(第4版)",
                "voltage_level": "AC_35KV",
                "equipment_code": "35kV母联开关400",
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2027-06-01T00:00:00Z",
                "supersedes_rev_id": "SOP-35KV-BT-2026R2",
                "requires_rev_ids": ["SOP-110KV-XFMR-2026R1"],
                "content": "第4版：退出备自投压板，确认400断路器分闸后拉开隔离刀闸并验电合接地刀闸。",
            }
        )

        res = self._ask_35kv_bustie()
        self.assertEqual(res["grounding"]["decision"], "ABSTAIN")
        self.assertEqual(res["grounding"]["abstain_code"], "PRECONDITION_BLOCKED")
        self.assertIn("PRECONDITION_ACL_DENIED", res["grounding"]["abstain_reasons"])
        self.assertIn("权限", res["grounding"]["checklist_answer"])

        # 不泄露越权细则的编号和正文：核对单本体（grounding 决定与前置门禁报告）保持干净。
        # 注：acl_prune 诊断段与越权拦截台账按既有契约记录通用 ACL 拦截 id（与前置关联无关），
        # 不属于核对单出单内容。
        checklist_sections = json.dumps(
            {
                "grounding": res["grounding"],
                "precondition_gate": res["precondition_gate"],
            },
            ensure_ascii=False,
        )
        self.assertNotIn("SOP-110KV-XFMR-2026R1", checklist_sections)
        self.assertNotIn("110kV主变1号停电倒闸与中性点接地操作规程", checklist_sections)
        self.assertNotIn("确认35kV侧负荷已转移", checklist_sections)
        # 台账 payload 仅记录受阻关联操作（已授权条目）与原因码，不含越权前置编号。
        ledger_payload = json.dumps(res["ledger_entry"]["payload"], ensure_ascii=False)
        self.assertNotIn("SOP-110KV-XFMR-2026R1", ledger_payload)

        check = next(
            c for c in res["precondition_gate"]["checks"] if c["dependent_rev_id"] == "SOP-35KV-BT-2026R4"
        )
        self.assertEqual(check["reason_code"], "PRECONDITION_ACL_DENIED")
        self.assertIsNone(check["precondition_rev_id"])
        self.assertTrue(check["masked"])

    def test_missing_precondition_blocks_checklist(self) -> None:
        self._publish(
            {
                "rev_id": "SOP-AUX-400V-2026R2",
                "clause_id": "CL-AUX-400V",
                "version_num": 2,
                "title": "400V站用变巡视须知(第2版)",
                "voltage_level": "GENERAL_AUX",
                "equipment_code": "400V站用屏",
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2027-06-01T00:00:00Z",
                "supersedes_rev_id": "SOP-AUX-400V-2026R1",
                "requires_rev_ids": ["SOP-GHOST-404"],
                "content": "第2版：400V站用变巡视须两人同行并保持安全距离。",
            }
        )

        res = self.coord.ask_switching_sop(
            {
                "query_id": "Q-TRAINEE-AUX",
                "operator_id": "OP-TRAINEE",
                "role_level": "TRAINEE_OBSERVER",
                "query_utc": QUERY_UTC,
                "utterance": "400V站用屏巡视要注意哪些安全距离？",
            }
        )
        self.assertEqual(res["grounding"]["decision"], "ABSTAIN")
        self.assertEqual(res["grounding"]["abstain_code"], "PRECONDITION_BLOCKED")
        self.assertIn("PRECONDITION_MISSING", res["grounding"]["abstain_reasons"])
        self.assertIn("缺失", res["grounding"]["checklist_answer"])


class TestBatchRecheckConsistencyAndBudget(unittest.TestCase):
    """同批复查：结果一致，耗时与峰值内存不超过原来的 1.2 倍。"""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "batch.sqlite3"
        self.coord = TractionRagCoordinator(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    @staticmethod
    def _payloads() -> list[dict[str, Any]]:
        base = [
            ("AC_35KV", "35kV母联开关400退出备自投压板拉开隔离刀闸怎么操作？"),
            ("DC_1500V", "1500V直流馈线断路器211分闸摇至试验位置后如何验电挂接地线？"),
            ("TRAINEE_OBSERVER", "400V站用屏巡视要注意哪些安全距离？"),
            ("AC_35KV", "35kV GIS开关柜三工位隔离开关操作前五防联锁检查什么？"),
            ("DC_1500V", "1500V负极柜停电前钢轨电位限制装置OVPD怎么核对？"),
            ("TRAINEE_OBSERVER", "见习人员进入400V交直流屏通道要遵守什么规定？"),
            ("AC_35KV", "35kV母联开关400热备用转冷备用步骤是什么？"),
            ("DC_1500V", "1500V直流馈线断路器211验电挂接地线顺序？"),
            ("TRAINEE_OBSERVER", "400V站用变巡视可以触碰操作把手吗？"),
            ("AC_35KV", "GIS开关柜SF6气压和五防闭锁电源如何检查？"),
            ("DC_1500V", "负极柜单向导通装置电流为零如何确认？"),
            ("AC_35KV", "母联400断路器分闸后还要做哪些确认？"),
        ]
        return [
            {
                "query_id": f"BATCH-{idx:02d}",
                "operator_id": f"OP-BATCH-{idx:02d}",
                "role_level": role,
                "query_utc": QUERY_UTC,
                "utterance": utterance,
            }
            for idx, (role, utterance) in enumerate(base)
        ]

    def test_batch_recheck_matches_individual_results(self) -> None:
        payloads = self._payloads()
        individual = [self.coord.ask_switching_sop(p, record_ledger=False) for p in payloads]
        batch = self.coord.ask_switching_sop_batch(payloads, record_ledger=False)
        self.assertEqual(len(batch), len(individual))
        for single, batched in zip(individual, batch):
            self.assertEqual(
                _strip_keys(single, frozenset({"cache_hit"})),
                _strip_keys(batched, frozenset({"cache_hit"})),
            )

    def test_unrelated_queries_consistent_across_unrelated_edition_mutation(self) -> None:
        payloads = self._payloads()
        before = [self.coord.ask_switching_sop(p, record_ledger=False) for p in payloads]

        # Mutation touches only MAIN_110KV editions, outside every queried ACL pool.
        self.coord.publish_edition(
            {
                "expected_version": self.coord.get_edition_state()["active_version"],
                "rev_id": "SOP-110KV-XFMR-2026R2",
                "clause_id": "CL-110KV-XFMR",
                "version_num": 2,
                "title": "110kV主变压器1号停电倒闸规程(第2版)",
                "voltage_level": "MAIN_110KV",
                "equipment_code": "110kV主变1号",
                "effective_start_utc": "2026-06-01T00:00:00Z",
                "effective_end_utc": "2027-06-01T00:00:00Z",
                "supersedes_rev_id": "SOP-110KV-XFMR-2026R1",
                "requires_rev_ids": [],
                "content": "第2版：停电倒闸前核对中性点接地刀闸与差动保护压板。",
            }
        )

        after = [self.coord.ask_switching_sop(p, record_ledger=False) for p in payloads]
        for pre, post in zip(before, after):
            self.assertEqual(_decision_view(pre), _decision_view(post))

    def test_batch_recheck_time_and_peak_memory_within_1_2x_baseline(self) -> None:
        payloads = self._payloads()

        def measure(fn) -> tuple[float, int]:
            tracemalloc.start()
            start = time.perf_counter()
            fn()
            elapsed = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return elapsed, peak

        # Baseline: original cold batch run on two fresh coordinators (min filters noise).
        coord_b = TractionRagCoordinator(db_path=Path(self.tmp_dir.name) / "batch_b.sqlite3")
        base_t1, base_m1 = measure(lambda: self.coord.ask_switching_sop_batch(payloads, record_ledger=False))
        base_t2, base_m2 = measure(lambda: coord_b.ask_switching_sop_batch(payloads, record_ledger=False))
        base_t, base_m = min(base_t1, base_t2), min(base_m1, base_m2)
        baseline_results = self.coord.ask_switching_sop_batch(payloads, record_ledger=False)

        # Three unrelated edition mutations, each followed by a cold batch re-check.
        recheck_times: list[float] = []
        recheck_mems: list[int] = []
        recheck_results: list[list[dict[str, Any]]] = []
        prev_rev = "SOP-110KV-XFMR-2026R1"
        for idx in (2, 3, 4):
            self.coord.publish_edition(
                {
                    "expected_version": self.coord.get_edition_state()["active_version"],
                    "rev_id": f"SOP-110KV-XFMR-2026R{idx}",
                    "clause_id": "CL-110KV-XFMR",
                    "version_num": idx,
                    "title": f"110kV主变压器1号停电倒闸规程(第{idx}版)",
                    "voltage_level": "MAIN_110KV",
                    "equipment_code": "110kV主变1号",
                    "effective_start_utc": "2026-06-01T00:00:00Z",
                    "effective_end_utc": "2027-06-01T00:00:00Z",
                    "supersedes_rev_id": prev_rev,
                    "requires_rev_ids": [],
                    "content": f"第{idx}版：停电倒闸前核对中性点接地刀闸与差动保护压板。",
                }
            )
            prev_rev = f"SOP-110KV-XFMR-2026R{idx}"
            elapsed, peak = measure(
                lambda: recheck_results.append(
                    self.coord.ask_switching_sop_batch(payloads, record_ledger=False)
                )
            )
            recheck_times.append(elapsed)
            recheck_mems.append(peak)

        # Unrelated queries stay consistent across every re-check.
        for results in recheck_results:
            for pre, post in zip(baseline_results, results):
                self.assertEqual(_decision_view(pre), _decision_view(post))

        recheck_t = min(recheck_times)
        recheck_m = min(recheck_mems)
        self.assertLessEqual(
            recheck_t,
            base_t * 1.2,
            msg=f"batch re-check time {recheck_t:.4f}s exceeds 1.2x baseline {base_t:.4f}s",
        )
        self.assertLessEqual(
            recheck_m,
            int(base_m * 1.2),
            msg=f"batch re-check peak memory {recheck_m} exceeds 1.2x baseline {base_m}",
        )


class TestHttpAskBatchEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.coord = TractionRagCoordinator(db_path=Path(self.tmp_dir.name) / "http_batch.sqlite3")
        self.server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp_dir.cleanup()

    def _post(self, path: str, body: Any) -> tuple[int, dict]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_ask_batch_endpoint_matches_single_ask(self) -> None:
        queries = [
            {
                "query_id": "HTTP-B1",
                "operator_id": "OP-HTTP-1",
                "role_level": "AC_35KV",
                "query_utc": QUERY_UTC,
                "utterance": "35kV母联开关400退出备自投压板拉开隔离刀闸怎么操作？",
            },
            {
                "query_id": "HTTP-B2",
                "operator_id": "OP-HTTP-2",
                "role_level": "DC_1500V",
                "query_utc": QUERY_UTC,
                "utterance": "1500V直流馈线断路器211分闸摇至试验位置后如何验电挂接地线？",
            },
        ]
        code, batch_res = self._post("/api/rag/ask-batch", {"queries": queries, "record_ledger": False})
        self.assertEqual(code, 200)
        self.assertEqual(len(batch_res["results"]), 2)

        for query, batched in zip(queries, batch_res["results"]):
            code, single = self._post("/api/rag/ask", query)
            self.assertEqual(code, 200)
            self.assertEqual(batched["grounding"], single["grounding"])
            self.assertEqual(batched["precondition_gate"], single["precondition_gate"])
            self.assertEqual(batched["fusion_candidates"], single["fusion_candidates"])

        code, routes = self._post("/api/rag/ask-batch", {"queries": "not-a-list"})
        self.assertEqual(code, 400)

        with urllib.request.urlopen(f"{self.base_url}/routes", timeout=5) as resp:
            route_doc = json.loads(resp.read().decode("utf-8"))
        paths = [r["path"] for r in route_doc["routes"]]
        self.assertIn("/api/rag/ask-batch", paths)


if __name__ == "__main__":
    unittest.main()
