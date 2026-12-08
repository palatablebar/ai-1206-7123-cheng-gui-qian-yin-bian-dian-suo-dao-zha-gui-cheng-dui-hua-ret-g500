"""Top-level orchestrator wiring the eight traction substation RAG subpackages."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from traction_power_rag.breaker_cite_ledger import (
    BreakerCiteLedgerService,
    LedgerAppendRequest,
)
from traction_power_rag.feeder_clause_fuser import (
    FeederClauseFuserService,
    FusionClauseDoc,
    FusionConfig,
    FusionQuery,
)
from traction_power_rag.interlock_precondition_gate import (
    InterlockPreconditionGateService,
)
from traction_power_rag.relay_ground_check import (
    GroundedCandidate,
    GroundingConfig,
    GroundingRequest,
    RelayGroundCheckService,
)
from traction_power_rag.substation_dialog_lexer import (
    DialogLexRequest,
    SubstationDialogLexerService,
)
from traction_power_rag.substation_rag_eval import (
    EvalCaseInput,
    EvalPredictionInput,
    SubstationRagEvalService,
)
from traction_power_rag.switch_rev_resolver import (
    SopRevisionNode,
    SwitchRevResolverService,
)
from traction_power_rag.traction_edition_vault import (
    EditionPublishRequest,
    EditionRevokeRequest,
    TractionEditionVaultService,
)
from traction_power_rag.traction_wal_db import (
    TractionWalDatabase,
    utc_now_iso,
)
from traction_power_rag.voltage_acl_pruner import (
    AclClauseInput,
    AclRule,
    OperatorCredential,
    VoltageAclPrunerService,
)


def default_project_root() -> Path:
    """Locate project root directory from package location."""
    return Path(__file__).resolve().parents[2]


def load_json_file(path: str | Path) -> dict[str, Any]:
    """Load UTF-8 JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


class TractionRagCoordinator:
    """Coordinates dialog lexing, ACL pruning, revision DAG resolution, RRF fusion, grounding, and ledger."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        root = default_project_root()
        resolved_policy = Path(
            policy_path or os.environ.get("TRACTION_RAG_POLICY") or (root / "configs" / "traction_rag_policy.json")
        )
        resolved_seed = Path(
            seed_path or os.environ.get("TRACTION_RAG_SEED") or (root / "configs" / "substation_sop_seed.json")
        )
        resolved_db = Path(
            db_path or os.environ.get("TRACTION_RAG_DB") or (root / "data" / "traction_power_rag.sqlite3")
        )

        self.project_root = root
        self.policy = load_json_file(resolved_policy)
        seed_doc = load_json_file(resolved_seed)
        seed_revisions = list(seed_doc.get("revisions") or [])

        self.db = TractionWalDatabase(resolved_db)
        self.vault = TractionEditionVaultService(self.db, self.policy, seed_revisions)

        state = self.vault.get_state()
        acl_rules = [AclRule.from_dict(r) for r in state.policy.get("acl_rules", [])]

        self.lexer = SubstationDialogLexerService()
        self.acl_pruner = VoltageAclPrunerService(rules=acl_rules, config_hash=state.config_hash)
        self.rev_resolver = SwitchRevResolverService(config_hash=state.config_hash)
        self.precondition_gate = InterlockPreconditionGateService(self.acl_pruner)
        self.fuser = FeederClauseFuserService(
            FusionConfig.from_dict(state.policy.get("fusion", {}))
        )
        self.grounder = RelayGroundCheckService(
            GroundingConfig.from_dict(state.policy.get("grounding", {}))
        )
        self.ledger = BreakerCiteLedgerService(self.db, config_hash=state.config_hash)
        self.evaluator = SubstationRagEvalService()

        # Register three downstream caches for synchronized config_hash invalidation
        self.vault.register_invalidation_target("voltage_acl_pruner", self.acl_pruner)
        self.vault.register_invalidation_target("switch_rev_resolver", self.rev_resolver)
        self.vault.register_invalidation_target("breaker_cite_ledger", self.ledger)

    def ask_switching_sop(self, payload: dict[str, Any], record_ledger: bool = True) -> dict[str, Any]:
        """Execute full conversational RAG pipeline with pre-scoring ACL & revision pruning."""
        if not isinstance(payload, dict):
            raise ValueError("Request payload must be a JSON object")
        state = self.vault.get_state()
        rev_nodes = [SopRevisionNode.from_dict(r) for r in state.revisions]
        return self._ask_with_state(payload, state=state, rev_nodes=rev_nodes, record_ledger=record_ledger)

    def ask_switching_sop_batch(
        self,
        payloads: list[dict[str, Any]],
        record_ledger: bool = True,
    ) -> list[dict[str, Any]]:
        """Re-check a batch of queries against one consistent vault snapshot.

        Every item runs through the exact same pipeline as `ask_switching_sop`,
        so batch re-check results match individually issued queries while sharing
        a single edition-state read across the batch.
        """
        if not isinstance(payloads, (list, tuple)):
            raise ValueError("Batch payload must be a list of ask payloads")
        state = self.vault.get_state()
        rev_nodes = [SopRevisionNode.from_dict(r) for r in state.revisions]
        return [
            self._ask_with_state(payload, state=state, rev_nodes=rev_nodes, record_ledger=record_ledger)
            for payload in payloads
        ]

    def _ask_with_state(
        self,
        payload: dict[str, Any],
        *,
        state: Any,
        rev_nodes: list[SopRevisionNode],
        record_ledger: bool,
    ) -> dict[str, Any]:
        """Run the ask pipeline against a fixed edition snapshot and revision nodes."""
        if not isinstance(payload, dict):
            raise ValueError("Request payload must be a JSON object")
        utterance = payload.get("utterance")
        if not isinstance(utterance, str) or not utterance.strip():
            raise ValueError("utterance must be a non-empty string")
        operator_id = str(payload.get("operator_id", "OP-DEFAULT")).strip() or "OP-DEFAULT"
        role_level = str(payload.get("role_level", "")).strip()
        if not role_level:
            raise ValueError("role_level is required")
        query_utc = str(payload.get("query_utc") or utc_now_iso())
        query_id = str(payload.get("query_id") or f"Q-{operator_id}")
        top_k = int(payload.get("top_k", 3))
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")

        operator = OperatorCredential(operator_id=operator_id, role_level=role_level)
        lex_req = DialogLexRequest(
            utterance=utterance,
            history=tuple(str(h) for h in (payload.get("history") or ())),
            operator_id=operator_id,
            role_level=role_level,
        )
        lex_result = self.lexer.lex_dialog(lex_req)

        rev_report = self.rev_resolver.resolve_active(
            revisions=rev_nodes,
            query_utc=query_utc,
            config_hash=state.config_hash,
        )

        acl_inputs = [
            AclClauseInput(
                rev_id=r.rev_id,
                clause_id=r.clause_id,
                voltage_level=r.voltage_level,
                title=r.title,
            )
            for r in rev_report.active_revisions
        ]
        acl_report = self.acl_pruner.prune_clauses(
            operator=operator,
            clauses=acl_inputs,
            config_hash=state.config_hash,
            query_voltages=lex_result.detected_voltages,
        )

        admitted_set = set(acl_report.admitted_rev_ids)
        admitted_nodes = [r for r in rev_report.active_revisions if r.rev_id in admitted_set]

        # Interlock precondition gate: an admitted revision may only issue a checklist
        # while every required precondition rule exists, is viewable by the operator,
        # and remains the current edition.
        gate_report = self.precondition_gate.evaluate(
            revisions=rev_nodes,
            resolution=rev_report,
            admitted_rev_ids=acl_report.admitted_rev_ids,
            operator_role=role_level,
        )
        issuable_set = set(gate_report.issuable_rev_ids)

        if acl_report.all_denied:
            fusion_candidates: tuple[Any, ...] = ()
            ground_req = GroundingRequest(
                query_text=lex_result.expanded_query,
                candidates=(),
                acl_denied=True,
                denied_reason_codes=tuple(
                    dict.fromkeys(
                        [d.reason_code for d in acl_report.blocked_decisions]
                        or ["VOLTAGE_QUALIFICATION_DENIED"]
                    )
                ),
                draft_answer=payload.get("draft_answer"),
            )
        elif not admitted_nodes:
            fusion_candidates = ()
            ground_req = GroundingRequest(
                query_text=lex_result.expanded_query,
                candidates=(),
                no_active_editions=True,
            )
        else:
            fusion_docs = [
                FusionClauseDoc(
                    rev_id=r.rev_id,
                    clause_id=r.clause_id,
                    title=r.title,
                    voltage_level=r.voltage_level,
                    equipment_code=r.equipment_code,
                    content=r.content,
                )
                for r in admitted_nodes
            ]
            f_query = FusionQuery(
                query_id=query_id,
                query_text=lex_result.expanded_query,
                tokens=lex_result.tokens,
            )
            fusion_report = self.fuser.fuse_single(f_query, fusion_docs, top_k=top_k)
            fusion_candidates = fusion_report.candidates
            top_candidate = fusion_candidates[0] if fusion_candidates else None
            if top_candidate is not None and top_candidate.rev_id not in issuable_set:
                # The operation the operator asked about fails its interlock
                # precondition check: no checklist may be issued for it.
                ground_req = GroundingRequest(
                    query_text=lex_result.expanded_query,
                    candidates=(),
                    precondition_blocked=True,
                    precondition_reason_codes=gate_report.blocking_reasons_for(top_candidate.rev_id),
                    draft_answer=payload.get("draft_answer"),
                )
            else:
                grounded_inputs = tuple(
                    GroundedCandidate(
                        rev_id=c.rev_id,
                        title=c.title,
                        voltage_level=c.voltage_level,
                        content=c.content,
                        rrf_score=c.rrf_score,
                        combined_logit=c.combined_logit,
                        bm25_score=c.bm25_score,
                        semantic_score=c.semantic_score,
                    )
                    for c in fusion_candidates
                    if c.rev_id in issuable_set
                )
                ground_req = GroundingRequest(
                    query_text=lex_result.expanded_query,
                    candidates=grounded_inputs,
                    acl_denied=False,
                    draft_answer=payload.get("draft_answer"),
                )

        ground_decision = self.grounder.verify_grounding(ground_req)

        ledger_entry_dict: dict[str, Any] | None = None
        if record_ledger:
            blocked_ids = tuple(d.rev_id for d in acl_report.blocked_decisions)
            entry = self.ledger.append_checklist(
                LedgerAppendRequest(
                    query_id=query_id,
                    operator_id=operator_id,
                    role_level=role_level,
                    decision=ground_decision.decision,
                    abstain_code=ground_decision.abstain_code,
                    cited_rev_ids=ground_decision.cited_rev_ids,
                    blocked_rev_ids=blocked_ids,
                    config_hash=state.config_hash,
                    payload={
                        "query_utc": rev_report.query_utc,
                        "top_confidence": round(ground_decision.top_confidence, 6),
                        "free_energy": round(ground_decision.helmholtz_free_energy, 6),
                        "admitted_count": len(admitted_nodes),
                        "precondition_blocked_rev_ids": list(gate_report.blocked_rev_ids),
                        "precondition_reason_codes": list(gate_report.blocking_reason_codes),
                    },
                )
            )
            ledger_entry_dict = entry.to_dict()

        return {
            "query_id": query_id,
            "active_version": state.active_version,
            "config_hash": state.config_hash,
            "lex": lex_result.to_dict(),
            "revision_resolution": {
                "query_utc": rev_report.query_utc,
                "active_rev_ids": [r.rev_id for r in rev_report.active_revisions],
                "excluded_revisions": [e.to_dict() for e in rev_report.excluded_revisions],
                "overlap_conflicts": [c.to_dict() for c in rev_report.overlap_conflicts],
            },
            "acl_prune": acl_report.to_dict(),
            "precondition_gate": gate_report.to_dict(),
            "fusion_candidates": [c.to_dict() for c in fusion_candidates],
            "grounding": ground_decision.to_dict(),
            "ledger_entry": ledger_entry_dict,
        }

    def prune_acl(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute standalone voltage ACL pruning endpoint."""
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object")
        operator = OperatorCredential(
            operator_id=str(payload.get("operator_id", "OP-API")),
            role_level=str(payload["role_level"]),
        )
        state = self.vault.get_state()
        raw_clauses = payload.get("clauses") or state.revisions
        clauses = [AclClauseInput.from_dict(c) for c in raw_clauses]
        q_voltages = [str(v) for v in (payload.get("query_voltages") or ())]
        report = self.acl_pruner.prune_clauses(
            operator=operator,
            clauses=clauses,
            config_hash=state.config_hash,
            query_voltages=q_voltages,
        )
        return report.to_dict()

    def ground_evidence(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute standalone grounding calibration and Helmholtz abstention check."""
        if not isinstance(payload, dict) or not payload.get("query_text"):
            raise ValueError("query_text is required")
        candidates = tuple(
            GroundedCandidate.from_dict(c) for c in (payload.get("candidates") or ())
        )
        req = GroundingRequest(
            query_text=str(payload["query_text"]),
            candidates=candidates,
            acl_denied=bool(payload.get("acl_denied", False)),
            denied_reason_codes=tuple(str(x) for x in (payload.get("denied_reason_codes") or ())),
            draft_answer=payload.get("draft_answer"),
            no_active_editions=bool(payload.get("no_active_editions", False)),
            precondition_blocked=bool(payload.get("precondition_blocked", False)),
            precondition_reason_codes=tuple(str(x) for x in (payload.get("precondition_reason_codes") or ())),
        )
        return self.grounder.verify_grounding(req).to_dict()

    def get_edition_state(self) -> dict[str, Any]:
        """Return current edition vault snapshot."""
        return self.vault.get_state().to_dict()

    def publish_edition(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish a new SOP revision via optimistic lock and invalidate caches."""
        req = EditionPublishRequest.from_dict(payload)
        return self.vault.publish_revision(req).to_dict()

    def revoke_edition(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Revoke an existing SOP revision via optimistic lock and invalidate caches."""
        req = EditionRevokeRequest.from_dict(payload)
        return self.vault.revoke_revision(req).to_dict()

    def evaluate_rag(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run offline RAG evaluation over provided cases or sample_data/substation_eval_cases.json."""
        data = payload or {}
        if data.get("cases"):
            raw_cases = data["cases"]
        else:
            eval_file = self.project_root / "sample_data" / "substation_eval_cases.json"
            raw_cases = load_json_file(eval_file).get("eval_cases", [])
        top_k = int(data.get("top_k", 3))
        cases = [EvalCaseInput.from_dict(c) for c in raw_cases]
        predictions: list[EvalPredictionInput] = []
        for case in cases:
            res = self.ask_switching_sop(
                {
                    "query_id": case.case_id,
                    "operator_id": case.operator_id,
                    "role_level": case.role_level,
                    "query_utc": case.query_utc,
                    "history": list(case.history),
                    "utterance": case.utterance,
                    "top_k": top_k,
                },
                record_ledger=False,
            )
            acl = res["acl_prune"]
            ground = res["grounding"]
            cands = res["fusion_candidates"]
            predictions.append(
                EvalPredictionInput(
                    case_id=case.case_id,
                    retrieved_rev_ids=tuple(c["rev_id"] for c in cands),
                    cited_rev_ids=tuple(ground["cited_rev_ids"]),
                    decision=ground["decision"],
                    abstain_code=ground["abstain_code"],
                    sentence_support_ratio=float(ground["overall_support_ratio"]),
                    admitted_pool_size=0 if acl["all_denied"] else len(acl["admitted_rev_ids"]),
                    acl_denied=(ground["abstain_code"] == "ACL_DENIED"),
                )
            )
        report = self.evaluator.evaluate(cases, predictions, top_k=top_k)
        return report.to_dict()

    def get_ledger_chain(self) -> dict[str, Any]:
        """Return verified SHA-256 hash chain ledger entries and summary."""
        verification = self.ledger.verify_chain()
        summary = self.ledger.get_summary()
        entries = [e.to_dict() for e in self.ledger.list_entries()]
        return {
            "verification": verification.to_dict(),
            "summary": summary.to_dict(),
            "entries": entries,
        }

    def run_demo(self) -> dict[str, Any]:
        """Execute clean end-to-end demo across dirty dialogs, edition publish, eval, and export."""
        dialogs_doc = load_json_file(self.project_root / "sample_data" / "substation_dialogs_dirty.json")
        dialog_outputs = []
        for item in dialogs_doc["dialogs"]:
            dialog_outputs.append(
                self.ask_switching_sop(
                    {
                        "query_id": item["dialog_id"],
                        "operator_id": item["operator_id"],
                        "role_level": item["role_level"],
                        "query_utc": item["query_utc"],
                        "history": item["history"],
                        "utterance": item["current_utterance"],
                    },
                    record_ledger=True,
                )
            )
        eval_report = self.evaluate_rag({"top_k": 3})
        with tempfile.TemporaryDirectory() as tmp_dir:
            export_info = self.ledger.export_atomic_json(Path(tmp_dir) / "ledger_export.json")
        return {
            "mode": "demo",
            "dialogs_processed": len(dialog_outputs),
            "decisions": [
                {
                    "query_id": d["query_id"],
                    "decision": d["grounding"]["decision"],
                    "abstain_code": d["grounding"]["abstain_code"],
                    "cited_rev_ids": d["grounding"]["cited_rev_ids"],
                }
                for d in dialog_outputs
            ],
            "eval_summary": {
                "status_code": eval_report["status_code"],
                "recall_at_k": eval_report["recall_at_k"],
                "mrr": eval_report["mrr"],
                "ood_abstain_accuracy": eval_report["ood_abstain_accuracy"],
                "acl_abstain_accuracy": eval_report["acl_abstain_accuracy"],
            },
            "ledger_export": export_info,
        }

    def run_degraded(self) -> dict[str, Any]:
        """Exercise degraded edge cases: cycle rejection, stale lock rejection, ACL block, OOD abstain."""
        dirty_revs = load_json_file(self.project_root / "sample_data" / "sop_revisions_dirty.json")
        cycle_nodes = [SopRevisionNode.from_dict(r) for r in dirty_revs["revisions_with_cycle"]]
        cycle_error = ""
        try:
            self.rev_resolver.validate_dag(cycle_nodes)
        except Exception as exc:
            cycle_error = str(exc)

        overlap_nodes = [SopRevisionNode.from_dict(r) for r in dirty_revs["revisions_valid_and_overlapping"]]
        overlap_report = self.rev_resolver.resolve_active(overlap_nodes, "2026-06-15T00:00:00Z")

        state = self.get_edition_state()
        stale_error = ""
        try:
            self.revoke_edition(
                {
                    "expected_version": max(0, state["active_version"] - 1),
                    "rev_id": "SOP-35KV-BT-2026R2",
                    "actor": "degraded-check",
                }
            )
        except Exception as exc:
            stale_error = str(exc)

        unauth_res = self.ask_switching_sop(
            {
                "query_id": "DEG-ACL-110KV",
                "operator_id": "OP-DC-ONLY",
                "role_level": "DC_1500V",
                "query_utc": "2026-06-15T01:00:00Z",
                "utterance": "110kV主变1号中性点接地刀闸怎么操作？",
            }
        )
        ood_res = self.ask_switching_sop(
            {
                "query_id": "DEG-OOD-SPACE",
                "operator_id": "OP-MAIN",
                "role_level": "MAIN_110KV",
                "query_utc": "2026-06-15T01:00:00Z",
                "utterance": "深空探测卫星太阳翼展开锁紧力矩标准是多少？",
            }
        )
        empty_eval = self.evaluator.evaluate([], [], top_k=3).to_dict()
        return {
            "mode": "degraded",
            "cycle_rejected": bool(cycle_error),
            "cycle_error": cycle_error,
            "overlap_conflicts_detected": len(overlap_report.overlap_conflicts),
            "stale_version_rejected": bool(stale_error),
            "stale_error": stale_error,
            "acl_denied_code": unauth_res["grounding"]["abstain_code"],
            "ood_abstain_code": ood_res["grounding"]["abstain_code"],
            "empty_eval_status": empty_eval["status_code"],
        }
