"""Order-invariant voltage qualification ACL pruner with config_hash-bound cache."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

from traction_power_rag.voltage_acl_pruner.contracts import (
    AclClauseInput,
    AclDecision,
    AclPruneReport,
    AclRule,
    OperatorCredential,
)


class VoltageAclPrunerService:
    """Hard-filters restricted voltage SOP clauses prior to retrieval scoring."""

    def __init__(self, rules: Sequence[AclRule] | None = None, config_hash: str = "bootstrap") -> None:
        self._rules: tuple[AclRule, ...] = self._canonicalize_rules(rules or ())
        self._config_hash: str = config_hash
        self._cache: dict[tuple[str, str, str, tuple[str, ...]], AclPruneReport] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.invalidation_count: int = 0

    @staticmethod
    def _canonicalize_rules(rules: Sequence[AclRule]) -> tuple[AclRule, ...]:
        return tuple(sorted(rules, key=lambda r: r.sort_key()))

    @property
    def config_hash(self) -> str:
        """Return active config_hash bound to the pruner cache."""
        return self._config_hash

    @property
    def rules(self) -> tuple[AclRule, ...]:
        """Return rules in canonical priority order."""
        return self._rules

    def update_rules(self, rules: Sequence[AclRule], config_hash: str) -> None:
        """Replace ACL rules and invalidate cached decisions for prior config_hash."""
        self._rules = self._canonicalize_rules(rules)
        self.invalidate(config_hash)

    def invalidate(self, new_config_hash: str) -> None:
        """Clear stale cached ACL decisions when configuration or editions change."""
        if new_config_hash != self._config_hash or self._cache:
            self._cache.clear()
            self.invalidation_count += 1
        self._config_hash = new_config_hash

    def evaluate_voltage(self, role_level: str, voltage_level: str, rev_id: str = "") -> AclDecision:
        """Evaluate access for (role_level, voltage_level) using explicit priority lattice."""
        matching = [
            rule
            for rule in self._rules
            if (rule.role == role_level or rule.role == "*")
            and (voltage_level in rule.voltage_levels or "*" in rule.voltage_levels)
        ]
        if not matching:
            return AclDecision(
                rev_id=rev_id,
                voltage_level=voltage_level,
                allowed=False,
                winning_rule_id="DEFAULT-DENY",
                reason_code="NO_MATCHING_ACL_ALLOW",
                matched_rule_ids=(),
                conflict_detected=False,
            )

        ordered = sorted(matching, key=lambda r: r.sort_key())
        winner = ordered[0]
        effects = {r.effect for r in ordered}
        conflict = len(effects) > 1
        return AclDecision(
            rev_id=rev_id,
            voltage_level=voltage_level,
            allowed=(winner.effect == "ALLOW"),
            winning_rule_id=winner.rule_id,
            reason_code=winner.reason_code,
            matched_rule_ids=tuple(r.rule_id for r in ordered),
            conflict_detected=conflict,
        )

    def prune_clauses(
        self,
        operator: OperatorCredential,
        clauses: Sequence[AclClauseInput],
        config_hash: str | None = None,
        query_voltages: Sequence[str] = (),
    ) -> AclPruneReport:
        """Filter out unauthorized clauses before scoring; reject stale cached entries automatically."""
        effective_hash = config_hash or self._config_hash
        if effective_hash != self._config_hash:
            self.invalidate(effective_hash)

        corpus_sig = self._corpus_signature(clauses)
        q_vol_tuple = tuple(sorted(set(query_voltages)))
        cache_key = (effective_hash, operator.role_level, corpus_sig, q_vol_tuple)

        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return AclPruneReport(
                config_hash=cached.config_hash,
                operator_id=operator.operator_id,
                role_level=cached.role_level,
                admitted_rev_ids=cached.admitted_rev_ids,
                blocked_decisions=cached.blocked_decisions,
                admitted_decisions=cached.admitted_decisions,
                denied_query_voltages=cached.denied_query_voltages,
                cache_hit=True,
            )

        self.cache_misses += 1
        admitted_ids: list[str] = []
        admitted_decisions: list[AclDecision] = []
        blocked_decisions: list[AclDecision] = []

        for clause in sorted(clauses, key=lambda c: c.rev_id):
            decision = self.evaluate_voltage(operator.role_level, clause.voltage_level, rev_id=clause.rev_id)
            if decision.allowed:
                admitted_ids.append(clause.rev_id)
                admitted_decisions.append(decision)
            else:
                blocked_decisions.append(decision)

        denied_q_voltages: list[str] = []
        for q_volt in q_vol_tuple:
            q_decision = self.evaluate_voltage(operator.role_level, q_volt, rev_id="QUERY")
            if not q_decision.allowed:
                denied_q_voltages.append(q_volt)

        report = AclPruneReport(
            config_hash=effective_hash,
            operator_id=operator.operator_id,
            role_level=operator.role_level,
            admitted_rev_ids=tuple(admitted_ids),
            blocked_decisions=tuple(blocked_decisions),
            admitted_decisions=tuple(admitted_decisions),
            denied_query_voltages=tuple(denied_q_voltages),
            cache_hit=False,
        )
        self._cache[cache_key] = report
        return report

    @staticmethod
    def _corpus_signature(clauses: Sequence[AclClauseInput]) -> str:
        items = sorted((c.rev_id, c.clause_id, c.voltage_level) for c in clauses)
        raw = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
