"""Shifted Softmax calibration, Helmholtz free-energy OOD gate, and sentence grounding."""

from __future__ import annotations

import math
import re
from typing import Sequence

from traction_power_rag.relay_ground_check.contracts import (
    ABSTAIN_ACL_DENIED,
    ABSTAIN_INSUFFICIENT_EVIDENCE,
    ABSTAIN_PRECONDITION_BLOCKED,
    GroundedCandidate,
    GroundingConfig,
    GroundingDecision,
    GroundingRequest,
    SentenceGrounding,
)


SENTENCE_SPLIT_RE = re.compile(r"[。；;！!？?\n]+")
TERM_RE = re.compile(r"[A-Za-z0-9_.]+|[\u4e00-\u9fff]+")
SPEC_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?(?:kV|V)?\b", re.IGNORECASE)


# Leak-safe blocking explanations: reason codes only, never rule ids or content.
PRECONDITION_REASON_TEXTS: dict[str, str] = {
    "PRECONDITION_REVOKED": "关联联锁前置细则已作废",
    "PRECONDITION_ACL_DENIED": "关联联锁前置细则超出当前电压资质查阅权限",
    "PRECONDITION_SUPERSEDED": "关联联锁前置细则已换版生效，原规程待重新核验",
    "PRECONDITION_MISSING": "关联联锁前置细则在现行规程库中缺失",
    "PRECONDITION_NOT_EFFECTIVE": "关联联锁前置细则不在生效窗口内",
    "PRECONDITION_BLOCKED": "关联联锁前置细则未通过核验",
}


def compose_precondition_block_message(reason_codes: Sequence[str]) -> str:
    """Compose the blocked-checklist explanation without leaking rule ids or content."""
    texts = [
        PRECONDITION_REASON_TEXTS.get(code, PRECONDITION_REASON_TEXTS["PRECONDITION_BLOCKED"])
        for code in dict.fromkeys(reason_codes)
    ]
    if not texts:
        texts = [PRECONDITION_REASON_TEXTS["PRECONDITION_BLOCKED"]]
    return "联锁前置核验未通过：" + "；".join(texts) + "。依据联锁前置细则管控要求，本次关联操作不予出单。"


def shifted_temperature_softmax(logits: Sequence[float], temperature: float) -> tuple[tuple[float, ...], float, float]:
    """Compute overflow-safe shifted Softmax, Helmholtz free energy E, and uniform-noise gap."""
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")

    scaled = [float(z) / temperature for z in logits]
    max_scaled = max(scaled)
    exps = [math.exp(s - max_scaled) for s in scaled]
    sum_exp = sum(exps)
    probs = tuple(e / sum_exp for e in exps)
    log_sum_exp = max_scaled + math.log(sum_exp)
    free_energy = -temperature * log_sum_exp
    uniform_baseline = -temperature * math.log(float(len(logits)))
    # Shift by top logit scale vs uniform baseline to detect flat OOD distributions
    energy_gap = free_energy - (uniform_baseline - min(float(z) for z in logits))
    return probs, free_energy, energy_gap


def compute_calibration_ece(
    confidences: Sequence[float],
    correctness: Sequence[int],
    num_bins: int = 5,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have identical length")
    if not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b_idx in range(num_bins):
        low = b_idx / num_bins
        high = (b_idx + 1) / num_bins
        indices = [
            i
            for i, p in enumerate(confidences)
            if (low <= p < high) or (b_idx == num_bins - 1 and p == 1.0)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(correctness[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
    return ece


def _extract_grounding_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for seg in TERM_RE.findall(text.lower()):
        if seg.isascii():
            terms.add(seg)
        else:
            if len(seg) >= 2:
                for i in range(len(seg) - 1):
                    terms.add(seg[i : i + 2])
            else:
                terms.add(seg)
    return terms


class RelayGroundCheckService:
    """Verifies sentence-level evidence grounding and gates OOD/ACL-denied queries."""

    def __init__(self, config: GroundingConfig | None = None) -> None:
        self.config = config or GroundingConfig()

    def verify_grounding(self, request: GroundingRequest) -> GroundingDecision:
        """Calibrate candidate probabilities, check Helmholtz free energy, and verify sentences."""
        if request.acl_denied:
            reasons = request.denied_reason_codes or ("VOLTAGE_ACL_LOCKOUT",)
            return GroundingDecision(
                decision="ABSTAIN",
                abstain_code=ABSTAIN_ACL_DENIED,
                abstain_reasons=tuple(reasons),
                ood_triggered=False,
                calibrated_probs=(),
                top_confidence=0.0,
                helmholtz_free_energy=0.0,
                free_energy_gap=0.0,
                cited_rev_ids=(),
                sentence_groundings=(),
                overall_support_ratio=0.0,
                checklist_answer="权限校验未通过：当前操作员电压等级资质不足，禁止检索或引用受限倒闸细则。",
            )

        if request.precondition_blocked:
            reasons = request.precondition_reason_codes or ("PRECONDITION_BLOCKED",)
            return GroundingDecision(
                decision="ABSTAIN",
                abstain_code=ABSTAIN_PRECONDITION_BLOCKED,
                abstain_reasons=tuple(reasons),
                ood_triggered=False,
                calibrated_probs=(),
                top_confidence=0.0,
                helmholtz_free_energy=0.0,
                free_energy_gap=0.0,
                cited_rev_ids=(),
                sentence_groundings=(),
                overall_support_ratio=0.0,
                checklist_answer=compose_precondition_block_message(reasons),
            )

        if request.no_active_editions or not request.candidates:
            return GroundingDecision(
                decision="ABSTAIN",
                abstain_code=ABSTAIN_INSUFFICIENT_EVIDENCE,
                abstain_reasons=("NO_ACTIVE_EDITION_CANDIDATES",),
                ood_triggered=True,
                calibrated_probs=(),
                top_confidence=0.0,
                helmholtz_free_energy=0.0,
                free_energy_gap=0.0,
                cited_rev_ids=(),
                sentence_groundings=(),
                overall_support_ratio=0.0,
                checklist_answer="当前生效规程库内无匹配或有效条文，已触发安全拒答。",
            )

        logits = [cand.combined_logit for cand in request.candidates]
        probs, free_energy, energy_gap = shifted_temperature_softmax(logits, self.config.temperature)
        top_idx = max(range(len(probs)), key=lambda i: (probs[i], -i))
        top_prob = probs[top_idx]
        top_cand = request.candidates[top_idx]

        abstain_reasons: list[str] = []
        ood_triggered = False

        if top_cand.rrf_score < self.config.min_top_rrf_score:
            abstain_reasons.append("TOP_RRF_BELOW_MIN")
            ood_triggered = True
        if free_energy > self.config.max_free_energy:
            abstain_reasons.append("HELMHOLTZ_FREE_ENERGY_EXCEEDED")
            ood_triggered = True
        if energy_gap > self.config.max_energy_gap:
            abstain_reasons.append("LOW_ENERGY_MARGIN_OOD")
            ood_triggered = True
        if top_prob < self.config.min_confidence:
            abstain_reasons.append("CALIBRATED_CONFIDENCE_LOW")
            ood_triggered = True

        # Check lexical/semantic query alignment against top candidate to guard ungrounded OOD
        q_terms = _extract_grounding_terms(request.query_text)
        top_doc_terms = _extract_grounding_terms(f"{top_cand.title} {top_cand.content}")
        query_overlap = len(q_terms & top_doc_terms) / max(1, len(q_terms))
        if query_overlap < 0.08 and top_cand.bm25_score <= 1e-9:
            abstain_reasons.append("QUERY_EVIDENCE_OVERLAP_ZERO")
            ood_triggered = True

        selected_for_draft = [
            cand
            for idx, cand in enumerate(request.candidates)
            if idx == top_idx or (probs[idx] >= 0.20 and cand.bm25_score > 0.0)
        ][:2]
        draft_text = request.draft_answer or self._compose_grounded_draft(selected_for_draft)
        sent_groundings = self._verify_sentences(draft_text, request.candidates)
        if sent_groundings:
            overall_support = sum(sg.support_ratio for sg in sent_groundings) / len(sent_groundings)
            all_supported = all(sg.supported for sg in sent_groundings)
        else:
            overall_support = 0.0
            all_supported = False

        if overall_support < self.config.min_sentence_support or not all_supported:
            abstain_reasons.append("SENTENCE_CITATION_UNSUPPORTED")

        if abstain_reasons:
            return GroundingDecision(
                decision="ABSTAIN",
                abstain_code=ABSTAIN_INSUFFICIENT_EVIDENCE,
                abstain_reasons=tuple(dict.fromkeys(abstain_reasons)),
                ood_triggered=ood_triggered,
                calibrated_probs=probs,
                top_confidence=top_prob,
                helmholtz_free_energy=free_energy,
                free_energy_gap=energy_gap,
                cited_rev_ids=(),
                sentence_groundings=tuple(sent_groundings),
                overall_support_ratio=overall_support,
                checklist_answer="证据支持度不足或问询超出牵引变电所规程分布范围，已安全拒答。",
            )

        cited_ids = tuple(
            dict.fromkeys(sg.best_rev_id for sg in sent_groundings if sg.best_rev_id is not None)
        )
        return GroundingDecision(
            decision="ANSWER",
            abstain_code=None,
            abstain_reasons=(),
            ood_triggered=False,
            calibrated_probs=probs,
            top_confidence=top_prob,
            helmholtz_free_energy=free_energy,
            free_energy_gap=energy_gap,
            cited_rev_ids=cited_ids,
            sentence_groundings=tuple(sent_groundings),
            overall_support_ratio=overall_support,
            checklist_answer=draft_text,
        )

    @staticmethod
    def _compose_grounded_draft(top_candidates: Sequence[GroundedCandidate]) -> str:
        parts: list[str] = []
        for cand in top_candidates:
            sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(cand.content) if s.strip()]
            if sents:
                parts.append(f"[{cand.rev_id}] {sents[0]}。")
        return " ".join(parts)

    def _verify_sentences(
        self,
        draft_text: str,
        candidates: Sequence[GroundedCandidate],
    ) -> list[SentenceGrounding]:
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(draft_text) if s.strip()]
        results: list[SentenceGrounding] = []
        cand_terms = [
            (cand, _extract_grounding_terms(f"{cand.title} {cand.content}"), set(SPEC_NUMBER_RE.findall(cand.content.lower())))
            for cand in candidates
        ]
        for sent in sentences:
            cleaned_sent = re.sub(r"^\[[^\]]+\]\s*", "", sent)
            s_terms = _extract_grounding_terms(cleaned_sent)
            s_nums = set(SPEC_NUMBER_RE.findall(cleaned_sent.lower()))
            if not s_terms:
                continue
            best_rev: str | None = None
            best_ratio = 0.0
            best_matched: tuple[str, ...] = ()
            best_excerpt = ""
            for cand, c_terms, c_nums in cand_terms:
                common = sorted(s_terms & c_terms)
                term_ratio = len(common) / max(1, len(s_terms))
                num_penalty = 0.0
                if s_nums and not s_nums.issubset(c_nums):
                    missing_nums = s_nums - c_nums
                    num_penalty = 0.35 * (len(missing_nums) / len(s_nums))
                score = max(0.0, term_ratio - num_penalty)
                if score > best_ratio:
                    best_ratio = score
                    best_rev = cand.rev_id
                    best_matched = tuple(common[:12])
                    best_excerpt = cand.content[:120]
            supported = best_ratio >= self.config.min_sentence_support and best_rev is not None
            results.append(
                SentenceGrounding(
                    sentence=sent,
                    supported=supported,
                    best_rev_id=best_rev if supported else None,
                    support_ratio=best_ratio,
                    matched_terms=best_matched,
                    evidence_excerpt=best_excerpt,
                )
            )
        return results
