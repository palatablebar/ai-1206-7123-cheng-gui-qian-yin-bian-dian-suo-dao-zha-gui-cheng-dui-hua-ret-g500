"""Unit tests for relay_ground_check."""

from __future__ import annotations

import decimal
import math
import unittest

from traction_power_rag.relay_ground_check import (
    GroundedCandidate,
    GroundingConfig,
    GroundingRequest,
    RelayGroundCheckService,
    compute_calibration_ece,
    shifted_temperature_softmax,
)


class TestRelayGroundCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.service = RelayGroundCheckService(GroundingConfig())

    def test_shifted_softmax_handles_extreme_500_logits_without_overflow_and_matches_decimal(self) -> None:
        logits = [500.0, 499.1, -500.0]
        temperature = 0.45
        probs, free_energy, _ = shifted_temperature_softmax(logits, temperature)

        for p in probs:
            self.assertFalse(math.isnan(p))
            self.assertFalse(math.isinf(p))
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertFalse(math.isnan(free_energy))

        with decimal.localcontext() as ctx:
            ctx.prec = 70
            t_dec = decimal.Decimal(str(temperature))
            scaled = [decimal.Decimal(str(z)) / t_dec for z in logits]
            m_dec = max(scaled)
            exps_dec = [(s - m_dec).exp() for s in scaled]
            sum_dec = sum(exps_dec)
            probs_dec = [float(e / sum_dec) for e in exps_dec]
            for p_flt, p_ref in zip(probs, probs_dec):
                self.assertLess(abs(p_flt - p_ref), 1e-6)

    def test_temperature_calibration_reduces_ece_on_overconfident_logits(self) -> None:
        raw_logits = [
            [4.5, 0.2],
            [4.2, 0.1],
            [3.9, 0.4],
            [3.8, 0.3],
            [3.5, 0.5],
        ]
        labels = [1, 0, 1, 0, 1]
        uncal_confs = [shifted_temperature_softmax(z, 1.0)[0][0] for z in raw_logits]
        cal_confs = [shifted_temperature_softmax(z, 8.0)[0][0] for z in raw_logits]
        ece_before = compute_calibration_ece(uncal_confs, labels, num_bins=5)
        ece_after = compute_calibration_ece(cal_confs, labels, num_bins=5)
        self.assertLess(ece_after, ece_before)

    def test_ood_flat_logits_trigger_free_energy_abstention(self) -> None:
        ood_cands = (
            GroundedCandidate(
                rev_id="SOP-35KV-BT-2026R2",
                title="35kV母联开关400热备用转冷备用操作细则",
                voltage_level="AC_35KV",
                content="退出35kV备自投装置出口压板，拉开4001及4002隔离刀闸并验电合接地刀闸。",
                rrf_score=0.016,
                combined_logit=0.20,
                bm25_score=0.0,
                semantic_score=0.02,
            ),
            GroundedCandidate(
                rev_id="SOP-1500V-FDR-2026R1",
                title="1500V直流馈线断路器211规程",
                voltage_level="DC_1500V",
                content="断开1500V直流馈线断路器211后摇至试验位置并验电挂接地线。",
                rrf_score=0.015,
                combined_logit=0.18,
                bm25_score=0.0,
                semantic_score=0.01,
            ),
        )
        decision = self.service.verify_grounding(
            GroundingRequest(
                query_text="今天地铁食堂午餐有哪些菜品供应？",
                candidates=ood_cands,
            )
        )
        self.assertEqual(decision.decision, "ABSTAIN")
        self.assertEqual(decision.abstain_code, "ABSTAIN_INSUFFICIENT_EVIDENCE")
        self.assertTrue(decision.ood_triggered)
        self.assertIn("HELMHOLTZ_FREE_ENERGY_EXCEEDED", decision.abstain_reasons)

    def test_acl_denied_returns_explicit_acl_denied_code(self) -> None:
        decision = self.service.verify_grounding(
            GroundingRequest(
                query_text="110kV主变停电",
                candidates=(),
                acl_denied=True,
                denied_reason_codes=("MAIN_110KV_CERT_REQUIRED",),
            )
        )
        self.assertEqual(decision.decision, "ABSTAIN")
        self.assertEqual(decision.abstain_code, "ACL_DENIED")
        self.assertEqual(decision.cited_rev_ids, ())

    def test_fabricated_voltage_number_in_draft_fails_sentence_grounding(self) -> None:
        cands = (
            GroundedCandidate(
                rev_id="SOP-35KV-BT-2026R2",
                title="35kV母联开关400操作细则",
                voltage_level="AC_35KV",
                content="退出35kV备自投装置出口压板，拉开4001及4002隔离刀闸并合上接地刀闸。",
                rrf_score=0.016,
                combined_logit=2.8,
                bm25_score=9.5,
                semantic_score=0.72,
            ),
            GroundedCandidate(
                rev_id="SOP-AUX-400V-2026R1",
                title="400V站用屏巡视须知",
                voltage_level="GENERAL_AUX",
                content="见习人员仅可进入400V站用屏通道观摩。",
                rrf_score=0.009,
                combined_logit=0.25,
                bm25_score=0.1,
                semantic_score=0.05,
            ),
        )
        # Draft mentions fabricated 500kV voltage and unrelated claim
        decision = self.service.verify_grounding(
            GroundingRequest(
                query_text="35kV母联开关400拉开隔离刀闸",
                candidates=cands,
                draft_answer="必须先带负荷合上500kV联络刀闸并短接保护电池。",
            )
        )
        self.assertEqual(decision.decision, "ABSTAIN")
        self.assertEqual(decision.abstain_code, "ABSTAIN_INSUFFICIENT_EVIDENCE")
        self.assertIn("SENTENCE_CITATION_UNSUPPORTED", decision.abstain_reasons)

    def test_valid_evidence_passes_grounding_and_cites_revision(self) -> None:
        cands = (
            GroundedCandidate(
                rev_id="SOP-35KV-BT-2026R2",
                title="35kV母联开关400操作细则",
                voltage_level="AC_35KV",
                content="退出35kV备自投装置出口压板，拉开4001及4002隔离刀闸并验电合接地刀闸。",
                rrf_score=0.0163,
                combined_logit=2.9,
                bm25_score=10.2,
                semantic_score=0.78,
            ),
            GroundedCandidate(
                rev_id="SOP-AUX-400V-2026R1",
                title="400V站用屏巡视须知",
                voltage_level="GENERAL_AUX",
                content="见习人员仅可进入400V站用屏通道观摩。",
                rrf_score=0.0085,
                combined_logit=0.2,
                bm25_score=0.0,
                semantic_score=0.04,
            ),
        )
        decision = self.service.verify_grounding(
            GroundingRequest(
                query_text="35kV母联开关400退出备自投压板拉开隔离刀闸",
                candidates=cands,
            )
        )
        self.assertEqual(decision.decision, "ANSWER")
        self.assertIsNone(decision.abstain_code)
        self.assertEqual(decision.cited_rev_ids, ("SOP-35KV-BT-2026R2",))
        self.assertGreater(decision.top_confidence, 0.8)
