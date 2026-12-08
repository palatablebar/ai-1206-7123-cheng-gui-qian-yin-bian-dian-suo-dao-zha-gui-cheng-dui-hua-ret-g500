"""Unit tests for substation_rag_eval."""

from __future__ import annotations

import unittest

from traction_power_rag.substation_rag_eval import (
    EvalBucket,
    EvalCaseInput,
    EvalPredictionInput,
    SubstationRagEvalService,
)


class TestSubstationRagEval(unittest.TestCase):
    def setUp(self) -> None:
        self.service = SubstationRagEvalService()

    def test_mixed_standard_empty_positive_and_acl_empty_buckets_compute_safely(self) -> None:
        cases = [
            EvalCaseInput(
                case_id="C-STD-1",
                operator_id="OP-1",
                role_level="AC_35KV",
                query_utc="2026-06-15T00:00:00Z",
                utterance="35kV母联开关400",
                relevant_rev_ids=("SOP-35KV-BT-2026R2",),
                expected_abstain=False,
            ),
            EvalCaseInput(
                case_id="C-STD-2",
                operator_id="OP-2",
                role_level="DC_1500V",
                query_utc="2026-06-15T00:00:00Z",
                utterance="1500V馈线211",
                relevant_rev_ids=("SOP-1500V-FDR-2026R1",),
                expected_abstain=False,
            ),
            EvalCaseInput(
                case_id="C-OOD-EMPTY-POS",
                operator_id="OP-3",
                role_level="MAIN_110KV",
                query_utc="2026-06-15T00:00:00Z",
                utterance="食堂午餐菜单",
                relevant_rev_ids=(),
                expected_abstain=True,
                expected_abstain_code="ABSTAIN_INSUFFICIENT_EVIDENCE",
            ),
            EvalCaseInput(
                case_id="C-ACL-EMPTY-POOL",
                operator_id="OP-TRN",
                role_level="TRAINEE_OBSERVER",
                query_utc="2026-06-15T00:00:00Z",
                utterance="110kV主变倒闸",
                relevant_rev_ids=("SOP-110KV-XFMR-2026R1",),
                expected_abstain=True,
                expected_abstain_code="ACL_DENIED",
            ),
        ]
        preds = [
            EvalPredictionInput(
                case_id="C-STD-1",
                retrieved_rev_ids=("SOP-35KV-BT-2026R2", "SOP-35KV-GIS-LOCK-2026R1"),
                cited_rev_ids=("SOP-35KV-BT-2026R2",),
                decision="ANSWER",
                abstain_code=None,
                sentence_support_ratio=0.90,
                admitted_pool_size=4,
            ),
            EvalPredictionInput(
                case_id="C-STD-2",
                retrieved_rev_ids=("SOP-1500V-RAIL-2026R1", "SOP-1500V-FDR-2026R1"),
                cited_rev_ids=("SOP-1500V-FDR-2026R1",),
                decision="ANSWER",
                abstain_code=None,
                sentence_support_ratio=0.80,
                admitted_pool_size=2,
            ),
            EvalPredictionInput(
                case_id="C-OOD-EMPTY-POS",
                retrieved_rev_ids=(),
                cited_rev_ids=(),
                decision="ABSTAIN",
                abstain_code="ABSTAIN_INSUFFICIENT_EVIDENCE",
                sentence_support_ratio=0.0,
                admitted_pool_size=6,
            ),
            EvalPredictionInput(
                case_id="C-ACL-EMPTY-POOL",
                retrieved_rev_ids=(),
                cited_rev_ids=(),
                decision="ABSTAIN",
                abstain_code="ACL_DENIED",
                sentence_support_ratio=0.0,
                admitted_pool_size=0,
                acl_denied=True,
            ),
        ]

        report = self.service.evaluate(cases, preds, top_k=2)
        self.assertEqual(report.status_code, "EVAL_OK")
        self.assertEqual(report.rankable_cases, 2)
        self.assertEqual(report.empty_positive_cases, 1)
        self.assertEqual(report.empty_acl_pool_cases, 1)
        self.assertAlmostEqual(report.recall_at_k, 1.0)
        self.assertAlmostEqual(report.mrr, 0.75)
        self.assertAlmostEqual(report.ood_abstain_accuracy, 1.0)
        self.assertAlmostEqual(report.acl_abstain_accuracy, 1.0)
        self.assertAlmostEqual(report.overall_abstain_accuracy, 1.0)

    def test_all_empty_positives_returns_zero_metrics_without_zero_division(self) -> None:
        cases = [
            EvalCaseInput(
                case_id="OOD-1",
                operator_id="OP-1",
                role_level="MAIN_110KV",
                query_utc="2026-06-15T00:00:00Z",
                utterance="无关噪声",
                relevant_rev_ids=(),
                expected_abstain=True,
                expected_abstain_code="ABSTAIN_INSUFFICIENT_EVIDENCE",
            )
        ]
        preds = [
            EvalPredictionInput(
                case_id="OOD-1",
                retrieved_rev_ids=(),
                cited_rev_ids=(),
                decision="ABSTAIN",
                abstain_code="ABSTAIN_INSUFFICIENT_EVIDENCE",
                sentence_support_ratio=0.0,
                admitted_pool_size=5,
            )
        ]
        report = self.service.evaluate(cases, preds, top_k=3)
        self.assertEqual(report.status_code, "EVAL_NO_RANKABLE_CASES")
        self.assertEqual(report.recall_at_k, 0.0)
        self.assertEqual(report.mrr, 0.0)
        self.assertEqual(report.ood_abstain_accuracy, 1.0)

    def test_all_acl_empty_pool_bucketed_without_inflating_recall(self) -> None:
        cases = [
            EvalCaseInput(
                case_id="ACL-1",
                operator_id="OP-TRN",
                role_level="TRAINEE_OBSERVER",
                query_utc="2026-06-15T00:00:00Z",
                utterance="1500V馈线合闸",
                relevant_rev_ids=("SOP-1500V-FDR-2026R1",),
                expected_abstain=True,
                expected_abstain_code="ACL_DENIED",
            )
        ]
        preds = [
            EvalPredictionInput(
                case_id="ACL-1",
                retrieved_rev_ids=(),
                cited_rev_ids=(),
                decision="ABSTAIN",
                abstain_code="ACL_DENIED",
                sentence_support_ratio=0.0,
                admitted_pool_size=0,
                acl_denied=True,
            )
        ]
        report = self.service.evaluate(cases, preds, top_k=3)
        self.assertEqual(report.status_code, "EVAL_NO_RANKABLE_CASES")
        self.assertEqual(report.empty_acl_pool_cases, 1)
        self.assertEqual(report.details[0].bucket, EvalBucket.EMPTY_ACL_POOL.value)
        self.assertEqual(report.acl_abstain_accuracy, 1.0)

    def test_empty_dataset_returns_explicit_empty_status(self) -> None:
        report = self.service.evaluate([], [], top_k=3)
        self.assertEqual(report.status_code, "EVAL_EMPTY_DATASET")
        self.assertEqual(report.total_cases, 0)

    def test_wrong_citation_reduces_citation_faithfulness(self) -> None:
        cases = [
            EvalCaseInput(
                case_id="C-1",
                operator_id="OP-1",
                role_level="AC_35KV",
                query_utc="2026-06-15T00:00:00Z",
                utterance="35kV母联",
                relevant_rev_ids=("SOP-35KV-BT-2026R2",),
            )
        ]
        preds = [
            EvalPredictionInput(
                case_id="C-1",
                retrieved_rev_ids=("SOP-35KV-BT-2026R2",),
                cited_rev_ids=("SOP-WRONG-REV",),
                decision="ANSWER",
                abstain_code=None,
                sentence_support_ratio=0.8,
                admitted_pool_size=3,
            )
        ]
        report = self.service.evaluate(cases, preds, top_k=1)
        self.assertAlmostEqual(report.citation_faithfulness, 0.4)

    def test_invalid_top_k_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.service.evaluate([], [], top_k=0)
