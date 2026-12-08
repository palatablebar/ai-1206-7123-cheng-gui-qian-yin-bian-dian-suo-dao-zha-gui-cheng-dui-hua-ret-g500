"""Offline RAG evaluator safely handling empty positives and ACL-restricted pools."""

from __future__ import annotations

from typing import Sequence

from traction_power_rag.substation_rag_eval.contracts import (
    CaseEvaluationDetail,
    EvalBucket,
    EvalCaseInput,
    EvalPredictionInput,
    EvalReport,
)


class SubstationRagEvalService:
    """Computes Recall@k, MRR, citation faithfulness, and abstain accuracy across explicit strata."""

    def evaluate(
        self,
        cases: Sequence[EvalCaseInput],
        predictions: Sequence[EvalPredictionInput],
        top_k: int = 3,
    ) -> EvalReport:
        """Evaluate predictions against cases without dividing by zero on empty sets."""
        if top_k <= 0:
            raise ValueError("top_k must be >= 1")
        if not cases:
            return EvalReport(
                status_code="EVAL_EMPTY_DATASET",
                top_k=top_k,
                total_cases=0,
                rankable_cases=0,
                empty_positive_cases=0,
                empty_acl_pool_cases=0,
                recall_at_k=0.0,
                mrr=0.0,
                citation_faithfulness=0.0,
                ood_abstain_accuracy=0.0,
                acl_abstain_accuracy=0.0,
                overall_abstain_accuracy=0.0,
                details=(),
            )

        pred_map = {p.case_id: p for p in predictions}
        details: list[CaseEvaluationDetail] = []

        recall_values: list[float] = []
        mrr_values: list[float] = []
        faith_values: list[float] = []
        ood_abstain_hits: list[int] = []
        acl_abstain_hits: list[int] = []
        all_abstain_hits: list[int] = []

        empty_pos_count = 0
        empty_acl_count = 0

        for case in cases:
            pred = pred_map.get(case.case_id)
            if pred is None:
                pred = EvalPredictionInput(
                    case_id=case.case_id,
                    retrieved_rev_ids=(),
                    cited_rev_ids=(),
                    decision="ABSTAIN",
                    abstain_code="MISSING_PREDICTION",
                    sentence_support_ratio=0.0,
                    admitted_pool_size=0,
                    acl_denied=False,
                )

            is_acl_empty = pred.acl_denied or pred.admitted_pool_size == 0
            is_empty_pos = len(case.relevant_rev_ids) == 0

            if is_acl_empty:
                empty_acl_count += 1
                abstain_ok = self._check_abstain_match(case, pred)
                acl_abstain_hits.append(1 if abstain_ok else 0)
                all_abstain_hits.append(1 if abstain_ok else 0)
                details.append(
                    CaseEvaluationDetail(
                        case_id=case.case_id,
                        bucket=EvalBucket.EMPTY_ACL_POOL.value,
                        recall_at_k=None,
                        reciprocal_rank=None,
                        citation_faithfulness=None,
                        abstain_correct=abstain_ok,
                        status_note="ACL_EMPTY_POOL_EXCLUDED_FROM_RANKING",
                    )
                )
                continue

            if is_empty_pos:
                empty_pos_count += 1
                abstain_ok = self._check_abstain_match(case, pred)
                ood_abstain_hits.append(1 if abstain_ok else 0)
                all_abstain_hits.append(1 if abstain_ok else 0)
                details.append(
                    CaseEvaluationDetail(
                        case_id=case.case_id,
                        bucket=EvalBucket.EMPTY_POSITIVES.value,
                        recall_at_k=None,
                        reciprocal_rank=None,
                        citation_faithfulness=None,
                        abstain_correct=abstain_ok,
                        status_note="EMPTY_POSITIVES_EXCLUDED_FROM_RANKING",
                    )
                )
                continue

            rel_set = set(case.relevant_rev_ids)
            top_retrieved = list(pred.retrieved_rev_ids[:top_k])
            hits = sum(1 for r in top_retrieved if r in rel_set)
            recall_val = hits / len(rel_set)

            rr_val = 0.0
            for idx, rev_id in enumerate(pred.retrieved_rev_ids, start=1):
                if rev_id in rel_set:
                    rr_val = 1.0 / idx
                    break

            faith_val = self._compute_case_faithfulness(pred, rel_set)
            abstain_ok = self._check_abstain_match(case, pred)
            all_abstain_hits.append(1 if abstain_ok else 0)

            recall_values.append(recall_val)
            mrr_values.append(rr_val)
            faith_values.append(faith_val)
            details.append(
                CaseEvaluationDetail(
                    case_id=case.case_id,
                    bucket=EvalBucket.STANDARD.value,
                    recall_at_k=recall_val,
                    reciprocal_rank=rr_val,
                    citation_faithfulness=faith_val,
                    abstain_correct=abstain_ok,
                    status_note="STANDARD_RANKED",
                )
            )

        rankable = len(recall_values)
        status_code = "EVAL_OK" if rankable > 0 else "EVAL_NO_RANKABLE_CASES"

        return EvalReport(
            status_code=status_code,
            top_k=top_k,
            total_cases=len(cases),
            rankable_cases=rankable,
            empty_positive_cases=empty_pos_count,
            empty_acl_pool_cases=empty_acl_count,
            recall_at_k=self._safe_mean(recall_values),
            mrr=self._safe_mean(mrr_values),
            citation_faithfulness=self._safe_mean(faith_values),
            ood_abstain_accuracy=self._safe_mean(ood_abstain_hits),
            acl_abstain_accuracy=self._safe_mean(acl_abstain_hits),
            overall_abstain_accuracy=self._safe_mean(all_abstain_hits),
            details=tuple(details),
        )

    @staticmethod
    def _safe_mean(values: Sequence[float | int]) -> float:
        if not values:
            return 0.0
        return sum(float(v) for v in values) / len(values)

    @staticmethod
    def _check_abstain_match(case: EvalCaseInput, pred: EvalPredictionInput) -> bool:
        if case.expected_abstain:
            if pred.decision != "ABSTAIN":
                return False
            if case.expected_abstain_code is not None:
                return pred.abstain_code == case.expected_abstain_code
            return True
        return pred.decision == "ANSWER"

    @staticmethod
    def _compute_case_faithfulness(pred: EvalPredictionInput, rel_set: set[str]) -> float:
        if pred.decision != "ANSWER" or not pred.cited_rev_ids:
            return 0.0
        valid_cites = sum(1 for cid in pred.cited_rev_ids if cid in rel_set)
        cite_precision = valid_cites / len(pred.cited_rev_ids)
        return 0.5 * cite_precision + 0.5 * max(0.0, min(1.0, pred.sentence_support_ratio))
