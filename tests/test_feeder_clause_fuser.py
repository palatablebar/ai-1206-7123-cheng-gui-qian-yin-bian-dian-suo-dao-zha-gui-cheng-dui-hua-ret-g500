"""Unit tests for feeder_clause_fuser."""

from __future__ import annotations

import unittest

from traction_power_rag.feeder_clause_fuser import (
    FeederClauseFuserService,
    FusionClauseDoc,
    FusionQuery,
)


def _sample_docs() -> list[FusionClauseDoc]:
    return [
        FusionClauseDoc(
            rev_id="SOP-35KV-BT-2026R2",
            clause_id="CL-35KV-BT",
            title="35kV母联开关400热备用转冷备用操作细则",
            voltage_level="AC_35KV",
            equipment_code="35kV母联开关400",
            content="先退出35kV备自投装置出口压板，确认400断路器分闸后拉开4001及4002隔离刀闸并验电合接地刀闸。",
        ),
        FusionClauseDoc(
            rev_id="SOP-1500V-FDR-2026R1",
            clause_id="CL-1500V-FDR",
            title="1500V直流馈线断路器211分闸验电与手车抽出规程",
            voltage_level="DC_1500V",
            equipment_code="1500V直流馈线断路器211",
            content="断开1500V直流馈线断路器211后将小车摇至试验位置，确认框架泄漏保护未动作并使用1500V验电器验电挂接地线。",
        ),
        FusionClauseDoc(
            rev_id="SOP-110KV-XFMR-2026R1",
            clause_id="CL-110KV-XFMR",
            title="110kV主变压器1号停电倒闸与中性点接地操作规程",
            voltage_level="MAIN_110KV",
            equipment_code="110kV主变1号",
            content="停电前先合上110kV中性点接地刀闸，断开35kV进线断路器后再断开110kV高压侧101断路器。",
        ),
    ]


class TestFeederClauseFuser(unittest.TestCase):
    def setUp(self) -> None:
        self.service = FeederClauseFuserService()
        self.docs = _sample_docs()

    def test_scaling_bm25_or_semantic_constant_does_not_alter_rrf_ranking(self) -> None:
        base_q = FusionQuery(query_id="Q-BASE", query_text="35kV母联开关400退出备自投压板拉开隔离刀闸")
        scaled_bm25_q = FusionQuery(
            query_id="Q-SCALE-BM25",
            query_text=base_q.query_text,
            bm25_scale=250.0,
            semantic_scale=1.0,
        )
        scaled_sem_q = FusionQuery(
            query_id="Q-SCALE-SEM",
            query_text=base_q.query_text,
            bm25_scale=1.0,
            semantic_scale=80.0,
        )

        r_base = self.service.fuse_single(base_q, self.docs)
        r_b = self.service.fuse_single(scaled_bm25_q, self.docs)
        r_s = self.service.fuse_single(scaled_sem_q, self.docs)

        self.assertEqual([c.rev_id for c in r_base.candidates], [c.rev_id for c in r_b.candidates])
        self.assertEqual([c.rev_id for c in r_base.candidates], [c.rev_id for c in r_s.candidates])
        for c0, c1, c2 in zip(r_base.candidates, r_b.candidates, r_s.candidates):
            self.assertAlmostEqual(c0.rrf_score, c1.rrf_score, places=12)
            self.assertAlmostEqual(c0.rrf_score, c2.rrf_score, places=12)
        self.assertEqual(r_base.candidates[0].rev_id, "SOP-35KV-BT-2026R2")

    def test_batch_invariance_between_single_and_mixed_length_padded_batch(self) -> None:
        short_tokens = ("1500v", "直流", "馈线", "211", "试验位置", "验电")
        padded_short_tokens = short_tokens + ("<PAD>",) * 14
        short_mask = (True,) * len(short_tokens) + (False,) * 14

        long_tokens = (
            "110kv", "主变", "1号", "停电", "中性点", "接地刀闸", "101", "断路器",
            "35kv", "进线", "负荷", "转移", "差动", "保护", "压板", "油温", "检查", "记录", "核对", "操作",
        )
        unrelated_tokens = ("35kv", "母联", "400", "备自投", "<PAD>", "<PAD>")
        unrelated_mask = (True, True, True, True, False, False)

        single_q = FusionQuery(query_id="Q-SINGLE", query_text="1500v", tokens=short_tokens)
        single_rep = self.service.fuse_single(single_q, self.docs)

        batch_queries = [
            FusionQuery(query_id="Q-LONG", query_text="110kv", tokens=long_tokens),
            FusionQuery(
                query_id="Q-PADDED-SHORT",
                query_text="1500v",
                tokens=padded_short_tokens,
                valid_mask=short_mask,
            ),
            FusionQuery(
                query_id="Q-OTHER",
                query_text="35kv",
                tokens=unrelated_tokens,
                valid_mask=unrelated_mask,
            ),
        ]
        batch_rep = self.service.fuse_batch(batch_queries, self.docs)
        paired = batch_rep.reports[1]

        self.assertEqual(
            [c.rev_id for c in single_rep.candidates],
            [c.rev_id for c in paired.candidates],
        )
        for c_single, c_batch in zip(single_rep.candidates, paired.candidates):
            self.assertLess(abs(c_single.rrf_score - c_batch.rrf_score), 1e-6)
            self.assertLess(abs(c_single.combined_logit - c_batch.combined_logit), 1e-6)
            self.assertLess(abs(c_single.bm25_score - c_batch.bm25_score), 1e-6)
            self.assertLess(abs(c_single.semantic_score - c_batch.semantic_score), 1e-6)

    def test_empty_corpus_returns_explicit_empty_status(self) -> None:
        rep = self.service.fuse_single(FusionQuery(query_id="Q-EMPTY", query_text="35kV母联"), [])
        self.assertEqual(rep.status_code, "EMPTY_CORPUS")
        self.assertEqual(rep.candidates, ())

    def test_all_padded_tokens_returns_empty_query_tokens_status(self) -> None:
        q = FusionQuery(
            query_id="Q-ALL-PAD",
            query_text="pad",
            tokens=("<PAD>", "<PAD>", "<PAD>"),
            valid_mask=(False, False, False),
        )
        rep = self.service.fuse_single(q, self.docs)
        self.assertEqual(rep.status_code, "EMPTY_QUERY_TOKENS")
        self.assertEqual(rep.effective_token_count, 0)

    def test_top_k_limits_returned_candidates_deterministically(self) -> None:
        q = FusionQuery(query_id="Q-TOPK", query_text="110kV主变1号中性点接地刀闸")
        rep = self.service.fuse_single(q, self.docs, top_k=2)
        self.assertEqual(len(rep.candidates), 2)
        self.assertEqual(rep.candidates[0].rev_id, "SOP-110KV-XFMR-2026R1")

    def test_non_positive_scale_or_mismatched_mask_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.service.fuse_single(
                FusionQuery(query_id="Q-NEG", query_text="35kV", bm25_scale=0.0),
                self.docs,
            )
        with self.assertRaises(ValueError):
            self.service.fuse_single(
                FusionQuery(query_id="Q-MASK", query_text="35kV", tokens=("a", "b"), valid_mask=(True,)),
                self.docs,
            )
