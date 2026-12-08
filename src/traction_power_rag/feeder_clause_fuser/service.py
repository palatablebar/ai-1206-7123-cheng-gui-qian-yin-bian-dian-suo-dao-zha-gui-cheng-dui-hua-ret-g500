"""BM25 + domain semantic cosine RRF fuser with strict per-sample batch invariance."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Sequence

from traction_power_rag.feeder_clause_fuser.contracts import (
    FusedClauseCandidate,
    FusionBatchReport,
    FusionClauseDoc,
    FusionConfig,
    FusionQuery,
    FusionSearchReport,
)


PAD_TOKEN = "<PAD>"
SPLIT_RE = re.compile(r"[A-Za-z0-9_.]+|[\u4e00-\u9fff]+")

CONCEPT_ANCHORS: tuple[tuple[str, ...], ...] = (
    ("1500v", "直流", "dc"),
    ("35kv", "交流", "环网"),
    ("110kv", "主变", "主变压器"),
    ("400v", "站用", "交直流屏", "见习"),
    ("母联", "分段", "400", "备自投"),
    ("馈线", "断路器", "211", "101", "手车", "小车"),
    ("隔离", "刀闸", "4001", "4002", "三工位"),
    ("接地", "地线", "接地刀闸", "验电"),
    ("gis", "sf6", "五防", "闭锁", "联锁"),
    ("负极柜", "ovpd", "钢轨", "单向导通"),
    ("中性点", "差动", "油温", "压板"),
    ("scada", "试验位置", "框架泄漏", "越区"),
)


def extract_clause_tokens(text: str) -> tuple[str, ...]:
    """Tokenize mixed Chinese/English/voltage SOP text deterministically."""
    tokens: list[str] = []
    for seg in SPLIT_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
            m = re.match(r"^(\d+(?:\.\d+)?)(kv|v)$", seg)
            if m:
                tokens.append(m.group(1))
                tokens.append(m.group(2))
        else:
            tokens.append(seg)
            if len(seg) >= 2:
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
            if len(seg) >= 3:
                for i in range(len(seg) - 2):
                    tokens.append(seg[i : i + 3])
    return tuple(tokens)


def filter_valid_tokens(query: FusionQuery) -> tuple[str, ...]:
    """Strip <PAD> and masked positions strictly per sample."""
    if not query.tokens:
        return extract_clause_tokens(query.query_text)
    if query.valid_mask is not None:
        if len(query.valid_mask) != len(query.tokens):
            raise ValueError("valid_mask length must match tokens length")
        kept = [
            tok.lower()
            for tok, keep in zip(query.tokens, query.valid_mask)
            if keep and tok and tok != PAD_TOKEN
        ]
    else:
        kept = [tok.lower() for tok in query.tokens if tok and tok != PAD_TOKEN]
    return tuple(kept)


def build_semantic_vector(tokens: Sequence[str], dim: int) -> list[float]:
    """Project domain concepts and hashed tokens into an L2-normalized dense vector."""
    if dim < len(CONCEPT_ANCHORS) + 8:
        raise ValueError(f"embedding_dim must be >= {len(CONCEPT_ANCHORS) + 8}")
    vec = [0.0] * dim
    joined = " ".join(tokens)
    for idx, keywords in enumerate(CONCEPT_ANCHORS):
        hits = sum(1 for kw in keywords if kw in joined)
        if hits > 0:
            vec[idx] += 1.5 * math.sqrt(float(hits))

    hash_offset = len(CONCEPT_ANCHORS)
    hash_width = dim - hash_offset
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % hash_width
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.0 if len(tok) >= 2 else 0.5
        vec[hash_offset + bucket] += sign * weight

    norm_sq = sum(v * v for v in vec)
    if norm_sq <= 1e-12:
        return vec
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact inner product over L2-normalized feature vectors."""
    return sum(a * b for a, b in zip(vec_a, vec_b))


class FeederClauseFuserService:
    """Executes sparse BM25 + semantic cosine retrieval fused via Reciprocal Rank Fusion."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.config = config or FusionConfig()

    def fuse_single(
        self,
        query: FusionQuery,
        docs: Sequence[FusionClauseDoc],
        top_k: int | None = None,
    ) -> FusionSearchReport:
        """Rank admitted SOP clauses for a single query using two-stream RRF."""
        if not docs:
            return FusionSearchReport(
                query_id=query.query_id,
                candidates=(),
                corpus_size=0,
                effective_token_count=len(filter_valid_tokens(query)),
                status_code="EMPTY_CORPUS",
            )
        if query.bm25_scale <= 0.0 or query.semantic_scale <= 0.0:
            raise ValueError("bm25_scale and semantic_scale must be strictly positive")

        q_tokens = filter_valid_tokens(query)
        if not q_tokens:
            return FusionSearchReport(
                query_id=query.query_id,
                candidates=(),
                corpus_size=len(docs),
                effective_token_count=0,
                status_code="EMPTY_QUERY_TOKENS",
            )

        doc_tokens_list = [
            extract_clause_tokens(f"{doc.title} {doc.equipment_code} {doc.content}")
            for doc in docs
        ]
        n_docs = len(docs)
        avg_dl = sum(len(toks) for toks in doc_tokens_list) / max(1, n_docs)

        df_counts: Counter[str] = Counter()
        tf_counters: list[Counter[str]] = []
        for toks in doc_tokens_list:
            counts = Counter(toks)
            tf_counters.append(counts)
            for term in counts:
                df_counts[term] += 1

        q_tf = Counter(q_tokens)
        q_vec = build_semantic_vector(q_tokens, self.config.embedding_dim)

        bm25_raw: list[float] = []
        sem_raw: list[float] = []
        k1 = self.config.bm25_k1
        b = self.config.bm25_b

        for doc_idx, toks in enumerate(doc_tokens_list):
            dl = len(toks)
            tf_map = tf_counters[doc_idx]
            bm25_val = 0.0
            for term, q_cnt in q_tf.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = df_counts[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / max(1e-9, avg_dl)))
                bm25_val += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom)) * math.sqrt(float(q_cnt))
            bm25_raw.append(bm25_val * query.bm25_scale)

            d_vec = build_semantic_vector(toks, self.config.embedding_dim)
            sem_val = cosine_similarity(q_vec, d_vec) * query.semantic_scale
            sem_raw.append(sem_val)

        bm25_order = sorted(range(n_docs), key=lambda idx: (-round(bm25_raw[idx], 12), docs[idx].rev_id))
        sem_order = sorted(range(n_docs), key=lambda idx: (-round(sem_raw[idx], 12), docs[idx].rev_id))

        bm25_ranks = [0] * n_docs
        sem_ranks = [0] * n_docs
        for rank_idx, doc_idx in enumerate(bm25_order, start=1):
            bm25_ranks[doc_idx] = rank_idx
        for rank_idx, doc_idx in enumerate(sem_order, start=1):
            sem_ranks[doc_idx] = rank_idx

        rrf_k = self.config.rrf_k
        w_b = self.config.bm25_weight
        w_s = self.config.semantic_weight

        candidates: list[FusedClauseCandidate] = []
        for idx, doc in enumerate(docs):
            r_b = bm25_ranks[idx]
            r_s = sem_ranks[idx]
            rrf_val = (w_b / (rrf_k + r_b)) + (w_s / (rrf_k + r_s))
            unscaled_bm25 = bm25_raw[idx] / query.bm25_scale
            unscaled_sem = sem_raw[idx] / query.semantic_scale
            # Evidence logit combines calibrated lexical match and semantic alignment with RRF tie support
            combined_logit = 12.0 * rrf_val + 0.70 * math.log1p(unscaled_bm25) + 1.5 * max(0.0, unscaled_sem)
            candidates.append(
                FusedClauseCandidate(
                    rev_id=doc.rev_id,
                    clause_id=doc.clause_id,
                    title=doc.title,
                    voltage_level=doc.voltage_level,
                    content=doc.content,
                    bm25_score=bm25_raw[idx],
                    semantic_score=sem_raw[idx],
                    bm25_rank=r_b,
                    semantic_rank=r_s,
                    rrf_score=rrf_val,
                    combined_logit=combined_logit,
                )
            )

        candidates.sort(key=lambda c: (-round(c.rrf_score, 12), -round(c.combined_logit, 12), c.rev_id))
        if top_k is not None and top_k > 0:
            candidates = candidates[:top_k]

        return FusionSearchReport(
            query_id=query.query_id,
            candidates=tuple(candidates),
            corpus_size=n_docs,
            effective_token_count=len(q_tokens),
            status_code="FUSION_OK",
        )

    def fuse_batch(
        self,
        queries: Sequence[FusionQuery],
        docs: Sequence[FusionClauseDoc],
        top_k: int | None = None,
    ) -> FusionBatchReport:
        """Score mixed-length padded queries strictly independently for Batch Invariance."""
        results = [self.fuse_single(q, docs, top_k=top_k) for q in queries]
        return FusionBatchReport(reports=tuple(results))
