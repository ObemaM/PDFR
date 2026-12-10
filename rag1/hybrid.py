"""Гибридный поиск: объединение кандидатов BM25 и dense с одним локальным реранкером."""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable, Sequence
from functools import partial

from rag1.lmstudio import DEFAULT_EMBEDDING_MODEL
from rag1.pipeline import Hit, Retriever, demote_hits, search
from rag1.reranker import DEFAULT_RERANK_MODEL, LocalCrossEncoder, Reranker

DEFAULT_HYBRID_CANDIDATES = 10


def merge_candidates(*hit_lists: Sequence[Hit]) -> list[Hit]:
    """Объедини списки кандидатов по chunk_id без RRF и без бонуса за дублирование."""
    by_id: dict[int, Hit] = {}
    for hits in hit_lists:
        for hit in hits:
            by_id.setdefault(hit.chunk_id, hit)
    return [by_id[chunk_id] for chunk_id in sorted(by_id)]


def fuse_rrf(*hit_lists: Sequence[Hit], k: int = 60) -> list[Hit]:
    """Объедини ранжированные списки через Reciprocal Rank Fusion (без нейросети-реранкера)."""
    by_id: dict[int, Hit] = {}
    scores: dict[int, float] = {}
    for hits in hit_lists:
        for rank, hit in enumerate(hits, start=1):
            by_id.setdefault(hit.chunk_id, hit)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)

    fused = [
        Hit(hit.chunk_id, hit.source_path, hit.page_number, hit.text, scores[hit.chunk_id])
        for hit in by_id.values()
    ]
    fused.sort(key=lambda hit: (-hit.score, hit.chunk_id))
    return fused


def search_hybrid(
    connection: sqlite3.Connection,
    question: str,
    *,
    limit: int = 5,
    candidate_limit: int = DEFAULT_HYBRID_CANDIDATES,
    model: str = DEFAULT_EMBEDDING_MODEL,
    rerank: Reranker | None = None,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    use_reranker: bool = True,
    lexical_retrieve: Retriever = search,
    dense_retrieve: Retriever | None = None,
    on_stage: Callable[[str, dict], None] | None = None,
    demote_phrases: Sequence[str] | None = None,
    demote_penalty: float | None = None,
) -> list[Hit]:
    """Найди кандидатов через BM25 и dense, объедини через RRF или локальный реранкер."""
    if not question.strip() or limit < 1:
        return []

    per_source_limit = max(1, candidate_limit, limit)
    if dense_retrieve is None:
        from rag1.vectors import search_dense

        dense_retrieve = partial(search_dense, model=model)

    if on_stage is not None:
        on_stage('bm25', {'status': 'running'})
    t_bm25 = time.perf_counter()
    lexical_hits = lexical_retrieve(connection, question, limit=per_source_limit)
    bm25_ms = round((time.perf_counter() - t_bm25) * 1000, 1)
    if on_stage is not None:
        on_stage('bm25', {'status': 'done', 'duration_ms': bm25_ms, 'count': len(lexical_hits)})

    if on_stage is not None:
        on_stage('dense', {'status': 'running'})
    t_dense = time.perf_counter()
    dense_hits = dense_retrieve(connection, question, limit=per_source_limit)
    dense_ms = round((time.perf_counter() - t_dense) * 1000, 1)
    if on_stage is not None:
        on_stage('dense', {'status': 'done', 'duration_ms': dense_ms, 'count': len(dense_hits)})

    if rerank is None and not use_reranker:
        ranked = fuse_rrf(lexical_hits, dense_hits)
        if not ranked:
            return []
        ranked = demote_hits(
            ranked,
            demote_phrases,
            penalty=demote_penalty,
            higher_is_better=True,
        )
        return ranked[:limit]

    pool = merge_candidates(lexical_hits, dense_hits)
    if not pool:
        return []

    scorer = rerank if rerank is not None else LocalCrossEncoder(model_name=rerank_model)
    if on_stage is not None:
        on_stage('rerank', {'status': 'running', 'pool': len(pool)})
    t_rerank = time.perf_counter()
    scores = [float(score) for score in scorer(question, [hit.text for hit in pool])]
    rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 1)
    if len(scores) != len(pool) or not all(math.isfinite(score) for score in scores):
        raise RuntimeError('Реранкер вернул некорректное число или значение оценок.')

    ranked = [
        Hit(hit.chunk_id, hit.source_path, hit.page_number, hit.text, score)
        for hit, score in zip(pool, scores)
    ]
    ranked.sort(key=lambda hit: (-hit.score, hit.chunk_id))
    ranked = demote_hits(
        ranked,
        demote_phrases,
        penalty=demote_penalty,
        higher_is_better=True,
    )
    result = ranked[:limit]
    if on_stage is not None:
        on_stage('rerank', {
            'status': 'done',
            'duration_ms': rerank_ms,
            'pool': len(pool),
            'count': len(result),
        })
    return result
