
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from embedding_pipeline import (
    EmbeddedCorpus,
    TextEncoder,
    embed_query,
)


@dataclass(frozen=True)
class SearchHit:
    """单条检索结果。"""

    rank: int
    chunk_id: str
    source: str
    page: int | None
    section: str | None
    text: str
    score: float


def search_vectors(
    corpus: EmbeddedCorpus,
    query_vector: np.ndarray,
    *,
    top_k: int = 3,
    min_score: float | None = None,
) -> list[SearchHit]:
    """基于已归一化向量执行精确余弦检索。"""

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k 必须是正整数")

    if (
        min_score is not None
        and not (-1.0 <= min_score <= 1.0)
    ):
        raise ValueError(
            "min_score 必须位于 [-1, 1]"
        )

    vectors = np.asarray(
        corpus.vectors, dtype=np.float32
    )
    query = np.asarray(
        query_vector, dtype=np.float32
    )

    # 1. 验证形状与文档记录数量
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(corpus.chunks)
        or vectors.shape[1] == 0
        or query.ndim != 1
        or query.shape[0] != vectors.shape[1]
    ):
        raise ValueError(
            "查询与文档向量维度不匹配"
        )

    # 2. 检查数值是否有效
    if (
        not np.isfinite(vectors).all()
        or not np.isfinite(query).all()
    ):
        raise ValueError(
            "向量包含 NaN 或 Inf"
        )

    doc_norms = np.linalg.norm(
        vectors, axis=1
    )
    query_norm = float(np.linalg.norm(query))

    if (
        query_norm == 0
        or not np.isfinite(query_norm)
        or np.any(doc_norms == 0)
        or not np.isfinite(doc_norms).all()
        or not np.allclose(
            doc_norms, 1.0, atol=1e-4
        )
    ):
        raise ValueError(
            "文档向量无效或未完成 L2 归一化"
        )

    # 3. 查询向量归一化
    query = query / query_norm

    # 4. 计算全部候选的余弦相似度
    scores = np.clip(
        vectors @ query,
        -1.0,
        1.0,
    )

    # 5. 排序；同分时按照 chunk_id 排序
    ranked_indices = sorted(
        range(len(corpus.chunks)),
        key=lambda i: (
            -float(scores[i]),
            corpus.chunks[i].chunk_id,
        ),
    )

    # 6. 过滤阈值，返回最多 top_k 个结果
    hits: list[SearchHit] = []

    for index in ranked_indices:
        score = float(scores[index])

        if (
            min_score is not None
            and score < min_score
        ):
            continue

        chunk = corpus.chunks[index]

        hits.append(
            SearchHit(
                rank=len(hits) + 1,
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                page=chunk.page,
                section=chunk.section,
                text=chunk.text,
                score=score,
            )
        )

        if len(hits) >= top_k:
            break

    return hits


def retrieve(
    question: str,
    encoder: TextEncoder,
    corpus: EmbeddedCorpus,
    *,
    top_k: int = 3,
    min_score: float | None = None,
) -> list[SearchHit]:
    """在线检索统一入口。"""

    if not question.strip():
        raise ValueError("查询不能为空")

    # Day 4：生成兼容的查询向量
    query_vector = embed_query(
        question,
        encoder,
        corpus,
    )

    # Day 5：计算相似度并返回结果
    return search_vectors(
        corpus,
        query_vector,
        top_k=top_k,
        min_score=min_score,
    )
