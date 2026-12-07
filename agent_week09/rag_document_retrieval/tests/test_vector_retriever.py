
import numpy as np
import pytest

from embedding_pipeline import (
    EmbeddedCorpus,
    embed_chunks,
)
from document_chunker import ChunkRecord
from vector_retriever import retrieve, search_vectors


class FakeEncoder:
    model_id = "fake-embedding-v1"

    @staticmethod
    def vector(text):
        if "反向" in text:
            return [-1.0, 0.0, 0.0]
        if "混合" in text:
            return [0.6, 0.8, 0.0]
        if "退款" in text:
            return [1.0, 0.0, 0.0]
        if "发票" in text:
            return [0.0, 1.0, 0.0]
        if "配送" in text:
            return [0.0, 0.0, 1.0]
        if "空向量" in text:
            return [0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    def encode_documents(self, texts, batch_size):
        return np.asarray(
            [self.vector(t) for t in texts],
            dtype=np.float32,
        )

    def encode_query(self, text):
        return np.asarray(
            self.vector(text),
            dtype=np.float32,
        )


def corpus():
    chunks = [
        ChunkRecord(
            "c3", "rules.md", 3,
            "退款规则", "退款政策",
        ),
        ChunkRecord(
            "c1", "invoice.txt", None,
            None, "发票信息",
        ),
        ChunkRecord(
            "c2", "mix.md", None,
            None, "混合业务",
        ),
        ChunkRecord(
            "c4", "delivery.txt", None,
            None, "配送政策",
        ),
        ChunkRecord(
            "c5", "opposite.txt", None,
            None, "反向样本",
        ),
    ]
    return embed_chunks(chunks, FakeEncoder())


def test_ranking():
    hits = retrieve(
        "退款如何处理",
        FakeEncoder(),
        corpus(),
        top_k=5,
    )

    assert [h.chunk_id for h in hits] == [
        "c3", "c2", "c1", "c4", "c5"
    ]

    assert hits[0].score == pytest.approx(1)
    assert hits[1].score == pytest.approx(0.6)
    assert hits[-1].score == pytest.approx(-1)


def test_top_k():
    hits = retrieve(
        "退款", FakeEncoder(), corpus(),
        top_k=2,
    )
    assert len(hits) == 2


def test_top_k_over_corpus():
    hits = retrieve(
        "退款", FakeEncoder(), corpus(),
        top_k=100,
    )
    assert len(hits) == 5


def test_threshold():
    hits = retrieve(
        "退款", FakeEncoder(), corpus(),
        top_k=5, min_score=0.7,
    )
    assert [h.chunk_id for h in hits] == ["c3"]


def test_no_qualified_evidence():
    only_invoice = EmbeddedCorpus(
        (
            ChunkRecord(
                "i", "i", None, None, "发票"
            ),
        ),
        np.array([[0, 1, 0]], dtype=np.float32),
        "fake-embedding-v1",
    )

    hits = retrieve(
        "退款",
        FakeEncoder(),
        only_invoice,
        min_score=0.1,
    )
    assert hits == []


def test_metadata_retained():
    hit = retrieve(
        "退款", FakeEncoder(), corpus(),
        top_k=1,
    )[0]

    assert (
        hit.rank,
        hit.source,
        hit.page,
        hit.section,
        hit.text,
    ) == (
        1, "rules.md", 3,
        "退款规则", "退款政策",
    )


def test_tie_stability():
    chunks = (
        ChunkRecord(
            "z", "z", None, None, "foo"
        ),
        ChunkRecord(
            "a", "a", None, None, "bar"
        ),
    )
    c = EmbeddedCorpus(
        chunks,
        np.array(
            [[1, 0, 0], [1, 0, 0]],
            dtype=np.float32,
        ),
        "fake-embedding-v1",
    )

    hits = search_vectors(
        c, np.array([1, 0, 0])
    )
    assert [h.chunk_id for h in hits] == ["a", "z"]


@pytest.mark.parametrize(
    "top_k", [0, -1, 1.5, True]
)
def test_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        search_vectors(
            corpus(),
            np.array([1, 0, 0]),
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "min_score", [1.1, -1.1, float("nan")]
)
def test_invalid_min_score(min_score):
    with pytest.raises(ValueError, match="min_score"):
        search_vectors(
            corpus(),
            np.array([1, 0, 0]),
            min_score=min_score,
        )


def test_empty_question():
    with pytest.raises(
        ValueError, match="查询不能为空"
    ):
        retrieve("  ", FakeEncoder(), corpus())


def test_model_mismatch():
    encoder = FakeEncoder()
    encoder.model_id = "other"

    with pytest.raises(
        ValueError, match="模型不一致"
    ):
        retrieve("退款", encoder, corpus())


def test_query_dimension_mismatch():
    with pytest.raises(
        ValueError, match="维度不匹配"
    ):
        search_vectors(
            corpus(), np.array([1, 2])
        )


def test_nonfinite_vector():
    with pytest.raises(ValueError, match="NaN"):
        search_vectors(
            corpus(),
            np.array([float("nan"), 0, 0]),
        )


def test_zero_query():
    with pytest.raises(ValueError, match="无效"):
        search_vectors(
            corpus(), np.zeros(3)
        )


def test_bad_document_norm():
    c = corpus()
    malformed = EmbeddedCorpus(
        c.chunks,
        c.vectors * 2,
        c.model_id,
    )

    with pytest.raises(ValueError, match="L2"):
        search_vectors(
            malformed, np.array([1, 0, 0])
        )


def test_empty_corpus():
    empty = EmbeddedCorpus(
        (),
        np.zeros((0, 3), dtype=np.float32),
        "fake-embedding-v1",
    )

    assert search_vectors(
        empty, np.array([1, 0, 0])
    ) == []
