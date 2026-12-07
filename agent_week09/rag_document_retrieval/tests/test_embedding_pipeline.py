
import numpy as np
import pytest

from document_chunker import ChunkRecord
from embedding_pipeline import (
    embed_chunks,
    embed_query,
    save_corpus,
    load_corpus,
)


class FakeEncoder:
    """测试用确定性向量编码器。"""

    model_id = "fake-v1"

    def __init__(self):
        self.inputs = []

    def _vector(self, text):
        return np.array(
            [
                1,
                float("退款" in text),
                float("审批" in text),
            ],
            dtype=np.float32,
        )

    def encode_documents(self, texts, batch_size):
        self.inputs = texts
        return np.stack([
            self._vector(t) for t in texts
        ])

    def encode_query(self, text):
        return self._vector(text)


def chunks():
    return [
        ChunkRecord(
            "id1", "a.md", None,
            "退款", "退款需人工审批",
        ),
        ChunkRecord(
            "id2", "b.txt", None,
            None, "发票办理指南",
        ),
    ]


def test_document_embeddings_shape_and_normalized():
    encoder = FakeEncoder()

    corpus = embed_chunks(chunks(), encoder)

    assert corpus.vectors.shape == (2, 3)

    np.testing.assert_allclose(
        np.linalg.norm(corpus.vectors, axis=1),
        1,
    )

    assert encoder.inputs[0].startswith(
        "章节：退款\n"
    )

    assert corpus.chunks[0].source == "a.md"


def test_query_embedding_same_space():
    encoder = FakeEncoder()
    corpus = embed_chunks(chunks(), encoder)

    vector = embed_query(
        "退款怎么审批", encoder, corpus
    )

    assert vector.shape == (3,)

    np.testing.assert_allclose(
        np.linalg.norm(vector), 1
    )


def test_model_mismatch_rejected():
    encoder = FakeEncoder()
    corpus = embed_chunks(chunks(), encoder)

    encoder.model_id = "fake-v2"

    with pytest.raises(
        ValueError, match="模型不一致"
    ):
        embed_query("退款", encoder, corpus)


def test_reject_bad_chunk():
    with pytest.raises(
        ValueError, match="空 Chunk"
    ):
        embed_chunks([
            ChunkRecord(
                "a", "x", None, None, " "
            )
        ], FakeEncoder())


def test_reject_duplicate_ids():
    c = chunks()[0]

    with pytest.raises(
        ValueError, match="重复"
    ):
        embed_chunks([c, c], FakeEncoder())


def test_reject_empty_or_invalid_batch():
    with pytest.raises(ValueError):
        embed_chunks([], FakeEncoder())

    with pytest.raises(ValueError):
        embed_chunks(
            chunks(), FakeEncoder(), batch_size=0
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), 0.0],
)
def test_reject_invalid_vectors(value):
    class Bad(FakeEncoder):
        def encode_documents(self, texts, batch_size):
            return np.full(
                (len(texts), 3),
                value,
                dtype=np.float32,
            )

    with pytest.raises(
        ValueError, match="向量"
    ):
        embed_chunks(chunks(), Bad())


def test_reject_row_mismatch():
    class Bad(FakeEncoder):
        def encode_documents(self, texts, batch_size):
            return np.ones((1, 3))

    with pytest.raises(
        ValueError, match="数量或维度"
    ):
        embed_chunks(chunks(), Bad())


def test_reject_query_dimension_mismatch():
    class Bad(FakeEncoder):
        def encode_query(self, text):
            return np.ones(4)

    encoder = Bad()
    corpus = embed_chunks(chunks(), encoder)

    with pytest.raises(
        ValueError, match="维度不一致"
    ):
        embed_query("test", encoder, corpus)


def test_save_and_load(tmp_path):
    corpus = embed_chunks(
        chunks(), FakeEncoder()
    )

    save_corpus(corpus, tmp_path)

    loaded = load_corpus(tmp_path)

    np.testing.assert_array_equal(
        loaded.vectors, corpus.vectors
    )

    assert loaded.chunks == corpus.chunks
    assert loaded.model_id == "fake-v1"


def test_corrupt_metadata_rejected(tmp_path):
    corpus = embed_chunks(
        chunks(), FakeEncoder()
    )

    save_corpus(corpus, tmp_path)

    np.save(
        tmp_path / "vectors.npy",
        np.zeros((1, 3)),
    )

    with pytest.raises(
        ValueError, match="不匹配"
    ):
        load_corpus(tmp_path)
