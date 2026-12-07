
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from document_chunker import ChunkRecord


class TextEncoder(Protocol):
    """统一向量化接口。"""

    model_id: str

    def encode_documents(
        self, texts: list[str], batch_size: int
    ) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """真实 Embedding 模型适配器。"""

    def __init__(
        self,
        model_id: str = (
            "sentence-transformers/"
            "paraphrase-multilingual-MiniLM-L12-v2"
        ),
        device: str = "cpu",
    ):
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.model = SentenceTransformer(
            model_id, device=device
        )

    def _check_lengths(self, texts: list[str]) -> None:
        """编码前检查真实 Token 长度，避免静默截断。"""
        limit = self.model.max_seq_length

        if limit is None:
            return

        for i, text in enumerate(texts):
            tokens = self.model.tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]

            if len(tokens) > limit:
                raise ValueError(
                    f"第 {i + 1} 条输入有 "
                    f"{len(tokens)} Tokens，"
                    f"超出模型上限 {limit}；请重新切分"
                )

    def encode_documents(
        self, texts: list[str], batch_size: int
    ) -> np.ndarray:
        self._check_lengths(texts)

        return self.model.encode_document(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

    def encode_query(self, text: str) -> np.ndarray:
        self._check_lengths([text])

        return self.model.encode_query(
            text,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )


@dataclass(frozen=True)
class EmbeddedCorpus:
    """文档向量集合。"""

    chunks: tuple[ChunkRecord, ...]
    vectors: np.ndarray
    model_id: str

    @property
    def dimension(self) -> int:
        return self.vectors.shape[1]


def _normalize(
    matrix: np.ndarray,
    rows: int,
) -> np.ndarray:
    """校验向量，并进行 L2 归一化。"""
    arr = np.asarray(matrix, dtype=np.float32)

    if (
        arr.ndim != 2
        or arr.shape[0] != rows
        or arr.shape[1] == 0
    ):
        raise ValueError("向量数量或维度不符合预期")

    if not np.isfinite(arr).all():
        raise ValueError("向量包含 NaN 或 Inf")

    norms = np.linalg.norm(
        arr, axis=1, keepdims=True
    )

    if (
        np.any(~np.isfinite(norms))
        or np.any(norms == 0)
    ):
        raise ValueError("存在零向量或不可用向量")

    return (arr / norms).astype(np.float32)


def embed_chunks(
    chunks: list[ChunkRecord],
    encoder: TextEncoder,
    *,
    batch_size: int = 16,
) -> EmbeddedCorpus:
    """将 Chunk 列表批量转换为文档向量。"""
    if not chunks:
        raise ValueError("没有可向量化的 Chunk")

    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    if not encoder.model_id.strip():
        raise ValueError("缺少模型标识")

    ids = [c.chunk_id for c in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Chunk ID 重复")

    if any(not c.text.strip() for c in chunks):
        raise ValueError("存在空 Chunk")

    # 章节信息可作为 Embedding 的输入上下文
    inputs = [
        f"章节：{c.section}\n{c.text}"
        if c.section else c.text
        for c in chunks
    ]

    raw = encoder.encode_documents(
        inputs, batch_size
    )

    vectors = _normalize(
        raw, len(chunks)
    )

    return EmbeddedCorpus(
        chunks=tuple(chunks),
        vectors=vectors,
        model_id=encoder.model_id,
    )


def embed_query(
    question: str,
    encoder: TextEncoder,
    corpus: EmbeddedCorpus,
) -> np.ndarray:
    """生成与已有文档索引兼容的查询向量。"""
    if not question.strip():
        raise ValueError("查询不能为空")

    if encoder.model_id != corpus.model_id:
        raise ValueError(
            "查询模型与文档模型不一致，禁止混用"
        )

    raw = np.asarray(
        encoder.encode_query(question),
        dtype=np.float32,
    )

    if raw.ndim == 1:
        raw = raw.reshape(1, -1)

    vector = _normalize(raw, 1)[0]

    if vector.shape[0] != corpus.dimension:
        raise ValueError(
            "查询向量与文档向量维度不一致"
        )

    return vector


def save_corpus(
    corpus: EmbeddedCorpus,
    directory: str | Path,
) -> None:
    """保存向量及其对应的文档元数据。"""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)

    np.save(
        folder / "vectors.npy",
        corpus.vectors,
        allow_pickle=False,
    )

    manifest = {
        "schema_version": 1,
        "model_id": corpus.model_id,
        "dimension": corpus.dimension,
        "normalized": True,
        "chunks": [
            asdict(c) for c in corpus.chunks
        ],
    }

    (folder / "manifest.json").write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_corpus(
    directory: str | Path,
) -> EmbeddedCorpus:
    """加载已有向量集合并检查基本完整性。"""
    folder = Path(directory)

    manifest = json.loads(
        (folder / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        manifest.get("schema_version") != 1
        or manifest.get("normalized") is not True
    ):
        raise ValueError(
            "不支持的索引格式或归一化配置"
        )

    vectors = np.load(
        folder / "vectors.npy",
        allow_pickle=False,
    )

    chunks = tuple(
        ChunkRecord(**c)
        for c in manifest["chunks"]
    )

    if (
        not chunks
        or not isinstance(
            manifest.get("model_id"), str
        )
        or not manifest["model_id"]
    ):
        raise ValueError("索引元数据缺失")

    if vectors.shape != (
        len(chunks), manifest["dimension"]
    ):
        raise ValueError(
            "索引向量和元数据数量或维度不匹配"
        )

    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError(
            "索引中存在重复 Chunk ID"
        )

    clean = _normalize(vectors, len(chunks))

    if not np.allclose(
        clean, vectors, atol=1e-5
    ):
        raise ValueError(
            "持久化向量未按约定归一化"
        )

    return EmbeddedCorpus(
        chunks=chunks,
        vectors=np.asarray(
            vectors, dtype=np.float32
        ),
        model_id=manifest["model_id"],
    )
