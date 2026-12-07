
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import uuid

from dataclasses import dataclass
from pathlib import Path

from document_loader import import_directory
from document_chunker import chunk_documents

from embedding_pipeline import (
    EmbeddedCorpus,
    TextEncoder,
    embed_chunks,
    load_corpus,
    save_corpus,
)

from vector_retriever import SearchHit, retrieve


@dataclass(frozen=True)
class BuildResult:
    version: str
    records: int
    chunks: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def _active_version(index_dir: Path) -> str:
    """读取当前生效的索引版本。"""
    pointer = json.loads(
        (index_dir / "current.json").read_text(
            encoding="utf-8"
        )
    )

    version = pointer.get("version")

    if (
        not isinstance(version, str)
        or not re.fullmatch(r"[0-9a-f]{32}", version)
    ):
        raise ValueError("当前索引版本标识无效")

    return version


def load_active(
    index_dir: str | Path,
) -> tuple[str, EmbeddedCorpus]:
    """读取当前已发布的完整向量索引。"""
    root = Path(index_dir)

    version = _active_version(root)

    corpus = load_corpus(
        root / "versions" / version
    )

    return version, corpus


def _publish(index_dir: Path, version: str) -> None:
    """通过替换版本指针发布索引。"""

    fd, temp_path = tempfile.mkstemp(
        dir=index_dir,
        prefix=".current-",
        suffix=".json",
    )

    try:
        with os.fdopen(
            fd, "w", encoding="utf-8"
        ) as out:
            json.dump(
                {"version": version},
                out,
            )
            out.flush()
            os.fsync(out.fileno())

        os.replace(
            temp_path,
            index_dir / "current.json",
        )

    finally:
        Path(temp_path).unlink(
            missing_ok=True
        )


def build_index(
    docs_dir: str | Path,
    index_dir: str | Path,
    encoder: TextEncoder,
    *,
    strategy: str = "section",
    chunk_size: int = 80,
    chunk_overlap: int = 10,
    batch_size: int = 8,
    allow_partial: bool = False,
) -> BuildResult:
    """构建新索引；成功验证后才发布。"""

    # 1. 文档加载与清洗（Day 2）
    report = import_directory(docs_dir)

    if not report.records:
        raise ValueError("没有可用于建库的文档")

    # 默认拒绝发布不完整的知识库
    if (
        report.errors or report.warnings
    ) and not allow_partial:
        raise ValueError(
            f"文档导入不完整："
            f"{len(report.errors)} 个错误，"
            f"{len(report.warnings)} 个警告；"
            "请处理异常，或显式设置 "
            "allow_partial=True"
        )

    # 2. 文档切分（Day 3）
    chunks = chunk_documents(
        report.records,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise ValueError("切分结果为空")

    # 3. 文档 Embedding（Day 4）
    corpus = embed_chunks(
        chunks,
        encoder,
        batch_size=batch_size,
    )

    # 4. 为新索引创建独立版本
    root = Path(index_dir)
    versions = root / "versions"
    versions.mkdir(
        parents=True, exist_ok=True
    )

    version = uuid.uuid4().hex
    location = versions / version
    location.mkdir()

    try:
        # 5. 保存向量和来源信息
        save_corpus(corpus, location)

        # 6. 保存导入异常报告
        (location / "import_report.json").write_text(
            json.dumps(
                {
                    "errors": report.errors,
                    "warnings": report.warnings,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # 7. 发布前重新加载并验证
        restored = load_corpus(location)

        if (
            restored.model_id != encoder.model_id
            or len(restored.chunks) != len(chunks)
        ):
            raise ValueError("索引回读校验失败")

        # 8. 所有步骤成功后，切换当前版本
        _publish(root, version)

    except Exception:
        # 不修改当前生效的索引指针
        shutil.rmtree(
            location,
            ignore_errors=True,
        )
        raise

    return BuildResult(
        version=version,
        records=len(report.records),
        chunks=len(chunks),
        errors=tuple(report.errors),
        warnings=tuple(report.warnings),
    )


def query_index(
    index_dir: str | Path,
    question: str,
    encoder: TextEncoder,
    *,
    top_k: int = 3,
    min_score: float | None = None,
) -> tuple[str, list[SearchHit]]:
    """在线查询统一入口。"""

    # 1. 加载当前版本索引
    version, corpus = load_active(index_dir)

    # 2. 使用 Day 5 的检索模块
    hits = retrieve(
        question,
        encoder,
        corpus,
        top_k=top_k,
        min_score=min_score,
    )

    return version, hits
