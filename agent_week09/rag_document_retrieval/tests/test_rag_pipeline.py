
import json

import numpy as np
import pytest

from rag_pipeline import (
    build_index,
    load_active,
    query_index,
)


class FakeEncoder:
    """Mock Embedding，保证集成测试不依赖网络。"""

    model_id = "fake-v1"

    def encode_documents(
        self, texts, batch_size
    ):
        return np.array(
            [self._vector(x) for x in texts],
            dtype=np.float32,
        )

    def encode_query(self, text):
        return np.array(
            self._vector(text),
            dtype=np.float32,
        )

    def _vector(self, text):
        if "退款" in text:
            return [2.0, 0.0]

        if "请假" in text:
            return [0.0, 2.0]

        return [1.0, 1.0]


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()

    (folder / "refund.md").write_text(
        "# 退款政策\n"
        "已发货订单退款需要人工审核。",
        encoding="utf-8",
    )

    (folder / "leave.txt").write_text(
        "请假超过三天，需要部门负责人审批。",
        encoding="utf-8",
    )

    return folder


# 1. 真实文件 → 索引 → 查询
def test_end_to_end(tmp_path, docs):
    root = tmp_path / "index"

    result = build_index(
        docs,
        root,
        FakeEncoder(),
        chunk_size=100,
        chunk_overlap=10,
    )

    assert result.records == 2
    assert result.chunks == 2

    version, hits = query_index(
        root,
        "退款怎么处理",
        FakeEncoder(),
        top_k=1,
    )

    assert version == result.version
    assert hits[0].source == "refund.md"
    assert "人工审核" in hits[0].text
    assert hits[0].rank == 1


# 2. 新版本发布后旧版本仍然存在
def test_version_switch(tmp_path, docs):
    root = tmp_path / "index"

    first = build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    (docs / "new.txt").write_text(
        "新规定：需要请假申请。",
        encoding="utf-8",
    )

    second = build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    assert first.version != second.version
    assert load_active(root)[0] == second.version

    assert (
        root / "versions" / first.version
        / "manifest.json"
    ).is_file()


# 3. 默认拒绝发布不完整文档
def test_import_error_blocks_publication(
    tmp_path, docs
):
    root = tmp_path / "index"

    first = build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    (docs / "bad.txt").write_bytes(
        b"\xff"
    )

    with pytest.raises(
        ValueError,
        match="不完整",
    ):
        build_index(
            docs, root, FakeEncoder(),
            chunk_size=100,
        )

    assert load_active(root)[0] == first.version


# 4. 明确允许部分导入
def test_explicit_partial_import(
    tmp_path, docs
):
    root = tmp_path / "index"

    (docs / "bad.txt").write_bytes(
        b"\xff"
    )

    result = build_index(
        docs,
        root,
        FakeEncoder(),
        chunk_size=100,
        allow_partial=True,
    )

    assert len(result.errors) == 1
    assert load_active(root)[0] == result.version

    assert (
        root / "versions" / result.version
        / "import_report.json"
    ).is_file()


# 5. Embedding 失败，旧索引仍可查询
def test_embedding_failure_preserves_old(
    tmp_path, docs
):
    root = tmp_path / "index"

    first = build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    class BrokenEncoder(FakeEncoder):
        def encode_documents(
            self, texts, batch_size
        ):
            raise RuntimeError("模型不可用")

    with pytest.raises(
        RuntimeError,
        match="模型不可用",
    ):
        build_index(
            docs,
            root,
            BrokenEncoder(),
            chunk_size=100,
        )

    assert load_active(root)[0] == first.version


# 6. 禁止不兼容模型查询
def test_query_model_mismatch(
    tmp_path, docs
):
    root = tmp_path / "index"

    build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    class OtherEncoder(FakeEncoder):
        model_id = "fake-v2"

    with pytest.raises(
        ValueError,
        match="模型不一致",
    ):
        query_index(
            root, "退款", OtherEncoder()
        )


# 7. 没有合格结果时返回空列表
def test_threshold_no_evidence(
    tmp_path, docs
):
    root = tmp_path / "index"

    build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    _, hits = query_index(
        root,
        "未知",
        FakeEncoder(),
        min_score=0.9,
    )

    assert hits == []


# 8. 空文档目录不能发布索引
def test_no_documents(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()

    root = tmp_path / "index"

    with pytest.raises(
        ValueError,
        match="没有可用于建库",
    ):
        build_index(
            docs, root, FakeEncoder()
        )

    assert not (
        root / "current.json"
    ).exists()


# 9. 拒绝不合法的版本指针
def test_invalid_pointer(tmp_path):
    root = tmp_path / "index"
    root.mkdir()

    (root / "current.json").write_text(
        json.dumps({
            "version": "../../other"
        }),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="版本标识无效",
    ):
        load_active(root)


# 10. 切分参数错误不会影响旧索引
def test_invalid_chunk_configuration(
    tmp_path, docs
):
    root = tmp_path / "index"

    first = build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    with pytest.raises(ValueError):
        build_index(
            docs,
            root,
            FakeEncoder(),
            chunk_size=20,
            chunk_overlap=20,
        )

    assert load_active(root)[0] == first.version


# 11. 查询不会修改版本指针
def test_query_does_not_change_version(
    tmp_path, docs
):
    root = tmp_path / "index"

    build_index(
        docs, root, FakeEncoder(),
        chunk_size=100,
    )

    before = (
        root / "current.json"
    ).read_bytes()

    query_index(
        root, "请假", FakeEncoder()
    )

    after = (
        root / "current.json"
    ).read_bytes()

    assert before == after


# 12. 评测问答与模拟文档一致
def test_30_questions_have_evidence(
    tmp_path,
):
    from prepare_day06_data import (
        DATA, prepare
    )

    folder = tmp_path / "demo"
    prepare(folder)

    cases = json.loads(
        (folder / "qa_30.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(cases) == 30
    assert len(DATA) == 6

    for case in cases:
        text = (
            folder / "docs" / case["source"]
        ).read_text(encoding="utf-8")

        assert case["answer"] in text


# 13. 评测必须命中正确证据，而非仅文件名
def test_evaluation_requires_correct_evidence():
    from document_chunker import ChunkRecord
    from embedding_pipeline import EmbeddedCorpus
    from evaluate_retrieval import evaluate

    corpus = EmbeddedCorpus(
        chunks=(
            ChunkRecord(
                "x",
                "x.md",
                None,
                None,
                "其它无关内容",
            ),
        ),
        vectors=np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        ),
        model_id="fake-v1",
    )

    cases = [{
        "question": "退款",
        "answer": "退款需要人工审核",
        "source": "x.md",
    }]

    result = evaluate(
        cases,
        FakeEncoder(),
        corpus,
        top_k=1,
    )

    assert result[0]["hit"] is False
