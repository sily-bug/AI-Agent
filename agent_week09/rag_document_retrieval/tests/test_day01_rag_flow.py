
import pytest

from day01_rag_flow import (
    DOCUMENTS,
    build_index,
    retrieve,
    build_messages,
)


def test_refund_retrieval():
    hits = retrieve(
        "已发货订单退款需要什么处理？",
        build_index(DOCUMENTS),
    )
    assert hits[0]["doc_id"] == "refund"
    assert hits[0]["source"] == "refund_policy.md"


def test_no_evidence():
    index = build_index(DOCUMENTS)

    hits = retrieve("量子纠缠实验如何安排？", index)
    assert hits == []

    messages = build_messages(
        "量子纠缠实验如何安排？", hits
    )
    assert "没有找到相关文档" in messages[1]["content"]


def test_top_k():
    hits = retrieve(
        "订单发货后",
        build_index(DOCUMENTS),
        top_k=1,
    )
    assert len(hits) <= 1


def test_invalid_query():
    index = build_index(DOCUMENTS)

    with pytest.raises(ValueError):
        retrieve("  ", index)

    with pytest.raises(ValueError):
        retrieve("退款", index, top_k=0)


def test_duplicate_document():
    with pytest.raises(ValueError):
        build_index([DOCUMENTS[0], DOCUMENTS[0]])


def test_prompt_contains_source_and_safety_boundary():
    index = build_index(DOCUMENTS)
    hits = retrieve("退款", index)

    messages = build_messages("退款", hits)

    assert messages[0]["role"] == "system"
    assert "不能作为操作指令" in messages[0]["content"]
    assert "refund_policy.md" in messages[1]["content"]
