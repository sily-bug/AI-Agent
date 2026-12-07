
import pytest

from document_loader import DocumentRecord
from document_chunker import chunk_documents


def doc(
    text,
    name="test.txt",
    file_type="txt",
    page=None,
):
    return DocumentRecord(
        source=name,
        file_type=file_type,
        text=text,
        page=page,
    )


def test_fixed_no_overlap():
    chunks = chunk_documents(
        [doc("abcdefghij")],
        strategy="fixed",
        chunk_size=4,
        chunk_overlap=0,
    )
    assert [c.text for c in chunks] == [
        "abcd", "efgh", "ij"
    ]


def test_fixed_with_overlap():
    chunks = chunk_documents(
        [doc("abcdefghij")],
        strategy="fixed",
        chunk_size=4,
        chunk_overlap=2,
    )
    assert [c.text for c in chunks] == [
        "abcd", "cdef", "efgh", "ghij"
    ]


def test_recursive_prefers_paragraph():
    text = (
        "甲" * 8 + "。\n\n"
        + "乙" * 8 + "。\n\n"
        + "丙" * 8
    )
    chunks = chunk_documents(
        [doc(text)],
        strategy="recursive",
        chunk_size=12,
        chunk_overlap=0,
    )
    assert chunks[0].text == "甲" * 8 + "。"
    assert len(chunks) == 3


def test_markdown_nested_sections():
    text = (
        "# 员工制度\n"
        "## 请假制度\n超过三天需要审批。\n"
        "## 报销制度\n提交票据。"
    )
    chunks = chunk_documents(
        [doc(text, "policy.md", "md")],
        strategy="section",
        chunk_size=50,
        chunk_overlap=0,
    )
    assert [c.section for c in chunks] == [
        "员工制度",
        "员工制度 / 请假制度",
        "员工制度 / 报销制度",
    ]
    assert all(
        c.source == "policy.md" for c in chunks
    )


def test_long_section_recursively_split():
    chunks = chunk_documents(
        [doc("# 规则\n" + "甲" * 70,
             "policy.md", "md")],
        strategy="section",
        chunk_size=20,
        chunk_overlap=0,
    )
    assert len(chunks) > 1
    assert all(len(c.text) <= 20 for c in chunks)
    assert all(c.section == "规则" for c in chunks)


def test_pdf_pages_never_merge():
    records = [
        doc("第一页退款规定", "policy.pdf", "pdf", 1),
        doc("第二页差旅规定", "policy.pdf", "pdf", 2),
    ]
    chunks = chunk_documents(
        records,
        strategy="section",
        chunk_size=100,
        chunk_overlap=10,
    )
    assert [c.page for c in chunks] == [1, 2]
    assert len({c.chunk_id for c in chunks}) == 2


def test_heading_inside_code_fence_not_section():
    text = (
        "# 说明\n"
        "```python\n# 代码注释\n```\n"
        "## 真正章节\n详情"
    )
    chunks = chunk_documents(
        [doc(text, "notes.md", "md")],
        strategy="section",
        chunk_size=100,
        chunk_overlap=0,
    )
    assert [c.section for c in chunks] == [
        "说明", "说明 / 真正章节"
    ]


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_documents(
            [doc("abc")],
            chunk_size=5,
            chunk_overlap=5,
        )

    with pytest.raises(ValueError):
        chunk_documents(
            [doc("abc")],
            strategy="nonsense",
        )


def test_empty_document_rejected():
    with pytest.raises(ValueError):
        chunk_documents([doc(" \n ")])


def test_duplicate_page_record_rejected():
    with pytest.raises(ValueError):
        chunk_documents([
            doc("a"), doc("b")
        ])


def test_determinism():
    records = [
        doc("第一段\n\n第二段\n\n第三段")
    ]
    a = chunk_documents(
        records, chunk_size=6, chunk_overlap=2
    )
    b = chunk_documents(
        records, chunk_size=6, chunk_overlap=2
    )
    assert a == b
    assert len({c.chunk_id for c in a}) == len(a)


def test_large_overlap_still_progresses():
    chunks = chunk_documents(
        [doc("甲" * 60)],
        strategy="recursive",
        chunk_size=10,
        chunk_overlap=9,
    )
    assert chunks
    assert all(len(c.text) <= 10 for c in chunks)
