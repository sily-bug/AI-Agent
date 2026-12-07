
import pytest

from pypdf import PdfWriter
from reportlab.pdfgen import canvas

from document_loader import (
    DocumentLoadError,
    clean_text,
    load_document,
    import_directory,
)


def test_clean_preserves_markdown_structure():
    raw = "# 政策\r\n\r\n\r\n- 退款需审核  \r\n"

    assert clean_text(raw) == (
        "# 政策\n\n- 退款需审核"
    )


def test_txt_utf8_bom_and_metadata(tmp_path):
    doc = tmp_path / "folder" / "policy.txt"
    doc.parent.mkdir()

    doc.write_bytes(
        b"\xef\xbb\xbf"
        + "订单退款\r\n需审核".encode("utf-8")
    )

    result = load_document(doc, tmp_path)

    assert len(result.records) == 1
    assert result.records[0].source == "folder/policy.txt"
    assert result.records[0].page is None
    assert result.records[0].text == "订单退款\n需审核"


def test_markdown_headings_kept(tmp_path):
    path = tmp_path / "faq.md"

    path.write_text(
        "# 发票\n\n## 电子发票\n- 在线申请",
        encoding="utf-8",
    )

    result = load_document(path, tmp_path)

    assert "## 电子发票" in result.records[0].text
    assert result.records[0].file_type == "md"


def test_pdf_page_metadata_and_blank_page_warning(
    tmp_path,
):
    path = tmp_path / "rules.pdf"

    pdf = canvas.Canvas(str(path))
    pdf.drawString(
        70, 700,
        "Refund requires manual approval",
    )
    pdf.showPage()
    pdf.showPage()
    pdf.save()

    result = load_document(path, tmp_path)

    assert len(result.records) == 1
    assert result.records[0].page == 1
    assert "manual approval" in result.records[0].text
    assert any(
        "第 2 页" in w
        for w in result.warnings
    )


def test_pdf_with_no_text_is_failure(tmp_path):
    path = tmp_path / "scan.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)

    with path.open("wb") as f:
        writer.write(f)

    with pytest.raises(
        DocumentLoadError,
        match="未提取到任何文本",
    ):
        load_document(path, tmp_path)


def test_invalid_encoding_isolated(tmp_path):
    (tmp_path / "good.txt").write_text(
        "有效文档", encoding="utf-8"
    )
    (tmp_path / "bad.txt").write_bytes(
        b"\xff\xfe\xff"
    )

    result = import_directory(tmp_path)

    assert len(result.records) == 1
    assert len(result.errors) == 1
    assert "bad.txt" in result.errors[0]


def test_corrupted_pdf_does_not_stop_other_documents(
    tmp_path,
):
    (tmp_path / "bad.pdf").write_bytes(
        b"not a PDF file"
    )
    (tmp_path / "good.md").write_text(
        "# 正常文档", encoding="utf-8"
    )

    result = import_directory(tmp_path)

    assert len(result.records) == 1
    assert len(result.errors) == 1
    assert "bad.pdf" in result.errors[0]


def test_oversize_file_is_rejected(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text(
        "large content", encoding="utf-8"
    )

    with pytest.raises(
        DocumentLoadError,
        match="大小限制",
    ):
        load_document(
            path, tmp_path, max_bytes=3
        )


def test_path_outside_root_is_rejected(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()

    outside = tmp_path / "secret.txt"
    outside.write_text(
        "sensitive", encoding="utf-8"
    )

    with pytest.raises(
        DocumentLoadError,
        match="根目录之外",
    ):
        load_document(outside, root)


def test_encrypted_pdf_is_reported(tmp_path):
    path = tmp_path / "private.pdf"

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    writer.encrypt("secret")

    with path.open("wb") as f:
        writer.write(f)

    with pytest.raises(
        DocumentLoadError,
        match="加密",
    ):
        load_document(path, tmp_path)


def test_empty_directory_warning(tmp_path):
    result = import_directory(tmp_path)

    assert result.records == []
    assert "没有支持" in result.warnings[0]
