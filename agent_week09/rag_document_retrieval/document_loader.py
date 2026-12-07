
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_TYPES = {".txt", ".md", ".pdf"}


class DocumentLoadError(RuntimeError):
    """文档无法安全解析。"""


@dataclass(frozen=True)
class DocumentRecord:
    source: str
    file_type: str
    text: str
    page: int | None = None


@dataclass
class ImportReport:
    records: list[DocumentRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def clean_text(text: str) -> str:
    """保守清洗，保留标题、列表和段落边界。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+(?=\n)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(
    path: str | Path,
    root: str | Path,
    *,
    encoding: str = "utf-8-sig",
    max_bytes: int = 20 * 1024 * 1024,
    max_pages: int = 300,
) -> ImportReport:
    """加载单个文件，失败抛异常，PDF 空页记录警告。"""
    if max_bytes < 1 or max_pages < 1:
        raise ValueError("资源限制参数必须为正数")

    try:
        root_path = Path(root).resolve(strict=True)
        file_path = Path(path).resolve(strict=True)

        if not root_path.is_dir() or not file_path.is_file():
            raise DocumentLoadError(
                "根路径必须为目录，输入必须为文件"
            )
    except (OSError, RuntimeError) as exc:
        if isinstance(exc, DocumentLoadError):
            raise
        raise DocumentLoadError(
            f"文件路径不可用: {exc}"
        ) from exc

    # 防止路径跳出知识库根目录
    if not file_path.is_relative_to(root_path):
        raise DocumentLoadError(
            "拒绝读取知识库根目录之外的文件"
        )

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise DocumentLoadError(
            f"不支持的文件类型: {suffix}"
        )

    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise DocumentLoadError(
            f"无法检查文件大小: {exc}"
        ) from exc

    if size > max_bytes:
        raise DocumentLoadError("文件超过大小限制")

    source = file_path.relative_to(root_path).as_posix()
    report = ImportReport()

    # TXT 和 Markdown 解析
    if suffix in {".txt", ".md"}:
        try:
            raw = file_path.read_text(encoding=encoding)
        except (UnicodeError, LookupError, OSError) as exc:
            raise DocumentLoadError(
                f"文本读取失败: {exc}"
            ) from exc

        text = clean_text(raw)

        if not text:
            raise DocumentLoadError("文本为空")

        report.records.append(
            DocumentRecord(source, suffix[1:], text)
        )
        return report

    # PDF 解析
    try:
        reader = PdfReader(file_path)

        if reader.is_encrypted:
            raise DocumentLoadError(
                "PDF 已加密，需授权解密后再导入"
            )

        if len(reader.pages) > max_pages:
            raise DocumentLoadError("PDF 超过页数限制")

        for page_number, page in enumerate(
            reader.pages, start=1
        ):
            try:
                text = clean_text(
                    page.extract_text() or ""
                )
            except Exception as exc:
                report.warnings.append(
                    f"{source} 第 {page_number} 页提取失败: "
                    f"{type(exc).__name__}"
                )
                continue

            if not text:
                report.warnings.append(
                    f"{source} 第 {page_number} 页"
                    "无可提取文本（可能需要 OCR）"
                )
                continue

            report.records.append(
                DocumentRecord(
                    source=source,
                    file_type="pdf",
                    text=text,
                    page=page_number,
                )
            )

    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"PDF 解析失败: {type(exc).__name__}: {exc}"
        ) from exc

    if not report.records:
        raise DocumentLoadError(
            "PDF 未提取到任何文本，"
            "可能是扫描版或损坏文件"
        )

    return report


def import_directory(
    root: str | Path,
    *,
    encoding: str = "utf-8-sig",
    max_bytes: int = 20 * 1024 * 1024,
    max_pages: int = 300,
) -> ImportReport:
    """批量导入：单文件失败不影响其他文件。"""
    root_path = Path(root).resolve()

    if not root_path.is_dir():
        raise DocumentLoadError(
            "知识库根目录不存在或不是目录"
        )

    report = ImportReport()

    candidates = sorted(
        p for p in root_path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_TYPES
    )

    if not candidates:
        report.warnings.append(
            "目录中没有支持的文档文件"
        )

    for file_path in candidates:
        try:
            result = load_document(
                file_path,
                root_path,
                encoding=encoding,
                max_bytes=max_bytes,
                max_pages=max_pages,
            )
        except DocumentLoadError as exc:
            report.errors.append(
                f"{file_path.relative_to(root_path)}: {exc}"
            )
            continue

        report.records.extend(result.records)
        report.warnings.extend(result.warnings)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="第九周 Day2 文档解析示例"
    )
    parser.add_argument(
        "directory", help="文档目录"
    )
    parser.add_argument(
        "--encoding", default="utf-8-sig"
    )
    args = parser.parse_args()

    result = import_directory(
        args.directory,
        encoding=args.encoding,
    )

    print(
        f"成功解析 {len(result.records)} "
        "个记录（PDF 按页计数）"
    )

    for record in result.records:
        print(
            f"[{record.source} "
            f"第{record.page or '-'}页] "
            f"{record.text[:60]!r}"
        )

    for warning in result.warnings:
        print("WARNING:", warning)

    for error in result.errors:
        print("ERROR:", error)
