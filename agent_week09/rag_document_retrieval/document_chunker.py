
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Iterable

from document_loader import DocumentRecord


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    source: str
    page: int | None
    section: str | None
    text: str


# 方式一：固定长度切分
def _fixed(
    text: str,
    size: int,
    overlap: int,
) -> list[str]:
    parts = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))
        parts.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return parts


# 方式二：递归细分文本，优先保留较大边界
def _recursive_units(
    text: str,
    size: int,
    separators: tuple[str, ...],
) -> list[str]:
    if len(text) <= size:
        return [text]

    if not separators:
        return [
            text[i:i + size]
            for i in range(0, len(text), size)
        ]

    sep, remaining = separators[0], separators[1:]

    if sep not in text:
        return _recursive_units(text, size, remaining)

    pieces = text.split(sep)
    units = []

    for i, piece in enumerate(pieces):
        segment = piece + (
            sep if i < len(pieces) - 1 else ""
        )

        if segment:
            units.extend(
                _recursive_units(
                    segment, size, remaining
                )
            )

    return units


# 合并切分单元并应用 Overlap
def _recursive(
    text: str,
    size: int,
    overlap: int,
) -> list[str]:
    separators = (
        "\n\n", "\n", "。", "！", "？", ".", " "
    )

    units = _recursive_units(
        text, size, separators
    )

    boundaries = []
    offset = 0

    for unit in units:
        offset += len(unit)
        boundaries.append(offset)

    assert offset == len(text)

    parts = []
    start = 0

    while start < len(text):
        limit = min(start + size, len(text))

        if limit == len(text):
            end = limit
        else:
            # 边界必须保证下一轮向前推进
            min_end = start + max(
                overlap + 1, size // 2
            )

            lo = bisect_left(boundaries, min_end)
            hi = bisect_right(boundaries, limit)

            end = (
                boundaries[hi - 1]
                if hi > lo
                else limit
            )

        parts.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return parts


# 方式三：按照 Markdown 标题层级划分章节
def _markdown_sections(
    text: str,
) -> list[tuple[str | None, str]]:
    sections = []
    stack: list[tuple[int, str]] = []
    current: list[str] = []

    section: str | None = None
    fence: str | None = None

    heading = re.compile(
        r"^(#{1,6})[ \t]+(.+?)\s*$"
    )

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()

        # 避免将代码块内部的 # 当作标题
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]

            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None

            current.append(line)
            continue

        match = (
            heading.match(line.rstrip("\r\n"))
            if fence is None
            else None
        )

        if match:
            content = "".join(current).strip()

            if content:
                sections.append((section, content))

            level = len(match.group(1))
            title = match.group(2).strip()

            while stack and stack[-1][0] >= level:
                stack.pop()

            stack.append((level, title))

            section = " / ".join(
                name for _, name in stack
            )
            current = [line]

        else:
            current.append(line)

    content = "".join(current).strip()

    if content:
        sections.append((section, content))

    return sections


# 统一入口
def chunk_documents(
    documents: Iterable[DocumentRecord],
    *,
    strategy: str = "recursive",
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[ChunkRecord]:

    if strategy not in {
        "fixed", "recursive", "section"
    }:
        raise ValueError(
            "unsupported chunking strategy"
        )

    if (
        chunk_size <= 0
        or not 0 <= chunk_overlap < chunk_size
    ):
        raise ValueError(
            "require chunk_size > chunk_overlap >= 0"
        )

    output = []
    seen = set()

    for doc in documents:
        key = (doc.source, doc.page)

        if key in seen:
            raise ValueError(
                "duplicate source/page document record"
            )

        seen.add(key)

        if not doc.text.strip():
            raise ValueError(
                f"empty document record: {doc.source}"
            )

        # Markdown 使用章节切分
        # TXT/PDF 在 section 策略下回退到递归切分
        if (
            strategy == "section"
            and doc.file_type == "md"
        ):
            sections = _markdown_sections(doc.text)
        else:
            sections = [(None, doc.text)]

        index = 0

        for section, content in sections:
            if strategy == "fixed":
                parts = _fixed(
                    content, chunk_size, chunk_overlap
                )
            else:
                parts = _recursive(
                    content, chunk_size, chunk_overlap
                )

            for part in parts:
                if not part.strip():
                    continue

                output.append(
                    ChunkRecord(
                        chunk_id=(
                            f"{doc.source}"
                            f"#p{doc.page or 0}"
                            f"#c{index:04d}"
                        ),
                        source=doc.source,
                        page=doc.page,
                        section=section,
                        text=part.strip(),
                    )
                )
                index += 1

    return output
