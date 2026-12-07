
"""Day 2: bounded, read-only keyword search within a fixed document root."""

import os
from pathlib import Path

from pydantic import BaseModel, Field

ALLOWED_SUFFIXES = {".md", ".txt"}
MAX_FILE_BYTES = 64 * 1024
MAX_FILES_SCANNED = 200
MAX_SNIPPET_CHARS = 180


class SearchHit(BaseModel):
    source: str = Field(
        description="Path relative to the knowledge-base root"
    )
    line: int = Field(
        ge=1,
        description="Original 1-based line number"
    )
    snippet: str = Field(
        description="A bounded extract containing the query"
    )


class SearchResult(BaseModel):
    query: str
    matches: list[SearchHit]
    scanned_files: int
    skipped_files: int
    has_more: bool
    scan_limited: bool


def _get_search_scope(
    root: Path,
    folder: str,
) -> tuple[Path, Path]:
    """Resolve and validate the requested subdirectory."""
    if not folder or not folder.strip():
        raise ValueError("folder 不能为空")

    if Path(folder).is_absolute():
        raise PermissionError("不允许使用绝对路径")

    base = root.resolve()
    if not base.is_dir():
        raise FileNotFoundError("知识库根目录不存在")

    candidate = (base / folder).resolve()

    if not candidate.is_relative_to(base):
        raise PermissionError("禁止访问知识库之外的目录")

    if not candidate.is_dir():
        raise FileNotFoundError("指定的知识库子目录不存在")

    return base, candidate


def _read_bounded_utf8(path: Path) -> str | None:
    """Read a limited-size UTF-8 text file."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None

        with path.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)

        if len(data) > MAX_FILE_BYTES:
            return None

        text = data.decode("utf-8")

        if "\x00" in text:
            return None

        return text

    except (OSError, UnicodeError):
        return None


def search_documents(
    query: str,
    folder: str = ".",
    max_results: int = 5,
    *,
    root: Path,
) -> SearchResult:
    """Search Markdown/TXT files within the permitted root."""
    query = query.strip()

    if not query or len(query) > 100:
        raise ValueError("query 必须为 1～100 个非空字符")

    if (
        not isinstance(max_results, int)
        or isinstance(max_results, bool)
        or not 1 <= max_results <= 10
    ):
        raise ValueError("max_results 必须为 1～10 的整数")

    base, scope = _get_search_scope(root, folder)

    hits: list[SearchHit] = []
    scanned = 0
    skipped = 0
    scan_limited = False
    needle = query.lower()

    for dirname, dirnames, filenames in os.walk(
        scope, followlinks=False
    ):
        dirnames[:] = sorted(
            name for name in dirnames
            if not (Path(dirname) / name).is_symlink()
        )

        for name in sorted(filenames):
            path = Path(dirname) / name

            if (
                path.is_symlink()
                or path.suffix.lower() not in ALLOWED_SUFFIXES
            ):
                continue

            if not path.resolve().is_relative_to(base):
                continue

            if scanned >= MAX_FILES_SCANNED:
                scan_limited = True
                break

            scanned += 1

            content = _read_bounded_utf8(path)

            if content is None:
                skipped += 1
                continue

            for line_no, line in enumerate(
                content.splitlines(), start=1
            ):
                pos = line.lower().find(needle)

                if pos < 0:
                    continue

                start = max(0, pos - 45)
                end = min(
                    len(line),
                    start + MAX_SNIPPET_CHARS
                )

                snippet = (
                    ("…" if start else "")
                    + line[start:end]
                    + ("…" if end < len(line) else "")
                )

                hits.append(
                    SearchHit(
                        source=path.relative_to(base).as_posix(),
                        line=line_no,
                        snippet=snippet,
                    )
                )

                if len(hits) > max_results:
                    break

            if len(hits) > max_results:
                break

        if scan_limited or len(hits) > max_results:
            break

    return SearchResult(
        query=query,
        matches=hits[:max_results],
        scanned_files=scanned,
        skipped_files=skipped,
        has_more=len(hits) > max_results,
        scan_limited=scan_limited,
    )
