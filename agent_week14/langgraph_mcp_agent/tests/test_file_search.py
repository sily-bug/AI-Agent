
from pathlib import Path

import pytest

import file_search
from file_search import search_documents


@pytest.fixture
def kb(tmp_path: Path) -> Path:
    (tmp_path / "products").mkdir()
    (tmp_path / "policies").mkdir()

    (tmp_path / "products" / "keyboard.md").write_text(
        "# P100\n支持蓝牙连接\n另一行含蓝牙\n",
        encoding="utf-8",
    )

    (tmp_path / "policies" / "refund.txt").write_text(
        "支持七天退货\n",
        encoding="utf-8",
    )

    return tmp_path


def test_search_returns_source_and_original_line(kb: Path):
    result = search_documents("蓝牙", root=kb)

    assert len(result.matches) == 2
    assert result.matches[0].source == "products/keyboard.md"
    assert result.matches[0].line == 2
    assert "蓝牙" in result.matches[0].snippet


def test_subdirectory_restricts_scope(kb: Path):
    assert not search_documents(
        "退货", "products", root=kb
    ).matches

    assert len(search_documents(
        "退货", "policies", root=kb
    ).matches) == 1


def test_empty_result_is_not_an_error(kb: Path):
    result = search_documents("不存在的内容", root=kb)

    assert result.matches == []
    assert result.has_more is False


@pytest.mark.parametrize(
    "folder",
    ["../../private", "/etc", "../"],
)
def test_directory_escape_is_rejected(
    kb: Path,
    folder: str,
):
    with pytest.raises(PermissionError):
        search_documents("蓝牙", folder, root=kb)


def test_symlinked_folder_escape_is_rejected(
    kb: Path,
    tmp_path: Path,
):
    outside = tmp_path.parent / (
        tmp_path.name + "_secret"
    )

    outside.mkdir()
    (outside / "secret.txt").write_text(
        "秘密蓝牙",
        encoding="utf-8",
    )

    (kb / "shared").symlink_to(
        outside,
        target_is_directory=True,
    )

    with pytest.raises(PermissionError):
        search_documents("蓝牙", "shared", root=kb)

    assert all(
        x.source != "shared/secret.txt"
        for x in search_documents("蓝牙", root=kb).matches
    )


def test_symlinked_file_is_skipped(
    kb: Path,
    tmp_path: Path,
):
    outside = tmp_path.parent / (
        tmp_path.name + "_outside.md"
    )

    outside.write_text(
        "蓝牙 secret",
        encoding="utf-8",
    )

    (kb / "products" / "external.md").symlink_to(
        outside
    )

    result = search_documents("secret", root=kb)

    assert result.matches == []


def test_oversized_file_is_skipped(kb: Path):
    (kb / "large.md").write_text(
        "蓝牙" * 30000,
        encoding="utf-8",
    )

    result = search_documents("蓝牙", root=kb)

    assert len(result.matches) == 2
    assert result.skipped_files == 1


def test_bounded_results_and_has_more(kb: Path):
    result = search_documents(
        "蓝牙",
        max_results=1,
        root=kb,
    )

    assert len(result.matches) == 1
    assert result.has_more is True


def test_argument_validation_and_missing_folder(kb: Path):
    with pytest.raises(ValueError):
        search_documents("   ", root=kb)

    with pytest.raises(ValueError):
        search_documents(
            "蓝牙",
            max_results=11,
            root=kb,
        )

    with pytest.raises(FileNotFoundError):
        search_documents(
            "蓝牙",
            "missing",
            root=kb,
        )


def test_scanned_file_limit_marks_partial_result(
    kb: Path,
    monkeypatch,
):
    monkeypatch.setattr(
        file_search,
        "MAX_FILES_SCANNED",
        1,
    )

    result = search_documents(
        "没有匹配",
        root=kb,
    )

    assert result.scanned_files == 1
    assert result.scan_limited is True
