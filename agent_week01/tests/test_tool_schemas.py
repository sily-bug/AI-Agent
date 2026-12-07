import pytest
from pydantic import ValidationError
from tool_schemas import SearchArgs, CalculatorArgs
from tool_schemas import (
    SearchArgs,
    CalculatorArgs,
    FileReaderArgs
)
from tool_schemas import SearchArgs


def test_search_valid():
    args = SearchArgs(
        query="Transformer",
        top_k=3
    )

    assert args.query == "Transformer"
    assert args.top_k == 3


def test_search_default():
    args = SearchArgs(query="Agent")

    assert args.top_k == 5


def test_search_type_conversion():
    args = SearchArgs(
        query="Agent",
        top_k="5"
    )

    assert args.top_k == 5
    assert isinstance(args.top_k, int)


def test_search_invalid_query():
    with pytest.raises(ValidationError):
        SearchArgs(query="A", top_k=5)


def test_search_invalid_top_k():
    with pytest.raises(ValidationError):
        SearchArgs(query="Agent", top_k=20)


def test_search_missing_query():
    with pytest.raises(ValidationError):
        SearchArgs(top_k=5)


def test_calculator_valid():
    args = CalculatorArgs(
        operation="add",
        a=10,
        b=5
    )

    assert args.operation == "add"
    assert args.a == 10.0
    assert args.b == 5.0


def test_calculator_numeric_conversion():
    args = CalculatorArgs(
        operation="multiply",
        a="2.5",
        b="4"
    )

    assert args.a == 2.5
    assert args.b == 4.0
    assert isinstance(args.a, float)


def test_calculator_invalid_operation():
    with pytest.raises(ValidationError):
        CalculatorArgs(
            operation="abcf",
            a=2,
            b=3
        )


def test_calculator_missing_operand():
    with pytest.raises(ValidationError):
        CalculatorArgs(
            operation="add",
            a=10
        )


def test_calculator_invalid_operand_type():
    with pytest.raises(ValidationError):
        CalculatorArgs(
            operation="add",
            a="hello",
            b=2
        )


def test_calculator_zero_divisor_is_valid_schema():
    args = CalculatorArgs(
        operation="divide",
        a=10,
        b=0
    )

    assert args.b == 0.0

def test_file_reader_valid():
    args = FileReaderArgs(
        file_path="docs/guide.md"
    )

    assert args.file_path == "docs/guide.md"
    assert args.encoding == "utf-8"
    assert args.max_chars == 2000


def test_file_reader_custom_options():
    args = FileReaderArgs(
        file_path="docs/guide.md",
        encoding="gbk",
        max_chars=3000
    )

    assert args.encoding == "gbk"
    assert args.max_chars == 3000


def test_file_reader_empty_path():
    with pytest.raises(ValidationError):
        FileReaderArgs(file_path="")


def test_file_reader_absolute_path():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path="/etc/passwd"
        )


def test_file_reader_path_traversal():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path="../.env"
        )


def test_file_reader_invalid_encoding():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path="docs/guide.md",
            encoding="utf-16"
        )


def test_file_reader_max_chars_lower_bound():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path="docs/guide.md",
            max_chars=0
        )


def test_file_reader_max_chars_upper_bound():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path="docs/guide.md",
            max_chars=10001
        )


def test_file_reader_missing_path():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            encoding="utf-8"
        )

def test_file_reader_nested_traversal():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path="docs/../.env"
        )


def test_file_reader_backslash_traversal():
    with pytest.raises(ValidationError):
        FileReaderArgs(
            file_path=r"docs\..\secret.txt"
        )