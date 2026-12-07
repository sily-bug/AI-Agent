
import asyncio
import json

import pytest

from schemas.tool import CalculatorArgs
from tools.calculator import calculator
from tools.registry import ToolDefinition, build_registry


def run_tool(name, arguments, allowed=None):
    """通过 Tool Registry 执行工具。"""
    registry = build_registry()

    # 必须区分 None 和空集合，避免错误授予默认权限。
    allowed_tools = (
        {"calculator"}
        if allowed is None
        else allowed
    )

    return asyncio.run(
        registry.execute(
            name=name,
            arguments_json=json.dumps(arguments),
            allowed_tools=allowed_tools,
        )
    )


# =====================================================
# 第一部分：原有的 6 项基础测试
# =====================================================

def test_calculator_success():
    """1. 计算器正常执行。"""
    result = run_tool(
        "calculator",
        {
            "a": 10,
            "b": 20,
            "operation": "add",
        },
    )

    assert result["ok"] is True
    assert result["data"]["result"] == 30


def test_division_by_zero():
    """2. 除数为零时返回业务错误。"""
    result = run_tool(
        "calculator",
        {
            "a": 10,
            "b": 0,
            "operation": "divide",
        },
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "DivisionByZero"


def test_invalid_arguments():
    """3. 参数类型错误时拒绝执行。"""
    result = run_tool(
        "calculator",
        {
            "a": "abc",
            "b": 20,
            "operation": "add",
        },
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "InvalidToolArguments"


def test_unknown_tool():
    """4. 调用未注册工具时返回 ToolNotFound。"""
    result = run_tool("unknown", {})

    assert result["ok"] is False
    assert result["error"]["type"] == "ToolNotFound"


def test_search_not_found():
    """5. 搜索无结果，但工具执行本身成功。"""
    result = run_tool(
        "search_mock",
        {"query": "不存在的商品"},
        allowed={"search_mock"},
    )

    assert result["ok"] is True
    assert result["data"]["found"] is False
    assert result["data"]["items"] == []


def test_tool_not_allowed():
    """6. 未获得授权的工具不得执行。"""
    result = run_tool(
        "calculator",
        {
            "a": 10,
            "b": 20,
            "operation": "add",
        },
        allowed={"search_mock"},
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "ToolNotAllowed"


# =====================================================
# 第二部分：新增的 6 项边界测试
# =====================================================

def test_duplicate_registration():
    """7. 注册相同名称的工具应当失败。"""
    registry = build_registry()

    duplicate_tool = ToolDefinition(
        name="calculator",
        description="重复注册的计算器",
        args_model=CalculatorArgs,
        handler=calculator,
    )

    with pytest.raises(ValueError, match="DuplicateTool"):
        registry.register(duplicate_tool)


def test_describe_for_llm():
    """8. 注册表能够生成正确的工具 Schema。"""
    registry = build_registry()

    schemas = registry.describe_for_llm()

    assert len(schemas) == 3

    names = {
        item["function"]["name"]
        for item in schemas
    }

    assert names == {
        "calculator",
        "search_mock",
        "time_mock",
    }

    for item in schemas:
        assert item["type"] == "function"
        assert item["function"]["description"]
        assert "parameters" in item["function"]

    calculator_schema = next(
        item["function"]["parameters"]
        for item in schemas
        if item["function"]["name"] == "calculator"
    )

    assert calculator_schema["type"] == "object"

    assert {
        "a",
        "b",
        "operation",
    }.issubset(calculator_schema["properties"])

    assert set(calculator_schema["required"]) == {
        "a",
        "b",
        "operation",
    }


def test_malformed_json():
    """9. 非法 JSON 必须在参数解析阶段被拒绝。"""
    registry = build_registry()

    malformed_arguments = '{"a": 10, "b":'

    result = asyncio.run(
        registry.execute(
            name="calculator",
            arguments_json=malformed_arguments,
            allowed_tools={"calculator"},
        )
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "MalformedJSON"


def test_extra_arguments_forbidden():
    """10. Pydantic 拒绝未定义的多余参数。"""
    result = run_tool(
        "calculator",
        {
            "a": 10,
            "b": 20,
            "operation": "add",
            "unexpected_field": "invalid",
        },
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "InvalidToolArguments"


def test_time_mock_success():
    """11. 模拟时间工具正常执行。"""
    result = run_tool(
        "time_mock",
        {"timezone": "Asia/Tokyo"},
        allowed={"time_mock"},
    )

    assert result["ok"] is True
    assert result["tool_name"] == "time_mock"

    data = result["data"]

    assert data["mock"] is True
    assert data["timezone"] == "Asia/Tokyo"
    assert data["time"] == "2030-01-01T09:00:00+09:00"


def test_empty_allowlist():
    """12. 显式传入空权限集合时必须拒绝工具执行。"""
    result = run_tool(
        "calculator",
        {
            "a": 10,
            "b": 20,
            "operation": "add",
        },
        allowed=set(),
    )

    assert result["ok"] is False
    assert result["error"]["type"] == "ToolNotAllowed"
