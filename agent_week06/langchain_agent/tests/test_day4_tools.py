
import asyncio

import pytest
from pydantic import ValidationError

from langchain_core.messages import ToolMessage
from langchain_core.tools import ToolException

from langchain_agent.issue_service import (
    ApprovalRequired,
    IssueService,
    Principal,
)
from langchain_agent.tools import build_tools


@pytest.fixture
def service():
    return IssueService()


@pytest.fixture
def developer():
    return Principal(
        user_id="dev-01",
        department="研发",
    )


@pytest.fixture
def tools(service, developer):
    return build_tools(
        service,
        developer,
        approved_updates=False,
    )


def test_registered_tools(tools):
    assert set(tools) == {
        "query_issue",
        "query_release",
        "update_issue",
    }


def test_tool_schema(tools):
    schema = tools[
        "query_issue"
    ].args_schema.model_json_schema()

    assert "issue_id" in schema["properties"]
    assert "issue_id" in schema["required"]


def test_query_issue_success(tools):
    result = tools["query_issue"].invoke({
        "issue_id": "BUG-102"
    })

    assert "fixed" in result
    assert "v2.3.1" in result


def test_query_release_success(tools):
    result = tools["query_release"].invoke({
        "version": "v2.3.1"
    })

    assert "已发布" in result


def test_invalid_issue_id(tools):
    with pytest.raises(ValidationError):
        tools["query_issue"].invoke({
            "issue_id": "invalid"
        })


def test_missing_required_field(tools):
    with pytest.raises(ValidationError):
        tools["query_issue"].invoke({})


def test_reject_extra_arguments(tools):
    with pytest.raises(ValidationError):
        tools["update_issue"].invoke({
            "issue_id": "BUG-102",
            "status": "closed",
            "user_id": "admin",
        })


def test_unknown_issue(tools):
    with pytest.raises(ToolException):
        tools["query_issue"].invoke({
            "issue_id": "BUG-999"
        })


def test_invalid_status(tools):
    with pytest.raises(ValidationError):
        tools["update_issue"].invoke({
            "issue_id": "BUG-102",
            "status": "deleted",
        })


def test_approval_required_no_side_effect(
    service,
    tools,
):
    with pytest.raises(ApprovalRequired):
        tools["update_issue"].invoke({
            "issue_id": "BUG-102",
            "status": "closed",
        })

    assert (
        service.issues["BUG-102"]["status"]
        == "fixed"
    )


def test_unauthorized_department(
    service,
):
    tester = Principal(
        user_id="tester-01",
        department="测试",
    )

    tools = build_tools(
        service,
        tester,
        approved_updates=True,
    )

    with pytest.raises(PermissionError):
        tools["update_issue"].invoke({
            "issue_id": "BUG-102",
            "status": "closed",
        })

    assert (
        service.issues["BUG-102"]["status"]
        == "fixed"
    )


def test_unauthorized_owner(
    service,
    developer,
):
    tools = build_tools(
        service,
        developer,
        approved_updates=True,
    )

    # BUG-203 的负责人是 dev-02
    with pytest.raises(PermissionError):
        tools["update_issue"].invoke({
            "issue_id": "BUG-203",
            "status": "closed",
        })

    assert (
        service.issues["BUG-203"]["status"]
        == "open"
    )


def test_approved_update(
    service,
    developer,
):
    tools = build_tools(
        service,
        developer,
        approved_updates=True,
    )

    result = tools["update_issue"].invoke({
        "issue_id": "BUG-102",
        "status": "closed",
    })

    assert "closed" in result
    assert (
        service.issues["BUG-102"]["status"]
        == "closed"
    )


def test_tool_call_returns_tool_message(tools):
    tool_call = {
        "name": "query_issue",
        "args": {
            "issue_id": "BUG-102",
        },
        "id": "call_001",
        "type": "tool_call",
    }

    result = tools["query_issue"].invoke(
        tool_call
    )

    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call_001"
    assert "BUG-102" in result.content


def test_async_tool(tools):
    result = asyncio.run(
        tools["query_issue"].ainvoke({
            "issue_id": "BUG-102"
        })
    )

    assert "fixed" in result


def test_handle_tool_exception(tools):
    query_tool = tools["query_issue"]

    # 此项测试单独启用错误转换。
    query_tool.handle_tool_error = True

    result = query_tool.invoke({
        "issue_id": "BUG-999"
    })

    assert "不存在" in result
