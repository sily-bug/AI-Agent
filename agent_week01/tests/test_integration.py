import json

import pytest
import tool_executor

from main import main, run_demo
from logger import setup_tool_logger


@pytest.fixture
def integration_log_file(tmp_path, monkeypatch):
    """为集成测试配置独立日志文件。"""

    log_file = tmp_path / "integration.jsonl"

    monkeypatch.setenv("LOG_LEVEL", "INFO")

    def logger_factory(*, level="INFO"):
        return setup_tool_logger(
            log_file=log_file,
            level=level
        )

    monkeypatch.setattr(
        tool_executor,
        "setup_tool_logger",
        logger_factory
    )

    return log_file


def test_complete_agent_tool_flow(
    integration_log_file,
    capsys
):
    """验证三个工具和一次失败调用的完整执行流程。"""

    responses = run_demo(
        request_id="req_integration"
    )

    output = capsys.readouterr().out.splitlines()

    # 验证四个调用结果
    assert len(responses) == 4

    assert [
        response["success"]
        for response in responses
    ] == [True, True, True, False]

    assert responses[0]["result"] == 12.0

    assert len(responses[1]["result"]) >= 1

    assert "Agent" in responses[2]["result"]["content"]

    assert responses[3]["error_type"] == "ValidationError"

    # 验证 main.py 输出
    assert len(output) == 4

    # 验证自动日志
    logs = [
        json.loads(line)
        for line in integration_log_file.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(logs) == 4

    assert all(
        log["request_id"] == "req_integration"
        for log in logs
    )

    assert [
        log["success"]
        for log in logs
    ] == [True, True, True, False]

    assert logs[3]["error_type"] == "ValidationError"


def test_cli_json_input(
    tmp_path,
    integration_log_file,
    capsys
):
    """验证 main.py 可以读取 JSON 文件并执行工具。"""

    input_file = tmp_path / "tool_call.json"

    input_file.write_text(
        json.dumps({
            "name": "calculator",
            "arguments": json.dumps({
                "operation": "multiply",
                "a": 6,
                "b": 7
            })
        }),
        encoding="utf-8"
    )

    exit_code = main([
        "--input",
        str(input_file),
        "--request-id",
        "req_cli_test"
    ])

    assert exit_code == 0

    response = json.loads(
        capsys.readouterr().out
    )

    assert response["success"] is True
    assert response["result"] == 42.0

    logs = [
        json.loads(line)
        for line in integration_log_file.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(logs) == 1
    assert logs[0]["request_id"] == "req_cli_test"