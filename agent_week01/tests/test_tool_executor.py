import pytest
import json
import tool_executor
from tool_executor import calculator, TOOLS
from tool_executor import (
    calculator,
    TOOLS,
    execute_tool_call
)
from logger import setup_tool_logger

@pytest.fixture
def tool_log_file(tmp_path, monkeypatch):
    """为每个测试创建独立日志文件。"""

    log_file = tmp_path / "tool_calls.jsonl"

    # 避免外部 LOG_LEVEL 干扰测试
    monkeypatch.setenv("LOG_LEVEL", "INFO")

    def test_logger_factory(*, level="INFO"):
        return setup_tool_logger(
            log_file=log_file,
            level=level
        )

    monkeypatch.setattr(
        tool_executor,
        "setup_tool_logger",
        test_logger_factory
    )

    return log_file
@pytest.mark.parametrize(
    "operation,a,b,expected",
    [
        ("add", 10, 5, 15),
        ("subtract", 10, 5, 5),
        ("multiply", 10, 5, 50),
        ("divide", 10, 5, 2),
    ]
)
def test_calculator_operations(
    operation,
    a,
    b,
    expected
):
    result = calculator(operation, a, b)

    assert result == expected


def test_calculator_divide_by_zero():
    with pytest.raises(ZeroDivisionError):
        calculator("divide", 10, 0)


def test_calculator_registry():
    model_class, tool_func = TOOLS["calculator"]

    args = model_class.model_validate({
        "operation": "multiply",
        "a": "2.5",
        "b": "4"
    })

    result = tool_func(**args.model_dump())

    assert result == 10.0


def test_execute_tool_success():
    response = execute_tool_call({
        "name": "calculator",
        "arguments": (
            '{"operation":"divide","a":10,"b":2}'
        )
    })

    assert response["success"] is True
    assert response["result"] == 5.0


def test_execute_tool_type_conversion():
    response = execute_tool_call({
        "name": "calculator",
        "arguments": (
            '{"operation":"multiply","a":"2.5","b":"4"}'
        )
    })

    assert response["success"] is True
    assert response["result"] == 10.0


def test_execute_tool_not_found():
    response = execute_tool_call({
        "name": "unknown",
        "arguments": "{}"
    })

    assert response["success"] is False
    assert response["error_type"] == "ToolNotFound"


def test_execute_invalid_json():
    response = execute_tool_call({
        "name": "calculator",
        "arguments": '{"a":10,}'
    })

    assert response["success"] is False
    assert response["error_type"] == "InvalidJSON"


def test_execute_invalid_structure():
    response = execute_tool_call({
        "name": "calculator",
        "arguments": "[1, 2, 3]"
    })

    assert response["success"] is False
    assert response["error_type"] == "InvalidArguments"


def test_execute_validation_error():
    response = execute_tool_call({
        "name": "calculator",
        "arguments": (
            '{"operation":"power","a":2,"b":3}'
        )
    })

    assert response["success"] is False
    assert response["error_type"] == "ValidationError"
    assert response["details"][0]["field"] == "operation"


def test_execute_zero_division():
    response = execute_tool_call({
        "name": "calculator",
        "arguments": (
            '{"operation":"divide","a":10,"b":0}'
        )
    })

    assert response["success"] is False
    assert response["error_type"] == "ZeroDivisionError"


def test_execute_missing_arguments():
    response = execute_tool_call({
        "name": "calculator"
    })

    assert response["success"] is False
    assert response["error_type"] == "InvalidArguments"


def test_execute_invalid_tool_call():
    response = execute_tool_call(None)

    assert response["success"] is False
    assert response["error_type"] == "InvalidToolCall"


def test_search_success():
    response = execute_tool_call({
        "name": "search",
        "arguments": json.dumps({
            "query": "Agent",
            "top_k": 2
        })
    })

    assert response["success"] is True
    assert len(response["result"]) >= 1
    assert len(response["result"]) <= 2


def test_search_no_results():
    response = execute_tool_call({
        "name": "search",
        "arguments": json.dumps({
            "query": "不存在的关键词XYZ"
        })
    })

    assert response["success"] is True
    assert response["result"] == []


def test_search_top_k():
    response = execute_tool_call({
        "name": "search",
        "arguments": json.dumps({
            "query": "Python",
            "top_k": 1
        })
    })

    assert response["success"] is True
    assert len(response["result"]) == 1


def test_file_reader_success():
    response = execute_tool_call({
        "name": "file_reader",
        "arguments": json.dumps({
            "file_path": "docs/agent.txt"
        })
    })

    assert response["success"] is True
    assert "Agent" in response["result"]["content"]


def test_file_reader_max_chars():
    response = execute_tool_call({
        "name": "file_reader",
        "arguments": json.dumps({
            "file_path": "docs/agent.txt",
            "max_chars": 5
        })
    })

    assert response["success"] is True
    assert len(response["result"]["content"]) == 5


def test_file_reader_path_traversal():
    response = execute_tool_call({
        "name": "file_reader",
        "arguments": json.dumps({
            "file_path": "../.env"
        })
    })

    assert response["success"] is False
    assert response["error_type"] == "ValidationError"


def test_file_reader_symlink_escape(tmp_path, monkeypatch):
    # 创建测试专用的允许目录
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # 在允许目录之外创建文件
    outside = tmp_path / "secret.txt"
    outside.write_text(
        "PRIVATE",
        encoding="utf-8"
    )

    # 在允许目录内创建指向外部文件的符号链接
    link = workspace / "link.txt"
    link.symlink_to(outside)

    # 临时替换允许目录，不影响真实项目
    monkeypatch.setattr(
        tool_executor,
        "WORKSPACE_ROOT",
        workspace
    )

    response = execute_tool_call({
        "name": "file_reader",
        "arguments": json.dumps({
            "file_path": "link.txt"
        })
    })

    assert response["success"] is False
    assert response["error_type"] == "FileAccessDenied"


def test_file_reader_not_found():
    response = execute_tool_call({
        "name": "file_reader",
        "arguments": json.dumps({
            "file_path": "docs/not_exist.txt"
        })
    })

    assert response["success"] is False
    assert response["error_type"] == "FileNotFound"


def test_file_reader_directory():
    response = execute_tool_call({
        "name": "file_reader",
        "arguments": json.dumps({
            "file_path": "docs"
        })
    })

    assert response["success"] is False
    assert response["error_type"] == "InvalidFileType"

def test_auto_log_success(tool_log_file):
    """成功执行时自动记录 INFO 日志。"""

    response = tool_executor.execute_tool_call(
        {
            "name": "calculator",
            "arguments": '{"operation":"add","a":2,"b":3}'
        },
        request_id="req_success"
    )

    assert response["success"] is True

    lines = tool_log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 1

    data = json.loads(lines[0])

    assert data["level"] == "INFO"
    assert data["event"] == "tool_call_finished"
    assert data["request_id"] == "req_success"
    assert data["tool"] == "calculator"
    assert data["success"] is True
    assert data["error_type"] is None
    assert data["duration_ms"] >= 0


def test_auto_log_error(tool_log_file):
    """工具失败时自动记录 WARNING 日志。"""

    response = tool_executor.execute_tool_call(
        {
            "name": "calculator",
            "arguments": '{"operation":"divide","a":10,"b":0}'
        },
        request_id="req_error"
    )

    assert response["success"] is False

    lines = tool_log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 1

    data = json.loads(lines[0])

    assert data["level"] == "WARNING"
    assert data["request_id"] == "req_error"
    assert data["success"] is False
    assert data["error_type"] == "ZeroDivisionError"


def test_shared_request_id(tool_log_file):
    """同一次用户请求的多个工具调用共享 request_id。"""

    for operation in ["add", "multiply"]:
        tool_executor.execute_tool_call(
            {
                "name": "calculator",
                "arguments": json.dumps({
                    "operation": operation,
                    "a": 2,
                    "b": 3
                })
            },
            request_id="req_shared"
        )

    lines = tool_log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    logs = [json.loads(line) for line in lines]

    assert len(logs) == 2

    assert all(
        log["request_id"] == "req_shared"
        for log in logs
    )


def test_auto_generated_request_id(tool_log_file):
    """未传入 request_id 时自动生成不同的请求标识。"""

    tool_call = {
        "name": "calculator",
        "arguments": '{"operation":"add","a":1,"b":2}'
    }

    tool_executor.execute_tool_call(tool_call)
    tool_executor.execute_tool_call(tool_call)

    lines = tool_log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    logs = [json.loads(line) for line in lines]

    assert len(logs) == 2

    first_id = logs[0]["request_id"]
    second_id = logs[1]["request_id"]

    assert first_id.startswith("req_")
    assert second_id.startswith("req_")
    assert first_id != second_id

def test_logger_setup_failure(monkeypatch):
    """日志初始化失败不应影响计算结果。"""

    def broken_logger(*args, **kwargs):
        raise PermissionError("无法初始化日志文件")

    monkeypatch.setattr(
        tool_executor,
        "setup_tool_logger",
        broken_logger
    )

    response = tool_executor.execute_tool_call({
        "name": "calculator",
        "arguments": '{"operation":"add","a":10,"b":5}'
    })

    assert response["success"] is True
    assert response["result"] == 15.0


def test_logger_write_failure(monkeypatch):
    """日志写入接口抛出异常不应影响工具执行。"""

    class BrokenLogger:
        def log(self, *args, **kwargs):
            raise OSError("模拟日志写入失败")

    monkeypatch.setattr(
        tool_executor,
        "setup_tool_logger",
        lambda **kwargs: BrokenLogger()
    )

    response = tool_executor.execute_tool_call({
        "name": "calculator",
        "arguments": '{"operation":"multiply","a":3,"b":4}'
    })

    assert response["success"] is True
    assert response["result"] == 12.0

def test_log_config_failure(monkeypatch):
    """日志配置读取失败不应影响工具结果。"""

    def broken_config():
        raise ValueError("模拟日志配置错误")

    monkeypatch.setattr(
        tool_executor,
        "load_config",
        broken_config
    )

    response = tool_executor.execute_tool_call({
        "name": "calculator",
        "arguments": '{"operation":"subtract","a":10,"b":3}'
    })

    assert response["success"] is True
    assert response["result"] == 7.0

def test_unexpected_exception_traceback(
    tool_log_file,
    monkeypatch
):
    """测试未知异常被记录为 traceback。"""

    # 1. 创建一个会发生未知异常的工具
    def broken_calculator(operation, a, b):
        raise RuntimeError("模拟工具内部故障")

    # 2. 保留原来的参数模型
    model_class, _ = tool_executor.TOOLS["calculator"]

    # 3. 临时替换注册表中的计算函数
    monkeypatch.setitem(
        tool_executor.TOOLS,
        "calculator",
        (model_class, broken_calculator)
    )

    # 4. 发起工具调用
    response = tool_executor.execute_tool_call(
        {
            "name": "calculator",
            "arguments": (
                '{"operation":"add","a":2,"b":3}'
            )
        },
        request_id="req_exception_test"
    )

    # 5. 调用者只能看到结构化错误
    assert response["success"] is False
    assert response["error_type"] == "ToolExecutionError"

    # 6. 读取 JSONL 日志
    logs = [
        json.loads(line)
        for line in tool_log_file.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    # 7. 应存在异常日志与完成日志
    assert len(logs) == 2

    exception_log = logs[0]
    finish_log = logs[1]

    assert exception_log["level"] == "ERROR"
    assert exception_log["event"] == "tool_execution_exception"
    assert exception_log["request_id"] == "req_exception_test"

    # traceback 中应包含原始异常及函数名
    assert "RuntimeError: 模拟工具内部故障" in (
        exception_log["traceback"]
    )
    assert "broken_calculator" in (
        exception_log["traceback"]
    )

    assert finish_log["level"] == "WARNING"
    assert finish_log["event"] == "tool_call_finished"
    assert finish_log["error_type"] == "ToolExecutionError"
    assert finish_log["request_id"] == "req_exception_test"