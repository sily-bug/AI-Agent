import json

from logger import setup_tool_logger


def test_jsonl_log_record(tmp_path):
    """测试日志是否正确写入 JSONL。"""

    log_file = tmp_path / "test.jsonl"

    logger = setup_tool_logger(
        log_file=log_file,
        level="INFO"
    )

    logger.info(
        "tool_call_finished",
        extra={
            "request_id": "req_001",
            "tool": "calculator",
            "success": True,
            "duration_ms": 1.25,
            "error_type": None
        }
    )

    lines = log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 1

    data = json.loads(lines[0])

    assert data["level"] == "INFO"
    assert data["event"] == "tool_call_finished"
    assert data["request_id"] == "req_001"
    assert data["tool"] == "calculator"
    assert data["success"] is True
    assert data["duration_ms"] == 1.25
    assert data["error_type"] is None
    assert "timestamp" in data


def test_logger_no_duplicate_handlers(tmp_path):
    """测试重复初始化不会重复写入日志。"""

    log_file = tmp_path / "duplicate.jsonl"

    setup_tool_logger(
        log_file=log_file,
        level="INFO"
    )

    logger = setup_tool_logger(
        log_file=log_file,
        level="INFO"
    )

    logger.info("test_event")

    lines = log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 1


def test_logger_level_filter(tmp_path):
    """测试日志级别过滤。"""

    log_file = tmp_path / "level.jsonl"

    logger = setup_tool_logger(
        log_file=log_file,
        level="WARNING"
    )

    logger.info("info_event")
    logger.warning("warning_event")

    lines = log_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 1

    data = json.loads(lines[0])

    assert data["level"] == "WARNING"
    assert data["event"] == "warning_event"