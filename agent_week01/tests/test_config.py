import pytest
from pydantic import ValidationError

import config


def test_config_from_env_file(tmp_path, monkeypatch):
    # 创建临时 .env 文件
    env_file = tmp_path / ".env"

    env_file.write_text(
        "LOG_LEVEL=WARNING\n"
        "MAX_TOOL_RETRIES=3\n",
        encoding="utf-8"
    )

    # 将配置文件路径临时替换为测试文件
    monkeypatch.setattr(
        config,
        "ENV_FILE",
        env_file
    )

    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("MAX_TOOL_RETRIES", raising=False)

    settings = config.load_config()

    assert settings.log_level == "WARNING"
    assert settings.max_tool_retries == 3


def test_system_env_priority(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"

    env_file.write_text(
        "LOG_LEVEL=INFO\n"
        "MAX_TOOL_RETRIES=2\n",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        config,
        "ENV_FILE",
        env_file
    )

    # 系统环境变量优先于 .env
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("MAX_TOOL_RETRIES", "4")

    settings = config.load_config()

    assert settings.log_level == "DEBUG"
    assert settings.max_tool_retries == 4


def test_invalid_log_level(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "TRACE")

    with pytest.raises(ValidationError):
        config.load_config()


def test_invalid_retry_count(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.setenv("MAX_TOOL_RETRIES", "100")

    with pytest.raises(ValidationError):
        config.load_config()