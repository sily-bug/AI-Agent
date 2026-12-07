import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field


# 获取当前项目根目录中的 .env 文件
ENV_FILE = Path(__file__).resolve().parent / ".env"


class AppConfig(BaseModel):
    """Agent 项目运行配置。"""

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL"
    ] = "INFO"

    max_tool_retries: int = Field(
        default=2,
        ge=0,
        le=5
    )


def load_config() -> AppConfig:
    """读取环境配置并使用 Pydantic 校验。"""

    # 1. 读取 .env 文件
    file_config = dotenv_values(ENV_FILE)

    # 2. 优先读取系统环境变量
    raw_config = {
        "log_level": os.getenv(
            "LOG_LEVEL",
            file_config.get("LOG_LEVEL") or "INFO"
        ),

        "max_tool_retries": os.getenv(
            "MAX_TOOL_RETRIES",
            file_config.get("MAX_TOOL_RETRIES") or "2"
        )
    }

    # 3. Pydantic 类型转换与校验
    config = AppConfig.model_validate(raw_config)

    return config