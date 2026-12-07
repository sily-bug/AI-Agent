from pydantic import BaseModel, Field
from typing import Literal
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, field_validator

class SearchArgs(BaseModel):
    """搜索工具的输入参数模型。"""

    query: str = Field(
        min_length=2,
        max_length=100,
        description="搜索关键词"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="返回的搜索结果数量"
    )

class CalculatorArgs(BaseModel):
    """计算器工具的输入参数模型。"""

    operation: Literal[
        "add",
        "subtract",
        "multiply",
        "divide"
    ] = Field(
        description="运算类型"
    )

    a: float = Field(
        description="第一个操作数"
    )

    b: float = Field(
        description="第二个操作数"
    )


class FileReaderArgs(BaseModel):
    """文件读取工具的输入参数模型。"""

    file_path: str = Field(
        min_length=1,
        max_length=255,
        description="允许读取目录内的相对文件路径"
    )

    encoding: Literal[
        "utf-8",
        "utf-8-sig",
        "gbk"
    ] = Field(
        default="utf-8",
        description="文件编码格式"
    )

    max_chars: int = Field(
        default=2000,
        ge=1,
        le=10000,
        description="最大读取字符数"
    )

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:

        # 拒绝绝对路径及反斜杠路径
        if value.startswith("/") or "\\" in value:
            raise ValueError(
                "文件路径必须是使用 / 分隔的相对路径"
            )

        # 拒绝 .. 目录穿越
        path = PurePosixPath(value)

        if ".." in path.parts:
            raise ValueError(
                "文件路径不允许包含 .. 目录"
            )

        # 拒绝空字节
        if "\x00" in value:
            raise ValueError(
                "文件路径不允许包含空字节"
            )

        return value