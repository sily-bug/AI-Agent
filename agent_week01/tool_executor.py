from tool_schemas import (
    CalculatorArgs,
    SearchArgs,
    FileReaderArgs
)
import sys
import logging
import json
from pathlib import Path
from pydantic import ValidationError
import time
from uuid import uuid4

from config import load_config
from logger import setup_tool_logger
def calculator(
    operation: str,
    a: float,
    b: float
) -> float:
    """执行基础数学运算。"""

    if operation == "add":
        return a + b

    if operation == "subtract":
        return a - b

    if operation == "multiply":
        return a * b

    if operation == "divide":
        if b == 0:
            raise ZeroDivisionError("除数不能为0")

        return a / b

    raise ValueError(f"不支持的运算类型: {operation}")


# 本项目唯一允许读取的目录
WORKSPACE_ROOT = Path(__file__).resolve().parent / "workspace"


def resolve_readable_file(file_path: str) -> Path:
    """检查文件的实际路径是否位于允许目录内。"""

    # 1. 获取允许目录的绝对真实路径
    root = WORKSPACE_ROOT.resolve(strict=True)

    # 2. 将用户提供的相对路径拼接到允许目录
    #    并解析路径中的符号链接
    target = (root / file_path).resolve(strict=True)

    # 3. 检查目标是否仍然位于允许目录内
    if not target.is_relative_to(root):
        raise PermissionError(
            "禁止访问允许目录之外的文件"
        )

    # 4. 只允许读取普通文件
    if not target.is_file():
        raise IsADirectoryError(
            "目标不是普通文件"
        )

    return target

def read_file(
    file_path: str,
    encoding: str,
    max_chars: int
) -> dict:
    """读取 workspace 内的文本文件。"""

    # 1. 验证真实路径
    target = resolve_readable_file(file_path)

    # 2. 读取文件
    with target.open(
        "r",
        encoding=encoding
    ) as f:
        content = f.read(max_chars)

    # 3. 返回结构化结果
    return {
        "file_path": file_path,
        "content": content
    }

# 当前搜索工具管理的本地文档
SEARCH_DOCUMENTS = [
    {
        "title": "Agent 基础",
        "file_path": "docs/agent.txt"
    },
    {
        "title": "Python 工程基础",
        "file_path": "docs/python.txt"
    },
    {
        "title": "Pydantic 参数校验",
        "file_path": "docs/pydantic.txt"
    }
]


def search(query: str, top_k: int) -> list[dict]:
    """在本地示例文档中搜索关键词。"""

    results = []

    # 转换为小写，便于不区分大小写的匹配
    keywords = query.casefold().split()

    for document in SEARCH_DOCUMENTS:

        # 1. 安全获取文档路径
        target = resolve_readable_file(
            document["file_path"]
        )

        # 2. 读取示例文档内容
        with target.open(
            "r",
            encoding="utf-8"
        ) as f:
            content = f.read(4096)

        # 3. 拼接标题和内容作为搜索范围
        searchable_text = (
            document["title"] + " " + content
        ).casefold()

        # 4. 判断是否包含全部搜索关键词
        if all(
            word in searchable_text
            for word in keywords
        ):
            results.append({
                "title": document["title"],
                "file_path": document["file_path"],
                "snippet": content[:150]
            })

        # 5. 达到结果数量限制后停止
        if len(results) >= top_k:
            break

    return results

TOOLS = {
    "calculator": (CalculatorArgs, calculator),
    "search": (SearchArgs, search),
    "file_reader": (FileReaderArgs, read_file)
}

def _execute_tool_call_impl(tool_call: dict) -> dict:
    """统一的 Agent 工具调用入口。"""

    # 1. 检查工具调用结构
    if not isinstance(tool_call, dict):
        return {
            "success": False,
            "error_type": "InvalidToolCall"
        }

    # 2. 查找工具
    name = tool_call.get("name")

    if not isinstance(name, str) or name not in TOOLS:
        return {
            "success": False,
            "error_type": "ToolNotFound"
        }

    model_class, tool_func = TOOLS[name]

    # 3. 检查并解析 JSON 参数
    raw_args = tool_call.get("arguments")

    if not isinstance(raw_args, str):
        return {
            "success": False,
            "error_type": "InvalidArguments"
        }

    try:
        data = json.loads(raw_args)
    except json.JSONDecodeError:
        return {
            "success": False,
            "error_type": "InvalidJSON"
        }

    # 4. 检查顶层数据结构
    if not isinstance(data, dict):
        return {
            "success": False,
            "error_type": "InvalidArguments"
        }

    # 5. 使用 Pydantic 校验参数
    try:
        args = model_class.model_validate(data)

    except ValidationError as e:
        details = []

        for error in e.errors(
            include_input=False,
            include_url=False
        ):
            details.append({
                "field": ".".join(
                    map(str, error["loc"])
                ),
                "type": error["type"],
                "message": error["msg"]
            })

        return {
            "success": False,
            "error_type": "ValidationError",
            "details": details
        }

    # 6. 执行工具
        # 6. 执行工具
    try:
        result = tool_func(**args.model_dump())

    except ZeroDivisionError:
        return {
            "success": False,
            "error_type": "ZeroDivisionError"
        }

    except PermissionError:
        return {
            "success": False,
            "error_type": "FileAccessDenied"
        }

    except FileNotFoundError:
        return {
            "success": False,
            "error_type": "FileNotFound"
        }

    except IsADirectoryError:
        return {
            "success": False,
            "error_type": "InvalidFileType"
        }

    except UnicodeError:
        return {
            "success": False,
            "error_type": "FileEncodingError"
        }



    # 7. 返回执行结果
    return {
        "success": True,
        "tool": name,
        "result": result
    }

def execute_tool_call(
    tool_call: dict,
    request_id: str | None = None
) -> dict:
    """执行工具调用，记录耗时、日志及未知异常。"""

    if request_id is None:
        request_id = f"req_{uuid4().hex}"

    tool_name = None

    if isinstance(tool_call, dict):
        tool_name = tool_call.get("name")

    # 开始计时
    start_time = time.perf_counter()

    try:
        # 执行原有工具逻辑
        response = _execute_tool_call_impl(tool_call)

    except Exception:
        # 进入这里说明出现了未预料的程序异常
        duration_ms = round(
            (time.perf_counter() - start_time) * 1000,
            3
        )

        try:
            config = load_config()

            logger = setup_tool_logger(
                level=config.log_level
            )

            # 必须在 except 中记录 traceback
            logger.exception(
                "tool_execution_exception",
                extra={
                    "request_id": request_id,
                    "tool": tool_name,
                    "success": False,
                    "duration_ms": duration_ms,
                    "error_type": "ToolExecutionError"
                }
            )

        except Exception as log_exc:
            print(
                f"日志系统故障: {type(log_exc).__name__}",
                file=sys.stderr
            )

        # 不向调用者暴露内部 traceback
        response = {
            "success": False,
            "error_type": "ToolExecutionError"
        }

    # 计算执行耗时
    duration_ms = round(
        (time.perf_counter() - start_time) * 1000,
        3
    )

    log_level = (
        logging.INFO
        if response["success"]
        else logging.WARNING
    )

    # 记录工具调用结束事件
    try:
        config = load_config()

        logger = setup_tool_logger(
            level=config.log_level
        )

        logger.log(
            log_level,
            "tool_call_finished",
            extra={
                "request_id": request_id,
                "tool": tool_name,
                "success": response["success"],
                "duration_ms": duration_ms,
                "error_type": response.get("error_type")
            }
        )

    except Exception as log_exc:
        print(
            f"日志系统故障: {type(log_exc).__name__}",
            file=sys.stderr
        )

    return response