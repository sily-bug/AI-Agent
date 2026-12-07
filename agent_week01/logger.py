import json
import logging
from datetime import datetime, timezone
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parent / "logs"


class JsonlFormatter(logging.Formatter):
    """将日志记录转换为一行 JSON。"""

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc
            ).isoformat(timespec="milliseconds"),

            "level": record.levelname,
            "event": record.getMessage(),

            "request_id": getattr(record, "request_id", None),
            "tool": getattr(record, "tool", None),
            "success": getattr(record, "success", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "error_type": getattr(record, "error_type", None),
        }
                # 如果日志记录中包含异常信息，则附加 traceback
        if record.exc_info:
            data["traceback"] = self.formatException(
                record.exc_info
            )

        return json.dumps(data, ensure_ascii=False)
     
def setup_tool_logger(
    log_file: Path | None = None,
    level: str = "INFO"
) -> logging.Logger:
    """初始化工具调用日志记录器。"""

    if log_file is None:
        log_file = LOG_DIR / "tool_calls.jsonl"

    log_file = Path(log_file).resolve()

    # 确保日志目录存在
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # 获取指定名称的 Logger
    logger = logging.getLogger("agent.tool_calls")

    logger.setLevel(level)
    logger.propagate = False

    # 避免重复初始化时添加重复的文件处理器
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            if Path(handler.baseFilename) == log_file:
                return logger

            logger.removeHandler(handler)
            handler.close()

    # 创建文件处理器
    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8"
    )

    # 设置 JSONL 格式
    file_handler.setFormatter(JsonlFormatter())

    logger.addHandler(file_handler)

    return logger