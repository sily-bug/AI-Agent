import argparse
import json
import sys

from pathlib import Path
from uuid import uuid4

from tool_executor import execute_tool_call


def make_tool_call(name: str, arguments: dict) -> dict:
    """构造模拟 LLM 工具调用请求。"""

    return {
        "name": name,
        "arguments": json.dumps(
            arguments,
            ensure_ascii=False
        )
    }


def run_demo(request_id: str | None = None) -> list[dict]:
    """运行四个演示案例。"""

    if request_id is None:
        request_id = f"req_demo_{uuid4().hex}"

    cases = [
        make_tool_call(
            "calculator",
            {
                "operation": "multiply",
                "a": 3,
                "b": 4
            }
        ),
        make_tool_call(
            "search",
            {
                "query": "Agent",
                "top_k": 2
            }
        ),
        make_tool_call(
            "file_reader",
            {
                "file_path": "docs/agent.txt",
                "max_chars": 100
            }
        ),
        make_tool_call(
            "file_reader",
            {
                "file_path": "../.env"
            }
        )
    ]

    responses = []

    for tool_call in cases:
        response = execute_tool_call(
            tool_call,
            request_id=request_id
        )

        responses.append(response)

        print(json.dumps(
            {
                "request_id": request_id,
                "response": response
            },
            ensure_ascii=False
        ))

    return responses


def main(argv: list[str] | None = None) -> int:
    """项目命令行入口。"""

    parser = argparse.ArgumentParser(
        description="Agent 工具执行演示"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--demo",
        action="store_true",
        help="运行完整演示"
    )

    group.add_argument(
        "--input",
        type=Path,
        help="指定工具调用 JSON 文件"
    )

    parser.add_argument(
        "--request-id",
        type=str,
        default=None,
        help="指定请求 ID"
    )

    args = parser.parse_args(argv)

    # 演示模式
    if args.demo:
        run_demo(request_id=args.request_id)
        return 0

    # 单次工具调用模式
    try:
        tool_call = json.loads(
            args.input.read_text(encoding="utf-8")
        )

    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        print(
            json.dumps({
                "success": False,
                "error_type": type(exc).__name__
            }),
            file=sys.stderr
        )
        return 2

    response = execute_tool_call(
        tool_call,
        request_id=args.request_id
    )

    print(json.dumps(
        response,
        ensure_ascii=False,
        indent=2
    ))

    return 0 if response["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())