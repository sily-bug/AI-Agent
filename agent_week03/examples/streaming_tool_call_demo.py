"""Week03 Day4: DeepSeek streaming tool calls with multi-tool aggregation.

Place in agent_week03/examples/ and run from the project root:
    python -m examples.streaming_tool_call_demo

Reuses the validated tools and executor from examples.tool_calling_demo.
A real DeepSeek request incurs token costs.
"""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

from examples.tool_calling_demo import EXPECTED_TOOLS, TOOLS, run_one_tool_call
from llm_client.client import LLMConfig, UnifiedLLMClient


@asynccontextmanager
async def _stream_scope(llm, params):
    """Unified clients use reliable admission; retain SDK-only fake injection."""
    managed = getattr(llm, "amanaged_stream", None)
    if managed is not None:
        async with managed(**params) as stream:
            yield stream
    else:
        # Legacy SDK-shaped fakes used by the original day-4 boundary tests.
        stream = await llm.async_client.chat.completions.create(**params)
        try:
            yield stream
        finally:
            await stream.close()


async def receive_streamed_round(
    llm: UnifiedLLMClient,
    messages: list[dict[str, Any]],
    tool_choice: str,
) -> tuple[str, str, list[dict[str, Any]], int | None]:
    """Read one whole stream; return finish reason, text, tool calls, token usage.

    IMPORTANT: no tool is executed until the stream is fully consumed.
    """
    params = dict(
        model=llm.config.model,
        messages=messages,
        tools=TOOLS,
        tool_choice=tool_choice,
        temperature=0.2,
        max_tokens=512,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"thinking": {"type": "disabled"}},
    )

    async with _stream_scope(llm, params) as stream:
        text_parts: list[str] = []
        tool_buffers: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage = None

        async for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = chunk_usage

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if delta.content:
                text_parts.append(delta.content)
                # Stream only the final natural-language answer in this demo.
                if tool_choice == "auto":
                    print(delta.content, end="", flush=True)

            for fragment in delta.tool_calls or []:
                idx = fragment.index
                if idx is None or idx < 0:
                    raise RuntimeError(f"Invalid tool-call index: {idx}")
                slot = tool_buffers.setdefault(
                    idx,
                    {"id": None, "type": "function", "name": None, "pieces": []},
                )

                if fragment.id:
                    if slot["id"] is not None and slot["id"] != fragment.id:
                        raise RuntimeError(f"Conflicting call IDs at index {idx}")
                    slot["id"] = fragment.id

                if fragment.type:
                    if fragment.type != "function":
                        raise RuntimeError(f"Unsupported tool type: {fragment.type}")
                    slot["type"] = fragment.type

                if fragment.function is not None:
                    function = fragment.function
                    if function.name:
                        if slot["name"] is not None and slot["name"] != function.name:
                            raise RuntimeError(f"Conflicting names at index {idx}")
                        slot["name"] = function.name
                    if function.arguments:
                        slot["pieces"].append(function.arguments)

            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

        if finish_reason is None:
            raise RuntimeError("Stream ended without finish_reason; do not treat as complete")

        calls: list[dict[str, Any]] = []
        for idx, slot in sorted(tool_buffers.items()):
            if not slot["id"] or not slot["name"]:
                raise RuntimeError(f"Incomplete tool metadata at index {idx}")
            raw_arguments = "".join(slot["pieces"])
            if not raw_arguments:
                raise RuntimeError(f"Missing tool arguments at index {idx}")
            print(
                f"\n[tool_call index={idx}] id={slot['id']}, "
                f"name={slot['name']}, fragments={len(slot['pieces'])}, "
                f"arguments={raw_arguments}",
                flush=True,
            )
            calls.append(
                {
                    "id": slot["id"],
                    "type": slot["type"],
                    "function": {"name": slot["name"], "arguments": raw_arguments},
                }
            )

        if finish_reason == "tool_calls" and not calls:
            raise RuntimeError("finish_reason=tool_calls but no tool calls were received")
        if finish_reason != "tool_calls" and calls:
            raise RuntimeError(f"Tool calls appeared but finish_reason={finish_reason}")

        return (
            finish_reason,
            "".join(text_parts),
            calls,
            usage.total_tokens if usage is not None else None,
        )


async def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY in project .env")

    llm = UnifiedLLMClient(api_key=api_key, config=LLMConfig(max_tokens=512))
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "你是计算助手。必须使用提供的真实工具完成乘法和加法，不要自行心算。"
                "请分别调用 multiply 和 add，获得两个工具的结果后，再用中文回答。"
            ),
        },
        {
            "role": "user",
            "content": "分别调用 multiply 计算12×8、add 计算35+17，然后告诉我两个结果。",
        },
    ]

    completed: set[str] = set()
    total_tokens: int | None = 0

    try:
        for round_number in range(1, 7):
            tool_choice = (
                "required" if not EXPECTED_TOOLS.issubset(completed) else "auto"
            )
            print(f"\n===== 流式第 {round_number} 轮 ({tool_choice}) =====", flush=True)

            finish_reason, text, calls, used = await receive_streamed_round(
                llm, messages, tool_choice
            )
            if used is None:
                total_tokens = None  # Unknown != 0
            elif total_tokens is not None:
                total_tokens += used
            print(f"\n[DeepSeek] finish_reason={finish_reason}", flush=True)

            if finish_reason == "tool_calls":
                messages.append(
                    {"role": "assistant", "content": text or None, "tool_calls": calls}
                )

                # Reuse the same validated, allow-listed executor as the non-streaming demo.
                # SimpleNamespace adapts reconstructed dict fields to its SDK-style input.
                sdk_style_calls = [
                    SimpleNamespace(
                        id=call["id"],
                        function=SimpleNamespace(**call["function"]),
                    )
                    for call in calls
                ]
                results = await asyncio.gather(
                    *(run_one_tool_call(call) for call in sdk_style_calls)
                )
                for name, success, tool_message in results:
                    messages.append(tool_message)
                    if success:
                        completed.add(name)
                continue

            if finish_reason == "stop":
                if not EXPECTED_TOOLS.issubset(completed):
                    raise RuntimeError(
                        f"Model stopped before required tools succeeded: "
                        f"{EXPECTED_TOOLS - completed}"
                    )
                messages.append({"role": "assistant", "content": text})
                print("\n===== 最终流式回答 =====")
                print(text)
                print(f"\n总 Token: {total_tokens if total_tokens is not None else '未知'}")
                print("执行成功的工具:", ", ".join(sorted(completed)))
                return

            # Includes length, content_filter, aborted, resource errors, etc.
            raise RuntimeError(f"Stream ended with unexpected finish_reason={finish_reason}")

        raise RuntimeError("Maximum 6 model turns reached without final answer")
    finally:
        llm.close()
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
