
import json
import logging

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from tools.registry import ToolRegistry


logger = logging.getLogger(__name__)


# =====================================================
# 1. LLM 抽象接口
# =====================================================

class LLMClient(Protocol):

    async def acomplete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ...


# =====================================================
# 2. Agent 异常类型
# =====================================================

class InvalidModelResponse(Exception):
    pass


class MaxRoundsExceeded(Exception):
    pass


class RepeatedToolCall(Exception):
    pass


class LLMCallFailed(Exception):
    pass


# =====================================================
# 3. 正常执行结果
# =====================================================

@dataclass
class AgentRunResult:
    answer: str
    messages: list[dict[str, Any]]
    model_calls: int
    tool_requests: int


# =====================================================
# 4. 工具调用结构及 ID 校验
# =====================================================

def _validate_tool_calls(
    tool_calls: list[Any],
    used_ids: set[str],
) -> set[str]:

    current_ids: set[str] = set()

    for call in tool_calls:

        if (
            not isinstance(call, dict)
            or call.get("type") != "function"
        ):
            raise InvalidModelResponse(
                "工具调用结构不正确"
            )

        call_id = call.get("id")
        fn = call.get("function")

        if (
            not isinstance(call_id, str)
            or not call_id.strip()
        ):
            raise InvalidModelResponse(
                "工具调用 ID 缺失"
            )

        if call_id in used_ids or call_id in current_ids:
            raise InvalidModelResponse(
                "工具调用 ID 重复"
            )

        if (
            not isinstance(fn, dict)
            or not isinstance(fn.get("name"), str)
            or not fn["name"].strip()
            or not isinstance(fn.get("arguments"), str)
        ):
            raise InvalidModelResponse(
                "工具名称或参数格式不正确"
            )

        current_ids.add(call_id)

    return current_ids


# =====================================================
# 5. 生成工具调用特征
# =====================================================

def _tool_signature(
    call: dict[str, Any],
) -> tuple[str, str]:

    fn = call["function"]
    raw = fn["arguments"]

    try:
        parsed = json.loads(raw)

    except json.JSONDecodeError:
        # 非法 JSON 仍交由 Tool Registry 分类处理。
        normalized = "raw:" + raw

    else:
        # 排序键名，避免字段顺序影响重复判断。
        normalized = json.dumps(
            parsed,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    return (
        fn["name"],
        normalized,
    )


# =====================================================
# 6. Agent Loop 主函数
# =====================================================

async def agent_run(
    *,
    llm: LLMClient,
    registry: ToolRegistry,
    messages: list[dict[str, Any]],
    allowed_tools: set[str],
    max_rounds: int = 8,
    repeat_limit: int = 3,
) -> AgentRunResult:

    if max_rounds < 1:
        raise ValueError(
            "max_rounds 必须大于等于 1"
        )

    if repeat_limit < 2:
        raise ValueError(
            "repeat_limit 必须大于等于 2"
        )

    # 本次运行单独维护消息历史与授权集合
    history = deepcopy(messages)
    authorized_tools = set(allowed_tools)

    # 只向模型暴露当前允许的工具
    schemas = [
        item
        for item in registry.describe_for_llm()
        if item["function"]["name"] in authorized_tools
    ]

    used_call_ids: set[str] = set()

    # 记录相同工具与参数出现的次数
    signature_counts: Counter[
        tuple[str, str]
    ] = Counter()

    tool_requests = 0

    # =================================================
    # 开始 Agent Loop
    # =================================================

    for round_no in range(1, max_rounds + 1):

        logger.info(
            "agent.llm.request round=%s",
            round_no,
        )

        # 1. 发起 LLM 请求
        try:
            response = await llm.acomplete(
                messages=deepcopy(history),
                tools=deepcopy(schemas),
            )

        except Exception as exc:
            logger.warning(
                "agent.llm.failed error_type=%s",
                type(exc).__name__,
            )

            raise LLMCallFailed(
                "LLM 请求或响应适配失败"
            ) from exc

        # 2. 验证 Assistant 响应
        if (
            not isinstance(response, dict)
            or response.get("role") != "assistant"
        ):
            raise InvalidModelResponse(
                "模型响应不是有效的 Assistant 消息"
            )

        calls = response.get("tool_calls")

        if calls is None:
            calls = []

        if not isinstance(calls, list):
            raise InvalidModelResponse(
                "tool_calls 必须是列表"
            )

        # 3. 模型提出工具调用
        if calls:

            current_ids = _validate_tool_calls(
                calls,
                used_call_ids,
            )

            # 最后一轮不允许再产生未处理的工具调用
            if round_no == max_rounds:

                logger.warning(
                    "agent.max_rounds_reached limit=%s",
                    max_rounds,
                )

                raise MaxRoundsExceeded(
                    "模型调用达到上限，末轮工具调用未执行"
                )

            # 4. 在真正执行工具前检查重复调用
            proposed = signature_counts.copy()

            for call in calls:

                signature = _tool_signature(call)

                proposed[signature] += 1

                if proposed[signature] >= repeat_limit:

                    logger.warning(
                        "agent.repeated_call tool=%s",
                        signature[0],
                    )

                    raise RepeatedToolCall(
                        "检测到同一工具与参数重复调用过多"
                    )

            # 只有本轮调用全部通过检查后，才更新状态
            signature_counts = proposed
            used_call_ids.update(current_ids)

            # 5. 先保存 Assistant 工具调用消息
            history.append({
                "role": "assistant",
                "content": response.get("content"),
                "tool_calls": deepcopy(calls),
            })

            # 6. 顺序执行工具
            for call in calls:

                fn = call["function"]

                result = await registry.execute(
                    name=fn["name"],
                    arguments_json=fn["arguments"],
                    allowed_tools=authorized_tools,
                )

                tool_requests += 1

                logger.info(
                    "agent.tool.result "
                    "round=%s tool=%s call_id=%s ok=%s",
                    round_no,
                    fn["name"],
                    call["id"],
                    result.get("ok"),
                )

                # 工具结果与当前调用 ID 配对
                history.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                })

            # 7. 携带更新后的消息历史继续请求模型
            continue

        # 8. 没有工具调用，检查最终回答
        content = response.get("content")

        if (
            not isinstance(content, str)
            or not content.strip()
        ):
            raise InvalidModelResponse(
                "没有工具调用，也没有有效的最终回答"
            )

        history.append({
            "role": "assistant",
            "content": content,
        })

        logger.info(
            "agent.completed "
            "model_calls=%s tool_requests=%s",
            round_no,
            tool_requests,
        )

        return AgentRunResult(
            answer=content,
            messages=history,
            model_calls=round_no,
            tool_requests=tool_requests,
        )

    raise MaxRoundsExceeded(
        "模型请求次数达到上限"
    )
