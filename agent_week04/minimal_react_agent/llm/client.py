
from typing import Any


class LLMAdapterError(Exception):
    """真实 LLM 响应无法转换为有效 Agent 消息。"""
    pass


class Week3ToolCallingAdapter:
    """
    将第三周 UnifiedLLMClient 适配为第四周 Agent Loop 接口。

    复用：
        - 第三周初始化的 AsyncOpenAI
        - 第三周的模型配置
        - 已配置的 API 地址、密钥和 SDK 网络能力

    输出：
        - 第四周 Agent Loop 需要的 Assistant 消息 dict
    """

    def __init__(
        self,
        week3_client: Any,
        *,
        max_tokens: int = 512,
    ):
        if max_tokens < 1:
            raise ValueError("max_tokens 必须大于等于 1")

        self.week3_client = week3_client
        self.max_tokens = max_tokens

    async def acomplete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:

        # 1. 构造真实模型请求
        request = {
            "model": self.week3_client.config.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "extra_body": {
                "thinking": {
                    "type": "disabled"
                }
            },
        }

        temperature = getattr(
            self.week3_client.config,
            "temperature",
            None,
        )

        if temperature is not None:
            request["temperature"] = temperature

        # 2. 只有存在可用工具时，才传递 tools
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"

        # 3. 复用第三周已经初始化的异步 SDK 客户端
        completion = await (
            self.week3_client
            .async_client
            .chat
            .completions
            .create(**request)
        )

        # 4. 校验响应是否包含有效 choice
        if not completion.choices:
            raise LLMAdapterError(
                "LLM 未返回任何 choices"
            )

        choice = completion.choices[0]

        if choice.finish_reason == "length":
            raise LLMAdapterError(
                "模型输出达到 Token 上限，响应可能不完整"
            )

        if choice.finish_reason not in ("stop", "tool_calls"):
            raise LLMAdapterError(
                f"模型异常结束：{choice.finish_reason}"
            )

        message = choice.message

        if message.role != "assistant":
            raise LLMAdapterError(
                "模型未返回 Assistant 消息"
            )

        # 5. 将 SDK 工具调用对象标准化为字典
        normalized_calls = []

        for call in message.tool_calls or []:
            if call.type != "function":
                raise LLMAdapterError(
                    "不支持的工具调用类型"
                )

            normalized_calls.append({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            })

        # 6. 转为 Agent Loop 所需的标准结构
        result = {
            "role": "assistant",
            "content": message.content,
        }

        if normalized_calls:
            result["tool_calls"] = normalized_calls

        # 这里只做响应适配，不执行工具
        return result
