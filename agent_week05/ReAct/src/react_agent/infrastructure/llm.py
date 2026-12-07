"""模拟 LLM 和 OpenAI 兼容 HTTP 模型适配器。"""

from __future__ import annotations

import copy
import json

import httpx

from ..domain.errors import AgentError

from ..domain.models import (
    ModelDecision,
    ToolCall,
)

from .http import request_json


class ScriptedLLM:

    def __init__(self, *responses):
        self.responses = list(responses)

        self.inputs: list[
            list[dict]
        ] = []

        self.calls = 0

    async def generate(
        self,
        messages: list[dict],
    ):

        self.calls += 1

        self.inputs.append(
            copy.deepcopy(messages)
        )

        if not self.responses:
            raise AgentError(
                "MODEL_SCRIPT_EXHAUSTED"
            )

        item = self.responses.pop(0)

        if isinstance(
            item,
            Exception,
        ):
            raise item

        return item


class OpenAICompatibleLLM:
    """
    适配支持 chat/completions
    和 tool_calls 的 HTTP 模型服务。

    当前一次模型决策只支持一个工具调用。
    """

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str,
        registry,
    ):

        self.client = client

        self.url = (
            base_url.rstrip("/")
            + "/chat/completions"
        )

        self.api_key = api_key
        self.model = model
        self.registry = registry

    async def generate(
        self,
        messages: list[dict],
    ) -> ModelDecision:

        raw = await request_json(
            self.client,
            "POST",
            self.url,
            json_body={
                "model": self.model,
                "messages": messages,
                "tools": self.registry.schemas(),
                "tool_choice": "auto",
            },
            headers={
                "Authorization": (
                    f"Bearer {self.api_key}"
                )
            },
        )

        try:
            msg = raw["choices"][0]["message"]

            tool_calls = (
                msg.get("tool_calls")
                or []
            )

            if len(tool_calls) > 1:
                raise AgentError(
                    "PARALLEL_TOOL_CALLS_UNSUPPORTED"
                )

            if tool_calls:

                call = tool_calls[0]

                args = json.loads(
                    call["function"]["arguments"]
                )

                if not isinstance(args, dict):
                    raise AgentError(
                        "INVALID_MODEL_RESPONSE"
                    )

                return ModelDecision(
                    tool_call=ToolCall(
                        call["id"],
                        call["function"]["name"],
                        args,
                    )
                )

            content = msg.get("content")

            if (
                not isinstance(
                    content,
                    str,
                )
                or not content.strip()
            ):
                raise AgentError(
                    "INVALID_MODEL_RESPONSE"
                )

            return ModelDecision(
                final_text=content
            )

        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as exc:
            raise AgentError(
                "INVALID_MODEL_RESPONSE"
            ) from exc