from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, ValidationError

from schemas.tool import (
    CalculatorArgs, SearchArgs, TimeArgs
)
from tools.calculator import calculator
from tools.search_mock import search_mock
from tools.time_mock import time_mock


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[..., Awaitable[dict[str, Any]]]


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition):
        if definition.name in self._tools:
            raise ValueError("DuplicateTool")

        self._tools[definition.name] = definition

    def describe_for_llm(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.args_model.model_json_schema()
                }
            }
            for spec in self._tools.values()
        ]

    async def execute(
        self,
        name: str,
        arguments_json: str,
        allowed_tools: set[str]
    ) -> dict:
        spec = self._tools.get(name)

        if spec is None:
            return self._error(name, "ToolNotFound")

        if name not in allowed_tools:
            return self._error(name, "ToolNotAllowed")

        try:
            args = spec.args_model.model_validate_json(
                arguments_json
            )
        except ValidationError as exc:
            error_types = {
                item["type"] for item in exc.errors()
            }
            error_type = (
                "MalformedJSON"
                if "json_invalid" in error_types
                else "InvalidToolArguments"
            )
            return self._error(name, error_type)

        try:
            data = await spec.handler(args)
            return {
                "ok": True,
                "tool_name": name,
                "data": data
            }
        except ZeroDivisionError:
            return self._error(name, "DivisionByZero")
        except Exception:
            return self._error(name, "ToolExecutionError")

    @staticmethod
    def _error(name: str, error_type: str) -> dict:
        return {
            "ok": False,
            "tool_name": name,
            "error": {"type": error_type}
        }


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(ToolDefinition(
        name="calculator",
        description="执行加减乘除计算",
        args_model=CalculatorArgs,
        handler=calculator
    ))

    registry.register(ToolDefinition(
        name="search_mock",
        description="查询模拟商品库存",
        args_model=SearchArgs,
        handler=search_mock
    ))

    registry.register(ToolDefinition(
        name="time_mock",
        description="查询固定的模拟时间",
        args_model=TimeArgs,
        handler=time_mock
    ))

    return registry