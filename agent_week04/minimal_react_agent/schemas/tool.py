from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class StrictArgs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class CalculatorArgs(StrictArgs):
    a: float = Field(allow_inf_nan=False)
    b: float = Field(allow_inf_nan=False)

    operation: Literal[
        "add", "subtract", "multiply", "divide"
    ]


class SearchArgs(StrictArgs):
    query: str = Field(min_length=1, max_length=200)


class TimeArgs(StrictArgs):
    timezone: Literal[
        "Asia/Shanghai",
        "Asia/Tokyo"
    ]