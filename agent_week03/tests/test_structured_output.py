"""Day 5: one-shot, offline tests for Structured Outputs.

Place at tests/test_structured_output.py and run:
    python -m pytest -q tests/test_structured_output.py

No DeepSeek API request is made. These tests target the public helpers and methods
added to llm_client/client.py during Day 5.
"""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from llm_client.client import (
    StructuredOutputError,
    UnifiedLLMClient,
    build_structured_messages,
    parse_structured_response,
)


class Issue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Literal["login", "performance", "other"]
    description: str = Field(min_length=1)


class FeedbackAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sentiment: Literal["positive", "neutral", "negative"]
    confidence: float = Field(ge=0, le=1)
    issues: list[Issue]
    needs_follow_up: bool


GOOD_JSON = (
    '{"sentiment":"negative","confidence":0.8,"issues":'
    '[{"category":"login","description":"登录失败"}],'
    '"needs_follow_up":true}'
)


def response(content=GOOD_JSON, finish_reason="stop", usage=True):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            finish_reason=finish_reason,
            message=SimpleNamespace(content=content),
        )],
        usage=(
            SimpleNamespace(prompt_tokens=12, completion_tokens=30, total_tokens=42)
            if usage else None
        ),
    )


def fake_client():
    """Bypass real SDK clients: the tests must not use credentials or network."""
    client = object.__new__(UnifiedLLMClient)
    client.config = SimpleNamespace(
        model="deepseek-flash", temperature=0.2, max_tokens=400,
    )
    return client


def test_valid_nested_output_and_token_statistics():
    result = parse_structured_response(response(), FeedbackAnalysis)
    assert isinstance(result.data, FeedbackAnalysis)
    assert result.data.issues[0].category == "login"
    assert result.data.needs_follow_up is True
    assert result.total_tokens == 42
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 30
    assert result.raw_content == GOOD_JSON


def test_missing_usage_is_unknown_not_zero():
    result = parse_structured_response(response(usage=False), FeedbackAnalysis)
    assert result.total_tokens is None
    assert result.prompt_tokens is None
    assert result.completion_tokens is None


@pytest.mark.parametrize("content", [None, "", "   \n  "])
def test_empty_content_is_rejected(content):
    with pytest.raises(StructuredOutputError, match="空"):
        parse_structured_response(response(content=content), FeedbackAnalysis)


def test_length_truncation_rejected_even_with_valid_json():
    with pytest.raises(StructuredOutputError, match="length"):
        parse_structured_response(
            response(finish_reason="length"), FeedbackAnalysis
        )


def test_invalid_json_is_rejected():
    with pytest.raises(StructuredOutputError):
        parse_structured_response(response(content='{ "sentiment":'), FeedbackAnalysis)


@pytest.mark.parametrize("bad_json", [
    GOOD_JSON.replace('"confidence":0.8', '"confidence":1.5'),
    GOOD_JSON.replace('"category":"login"', '"category":"billing"'),
    GOOD_JSON.replace('"needs_follow_up":true',
                      '"needs_follow_up":true,"extra":"unexpected"'),
])
def test_pydantic_constraint_violations_are_rejected(bad_json):
    with pytest.raises(StructuredOutputError):
        parse_structured_response(response(content=bad_json), FeedbackAnalysis)


def test_no_choices_is_rejected():
    with pytest.raises(StructuredOutputError, match="Choice"):
        parse_structured_response(SimpleNamespace(choices=[], usage=None), FeedbackAnalysis)


def test_schema_prompt_does_not_modify_original_messages():
    original = [{"role": "user", "content": "分析登录问题"}]
    prepared = build_structured_messages(original, FeedbackAnalysis)
    assert len(original) == 1
    assert len(prepared) == 2
    assert prepared[0]["role"] == "system"
    assert "JSON" in prepared[0]["content"]
    assert "sentiment" in prepared[0]["content"]
    assert prepared[1] == original[0]


def test_sync_method_calls_json_mode_and_validates():
    client = fake_client()
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return response()

    client.sync_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = client.complete_structured(
        [{"role": "user", "content": "分析反馈"}], FeedbackAnalysis,
    )
    assert isinstance(result.data, FeedbackAnalysis)
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["model"] == "deepseek-flash"
    assert seen["messages"][0]["role"] == "system"


def test_async_method_calls_json_mode_and_validates():
    client = fake_client()
    seen = {}

    async def create(**kwargs):
        seen.update(kwargs)
        return response()

    client.async_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = asyncio.run(client.acomplete_structured(
        [{"role": "user", "content": "分析反馈"}], FeedbackAnalysis,
    ))
    assert isinstance(result.data, FeedbackAnalysis)
    assert seen["response_format"] == {"type": "json_object"}


def test_api_timeout_is_propagated_not_converted_to_business_result():
    client = fake_client()

    def create(**kwargs):
        raise TimeoutError("simulated SDK timeout")

    client.sync_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    with pytest.raises(TimeoutError, match="simulated SDK timeout"):
        client.complete_structured(
            [{"role": "user", "content": "分析反馈"}], FeedbackAnalysis,
        )
