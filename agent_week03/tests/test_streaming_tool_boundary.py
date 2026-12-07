"""Week03 Day4: one-shot tests for streaming tool-call execution boundaries.

Place this file in agent_week03/tests/test_streaming_tool_boundary.py and run:
    python -m pytest -q tests/test_streaming_tool_boundary.py

All responses are synthetic. These tests never call the DeepSeek API.
"""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError

from examples import streaming_tool_call_demo as demo
from examples.tool_calling_demo import run_one_tool_call


class FakeStream:
    def __init__(self, chunks, exc=None):
        self.chunks = chunks
        self.exc = exc
        self.close_count = 0

    async def _iterate(self):
        for chunk in self.chunks:
            yield chunk
        if self.exc is not None:
            raise self.exc

    def __aiter__(self):
        return self._iterate()

    async def close(self):
        self.close_count += 1


class FakeCompletionAPI:
    def __init__(self, stream):
        self.stream = stream

    async def create(self, **kwargs):
        assert kwargs["stream"] is True
        assert kwargs["stream_options"]["include_usage"] is True
        return self.stream


def fake_llm(stream):
    return SimpleNamespace(
        config=SimpleNamespace(model="fake-model"),
        async_client=SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletionAPI(stream))
        ),
    )


def tool_fragment(index, *, call_id=None, name=None, arguments=""):
    return SimpleNamespace(
        index=index,
        id=call_id,
        type="function" if call_id else None,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def chunk(*, fragments=None, finish_reason=None, content=None, usage=None):
    choice = SimpleNamespace(
        delta=SimpleNamespace(content=content, tool_calls=fragments or []),
        finish_reason=finish_reason,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def usage_only_chunk(total):
    return SimpleNamespace(
        choices=[],
        usage=SimpleNamespace(total_tokens=total),
    )


def timeout_exception():
    return APITimeoutError(
        request=httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    )


def run_round(fake_stream):
    return asyncio.run(demo.receive_streamed_round(fake_llm(fake_stream), [], "required"))


def test_timeout_after_partial_arguments_raises_and_closes():
    stream = FakeStream(
        [chunk(fragments=[tool_fragment(0, call_id="call_0", name="multiply", arguments='{"a":')])],
        timeout_exception(),
    )
    with pytest.raises(APITimeoutError):
        run_round(stream)
    assert stream.close_count == 1


def test_missing_finish_reason_is_rejected_and_closes():
    stream = FakeStream([
        chunk(fragments=[tool_fragment(0, call_id="call_0", name="multiply", arguments='{"a":12,"b":8}')])
    ])
    with pytest.raises(RuntimeError, match="finish_reason"):
        run_round(stream)
    assert stream.close_count == 1


def test_length_termination_with_tool_fragments_is_rejected():
    stream = FakeStream([
        chunk(fragments=[tool_fragment(0, call_id="call_0", name="multiply", arguments='{"a":12,"b":8}')],
              finish_reason="length")
    ])
    with pytest.raises(RuntimeError, match="Tool calls appeared"):
        run_round(stream)
    assert stream.close_count == 1


def test_tool_calls_reason_without_calls_is_rejected():
    stream = FakeStream([chunk(finish_reason="tool_calls")])
    with pytest.raises(RuntimeError, match="no tool calls"):
        run_round(stream)
    assert stream.close_count == 1


def test_successful_interleaved_calls_restore_ids_json_and_usage():
    stream = FakeStream([
        chunk(fragments=[tool_fragment(0, call_id="call_A", name="multiply", arguments='{"a":')]),
        chunk(fragments=[tool_fragment(1, call_id="call_B", name="add", arguments='{"a":35,')]),
        chunk(fragments=[tool_fragment(0, arguments='12,"b":8}')]),
        chunk(fragments=[tool_fragment(1, arguments='"b":17}')], finish_reason="tool_calls"),
        usage_only_chunk(110),
    ])
    reason, text, calls, token_count = run_round(stream)
    assert (reason, text, token_count) == ("tool_calls", "", 110)
    assert [call["id"] for call in calls] == ["call_A", "call_B"]
    assert [call["function"]["arguments"] for call in calls] == [
        '{"a":12,"b":8}', '{"a":35,"b":17}'
    ]
    assert stream.close_count == 1


def test_executor_returns_valid_tool_message_and_rejects_bad_arguments():
    async def execute():
        valid = SimpleNamespace(
            id="call_A",
            function=SimpleNamespace(name="multiply", arguments='{"a":12,"b":8}'),
        )
        invalid = SimpleNamespace(
            id="call_B",
            function=SimpleNamespace(name="multiply", arguments='{"a":"not_an_int","b":8}'),
        )
        good = await run_one_tool_call(valid)
        bad = await run_one_tool_call(invalid)
        return good, bad

    (good_name, good_ok, good_msg), (bad_name, bad_ok, bad_msg) = asyncio.run(execute())
    assert (good_name, good_ok) == ("multiply", True)
    assert good_msg["role"] == "tool"
    assert good_msg["tool_call_id"] == "call_A"
    assert '"result": 96' in good_msg["content"]
    assert (bad_name, bad_ok) == ("multiply", False)
    assert bad_msg["role"] == "tool"
    assert bad_msg["tool_call_id"] == "call_B"
    assert '"success": false' in bad_msg["content"]


def test_main_aborts_before_executor_on_stream_timeout(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-test-key")
    monkeypatch.setattr(demo, "load_dotenv", lambda *args, **kwargs: None)
    calls_executed = []
    clients = []

    class FakeManagedClient:
        def __init__(self, *, api_key, config):
            self.closed_sync = False
            self.closed_async = False
            clients.append(self)

        def close(self):
            self.closed_sync = True

        async def aclose(self):
            self.closed_async = True

    async def failed_receive(*args, **kwargs):
        raise timeout_exception()

    async def forbidden_tool_executor(call):
        calls_executed.append(call)
        raise AssertionError("Tool executor must not run after a stream timeout")

    monkeypatch.setattr(demo, "UnifiedLLMClient", FakeManagedClient)
    monkeypatch.setattr(demo, "receive_streamed_round", failed_receive)
    monkeypatch.setattr(demo, "run_one_tool_call", forbidden_tool_executor)

    with pytest.raises(APITimeoutError):
        asyncio.run(demo.main())

    assert calls_executed == []
    assert len(clients) == 1
    assert clients[0].closed_sync and clients[0].closed_async
