
from single_agent_baseline import (
    MockModel,
    SingleAgent,
    tool_call,
)


def test_single_agent_completes_three_read_only_tools():
    output = SingleAgent(MockModel()).run("PO-1024")

    assert output["status"] == "completed"
    assert output["model_calls"] == 3

    assert "9.09%" in output["answer"]
    assert "异常" in output["answer"]

    assert [
        entry["tool"]
        for entry in output["trace"]
    ] == [
        "get_order",
        "get_quote",
        "get_history",
    ]


def test_unknown_order_does_not_invent_evidence():
    output = SingleAgent(MockModel()).run("PO-9999")

    assert output["status"] == "incomplete"
    assert "无法出具核验结论" in output["answer"]
    assert output["trace"][0]["status"] == "error"


class WrongScopeModel:
    def complete(self, messages):
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                tool_call(
                    "get_order",
                    "PO-9999",
                    "wrong1",
                )
            ],
        }


def test_model_cannot_change_authorized_order_scope():
    output = SingleAgent(
        WrongScopeModel(),
        max_rounds=1,
    ).run("PO-1024")

    assert output["status"] == "max_rounds_exceeded"

    assert output["trace"] == [
        {
            "tool": "get_order",
            "status": "error",
        }
    ]
