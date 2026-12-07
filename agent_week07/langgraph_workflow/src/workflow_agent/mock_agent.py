
class ScriptedModel:
    """教学用 MockLLM，按顺序返回预设响应。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.received = []
        self.bound_tool_names = []

    def bind_tools(self, tools):
        self.bound_tool_names = [
            tool.name for tool in tools
        ]

        return self

    def invoke(self, messages):
        # 保存本次模型收到的消息，便于测试消息回传
        self.received.append(list(messages))

        if not self.responses:
            raise AssertionError(
                "MockLLM 没有更多预设响应"
            )

        return self.responses.pop(0)
