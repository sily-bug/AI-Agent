
import asyncio

from agent.loop import Agent
from agent.session import SessionStore
from agent.memory import JsonMemoryStore
from agent.context_manager import ContextManager


class RecordingLLM:
    def __init__(self):
        self.calls = []

    async def generate(self, messages):
        self.calls.append([
            m.copy() for m in messages
        ])
        return "模拟回复成功"


async def main():
    memory = JsonMemoryStore()

    memory.remember(
        "U1",
        "工单编号",
        "T1008"
    )

    model = RecordingLLM()
    store = SessionStore()

    context = ContextManager(
        recent_turns=1,
        max_input_tokens=500,
        use_summary=True,
        memory=memory,
    )

    agent = Agent(model, store, context)

    await agent.run(
        "A",
        "最开始讨论工单 T1008",
        user_id="U1"
    )

    await agent.run(
        "A",
        "现在讨论工单处理流程",
        user_id="U1"
    )

    await agent.run(
        "A",
        "我的工单编号是什么？",
        user_id="U1"
    )

    print("第三次模型调用收到的消息：")

    for message in model.calls[-1]:
        print(message)

    print(
        "SessionStore 完整历史条数：",
        len(store.get("A").messages)
    )


if __name__ == "__main__":
    asyncio.run(main())
