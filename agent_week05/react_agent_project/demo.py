
import asyncio

from agent.loop import Agent
from agent.session import SessionStore
from llm.client import MockLLM


async def main():
    store = SessionStore()
    agent = Agent(MockLLM(), store)

    # 会话 A 第一轮
    result = await agent.run("A", "查询工单 T1008")
    print("A1:", result)

    # 会话 B 第一轮
    result = await agent.run("B", "查询工单 T2005")
    print("B1:", result)

    # 会话 A 第二轮
    result = await agent.run(
        "A",
        "我上一轮查询的工单是什么？"
    )
    print("A2:", result)

    # 会话 B 第二轮
    result = await agent.run(
        "B",
        "我上一轮查询的工单是什么？"
    )
    print("B2:", result)

    print("A历史数量:", len(store.get("A").messages))
    print("B历史数量:", len(store.get("B").messages))


if __name__ == "__main__":
    asyncio.run(main())
