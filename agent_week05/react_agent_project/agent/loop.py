
from agent.session import SessionStore
from agent.context_manager import ContextManager


class Agent:
    def __init__(
        self,
        llm,
        store: SessionStore,
        context_manager: ContextManager | None = None,
    ):
        self.llm = llm
        self.store = store
        self.context_manager = context_manager

    async def run(
        self,
        session_id: str,
        user_input: str,
        *,
        user_id: str | None = None,
    ) -> str:

        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("用户输入不能为空")

        state = self.store.get(session_id)

        async with state.lock:

            if self.context_manager is None:
                # 兼容 Day 1 的原有行为
                messages = [
                    m.copy() for m in state.messages
                ]
                messages.append({
                    "role": "user",
                    "content": user_input
                })
            else:
                # Day 2：构建受预算约束的模型上下文
                messages = self.context_manager.build(
                    history=state.messages,
                    user_input=user_input,
                    user_id=user_id,
                )

            response = await self.llm.generate(messages)

            if not isinstance(response, str) or not response.strip():
                raise ValueError("模型返回内容无效")

            # 成功后仍保存完整的本轮对话
            state.messages.append({
                "role": "user",
                "content": user_input
            })

            state.messages.append({
                "role": "assistant",
                "content": response
            })

            return response
