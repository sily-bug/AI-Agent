
import asyncio
from dataclasses import dataclass, field


@dataclass
class AgentState:
    # 当前会话的历史消息
    messages: list[dict] = field(default_factory=list)

    # 同一会话的请求按顺序执行
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    def __init__(self):
        # key: session_id
        # value: AgentState
        self.sessions: dict[str, AgentState] = {}

    def get(self, session_id: str) -> AgentState:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id 不能为空")

        if session_id not in self.sessions:
            self.sessions[session_id] = AgentState()

        return self.sessions[session_id]
