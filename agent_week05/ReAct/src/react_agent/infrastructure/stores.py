"""会话内存存储、用户级 JSON 长期记忆。"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import tempfile
import threading

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..domain.errors import AgentError
from ..domain.models import Principal


@dataclass
class SessionState:
    session_id: str
    owner_id: str

    history: list[dict[str, Any]] = field(
        default_factory=list
    )

    summary: str = ""
    pending: Any = None

    lock: asyncio.Lock = field(
        default_factory=asyncio.Lock,
        repr=False,
    )


class SessionStore:

    def __init__(self):
        self._states: dict[
            str, SessionState
        ] = {}

    def create(
        self,
        principal: Principal,
    ) -> str:

        sid = secrets.token_urlsafe(18)

        self._states[sid] = SessionState(
            sid,
            principal.user_id,
        )

        return sid

    def get(
        self,
        session_id: str,
        principal: Principal,
    ) -> SessionState:

        state = self._states.get(session_id)

        if (
            state is None
            or state.owner_id != principal.user_id
        ):
            raise AgentError(
                "SESSION_ACCESS_DENIED"
            )

        return state


class JsonMemoryStore:
    """
    单进程安全写入长期记忆。

    使用线程锁、临时文件和原子替换。
    不提供跨进程锁或数据库事务。
    """

    def __init__(
        self,
        path: str | Path,
    ):
        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._lock = threading.RLock()

    def _load(self) -> dict:
        if not self.path.exists():
            return {}

        with self.path.open(
            encoding="utf-8"
        ) as f:
            return json.load(f)

    def get(
        self,
        user_id: str,
    ) -> dict[str, str]:

        with self._lock:
            return dict(
                self._load().get(user_id, {})
            )

    def put(
        self,
        user_id: str,
        key: str,
        value: str,
    ):
        if not all(
            isinstance(x, str) and x.strip()
            for x in (user_id, key, value)
        ):
            raise ValueError(
                "memory fields must be nonblank strings"
            )

        with self._lock:

            data = self._load()

            data.setdefault(
                user_id, {}
            )[key] = value

            fd, tmp = tempfile.mkstemp(
                prefix=".memory_",
                dir=self.path.parent,
            )

            try:
                with os.fdopen(
                    fd,
                    "w",
                    encoding="utf-8",
                ) as f:

                    json.dump(
                        data,
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

                    f.flush()
                    os.fsync(f.fileno())

                os.replace(
                    tmp,
                    self.path,
                )

            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)