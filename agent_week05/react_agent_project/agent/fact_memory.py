
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


class MemoryConflictError(RuntimeError):
    pass


class FactMemoryStore:
    def __init__(self, path="data/facts.json"):
        self.path = Path(path)
        self._lock = Lock()

        if self.path.exists():
            self._data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        else:
            self._data = {}

    def get(self, user_id: str, key: str):
        with self._lock:
            record = self._data.get(user_id, {}).get(key)
            return deepcopy(record)

    def upsert(
        self,
        user_id: str,
        key: str,
        value: str,
        *,
        source: str,
        expected_version: int,
    ):
        # 不直接接受模型推测作为确定事实
        if source not in ("user_confirmed", "tool_verified"):
            raise ValueError("不允许未经确认的记忆来源")

        if not all(
            isinstance(x, str) and x.strip()
            for x in (user_id, key, value)
        ):
            raise ValueError("记忆字段不能为空")

        with self._lock:
            old = self._data.get(user_id, {}).get(key)
            current_version = old["version"] if old else 0

            # 同样的值和来源，重复写入不增加版本
            if (
                old is not None
                and old["value"] == value
                and old["source"] == source
            ):
                return deepcopy(old)

            # 防止基于过期版本覆盖较新的记忆
            if expected_version != current_version:
                raise MemoryConflictError("记忆版本冲突")

            record = {
                "value": value,
                "source": source,
                "version": current_version + 1,
                "updated_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            new_data = deepcopy(self._data)
            new_data.setdefault(user_id, {})[key] = record

            self.path.parent.mkdir(
                parents=True, exist_ok=True
            )

            tmp = self.path.with_name(
                self.path.name + ".tmp"
            )

            tmp.write_text(
                json.dumps(
                    new_data,
                    ensure_ascii=False,
                    indent=2
                ),
                encoding="utf-8"
            )

            tmp.replace(self.path)
            self._data = new_data

            return deepcopy(record)
