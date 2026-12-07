
import json
from pathlib import Path


class JsonMemoryStore:
    def __init__(self, path: str = "data/memory.json"):
        self.path = Path(path)

        if self.path.exists():
            self.data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        else:
            self.data = {}

    def remember(
        self,
        user_id: str,
        key: str,
        value: str
    ) -> None:
        if not all(
            isinstance(x, str) and x.strip()
            for x in (user_id, key, value)
        ):
            raise ValueError("记忆参数不能为空")

        self.data.setdefault(user_id, {})[key] = value

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )
    
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        tmp.replace(self.path)

    def recall(self, user_id: str, query: str) -> dict:
        facts = self.data.get(user_id, {})

        return {
            key: value
            for key, value in facts.items()
            if key in query
        }
