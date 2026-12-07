
from pathlib import Path

from secure_orders import initialize_security_db


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "demo_security.db"


if __name__ == "__main__":
    initialize_security_db(DB_PATH)

    print(
        f"Day 5 模拟权限数据库已初始化：{DB_PATH}"
    )
