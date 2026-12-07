
import os

from app import create_app

app = create_app(
    db_path=os.getenv(
        "DAY4_DB",
        "state/orders.sqlite3",
    ),
    secret=os.environ["DAY4_JWT_SECRET"],
)
