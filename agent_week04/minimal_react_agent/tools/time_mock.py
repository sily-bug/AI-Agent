from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from schemas.tool import TimeArgs

MOCK_TIME = datetime(
    2030, 1, 1, 0, 0,
    tzinfo=timezone.utc
)


async def time_mock(args: TimeArgs) -> dict:
    local_time = MOCK_TIME.astimezone(
        ZoneInfo(args.timezone)
    )

    return {
        "mock": True,
        "timezone": args.timezone,
        "time": local_time.isoformat()
    }