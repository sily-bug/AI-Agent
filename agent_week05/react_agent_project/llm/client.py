
import re


class MockLLM:
    async def generate(self, messages: list[dict]) -> str:
        current_input = messages[-1]["content"]

        # 如果用户询问上一轮的工单
        if "上一轮" in current_input:
            for message in reversed(messages[:-1]):
                if message["role"] != "user":
                    continue

                match = re.search(
                    r"T\d+",
                    message["content"],
                    flags=re.IGNORECASE
                )

                if match:
                    return (
                        f"你上一轮查询的是 "
                        f"{match.group(0).upper()}"
                    )

            return "没有找到之前的工单记录"

        return f"已收到：{current_input}"
