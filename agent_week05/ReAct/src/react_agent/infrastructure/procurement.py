"""
模拟采购服务。

通过稳定 operation_id 模拟：
服务端幂等和写操作状态核实。
"""

import asyncio

from ..domain.errors import (
    BusinessFailure,
    TemporaryFailure,
)

from ..domain.models import (
    Invocation,
    OperationCheck,
    OperationState,
)


class ProcurementService:

    def __init__(self):

        self.prices = {
            "A": 850,
            "B": 900,
        }

        self.orders: dict[
            str, str
        ] = {}

        self._lock = asyncio.Lock()

        # 故障注入开关，用于测试。
        self.fail_next_quote = False
        self.lose_next_write_reply = False
        self.status_unknown = False

        self.write_attempts = 0

    async def query_quote(
        self,
        call: Invocation,
    ) -> str:

        if self.fail_next_quote:
            self.fail_next_quote = False

            raise TemporaryFailure(
                "HTTP 503"
            )

        vendor = call.arguments["vendor"]

        if vendor not in self.prices:
            raise BusinessFailure(
                "VENDOR_NOT_FOUND",
                "供应商不存在",
            )

        return (
            f"{vendor}报价"
            f"{self.prices[vendor]}元"
        )

    async def submit_order(
        self,
        call: Invocation,
    ) -> str:

        if not call.operation_id:
            raise BusinessFailure(
                "MISSING_IDEMPOTENCY_KEY",
                "缺少内部业务操作标识",
            )

        if call.arguments["amount"] <= 0:
            raise BusinessFailure(
                "INVALID_AMOUNT",
                "金额必须大于零",
            )

        async with self._lock:

            self.write_attempts += 1

            if (
                call.operation_id
                not in self.orders
            ):

                self.orders[
                    call.operation_id
                ] = (
                    f"订单{len(self.orders) + 1}："
                    f"{call.arguments['vendor']}，"
                    f"金额{call.arguments['amount']}元"
                )

            result = self.orders[
                call.operation_id
            ]

        # 模拟数据库已经提交，
        # 但客户端没有收到成功响应。
        if self.lose_next_write_reply:

            self.lose_next_write_reply = False

            raise TemporaryFailure(
                "response lost after commit"
            )

        return result

    async def lookup_order(
        self,
        operation_id: str,
    ) -> OperationCheck:

        if self.status_unknown:
            return OperationCheck(
                OperationState.UNKNOWN
            )

        value = self.orders.get(
            operation_id
        )

        if value is not None:
            return OperationCheck(
                OperationState.COMMITTED,
                value,
            )

        # 教学模拟服务能够明确保证未执行。
        # 真实业务中的普通 404 不一定
        # 足以证明写操作没有发生。
        return OperationCheck(
            OperationState.NOT_EXECUTED
        )