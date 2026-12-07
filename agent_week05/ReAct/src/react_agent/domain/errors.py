class AgentError(Exception):
    def __init__(
        self,
        code: str,
        public_message: str = "",
    ):
        self.code = code
        self.public_message = public_message or code
        super().__init__(code)


class TemporaryFailure(Exception):
    """
    外部接口的临时故障。

    是否重试还需要结合操作性质、
    次数和剩余时间预算决定。
    """

    def __init__(
        self,
        message="temporary failure",
        retry_after_s=None,
    ):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class BusinessFailure(AgentError):
    """
    业务拒绝，且工具保证没有写入副作用。
    """


class BudgetExceeded(AgentError):
    def __init__(self):
        super().__init__(
            "ACTIVE_BUDGET_EXCEEDED"
        )


class RetryExhausted(Exception):
    def __init__(self, last_error):
        self.last_error = last_error

        super().__init__(
            type(last_error).__name__
        )