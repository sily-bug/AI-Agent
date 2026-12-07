from ..domain.errors import AgentError
from ..domain.models import Principal


class DemoAuthenticator:
    """
    教学用可信凭据映射。
    完成职工名，职位以及访问资源范围的映射
    生产环境应由服务端认证中间件
    建立 Principal，而非信任用户或
    模型自行填写的 user_id。
    """

    def __init__(
        self,
        credentials: dict[str, Principal],
    ):
        self._credentials = dict(credentials)

    def authenticate(
        self,
        credential: str,
    ) -> Principal:

        principal = self._credentials.get(
            credential
        )

        if principal is None:
            raise AgentError(
                "UNAUTHENTICATED"
            )

        return principal

    def update(
        self,
        credential: str,
        principal: Principal,
    ):
        if credential not in self._credentials:
            raise AgentError(
                "UNAUTHENTICATED"
            )

        self._credentials[credential] = principal