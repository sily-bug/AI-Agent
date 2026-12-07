from pydantic import BaseModel


# 单个工具的信息
class ToolInfo(BaseModel):
    name: str
    description: str
    endpoint: str


# 工具列表响应
class ToolListResponse(BaseModel):
    tools: list[ToolInfo]