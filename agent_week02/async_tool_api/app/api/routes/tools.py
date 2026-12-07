from fastapi import APIRouter, HTTPException

from app.schemas.tool import ToolInfo, ToolListResponse


router = APIRouter(
    prefix="/tools",
    tags=["tools"]
)


# 工具注册表
TOOL_REGISTRY = {
    "calculator": ToolInfo(
        name="calculator",
        description="执行基本数学运算",
        endpoint="/tools/calculator"
    ),

    "search": ToolInfo(
        name="search",
        description="执行模拟搜索任务",
        endpoint="/tools/search"
    )
}


# 获取全部工具
@router.get("", response_model=ToolListResponse)
async def get_tools():

    return ToolListResponse(
        tools=list(TOOL_REGISTRY.values())
    )


# 获取指定工具
@router.get("/{tool_name}", response_model=ToolInfo)
async def get_tool(tool_name: str):

    tool = TOOL_REGISTRY.get(tool_name)

    if tool is None:
        raise HTTPException(
            status_code=404,
            detail=f"Tool '{tool_name}' not found"
        )

    return tool