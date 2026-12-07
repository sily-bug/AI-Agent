from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.tools import router as tools_router
from app.api.routes.executions import router as executions_router
from app.api.routes.stream import router as stream_router

from app.services.http_client import lifespan


app = FastAPI(
    title="Agent Tool API",
    description="Asynchronous Tool Execution API",
    version="0.1.0",
    lifespan=lifespan
)


app.include_router(health_router)
app.include_router(tools_router)
app.include_router(executions_router)
app.include_router(stream_router)