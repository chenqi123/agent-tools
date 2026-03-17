import os
from pathlib import Path

from dotenv import load_dotenv
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from plugins_market.core.config import settings
from plugins_market.core.database import engine, DATABASE_URL
from plugins_market.core.errors import PublishError
from plugins_market.models.base import Base
from plugins_market.routers.register import router_register


def create_app() -> FastAPI:
    """Store service entrypoint."""

    fastapi_app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.exception_handler(PublishError)
    async def publish_error_handler(request: Request, exc: PublishError):
        """Handle domain-level PublishError and return its payload."""
        return JSONResponse(status_code=exc.status_code, content=exc.detail)

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        """
        Normalize HTTPException output to {code,data,error,message}.
        If detail already matches this shape, pass it through unchanged.
        """
        detail = exc.detail
        if isinstance(detail, dict) and all(k in detail for k in ("code", "error", "message")):
            payload = detail
        else:
            payload = {
                "code": exc.status_code,
                "data": None,
                "error": "http_error",
                "message": detail if isinstance(detail, str) else str(detail),
            }
        return JSONResponse(status_code=exc.status_code, content=payload)

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Return 422 with structured validation errors from FastAPI."""
        return JSONResponse(
            status_code=422,
            content={
                "code": 422,
                "data": exc.errors(),
                "error": "validation_error",
                "message": "Request validation failed",
            },
        )

    @fastapi_app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        """
        Fallback handler for uncaught exceptions.
        Returns 500 with exception type and message for easier debugging.
        Consider redacting or truncating in production if sensitive.
        """
        return JSONResponse(
            status_code=500,
            content={
                "code": 500,
                "data": None,
                "error": exc.__class__.__name__,
                "message": str(exc) or "服务器内部错误，请稍后重试",
            },
        )

    @fastapi_app.get("/")
    async def root():
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/api/docs",
            "health": "/api/health",
        }

    @fastapi_app.get("/api/health")
    async def health():
        return {"status": "ok"}

    router_register(fastapi_app)

    Base.metadata.create_all(bind=engine)

    return fastapi_app


app = create_app()


def main() -> None:
    """Run service via `python main.py`."""
    host = os.getenv("STORE_HOST", settings.host)
    port = int(os.getenv("STORE_PORT", settings.port))

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=settings.debug,
        log_level="info",
    )


if __name__ == "__main__":
    main()

