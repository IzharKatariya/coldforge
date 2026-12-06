from __future__ import annotations

import time
import uuid
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from utils.logging_utils import get_logger

logger = get_logger(__name__)


class RequestTimingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        t0 = time.perf_counter()

        try:
            response = await call_next(request)
            latency_ms = (time.perf_counter() - t0) * 1000
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Latency-Ms"] = f"{latency_ms:.2f}"
            logger.info(
                f"method={request.method} path={request.url.path} "
                f"status={response.status_code} latency_ms={latency_ms:.2f} "
                f"request_id={request_id}"
            )
            return response

        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            logger.error(
                f"unhandled exception path={request.url.path} "
                f"error={e} latency_ms={latency_ms:.2f} request_id={request_id}",
                exc_info=True,
            )
            raise


class ErrorNormalizationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        from fastapi.responses import JSONResponse

        try:
            return await call_next(request)
        except RuntimeError as e:
            msg = str(e).lower()
            if "queue full" in msg or "queue is full" in msg:
                return JSONResponse(
                    status_code=503,
                    content={"error": "service overloaded", "detail": str(e)},
                )
            return JSONResponse(
                status_code=500,
                content={"error": "internal server error", "detail": str(e)},
            )
        except Exception as e:
            return JSONResponse(
                status_code=500,
                content={"error": "internal server error", "detail": str(e)},
            )
