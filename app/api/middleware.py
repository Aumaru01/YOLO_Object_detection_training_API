"""Request logging middleware.
"""


import logging
import time

from fastapi import Request

logger = logging.getLogger("api_log")


async def log_requests(request: Request, call_next):
    """Log method, path, status, duration, and client IP for every request."""
    start = time.perf_counter()
    client = request.client.host if request.client else "-"
    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = (time.perf_counter() - start) * 1000
        logger.exception(
            "HTTP %s %s -> 500 in %.1fms (client=%s) | unhandled: %s",
            request.method, request.url.path, duration_ms, client, exc,
        )
        raise
    if request.url.path.startswith("/ui"):
        # Always revalidate the UI files, so a browser never mixes a new
        # index.html with a cached old app.js / app.css after an update.
        response.headers["Cache-Control"] = "no-cache"
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "HTTP %s %s -> %d in %.1fms (client=%s)",
        request.method, request.url.path, response.status_code, duration_ms, client,
    )
    return response
