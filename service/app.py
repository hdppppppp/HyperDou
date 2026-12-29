from __future__ import annotations

import asyncio
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.openapi.utils import get_openapi
from pydantic import ValidationError

from service.engine import CpuEngine, DecisionError
from service.schema import DecisionRequest

MAX_BODY_BYTES = 64 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = await asyncio.to_thread(
        CpuEngine, os.getenv("MODEL_PATH", "/opt/models/hyperdou_net_v1.0_bf16.pt"),
        int(os.getenv("AI_THREADS", "1")), int(os.getenv("AI_DECISION_TIMEOUT_MS", "5000")),
    )
    yield


app = FastAPI(title="HyperDou-Net CPU", version="0.1.0", lifespan=lifespan)
DECISION_SCHEMA = DecisionRequest.model_json_schema(ref_template="#/components/schemas/{model}")
DEFINITIONS = DECISION_SCHEMA.pop("$defs", {})


def openapi():
    if app.openapi_schema is None:
        schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
        schema.setdefault("components", {}).setdefault("schemas", {}).update(DEFINITIONS)
        app.openapi_schema = schema
    return app.openapi_schema


app.openapi = openapi


@app.get("/healthz")
async def health(request: Request):
    return request.app.state.engine.health()


@app.post("/v1/decide", openapi_extra={
    "requestBody": {"required": True, "content": {
        "application/json": {"schema": DECISION_SCHEMA}
    }}
})
async def decide(request: Request):
    key = os.getenv("AI_API_KEY", "")
    authorization = request.headers.get("authorization", "")
    if key and not secrets.compare_digest(authorization.encode(), ("Bearer " + key).encode()):
        raise HTTPException(401, "invalid bearer token")
    engine = request.app.state.engine
    if engine.lock.locked():
        raise HTTPException(503, "AI is busy", headers={"Retry-After": "1"})
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413, "request body exceeds 64 KiB")
        data.extend(chunk)
    try:
        body = DecisionRequest.model_validate_json(bytes(data))
    except ValidationError:
        # Never reflect full private hands in an error response or access log.
        raise HTTPException(422, "invalid decision request; see /docs for schema") from None
    try:
        return await asyncio.to_thread(engine.decide, body)
    except DecisionError as error:
        headers = {"Retry-After": "1"} if error.status == 503 else None
        return JSONResponse({"detail": error.message}, status_code=error.status, headers=headers)
