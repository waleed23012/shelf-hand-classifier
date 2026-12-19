"""FastAPI service for the shelf hand-state classifier.

GET  /health   -> is the service up and the model loaded?
POST /predict  -> upload a hand-crop image, get holding/empty + a decision
"""

from __future__ import annotations

import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, Info, generate_latest
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.app.model import HandClassifier

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_SIDE_PX = 16
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
DEFAULT_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.70"))
# Set at image build time (Dockerfile ARG GIT_SHA), so /health says which code is running.
MODEL_VERSION = os.getenv("GIT_SHA", "dev")

# infer_lock serialises inference per pod (one CPU each, so parallel requests
# would only fight for the same core) while keeping the event loop free.
# Created in lifespan (or lazily) so it is bound to the loop that uses it.
state: dict = {"model": None, "infer_lock": None}

# Prometheus metrics, scraped from /metrics (see deploy/base/servicemonitor.yaml).
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests handled by the API",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
)
HAND_PROBABILITY = Histogram(
    "hand_holding_probability",
    "Distribution of predicted P(holding) for /predict requests",
    buckets=(
        0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
        0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
    ),
)
HAND_DECISIONS = Counter(
    "hand_decisions_total",
    "Predictions by decision (HOLDING, EMPTY or REVIEW)",
    ["decision"],
)
# Build info: lets Grafana and alerts say which commit is serving traffic.
BUILD_INFO = Info("shelf_model", "Shelf hand classifier build information")
BUILD_INFO.info({"version": MODEL_VERSION})


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["infer_lock"] = asyncio.Lock()
    # Tests set state["model"] to a fake before startup, so only load if empty.
    if state["model"] is None:
        state["model"] = HandClassifier.load()
    yield


app = FastAPI(title="Shelf Hand Classifier", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def record_http_metrics(request, call_next):
    """Count every request and time it, labelled by route (not raw URL)."""
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", None) or request.url.path
        # Scraping /metrics must not count as user traffic.
        if path != "/metrics" and not path.startswith("/metrics/"):
            elapsed = time.perf_counter() - started
            HTTP_REQUESTS.labels(request.method, path, str(status_code)).inc()
            HTTP_REQUEST_DURATION.labels(request.method, path).observe(elapsed)


# Prometheus scrapes this endpoint (ServiceMonitor in deploy/base).
# A plain route (not app.mount) so GET /metrics answers 200 directly instead of
# redirecting 307 to /metrics/ — simpler for Prometheus, curl and Envoy.
@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def _openapi_with_file_picker() -> dict:
    """Swagger UI only draws a 'Choose File' button for format: binary,
    which FastAPI's OpenAPI 3.1 output leaves out. Add it back."""
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
    for comp in schema.get("components", {}).get("schemas", {}).values():
        for prop in comp.get("properties", {}).values():
            if prop.get("contentMediaType") == "application/octet-stream":
                prop["format"] = "binary"
    app.openapi_schema = schema
    return schema


app.openapi = _openapi_with_file_picker


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str
    mlflow_run_id: str | None


class PredictResponse(BaseModel):
    label: Literal["holding", "empty"]
    confidence: float = Field(ge=0.0, le=1.0)
    prob_holding: float = Field(ge=0.0, le=1.0)
    decision: Literal["HOLDING", "EMPTY", "REVIEW"]
    threshold: float


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model = state["model"]
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        model_version=MODEL_VERSION,
        # getattr: tests may put a fake model in state without this attribute.
        mlflow_run_id=getattr(model, "mlflow_run_id", None),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(..., description="Cropped image of one hand at the shelf"),
    threshold: float = Query(
        DEFAULT_THRESHOLD, ge=0.5, le=1.0,
        description="Below this confidence the decision is REVIEW (sent to a human)",
    ),
) -> PredictResponse:
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=422, detail=f"Unsupported type {file.content_type}")

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=422, detail="Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 5 MB)")

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail="File is not a valid image") from None

    if min(image.size) < MIN_SIDE_PX:
        raise HTTPException(status_code=422, detail=f"Image smaller than {MIN_SIDE_PX}px")

    # Inference is CPU-bound (~1 s per image on a 1-CPU pod). Run it in a worker
    # thread so the event loop keeps serving /health: doing it inline blocked
    # the loop, readiness and liveness probes timed out under load, and every
    # pod dropped out of the Service at once (observed in the second k6 run).
    # The lock lets one inference run at a time per pod; extra requests wait in
    # the event loop (which stays free for probes) instead of fighting for the
    # single CPU core.
    lock = state.get("infer_lock")
    if lock is None:
        lock = state["infer_lock"] = asyncio.Lock()
    async with lock:
        result = await run_in_threadpool(model.predict, image.convert("RGB"))
    HAND_PROBABILITY.observe(result.prob_holding)

    if result.confidence < threshold:
        decision = "REVIEW"
    else:
        decision = result.label.upper()
    HAND_DECISIONS.labels(decision).inc()

    return PredictResponse(
        label=result.label,
        confidence=round(result.confidence, 4),
        prob_holding=round(result.prob_holding, 4),
        decision=decision,
        threshold=threshold,
    )
