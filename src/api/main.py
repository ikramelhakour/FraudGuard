
"""FastAPI application entry point for FraudGuard."""

from contextlib import asynccontextmanager
import logging
import math
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import uvicorn

from src.api.artifacts import ArtifactLoadError, get_loaded_artifacts, load_artifacts
from src.api.config import ApiSettings, get_api_settings
from src.api.predictor import predict_transaction
from src.api.schemas import HealthResponse, PredictionResponse, TransactionRequest

logger = logging.getLogger("fraudguard.api")


def _sanitize_validation_errors(obj: Any) -> Any:
    """Convert non-finite floats or non-JSON objects inside validation errors safely."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_validation_errors(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_validation_errors(item) for item in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def create_app(custom_settings: ApiSettings | None = None) -> FastAPI:
    """Create and configure the FraudGuard FastAPI application with ML artifact lifespan."""
    active_settings = custom_settings or get_api_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        artifacts = load_artifacts(active_settings)
        fastapi_app.state.artifacts = artifacts
        logger.info(
            "Loaded ML artifacts: model=%s, features=%d, threshold=%.2f",
            artifacts.model_name,
            len(artifacts.expected_features),
            artifacts.threshold,
        )
        try:
            yield
        finally:
            fastapi_app.state.artifacts = None

    fastapi_app = FastAPI(
        title=f"{active_settings.project_name} API",
        description="Real-time banking fraud detection inference service for FraudGuard.",
        version=active_settings.version,
        lifespan=lifespan,
    )

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return HTTP 422 even when invalid payloads contain bare NaN/Inf floats."""
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": _sanitize_validation_errors(exc.errors())},
        )

    @fastapi_app.get("/", tags=["System"])
    def root() -> dict[str, str]:
        """Return service information and links to documentation and health checks."""
        return {
            "name": fastapi_app.title,
            "description": fastapi_app.description,
            "status": "running",
            "documentation": fastapi_app.docs_url,
            "health": str(fastapi_app.url_path_for("health_check")),
        }

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        """Return a simple health status indicating that the API is running."""
        return HealthResponse(
            status="ok",
            service=f"{active_settings.project_name} API",
            version=active_settings.version,
        )

    @fastapi_app.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["Inference"],
        summary="Predict fraud risk for a single banking transaction",
        responses={
            500: {"description": "Internal inference or feature transformation error."},
            503: {"description": "ML artifacts are not loaded or unavailable."},
        },
    )
    def predict(transaction: TransactionRequest, request: Request) -> PredictionResponse:
        """Transform a single raw transaction and return its fraud risk score and decision."""
        try:
            artifacts = get_loaded_artifacts(request.app.state)
        except ArtifactLoadError as exc:
            logger.error("Artifacts unavailable during prediction: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

        try:
            return predict_transaction(transaction, artifacts)
        except Exception as exc:
            logger.exception("Prediction failed for transaction_id=%s", transaction.transaction_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction error: {exc}",
            ) from exc

    return fastapi_app


settings = get_api_settings()
app = create_app(settings)


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host=settings.host, port=settings.port)
