"""Tests for the FraudGuard FastAPI foundation (/health and OpenAPI docs)."""

from fastapi.testclient import TestClient

from src.api.config import get_api_settings
from src.api.main import app

client = TestClient(app)


def test_settings_paths_exist():
    """Configured inference artifact paths resolve to existing files."""
    settings = get_api_settings()
    assert settings.champion_model_path.exists()
    assert settings.preprocessor_path.exists()
    assert settings.threshold_path.exists()
    assert settings.cycle_period_seconds == 86400


def test_root_endpoint():
    """GET / returns service information without redirecting."""
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 200
    assert response.json() == {
        "name": "FraudGuard API",
        "description": app.description,
        "status": "running",
        "documentation": "/docs",
        "health": "/health",
    }


def test_health_endpoint():
    """GET /health returns 200 and expected status payload."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "FraudGuard API"
    assert data["version"] == "1.0.0"


def test_swagger_docs_accessible():
    """GET /docs returns Swagger UI HTML."""
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger-ui" in response.text.lower()


def test_openapi_schema_contains_endpoints():
    """GET /openapi.json exposes both /health and POST /predict."""
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json().get("paths", {})
    assert "/health" in paths
    assert "/predict" in paths
    assert "post" in paths["/predict"]
