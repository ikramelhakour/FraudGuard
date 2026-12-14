"""Tests for ML artifact loading, validation, and FastAPI lifespan."""

from dataclasses import replace
import json
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import pytest
from sklearn.preprocessing import RobustScaler

from src.api.artifacts import ArtifactLoadError, get_loaded_artifacts, load_artifacts
from src.api.config import get_api_settings
from src.api.main import app, create_app


class _DummyModelWithoutPredictProba:
    """Minimal dummy object missing predict_proba for validation tests."""

    n_features_in_ = 31


class _DummyPreprocessorWrongColumns:
    """Minimal dummy preprocessor expecting an unexpected column."""

    n_features_in_ = 1
    feature_names_in_ = ["WrongColumn"]

    def transform(self, x):
        return x


def test_load_real_artifacts_successfully():
    """Real ML artifacts load cleanly and pass all compatibility checks."""
    settings = get_api_settings()
    artifacts = load_artifacts(settings)

    assert artifacts.threshold == 0.92
    assert artifacts.model_name == "XGBoost"
    assert artifacts.cycle_period_seconds == 86400
    assert len(artifacts.expected_features) == 31
    assert [str(c) for c in artifacts.model.feature_names_in_] == artifacts.expected_features
    assert [str(c) for c in artifacts.preprocessor.feature_names_in_] == ["Amount"]
    assert callable(artifacts.model.predict_proba)


def test_lifespan_loads_artifacts_once_and_preserves_health_and_docs():
    """App lifespan loads artifacts into app.state and keeps /health and /docs working."""
    with TestClient(app) as client:
        loaded_first = get_loaded_artifacts(app.state)
        assert loaded_first.threshold == 0.92

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        docs_res = client.get("/docs")
        assert docs_res.status_code == 200
        assert "swagger-ui" in docs_res.text.lower()

        loaded_second = get_loaded_artifacts(app.state)
        assert loaded_first is loaded_second

    with pytest.raises(ArtifactLoadError, match="not loaded"):
        get_loaded_artifacts(app.state)


def test_missing_artifact_raises_explicit_error(tmp_path: Path):
    """Missing model, preprocessor, or threshold.json fails explicitly on startup."""
    base = get_api_settings()

    missing_model_settings = replace(base, champion_model_path=tmp_path / "missing_model.joblib")
    with pytest.raises(ArtifactLoadError, match="Missing champion model"):
        with TestClient(create_app(missing_model_settings)):
            pass

    missing_prep_settings = replace(base, preprocessor_path=tmp_path / "missing_prep.joblib")
    with pytest.raises(ArtifactLoadError, match="Missing preprocessor"):
        load_artifacts(missing_prep_settings)

    missing_th_settings = replace(base, threshold_path=tmp_path / "missing_threshold.json")
    with pytest.raises(ArtifactLoadError, match="Missing threshold metadata"):
        load_artifacts(missing_th_settings)


def test_invalid_threshold_or_corrupt_artifact_rejected(tmp_path: Path):
    """Corrupt JSON/joblib or out-of-range threshold raises ArtifactLoadError."""
    base = get_api_settings()

    bad_json = tmp_path / "bad_threshold.json"
    bad_json.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ArtifactLoadError, match="Invalid JSON"):
        load_artifacts(replace(base, threshold_path=bad_json))

    out_of_range = tmp_path / "out_of_range.json"
    th_data = json.loads(base.threshold_path.read_text(encoding="utf-8"))
    th_data["threshold"] = 1.5
    out_of_range.write_text(json.dumps(th_data), encoding="utf-8")
    with pytest.raises(ArtifactLoadError, match="Threshold value must be finite and in \\[0, 1\\]"):
        load_artifacts(replace(base, threshold_path=out_of_range))

    bad_model = tmp_path / "no_proba.joblib"
    joblib.dump(_DummyModelWithoutPredictProba(), bad_model)
    with pytest.raises(ArtifactLoadError, match="predict_proba"):
        load_artifacts(replace(base, champion_model_path=bad_model))


def test_feature_order_mismatch_between_model_and_json_detected(tmp_path: Path):
    """Swapped or mismatched expected_features vs model.feature_names_in_ is rejected."""
    base = get_api_settings()
    th_data = json.loads(base.threshold_path.read_text(encoding="utf-8"))

    # Swap last two features while keeping real XGBoost model
    swapped = list(th_data["expected_features"])
    swapped[-2], swapped[-1] = swapped[-1], swapped[-2]
    th_data["expected_features"] = swapped

    swapped_json = tmp_path / "swapped_threshold.json"
    swapped_json.write_text(json.dumps(th_data), encoding="utf-8")

    with pytest.raises(ArtifactLoadError, match="Feature order mismatch"):
        load_artifacts(replace(base, threshold_path=swapped_json))


def test_preprocessor_column_mismatch_detected(tmp_path: Path):
    """Preprocessor expecting wrong column or wrong feature count is rejected."""
    base = get_api_settings()

    wrong_prep = tmp_path / "wrong_prep.joblib"
    joblib.dump(_DummyPreprocessorWrongColumns(), wrong_prep)
    with pytest.raises(ArtifactLoadError, match="Preprocessor feature mismatch"):
        load_artifacts(replace(base, preprocessor_path=wrong_prep))

    multi_prep = tmp_path / "multi_prep.joblib"
    scaler = RobustScaler().fit([[1.0, 2.0], [3.0, 4.0]])
    joblib.dump(scaler, multi_prep)
    with pytest.raises(ArtifactLoadError, match="must expect exactly 1 feature"):
        load_artifacts(replace(base, preprocessor_path=multi_prep))
