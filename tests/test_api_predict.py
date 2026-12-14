"""Comprehensive tests for input validation, preprocessing parity, and POST /predict."""

from dataclasses import replace
import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from src.api.artifacts import LoadedArtifacts, load_artifacts
from src.api.config import PROJECT_ROOT, get_api_settings
from src.api.main import app, create_app
from src.api.predictor import build_feature_dataframe, predict_transaction
from src.api.schemas import TransactionRequest


def _sample_payload(**overrides) -> dict:
    payload = {
        "transaction_id": "TX-TEST-001",
        "Time": 406.0,
        "Amount": 25.5,
        **{f"V{i}": 0.0 for i in range(1, 29)},
    }
    payload.update(overrides)
    return payload


class _SpyModel:
    """Simulated binary classifier capturing the feature DataFrame and returning fixed probability."""

    def __init__(self, fraud_probability: float, expected_features: list[str]):
        self.fraud_probability = fraud_probability
        self.feature_names_in_ = np.array(expected_features)
        self.n_features_in_ = len(expected_features)
        self.last_df: pd.DataFrame | None = None

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.last_df = X.copy()
        p = self.fraud_probability
        return np.array([[1.0 - p, p]])


def test_predict_valid_transaction_with_real_artifacts():
    """POST /predict accepts a valid transaction and returns a compliant response."""
    with TestClient(app) as client:
        response = client.post("/predict", json=_sample_payload())

    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == {"transaction_id", "prediction", "risk_score", "status", "threshold_used"}
    assert data["transaction_id"] == "TX-TEST-001"
    assert data["prediction"] in (0, 1)
    assert 0.0 <= data["risk_score"] <= 1.0
    assert data["status"] in ("LEGITIMATE", "FRAUD")
    assert data["threshold_used"] == 0.92


def test_predict_without_transaction_id_generates_uuid():
    """Omitting transaction_id generates a valid UUID v4 automatically."""
    payload = _sample_payload()
    del payload["transaction_id"]

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    parsed = uuid.UUID(response.json()["transaction_id"])
    assert parsed.version == 4


def test_predict_with_null_transaction_id_generates_uuid():
    """Passing transaction_id=null generates a valid UUID v4 automatically."""
    payload = _sample_payload(transaction_id=None)

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    parsed = uuid.UUID(response.json()["transaction_id"])
    assert parsed.version == 4


@pytest.mark.parametrize("missing_field", ["Time", "Amount", "V1", "V14", "V28"])
def test_predict_missing_required_fields_returns_422(missing_field: str):
    """Missing any of the 30 required numeric fields returns HTTP 422."""
    payload = _sample_payload()
    del payload[missing_field]

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "bad_override",
    [
        {"Time": True},
        {"Amount": False},
        {"V1": True},
        {"Amount": "25.5"},
        {"Time": "invalid"},
        {"V5": [1.0]},
        {"transaction_id": 12345},
        {"transaction_id": True},
    ],
)
def test_predict_rejects_wrong_types_and_booleans_with_422(bad_override: dict):
    """Wrong types and booleans are strictly rejected with HTTP 422."""
    with TestClient(app) as client:
        response = client.post("/predict", json=_sample_payload(**bad_override))

    assert response.status_code == 422


@pytest.mark.parametrize(
    "raw_body",
    [
        json.dumps(_sample_payload()).replace('"Time": 406.0', '"Time": NaN'),
        json.dumps(_sample_payload()).replace('"Amount": 25.5', '"Amount": Infinity'),
        json.dumps(_sample_payload()).replace('"V3": 0.0', '"V3": -Infinity'),
        json.dumps(_sample_payload(Amount="NaN")),
        json.dumps(_sample_payload(V10="inf")),
    ],
)
def test_predict_rejects_nan_and_inf_with_422(raw_body: str):
    """NaN and Inf values (bare JSON literals or strings) return HTTP 422."""
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 422


@pytest.mark.parametrize("negative_override", [{"Time": -0.1}, {"Amount": -1.0}])
def test_predict_rejects_negative_time_or_amount_with_422(negative_override: dict):
    """Negative Time or Amount values return HTTP 422."""
    with TestClient(app) as client:
        response = client.post("/predict", json=_sample_payload(**negative_override))

    assert response.status_code == 422


@pytest.mark.parametrize("extra_override", [{"Class": 0}, {"merchant": "Online Store"}])
def test_predict_rejects_extra_fields_with_422(extra_override: dict):
    """Extra unknown fields like Class or merchant are rejected (extra='forbid')."""
    with TestClient(app) as client:
        response = client.post("/predict", json=_sample_payload(**extra_override))

    assert response.status_code == 422


def test_feature_order_and_exclusion_of_time_and_class():
    """Constructed DataFrame has exact 31-feature order and excludes Time and Class."""
    real_artifacts = load_artifacts(get_api_settings())
    spy = _SpyModel(0.15, real_artifacts.expected_features)
    custom_artifacts = replace(real_artifacts, model=spy)

    req = TransactionRequest(**_sample_payload())
    df = build_feature_dataframe(req, custom_artifacts)
    expected_cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "time_sin", "time_cos"]

    assert list(df.columns) == expected_cols
    assert len(df.columns) == 31
    assert "Time" not in df.columns
    assert "Class" not in df.columns

    res = predict_transaction(req, custom_artifacts)
    assert spy.last_df is not None
    assert list(spy.last_df.columns) == expected_cols
    assert res.prediction == 0
    assert res.status == "LEGITIMATE"


@pytest.mark.parametrize(
    ("threshold", "prob", "expected_pred", "expected_status"),
    [
        (0.92, 0.9199, 0, "LEGITIMATE"),
        (0.92, 0.92, 1, "FRAUD"),
        (0.92, 0.99, 1, "FRAUD"),
        (0.75, 0.80, 1, "FRAUD"),  # Proves threshold is read dynamically, not hardcoded to 0.92
    ],
)
def test_threshold_decision_boundaries(
    threshold: float, prob: float, expected_pred: int, expected_status: str
):
    """Threshold boundary (<, ==, >) and non-hardcoded thresholds work accurately."""
    real_artifacts = load_artifacts(get_api_settings())
    spy = _SpyModel(prob, real_artifacts.expected_features)
    custom_artifacts = replace(real_artifacts, model=spy, threshold=threshold)

    res = predict_transaction(TransactionRequest(**_sample_payload()), custom_artifacts)
    assert res.prediction == expected_pred
    assert res.status == expected_status
    assert res.threshold_used == threshold
    assert res.risk_score == pytest.approx(prob)


def test_preprocessing_and_prediction_parity_with_notebooks():
    """Single-transaction API inference matches notebook preprocessing and scoring on test rows."""
    raw_test_path = PROJECT_ROOT / "data" / "processed" / "test.csv"
    proc_test_path = PROJECT_ROOT / "data" / "processed" / "test_preprocessed.csv"
    if not raw_test_path.exists() or not proc_test_path.exists():
        pytest.skip("Processed test datasets unavailable for parity test.")

    raw_df = pd.read_csv(raw_test_path, nrows=10)
    proc_df = pd.read_csv(proc_test_path, nrows=10)

    # Pick one legitimate row and one fraud row if present in test_preprocessed.csv
    fraud_rows = pd.read_csv(proc_test_path)
    fraud_idx = int(fraud_rows.index[fraud_rows["Class"] == 1][0])
    raw_fraud = pd.read_csv(raw_test_path).iloc[fraud_idx]
    proc_fraud = fraud_rows.iloc[fraud_idx]

    real_artifacts = load_artifacts(get_api_settings())

    with TestClient(app) as client:
        for raw_row, proc_row in [(raw_df.iloc[0], proc_df.iloc[0]), (raw_fraud, proc_fraud)]:
            payload = {
                "transaction_id": f"PARITY-{int(raw_row['Time'])}",
                "Time": float(raw_row["Time"]),
                "Amount": float(raw_row["Amount"]),
                **{f"V{i}": float(raw_row[f"V{i}"]) for i in range(1, 29)},
            }
            req = TransactionRequest(**payload)
            built_df = build_feature_dataframe(req, real_artifacts)
            ref_row = proc_row[real_artifacts.expected_features].to_numpy(dtype=float)

            assert np.allclose(built_df.to_numpy(dtype=float)[0], ref_row, atol=1e-12)

            api_res = client.post("/predict", json=payload)
            assert api_res.status_code == 200
            expected_score = float(
                real_artifacts.model.predict_proba(
                    pd.DataFrame([ref_row], columns=real_artifacts.expected_features)
                )[0, 1]
            )
            assert api_res.json()["risk_score"] == pytest.approx(expected_score, abs=1e-7)


def test_predict_returns_503_when_artifacts_missing_from_state():
    """If app.state.artifacts is absent, POST /predict returns HTTP 503."""
    test_app = create_app(get_api_settings())
    client_no_lifespan = TestClient(test_app)
    response = client_no_lifespan.post("/predict", json=_sample_payload())
    assert response.status_code == 503
