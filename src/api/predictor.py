"""Single-transaction feature engineering and fraud prediction logic."""

import math

import numpy as np
import pandas as pd

from src.api.artifacts import LoadedArtifacts
from src.api.schemas import PCA_FIELDS, PredictionResponse, TransactionRequest


def compute_cyclical_time_features(time_seconds: float, period_seconds: int) -> tuple[float, float]:
    """Compute cyclical time_sin and time_cos from elapsed seconds using a 24h period."""
    if period_seconds <= 0:
        raise ValueError(f"cycle_period_seconds must be strictly positive, got {period_seconds}.")
    cycle_seconds = float(time_seconds) % period_seconds
    angle = 2.0 * math.pi * cycle_seconds / period_seconds
    return math.sin(angle), math.cos(angle)


def build_feature_dataframe(
    transaction: TransactionRequest, artifacts: LoadedArtifacts
) -> pd.DataFrame:
    """Transform a raw transaction into a 1-row DataFrame matching the champion model contract."""
    row: dict[str, float] = {col: float(getattr(transaction, col)) for col in PCA_FIELDS}

    # Scale Amount only using the pre-fitted RobustScaler (never refit)
    amount_input = pd.DataFrame({"Amount": [float(transaction.Amount)]})
    scaled_amount = float(artifacts.preprocessor.transform(amount_input)[0, 0])

    time_sin, time_cos = compute_cyclical_time_features(
        transaction.Time, artifacts.cycle_period_seconds
    )

    row["Amount"] = scaled_amount
    row["time_sin"] = time_sin
    row["time_cos"] = time_cos

    features_df = pd.DataFrame([row], columns=artifacts.expected_features)

    # Guard against Time/Class leakage or feature ordering mismatch
    model_features = getattr(artifacts.model, "feature_names_in_", None)
    if model_features is not None:
        expected_model_cols = [str(col) for col in model_features]
        if list(features_df.columns) != expected_model_cols:
            raise ValueError(
                "Constructed feature columns do not match model.feature_names_in_: "
                f"{list(features_df.columns)} != {expected_model_cols}."
            )

    if not np.isfinite(features_df.to_numpy()).all():
        raise ValueError("Non-finite values detected after feature transformation.")

    return features_df


def predict_transaction(
    transaction: TransactionRequest, artifacts: LoadedArtifacts
) -> PredictionResponse:
    """Run fraud probability scoring and apply the loaded classification threshold."""
    features_df = build_feature_dataframe(transaction, artifacts)
    probabilities = artifacts.model.predict_proba(features_df)
    risk_score = float(probabilities[0, 1])

    if not math.isfinite(risk_score) or not (0.0 <= risk_score <= 1.0):
        raise ValueError(f"Model produced an invalid fraud probability: {risk_score}.")

    threshold = float(artifacts.threshold)
    prediction = 1 if risk_score >= threshold else 0
    status = "FRAUD" if prediction == 1 else "LEGITIMATE"

    return PredictionResponse(
        transaction_id=transaction.transaction_id,
        prediction=prediction,
        risk_score=risk_score,
        status=status,
        threshold_used=threshold,
    )
