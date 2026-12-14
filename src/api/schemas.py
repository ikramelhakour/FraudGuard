"""Pydantic schemas for the FraudGuard FastAPI service."""

import math
from typing import Any, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

PCA_FIELDS = tuple(f"V{i}" for i in range(1, 29))


class HealthResponse(BaseModel):
    """Response model for the GET /health endpoint."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(..., examples=["ok"], description="Service health status.")
    service: str = Field(..., examples=["FraudGuard API"], description="API service name.")
    version: str = Field(..., examples=["1.0.0"], description="API semantic version.")


class TransactionRequest(BaseModel):
    """Input schema for a single raw banking transaction."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "transaction_id": "TX001",
                "Time": 406.0,
                "Amount": 25.5,
                **{f"V{i}": 0.0 for i in range(1, 29)},
            }
        },
    )

    transaction_id: str | None = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description=(
            "Optional unique transaction identifier. "
            "If omitted or null, the API generates a UUID v4 automatically."
        ),
        examples=["TX001"],
    )
    Time: float = Field(
        ...,
        ge=0.0,
        description="Elapsed time in seconds (>= 0), used for cyclical encoding (86,400 s period).",
        examples=[406.0],
    )
    Amount: float = Field(
        ...,
        ge=0.0,
        description="Raw transaction amount (>= 0) before RobustScaler transformation.",
        examples=[25.5],
    )
    V1: float = Field(..., description="PCA component V1 (finite float).")
    V2: float = Field(..., description="PCA component V2 (finite float).")
    V3: float = Field(..., description="PCA component V3 (finite float).")
    V4: float = Field(..., description="PCA component V4 (finite float).")
    V5: float = Field(..., description="PCA component V5 (finite float).")
    V6: float = Field(..., description="PCA component V6 (finite float).")
    V7: float = Field(..., description="PCA component V7 (finite float).")
    V8: float = Field(..., description="PCA component V8 (finite float).")
    V9: float = Field(..., description="PCA component V9 (finite float).")
    V10: float = Field(..., description="PCA component V10 (finite float).")
    V11: float = Field(..., description="PCA component V11 (finite float).")
    V12: float = Field(..., description="PCA component V12 (finite float).")
    V13: float = Field(..., description="PCA component V13 (finite float).")
    V14: float = Field(..., description="PCA component V14 (finite float).")
    V15: float = Field(..., description="PCA component V15 (finite float).")
    V16: float = Field(..., description="PCA component V16 (finite float).")
    V17: float = Field(..., description="PCA component V17 (finite float).")
    V18: float = Field(..., description="PCA component V18 (finite float).")
    V19: float = Field(..., description="PCA component V19 (finite float).")
    V20: float = Field(..., description="PCA component V20 (finite float).")
    V21: float = Field(..., description="PCA component V21 (finite float).")
    V22: float = Field(..., description="PCA component V22 (finite float).")
    V23: float = Field(..., description="PCA component V23 (finite float).")
    V24: float = Field(..., description="PCA component V24 (finite float).")
    V25: float = Field(..., description="PCA component V25 (finite float).")
    V26: float = Field(..., description="PCA component V26 (finite float).")
    V27: float = Field(..., description="PCA component V27 (finite float).")
    V28: float = Field(..., description="PCA component V28 (finite float).")

    @field_validator("transaction_id", mode="before")
    @classmethod
    def ensure_transaction_id(cls, value: Any) -> str:
        """Preserve provided string identifier or generate a UUID v4 when null."""
        if value is None:
            return str(uuid.uuid4())
        if not isinstance(value, str):
            raise ValueError("transaction_id must be a string or null.")
        return value

    @field_validator("Time", "Amount", *PCA_FIELDS, mode="before")
    @classmethod
    def reject_non_finite_and_booleans(cls, value: Any) -> float:
        """Ensure numeric fields are strict finite ints/floats (no booleans, strings, NaN, or Inf)."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Value must be a real number (booleans and strings are rejected).")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError("Value must be finite (NaN and Inf are rejected).")
        return numeric_value


class PredictionResponse(BaseModel):
    """Output schema returned by POST /predict."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., description="Transaction identifier (provided or generated UUID).")
    prediction: Literal[0, 1] = Field(
        ..., description="Binary prediction: 1 if risk_score >= threshold_used else 0."
    )
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Predicted fraud probability in [0.0, 1.0]."
    )
    status: Literal["LEGITIMATE", "FRAUD"] = Field(
        ..., description="Human-readable decision label."
    )
    threshold_used: float = Field(
        ..., ge=0.0, le=1.0, description="Classification threshold loaded from threshold.json."
    )
