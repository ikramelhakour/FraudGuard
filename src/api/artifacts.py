"""ML artifact loading and compatibility validation for the FraudGuard API."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import joblib

from src.api.config import ApiSettings


class ArtifactLoadError(RuntimeError):
    """Raised when an ML artifact is missing, unreadable, or incompatible."""


@dataclass(frozen=True)
class LoadedArtifacts:
    """In-memory container for validated inference artifacts."""

    model: Any
    preprocessor: Any
    threshold: float
    expected_features: list[str]
    cycle_period_seconds: int
    model_name: str
    metadata: dict[str, Any]


def _load_joblib_artifact(path: Path, label: str) -> Any:
    """Load a joblib artifact with explicit error messages."""
    if not path.exists():
        raise ArtifactLoadError(f"Missing {label} file: '{path}'.")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ArtifactLoadError(f"Failed to load {label} from '{path}': {exc}") from exc


def _load_threshold_metadata(path: Path) -> dict[str, Any]:
    """Load and parse threshold.json metadata."""
    if not path.exists():
        raise ArtifactLoadError(f"Missing threshold metadata file: '{path}'.")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception as exc:
        raise ArtifactLoadError(f"Invalid JSON in threshold metadata '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ArtifactLoadError(
            f"Threshold metadata '{path}' must contain a JSON object, got {type(data).__name__}."
        )
    return data


def _validate_threshold_and_features(
    threshold_data: dict[str, Any], settings: ApiSettings
) -> tuple[float, list[str], int]:
    """Validate threshold value, expected_features list, and cycle period."""
    if "threshold" not in threshold_data:
        raise ArtifactLoadError("Threshold metadata is missing required key 'threshold'.")

    raw_threshold = threshold_data["threshold"]
    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
        raise ArtifactLoadError(
            f"Invalid 'threshold' type: expected float in [0, 1], got {type(raw_threshold).__name__}."
        )
    threshold = float(raw_threshold)
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ArtifactLoadError(f"Threshold value must be finite and in [0, 1], got {threshold}.")

    expected_features = threshold_data.get("expected_features")
    if (
        not isinstance(expected_features, list)
        or len(expected_features) == 0
        or not all(isinstance(col, str) and col for col in expected_features)
    ):
        raise ArtifactLoadError(
            "Threshold metadata must define 'expected_features' as a non-empty list of column names."
        )

    if settings.amount_column not in expected_features:
        raise ArtifactLoadError(
            f"Expected features must contain '{settings.amount_column}' for scaling."
        )

    cycle_period = int(threshold_data.get("cycle_period_seconds", settings.cycle_period_seconds))
    if cycle_period <= 0 or cycle_period != settings.cycle_period_seconds:
        raise ArtifactLoadError(
            f"Incompatible cycle_period_seconds: metadata={cycle_period}, config={settings.cycle_period_seconds}."
        )

    return threshold, expected_features, cycle_period


def _validate_model_compatibility(model: Any, expected_features: list[str]) -> None:
    """Validate that the loaded model supports predict_proba and matches expected_features."""
    if not callable(getattr(model, "predict_proba", None)):
        raise ArtifactLoadError(
            f"Loaded model ({type(model).__name__}) does not expose a callable 'predict_proba' method."
        )

    n_features = getattr(model, "n_features_in_", None)
    if n_features is not None and int(n_features) != len(expected_features):
        raise ArtifactLoadError(
            f"Feature count mismatch: model expects {int(n_features)}, "
            f"threshold.json defines {len(expected_features)}."
        )

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None:
        raise ArtifactLoadError("Loaded model does not expose 'feature_names_in_' for order verification.")

    model_features_list = [str(col) for col in model_features]
    if model_features_list != expected_features:
        raise ArtifactLoadError(
            "Feature order mismatch between model.feature_names_in_ and threshold.json expected_features: "
            f"model={model_features_list} != json={expected_features}."
        )


def _validate_preprocessor_compatibility(preprocessor: Any, settings: ApiSettings) -> None:
    """Validate that the loaded preprocessor transforms the configured Amount column."""
    if not callable(getattr(preprocessor, "transform", None)):
        raise ArtifactLoadError(
            f"Loaded preprocessor ({type(preprocessor).__name__}) does not expose a callable 'transform' method."
        )

    n_features = getattr(preprocessor, "n_features_in_", None)
    if n_features is not None and int(n_features) != 1:
        raise ArtifactLoadError(
            f"Preprocessor must expect exactly 1 feature ('{settings.amount_column}'), got {int(n_features)}."
        )

    prep_features = getattr(preprocessor, "feature_names_in_", None)
    if prep_features is not None:
        prep_features_list = [str(col) for col in prep_features]
        if prep_features_list != [settings.amount_column]:
            raise ArtifactLoadError(
                f"Preprocessor feature mismatch: expected ['{settings.amount_column}'], got {prep_features_list}."
            )


def load_artifacts(settings: ApiSettings) -> LoadedArtifacts:
    """Load and cross-validate the champion model, preprocessor, and threshold metadata."""
    model = _load_joblib_artifact(settings.champion_model_path, "champion model")
    preprocessor = _load_joblib_artifact(settings.preprocessor_path, "preprocessor")
    threshold_data = _load_threshold_metadata(settings.threshold_path)

    threshold, expected_features, cycle_period = _validate_threshold_and_features(
        threshold_data, settings
    )
    _validate_model_compatibility(model, expected_features)
    _validate_preprocessor_compatibility(preprocessor, settings)

    return LoadedArtifacts(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        expected_features=expected_features,
        cycle_period_seconds=cycle_period,
        model_name=str(threshold_data.get("model_name", type(model).__name__)),
        metadata=threshold_data,
    )


def get_loaded_artifacts(app_state: Any) -> LoadedArtifacts:
    """Retrieve preloaded ML artifacts from FastAPI application state."""
    artifacts = getattr(app_state, "artifacts", None)
    if artifacts is None:
        raise ArtifactLoadError("ML artifacts are not loaded in application state.")
    return artifacts
