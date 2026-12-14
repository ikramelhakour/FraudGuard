"""Configuration loader for the FraudGuard FastAPI service."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class ApiSettings:
    """Centralized settings loaded from configs/config.yaml."""

    project_name: str
    version: str
    host: str
    port: int
    champion_model_path: Path
    preprocessor_path: Path
    threshold_path: Path
    cycle_period_seconds: int
    time_column: str
    amount_column: str
    pca_columns_prefix: str


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the project YAML configuration file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_api_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> ApiSettings:
    """Build typed API settings from configs/config.yaml."""
    cfg = load_config(config_path)
    project_cfg = cfg["project"]
    api_cfg = cfg["api"]
    features_cfg = cfg["features"]
    models_cfg = cfg["models"]

    return ApiSettings(
        project_name=str(project_cfg["name"]),
        version=str(project_cfg["version"]),
        host=str(api_cfg["host"]),
        port=int(api_cfg["port"]),
        champion_model_path=PROJECT_ROOT / models_cfg["champion_model_path"],
        preprocessor_path=PROJECT_ROOT / features_cfg["preprocessor_path"],
        threshold_path=PROJECT_ROOT / models_cfg["threshold_path"],
        cycle_period_seconds=int(features_cfg["cycle_period_seconds"]),
        time_column=str(features_cfg["time_column"]),
        amount_column=str(features_cfg["amount_column"]),
        pca_columns_prefix=str(features_cfg["pca_columns_prefix"]),
    )
