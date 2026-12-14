"""Local streaming settings shared by both Kafka clients."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from src.api.config import PROJECT_ROOT, load_config


class StreamingSettings(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    bootstrap_servers: str
    topic_transactions: str
    topic_dlq: str
    consumer_group: str
    api_url: str
    interval_seconds: float = Field(ge=0)
    max_transactions: int | None = Field(gt=0)
    http_timeout: float = Field(gt=0)
    http_attempts: int = Field(ge=1, le=10)
    dataset: Path


def settings(**overrides) -> StreamingSettings:
    config = load_config()
    values = config["kafka"] | {k: v for k, v in overrides.items() if v is not None}
    return StreamingSettings(dataset=PROJECT_ROOT / config["data"]["raw_path"], **values)
