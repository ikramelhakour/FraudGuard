"""Commit each record after a validated prediction or acknowledged quarantine."""

from datetime import datetime, timezone
import json
import logging
import time

import httpx
from kafka import KafkaConsumer, KafkaProducer, TopicPartition
from kafka.errors import KafkaError, KafkaTimeoutError
from kafka.structs import OffsetAndMetadata
from pydantic import ValidationError

from src.api.schemas import PredictionResponse, TransactionRequest
from src.database.predictions import StorageError, connection_options, save_prediction
from src.streaming.config import StreamingSettings, settings

logger = logging.getLogger(__name__)


def score(client: httpx.Client, transaction: TransactionRequest,
          config: StreamingSettings) -> PredictionResponse:
    for attempt in range(1, config.http_attempts + 1):
        try:
            response = client.post(
                config.api_url.rstrip("/") + "/predict",
                json=transaction.model_dump(),
                timeout=config.http_timeout,
            )
            response.raise_for_status()
            result = PredictionResponse.model_validate_json(response.content, strict=True)
            if result.transaction_id != transaction.transaction_id:
                raise ValueError("Prediction ID mismatch")
            return result
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if isinstance(exc, httpx.HTTPStatusError):
                if exc.response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise
            if attempt == config.http_attempts:
                raise
            logger.warning("Temporary HTTP failure id=%s attempt=%d: %s",
                           transaction.transaction_id, attempt, exc)
            time.sleep(min(attempt, 5))


def quarantine(producer, topic, record, reason):
    metadata = {
        "source_topic": record.topic,
        "source_partition": str(record.partition),
        "source_offset": str(record.offset),
        "quarantined_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }
    producer.send(
        topic, key=record.key, value=record.value,
        headers=[(name, value.encode()) for name, value in metadata.items()],
    ).get(timeout=30)
    logger.warning("Quarantined partition=%d offset=%d reason=%s",
                   record.partition, record.offset, reason)


def process(record, client, config, dlq):
    try:
        payload = json.loads(record.value or b"")
        if not isinstance(payload, dict) or not payload.get("transaction_id"):
            raise ValueError("Missing Kafka transaction ID")
        transaction = TransactionRequest.model_validate(payload)
        identifier = transaction.transaction_id
        if (not identifier.strip() or len(identifier) > 256 or not identifier.isprintable()):
            raise ValueError("Invalid transaction ID")
    except ValidationError as exc:
        error = exc.errors(include_input=False)[0]
        reason = f"Invalid field {error['loc']}: {error['type']}"
    except (ValueError, RecursionError, OverflowError) as exc:
        reason = f"Invalid input: {exc}"
    else:
        # A malformed prediction is an API failure, never a bad input record.
        try:
            return score(client, transaction, config)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 422:
                raise
            reason = "HTTP 422: transaction rejected by /predict"
    quarantine(dlq, config.topic_dlq, record, reason)


def commit_record(consumer, record):
    """Wait for the actual commit callback, including after coordinator discovery."""
    partition = TopicPartition(record.topic, record.partition)
    offsets = {partition: OffsetAndMetadata(record.offset + 1, "")}
    for attempt in range(3):
        replies = []
        consumer.commit_async(offsets=offsets, callback=lambda _, reply: replies.append(reply))
        deadline = time.monotonic() + 10
        while not replies:
            if time.monotonic() >= deadline:
                raise KafkaTimeoutError("Offset commit not confirmed")
            # kafka-python-ng 2.2.3 retries commit() forever. Drive only network
            # I/O and callbacks here, without fetching or advancing another record.
            consumer._client.poll(timeout_ms=100)
            consumer._coordinator._invoke_completed_offset_commit_callbacks()
        reply = replies[0]
        if not isinstance(reply, Exception):
            return
        if not getattr(reply, "retriable", False) or attempt == 2:
            raise reply
        time.sleep(1)


def consume(consumer: KafkaConsumer, client: httpx.Client, config: StreamingSettings,
            dlq: KafkaProducer, db_options=None):
    for record in consumer:
        logger.info("Received partition=%d offset=%d", record.partition, record.offset)
        result = process(record, client, config, dlq)
        if result is not None:
            if db_options is not None:
                save_prediction(db_options, result)
            log = logger.warning if result.prediction else logger.info
            log("Scored id=%s risk_score=%.6f prediction=%d status=%s",
                result.transaction_id, result.risk_score, result.prediction, result.status)
        commit_record(consumer, record)
        logger.info("Committed partition=%d next_offset=%d", record.partition, record.offset + 1)


def connect(factory, *args, **kwargs):
    for attempt in range(3):
        try:
            return factory(*args, **kwargs)
        except KafkaError as exc:
            if not exc.retriable or attempt == 2:
                raise
            logger.warning("Kafka connection failed: %s", exc)
            time.sleep(1)


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        config = settings()
        db_options = connection_options()
        logger.info("PostgreSQL persistence %s", "enabled" if db_options else "disabled")
        if config.topic_dlq == config.topic_transactions:
            raise ValueError("DLQ must differ from the source topic")
        consumer = connect(
            KafkaConsumer,
            config.topic_transactions,
            bootstrap_servers=config.bootstrap_servers,
            group_id=config.consumer_group,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            max_poll_records=1,
        )
        try:
            logger.info("Listening on %s", config.topic_transactions)
            dlq = connect(KafkaProducer, bootstrap_servers=config.bootstrap_servers,
                          acks="all", retries=2, max_block_ms=10000, request_timeout_ms=8000)
            try:
                with httpx.Client() as client:
                    consume(consumer, client, config, dlq, db_options)
            finally:
                dlq.close(timeout=10)
        finally:
            consumer.close(autocommit=False)
    except KeyboardInterrupt:
        logger.info("Consumer stopped")
    except StorageError:
        logger.error("PostgreSQL failure. Consumer stopped without committing the record.")
        raise SystemExit(1) from None
    except (KafkaError, httpx.HTTPError, ValueError) as exc:
        logger.error("Consumer stopped before confirmed commit: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
