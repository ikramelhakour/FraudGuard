"""Simulate raw transactions and wait for each Kafka acknowledgement."""

import argparse
import csv
from itertools import islice
import logging
import time

from kafka import KafkaProducer
from kafka.errors import KafkaError

from src.api.schemas import PCA_FIELDS, TransactionRequest
from src.streaming.config import StreamingSettings, settings

logger = logging.getLogger(__name__)


def publish(producer: KafkaProducer, config: StreamingSettings) -> None:
    fields = ("Time", "Amount", *PCA_FIELDS)
    with config.dataset.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not set(fields).issubset(rows.fieldnames or ()):
            raise ValueError("Missing raw transaction columns")
        for index, row in enumerate(islice(rows, config.max_transactions)):
            transaction = TransactionRequest(**{name: float(row[name]) for name in fields})
            if index:
                time.sleep(config.interval_seconds)
            result = producer.send(
                config.topic_transactions,
                key=transaction.transaction_id.encode(),
                value=transaction.model_dump_json().encode(),
            ).get(timeout=30)
            logger.info("Published id=%s partition=%s offset=%s",
                        transaction.transaction_id, result.partition, result.offset)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--interval", type=float)
    args = parser.parse_args()
    try:
        config = settings(max_transactions=args.limit, interval_seconds=args.interval)
        producer = KafkaProducer(bootstrap_servers=config.bootstrap_servers,
                                 acks="all", max_block_ms=10000)
        try:
            publish(producer, config)
        finally:
            producer.close(timeout=10)
    except KeyboardInterrupt:
        logger.info("Producer stopped")
    except (KafkaError, OSError, ValueError, TypeError, csv.Error) as exc:
        logger.error("Publication failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
