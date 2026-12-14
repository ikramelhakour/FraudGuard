

"""Publish four records to the local topic and verify quarantine with an isolated group."""

import json
import logging
from uuid import uuid4

import httpx
from kafka import KafkaConsumer, KafkaProducer, TopicPartition

from src.streaming.config import settings
from src.streaming.consumer import consume


def main():
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("kafka").setLevel(logging.WARNING)
    config = settings()
    group = f"dlq-demo-{uuid4()}"
    source = TopicPartition(config.topic_transactions, 0)
    target = TopicPartition(config.topic_dlq, 0)
    with httpx.Client() as client:
        client.get(config.api_url + "/health").raise_for_status()
        consumer = KafkaConsumer(bootstrap_servers=config.bootstrap_servers, group_id=group,
                                 enable_auto_commit=False, consumer_timeout_ms=4000,
                                 max_poll_records=1)
        try:
            producer = KafkaProducer(bootstrap_servers=config.bootstrap_servers,
                                     acks="all", retries=2, max_block_ms=10000)
            try:
                ends = consumer.end_offsets([source, target])
                fields = {"Time": 5, "Amount": 10, **{f"V{i}": 0 for i in range(1, 29)}}
                messages = []
                for index in range(4):
                    key = str(uuid4()).encode()
                    data = dict(fields, transaction_id=key.decode())
                    if index == 2:
                        data["Amount"] = -1
                    value = b'{"broken":' if index == 1 else json.dumps(data).encode()
                    sent = producer.send(source.topic, partition=0, key=key, value=value).get(timeout=30)
                    assert sent.offset == ends[source] + index
                    messages.append((key, value))
                consumer.assign([source])
                consumer.seek(source, ends[source])
                consume(consumer, client, config, producer)
                assert consumer.committed(source) == ends[source] + 4
                consumer.assign([target])
                consumer.seek(target, ends[target])
                records = list(consumer)
                assert len(records) == 2
                for i, record in enumerate(records, 1):
                    assert (record.key, record.value) == messages[i]
                    headers = dict(record.headers)
                    assert int(headers["source_offset"]) == ends[source] + i
                    assert headers["source_topic"] == source.topic.encode()
                    assert headers["source_partition"] == b"0"
                    print(record.offset, headers)
                print(group, "verified", ends[source], "->", ends[source] + 4)
            finally:
                producer.close(timeout=10)
        finally:
            consumer.close(autocommit=False)


if __name__ == "__main__":
    main()
