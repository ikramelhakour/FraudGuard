from datetime import datetime, timezone
import json
from unittest.mock import MagicMock, Mock, patch

import httpx
from kafka.errors import CommitFailedError, KafkaTimeoutError, NoBrokersAvailable, NotCoordinatorForGroupError
import pytest

from src.streaming.config import settings
from src.streaming.consumer import OffsetAndMetadata, TopicPartition, consume, main


PAYLOAD = {"transaction_id": "tx", "Time": 5, "Amount": 10,
           **{f"V{i}": 0 for i in range(1, 29)}}
RESULT = {"transaction_id": "tx", "prediction": 0, "status": "LEGITIMATE",
          "risk_score": 0.1, "threshold_used": 0.92}


@pytest.fixture
def broker():
    record = Mock(key=b'tx', topic="transactions", partition=2, offset=7, value=json.dumps(PAYLOAD).encode())
    consumer = MagicMock()
    consumer.__iter__.return_value = [record]
    consumer.commit_async.side_effect = lambda offsets, callback: callback(offsets, None)
    return consumer


def response(code, data=RESULT):
    return httpx.Response(code, json=data, request=httpx.Request("POST", "http://test/predict"))


@pytest.mark.parametrize("result", [RESULT, dict(RESULT, prediction=1, status="FRAUD", risk_score=0.99)])
def test_score_then_commit(broker, result):
    def post(*args, **kwargs):
        broker.commit_async.assert_not_called()
        return response(200, result)

    client = Mock()
    client.post.side_effect = post
    config = settings()
    consume(broker, client, config, broker.dlq)
    client.post.assert_called_once_with(config.api_url + "/predict", json=PAYLOAD,
                                        timeout=config.http_timeout)
    broker.dlq.send.assert_not_called()
    assert broker.commit_async.call_args.kwargs["offsets"] == {
        TopicPartition("transactions", 2): OffsetAndMetadata(8, "")
    }


@pytest.mark.parametrize("value", [None, b"{", b"{}", b"[]",
                                  json.dumps(dict(PAYLOAD, Class=1)),
                                  json.dumps(dict(PAYLOAD, Amount=-1)),
                                  json.dumps(dict(PAYLOAD, transaction_id=None))])
def test_invalid_message_then_valid(broker, value):
    if isinstance(value, str):
        value = value.encode()
    bad = Mock(topic="transactions", key=b"bad", value=value, partition=2, offset=6)
    broker.__iter__.return_value.insert(0, bad)
    client = Mock()
    client.post.return_value = response(200)
    before = datetime.now(timezone.utc)
    ack = broker.dlq.send.return_value.get
    ack.side_effect = lambda timeout: broker.commit_async.assert_not_called()
    consume(broker, client, settings(), broker.dlq)
    ack.assert_called_once_with(timeout=30)
    sent = broker.dlq.send.call_args
    assert sent.args == ("transactions_dlq",)
    assert sent.kwargs["key"] == bad.key and sent.kwargs["value"] == value
    headers = dict(sent.kwargs["headers"])
    assert headers["source_topic"] == b"transactions"
    assert headers["source_partition"] == b"2"
    assert headers["source_offset"] == b"6"
    assert headers["reason"]
    assert before <= datetime.fromisoformat(headers["quarantined_at"].decode()) <= datetime.now(timezone.utc)
    client.post.assert_called_once()
    assert [c.kwargs["offsets"] for c in broker.commit_async.call_args_list] == [
        {TopicPartition("transactions", 2): OffsetAndMetadata(n, "")} for n in (7, 8)
    ]


@pytest.mark.parametrize("failure,attempts", [
    (response(401), 1), (response(503), 3), (httpx.ReadTimeout("timeout"), 3),
    (response(200, {}), 1), (response(200, dict(RESULT, transaction_id="other")), 1),
])
def test_failure_no_commit(broker, failure, attempts):
    client = Mock()
    client.post.side_effect = [failure] * 3
    with patch("src.streaming.consumer.time.sleep"), pytest.raises((httpx.HTTPError, ValueError)):
        consume(broker, client, settings(http_attempts=3), broker.dlq)
    broker.dlq.send.assert_not_called()
    assert client.post.call_count == attempts
    broker.commit_async.assert_not_called()


def test_recovery(broker):
    client = Mock()
    client.post.side_effect = [response(503), response(200)]
    with patch("src.streaming.consumer.time.sleep"):
        consume(broker, client, settings(http_attempts=2), broker.dlq)
    broker.commit_async.assert_called_once()


def test_failed_commit_propagates(broker):
    broker.commit_async.side_effect = CommitFailedError()
    client = Mock()
    client.post.return_value = response(200)
    with pytest.raises(CommitFailedError):
        consume(broker, client, settings(), broker.dlq)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), NoBrokersAvailable()])
def test_shutdown_without_auto_commit(error):
    with patch("src.streaming.consumer.KafkaConsumer") as factory, patch("src.streaming.consumer.KafkaProducer") as producer:
        factory.return_value.__iter__.side_effect = error
        if isinstance(error, KeyboardInterrupt):
            main()
        else:
            with pytest.raises(SystemExit):
                main()
        assert factory.call_args.kwargs["enable_auto_commit"] is False
        producer.return_value.close.assert_called_once_with(timeout=10)
        factory.return_value.close.assert_called_once_with(autocommit=False)


def test_422(broker):
    client = Mock()
    client.post.return_value = response(422)
    consume(broker, client, settings(), broker.dlq)
    client.post.assert_called_once()
    assert b"422" in dict(broker.dlq.send.call_args.kwargs["headers"])["reason"]
    broker.dlq.send.return_value.get.assert_called_once()
    broker.commit_async.assert_called_once()


@pytest.mark.parametrize("on_ack", [True, False])
def test_dlq_unavailable(broker, on_ack):
    broker.__iter__.return_value.insert(0, Mock(topic="transactions", partition=2,
                                                offset=6, key=None, value=b"\xff"))
    send = broker.dlq.send
    failure = send.return_value.get if on_ack else send
    failure.side_effect = KafkaTimeoutError()
    client = Mock()
    with pytest.raises(KafkaTimeoutError):
        consume(broker, client, settings(), broker.dlq)
    assert send.call_args.kwargs["value"] == b"\xff"
    assert send.call_args.kwargs["key"] is None
    broker.commit_async.assert_not_called()
    client.post.assert_not_called()


def test_commit_timeout(broker):
    broker.commit_async.side_effect = None
    client = Mock()
    client.post.return_value = response(200)
    with patch("src.streaming.consumer.time.monotonic", side_effect=[0, 11]), pytest.raises(KafkaTimeoutError):
        consume(broker, client, settings(), broker.dlq)
    broker.commit_async.assert_called_once()
    broker.dlq.send.assert_not_called()


def test_commit_retries_bounded(broker):
    broker.commit_async.side_effect = lambda offsets, callback: callback(offsets, NotCoordinatorForGroupError())
    client = Mock()
    client.post.return_value = response(200)
    with patch("src.streaming.consumer.time.sleep"), pytest.raises(NotCoordinatorForGroupError):
        consume(broker, client, settings(), broker.dlq)
    assert broker.commit_async.call_count == 3
    client.post.assert_called_once()


def test_connect_retries_bounded():
    with patch("src.streaming.consumer.KafkaConsumer", side_effect=NoBrokersAvailable()) as factory:
        with patch("src.streaming.consumer.time.sleep"), pytest.raises(SystemExit):
            main()
    assert factory.call_count == 3
