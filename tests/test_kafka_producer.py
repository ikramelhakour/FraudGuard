import json
from unittest.mock import Mock, patch

from kafka.errors import KafkaTimeoutError
import pytest

from src.streaming.config import settings
from src.streaming.producer import publish


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "sample.csv"
    header = ["Time", "Amount", *(f"V{i}" for i in range(1, 29)), "Class"]
    row = ",".join(map(str, range(31)))
    path.write_text(",".join(header) + "\n" + (row + "\n") * 3)
    return settings(max_transactions=2, interval_seconds=0.2).model_copy(update={"dataset": path})


def test_publish(config):
    producer = Mock()
    with patch("src.streaming.producer.time.sleep") as sleep:
        publish(producer, config)
    sleep.assert_called_once_with(0.2)
    assert producer.send.call_count == 2
    ids = set()
    for call in producer.send.call_args_list:
        assert call.args == ("transactions",)
        data = json.loads(call.kwargs["value"])
        assert set(data) == {"transaction_id", "Time", "Amount", *(f"V{i}" for i in range(1, 29))}
        assert "Class" not in data
        assert data["Amount"] == 1 and data["V28"] == 29
        assert call.kwargs["key"] == data["transaction_id"].encode()
        ids.add(data["transaction_id"])
    assert len(ids) == 2


def test_failed_ack_stops_publication(config):
    producer = Mock()
    producer.send.return_value.get.side_effect = KafkaTimeoutError()
    with pytest.raises(KafkaTimeoutError):
        publish(producer, config)
    producer.send.assert_called_once()
