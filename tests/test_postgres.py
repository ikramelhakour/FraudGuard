"""Integration tests require a dedicated disposable Compose project."""
from contextlib import closing
import ast
import json
import os
import re
import secrets
from unittest.mock import MagicMock, Mock, patch

import httpx
from kafka import KafkaProducer, KafkaConsumer, TopicPartition
from kafka.admin import KafkaAdminClient, NewTopic
import psycopg2
import pytest

from src.api.config import PROJECT_ROOT
from src.api.schemas import PredictionResponse
from src.database.predictions import StorageError, connection_options, save_prediction
from src.streaming.config import settings
from src.streaming.consumer import consume
from src.streaming.producer import publish


def test_no_credentials():
    paths = [PROJECT_ROOT / name for name in ("configs/config.yaml", "docker-compose.yml",
                                              ".env.example", "postgres/init.sql")]
    for path in paths + list((PROJECT_ROOT / "src").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, (ast.Assign, ast.keyword)):
                    name = node.arg if isinstance(node, ast.keyword) else ast.unparse(node.targets[0])
                    if (name and name.lower().endswith("password")
                            and isinstance(node.value, ast.Constant) and node.value.value):
                        pytest.fail("Credential literal in " + path.name)
        elif re.search(r"""^[ \t]*\w*password[ \t]*[:=][ \t]*['"]?[^\s'"$#]+""", text, re.I | re.M):
            pytest.fail("Credential literal in " + path.name)
        if re.search(r"""postgres(ql)?://[^/\s]+@|PASSWORD\s+'[^']+'""", text, re.I):
            pytest.fail("Credential literal in " + path.name)
    assert "FG_DB_PASSWORD=\n" in paths[2].read_text()


def test_remote_tls(monkeypatch):
    monkeypatch.setenv("FG_DB_ENABLED", "1")
    monkeypatch.setenv("FG_DB_PASSWORD", secrets.token_hex())
    monkeypatch.setenv("FG_DB_HOST", "db.example.org")
    monkeypatch.setenv("FG_DB_CA", "")
    with pytest.raises(StorageError):
        connection_options()
    monkeypatch.setenv("FG_DB_CA", "ca.pem")
    assert connection_options()["sslmode"] == "verify-full"


def prediction(identifier):
    return PredictionResponse(transaction_id=identifier, prediction=0, risk_score=0.1,
                              threshold_used=0.5, status="LEGITIMATE")


def test_rollback_and_binding():
    conn = MagicMock()
    execute = conn.cursor.return_value.__enter__.return_value.execute
    execute.side_effect = psycopg2.OperationalError("private detail")
    identifier = "O'Brien"
    with patch("psycopg2.connect", return_value=conn), pytest.raises(StorageError) as error:
        save_prediction({}, prediction(identifier))
    assert "private detail" not in str(error.value)
    sql, params = execute.call_args.args
    assert identifier not in sql and params[0] == identifier
    assert conn.__exit__.call_args.args[0] is psycopg2.OperationalError
    conn.close.assert_called_once()


def test_invalid_and_outage():
    broker = MagicMock()
    bad = Mock(value=b'{"transaction_id":"invalid","Amount":-1}', topic="transactions",
               partition=0, offset=0)
    valid = dict(transaction_id="id", Amount=1, Time=1, **{f"V{i}": 0 for i in range(1, 29)})
    good = Mock(value=json.dumps(valid).encode(), topic="transactions", partition=0, offset=1)
    broker.__iter__.return_value = [bad, good]
    broker.commit_async.side_effect = lambda offsets, callback: callback(offsets, None)
    client = Mock()
    client.post.return_value = httpx.Response(200, json=prediction("id").model_dump(),
                                               request=httpx.Request("POST", "http://test"))
    with patch("psycopg2.connect", side_effect=psycopg2.OperationalError()) as connect:
        with pytest.raises(StorageError):
            consume(broker, client, settings(), broker.dlq, {})
    connect.assert_called_once()
    broker.dlq.send.assert_called_once()
    broker.commit_async.assert_called_once()
    assert next(iter(broker.commit_async.call_args.kwargs["offsets"].values())).offset == 1


@pytest.fixture
def isolated():
    if os.getenv("FG_ISOLATED_TEST") != "1":
        pytest.skip("Requires isolated Kafka and PostgreSQL")
    options = connection_options()
    assert options and options["port"] == 15439 and options["host"] == "127.0.0.1"
    return options


def test_permissions(isolated):
    for change in (dict(password=secrets.token_hex()), dict(user="postgres"), dict(dbname="postgres")):
        with pytest.raises(psycopg2.OperationalError):
            psycopg2.connect(**(isolated | change))
    with closing(psycopg2.connect(**isolated)) as conn, conn.cursor() as cur:
        cur.execute("""SELECT current_user, rolsuper, rolcreatedb, rolcreaterole,
                       has_database_privilege(current_database(),'CREATE'),
                       has_database_privilege(current_database(),'TEMP'),
                       has_schema_privilege('fraud','CREATE'),
                       has_column_privilege('fraud.predictions','recorded_at','INSERT')
                       FROM pg_roles WHERE rolname=current_user""")
        assert cur.fetchone() == ("fraudguard_app",) + (False,) * 7
        for privilege in ("SELECT", "UPDATE", "DELETE", "TRUNCATE"):
            cur.execute("SELECT has_table_privilege('fraud.predictions', %s)", (privilege,))
            assert not cur.fetchone()[0]
        with pytest.raises(psycopg2.errors.InsufficientPrivilege):
            cur.execute("SELECT * FROM fraud.predictions LIMIT 0")
    result = prediction("test'; SELECT 1; --" + secrets.token_hex(8))
    save_prediction(isolated, result)
    save_prediction(isolated, result)


def test_pipeline(isolated, tmp_path):
    address = "127.0.0.1:19092"
    topic = "test_" + secrets.token_hex(8)
    admin = KafkaAdminClient(bootstrap_servers=address)
    try:
        admin.create_topics([NewTopic(topic, 1, 1)])
    finally:
        admin.close()
    path = tmp_path / "synthetic.csv"
    path.write_text(",".join(["Time", "Amount", *(f"V{i}" for i in range(1, 29))])
                    + "\n" + ",".join(["1"] * 30) + "\n")
    cfg = settings(topic_transactions=topic, bootstrap_servers=address).model_copy(update={"dataset": path})
    producer = KafkaProducer(bootstrap_servers=address, acks="all")
    consumer = KafkaConsumer(topic, bootstrap_servers=address, group_id=topic,
                             auto_offset_reset="earliest", enable_auto_commit=False,
                             consumer_timeout_ms=9000)
    def predict(request):
        result = prediction(json.loads(request.content)["transaction_id"])
        return httpx.Response(200, json=result.model_dump())
    try:
        publish(producer, cfg)
        with httpx.Client(transport=httpx.MockTransport(predict)) as client:
            consume(consumer, client, cfg, producer, isolated)
        assert consumer.committed(TopicPartition(topic, 0)) == 1
    finally:
        consumer.close(autocommit=False)
        producer.close()
