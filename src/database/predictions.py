"""Persist only validated prediction results, before Kafka offset acknowledgement."""
from contextlib import closing
import os

from dotenv import dotenv_values
import psycopg2

from src.api.config import PROJECT_ROOT
from src.api.schemas import PredictionResponse


class StorageError(RuntimeError):
    pass


def connection_options():
    env = {**dotenv_values(PROJECT_ROOT / ".env", interpolate=False), **os.environ}
    enabled = env.get("FG_DB_ENABLED", "0")
    if enabled == "0":
        return None
    host = env.get("FG_DB_HOST", "127.0.0.1")
    password = env.get("FG_DB_PASSWORD")
    port = env.get("FG_DB_PORT", "55432")
    if (enabled != "1" or not password or not password.strip() or not host
            or not port or not port.isascii() or not port.isdigit()
            or len(port) > 5 or not 1 <= int(port) <= 65535):
        raise StorageError("Invalid database configuration")
    options = dict(host=host, port=int(port), dbname="fraudguard_db", user="fraudguard_app",
                   password=password, connect_timeout=5, require_auth="scram-sha-256",
                   options="-c statement_timeout=5000 -c lock_timeout=3000")
    if host == "127.0.0.1":
        options.update(sslmode="disable", hostaddr=host)
    else:
        ca = env.get("FG_DB_CA")
        if not ca or any(char in host for char in "/,\\@ "):
            raise StorageError("Remote database requires a TLS host and CA")
        options.update(sslmode="verify-full", sslrootcert=ca, gssencmode="disable")
    return options


def save_prediction(options, result: PredictionResponse):
    try:
        with closing(psycopg2.connect(**options)) as connection:
            with connection, connection.cursor() as cursor:
                cursor.execute(
                    """INSERT INTO fraud.predictions
                       (transaction_id, prediction, risk_score, threshold_used)
                       VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                    (result.transaction_id, result.prediction, result.risk_score,
                     result.threshold_used),
                )
    except (psycopg2.Error, UnicodeError, ValueError):
        raise StorageError("PostgreSQL write failed") from None
