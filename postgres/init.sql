\set ON_ERROR_STOP on
\set app_password `cat /run/secrets/app_password`
BEGIN;
SET LOCAL log_min_error_statement = 'panic';
SET LOCAL password_encryption = 'scram-sha-256';
CREATE ROLE fraudguard_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION
    NOBYPASSRLS CONNECTION LIMIT 8 PASSWORD :'app_password';
\unset app_password
REVOKE ALL ON DATABASE fraudguard_db FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE fraudguard_db TO fraudguard_app;
CREATE SCHEMA fraud;
CREATE TABLE fraud.predictions (
    transaction_id text PRIMARY KEY CHECK (length(transaction_id) BETWEEN 1 AND 256),
    prediction smallint NOT NULL CHECK (prediction IN (0, 1)),
    risk_score double precision NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    threshold_used double precision NOT NULL CHECK (threshold_used BETWEEN 0 AND 1),
    recorded_at timestamptz NOT NULL DEFAULT now()
);
GRANT USAGE ON SCHEMA fraud TO fraudguard_app;
GRANT INSERT (transaction_id, prediction, risk_score, threshold_used)
    ON fraud.predictions TO fraudguard_app;
COMMIT;
