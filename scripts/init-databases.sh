#!/bin/sh
set -eu
# Скрипт выполняется PostgreSQL только при первом создании Docker volume.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
CREATE DATABASE mlflow;
SQL
