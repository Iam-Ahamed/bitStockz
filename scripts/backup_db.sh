#!/usr/bin/env bash
set -euo pipefail

BACKUP_DIR="${1:-./backups}"
POSTGRES_DB="${POSTGRES_DB:-bitstockz}"
POSTGRES_USER="${POSTGRES_USER:-bitstockz_app}"
CONTAINER_NAME="${CONTAINER_NAME:-bitstockz-timescaledb}"
TS="$(date +%Y%m%d_%H%M%S)"

mkdir -p "${BACKUP_DIR}/state_${TS}"
echo "[bitStockz] Dumping PostgreSQL database '${POSTGRES_DB}' -> ${BACKUP_DIR}/bitstockz_db_${TS}.sql"
docker exec "${CONTAINER_NAME}" pg_dump -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" > "${BACKUP_DIR}/bitstockz_db_${TS}.sql"

[ -d "./backend/data" ] && cp -r ./backend/data "${BACKUP_DIR}/state_${TS}/" || true
[ -d "./backend/artifacts/models" ] && cp -r ./backend/artifacts/models "${BACKUP_DIR}/state_${TS}/" || true
echo "[bitStockz] Backup complete: ${BACKUP_DIR}/bitstockz_db_${TS}.sql"
