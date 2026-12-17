#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-local}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] Docker tidak ditemukan. Instal Docker Engine / Docker Desktop terlebih dahulu."
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "[ERROR] Plugin 'docker compose' (v2) tidak tersedia."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "[ERROR] Docker daemon belum aktif."
  exit 1
fi

if [ "$MODE" = "--stop" ] || [ "$MODE" = "stop" ]; then
  echo "[INFO] Menghentikan seluruh container..."
  docker compose -f docker-compose.yml -f docker-compose.vps.yml down 2>/dev/null || docker compose down
  exit 0
fi

if [ ! -f ".env" ]; then
  echo "[INFO] Menyalin .env.example ke .env..."
  cp .env.example .env
fi

APP_PORT="$(grep -E '^PORT=' .env | tail -n 1 | cut -d '=' -f 2- | tr -d '\r' || true)"
APP_PORT="${APP_PORT:-8080}"
APP_DOMAIN="$(grep -E '^DOMAIN=' .env | tail -n 1 | cut -d '=' -f 2- | tr -d '\r' || true)"

if [ "$MODE" = "--vps" ] || [ "$MODE" = "vps" ]; then
  echo "[INFO] Menjalankan stack produksi VPS dengan Caddy Auto-HTTPS..."
  docker compose -f docker-compose.yml -f docker-compose.vps.yml up -d --build
  echo "[SUKSES] Stack VPS aktif. Pastikan DNS ${APP_DOMAIN:-domain-anda} mengarah ke IP server (port 80/443)."
else
  echo "[INFO] Menjalankan stack lokal..."
  docker compose up -d --build
  echo "[SUKSES] Layanan aktif di http://localhost:${APP_PORT}"
fi

echo "Cek status : docker compose ps"
echo "Lihat log  : docker compose logs -f"
