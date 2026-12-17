@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ========================================================
echo   Hybrid RAG System - Go Gateway + Python NLP + Qdrant
echo ========================================================

where docker >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Docker tidak ditemukan. Silakan instal Docker Desktop terlebih dahulu.
    exit /b 1
)

docker info >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Docker daemon belum aktif. Jalankan Docker Desktop lalu ulangi kembali.
    exit /b 1
)

if not exist ".env" (
    echo [INFO] File .env belum ada, menyalin dari .env.example...
    copy /Y ".env.example" ".env" >nul
)

set "APP_PORT=8080"
for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /I "%%A"=="PORT" (
        if not "%%B"=="" set "APP_PORT=%%B"
    )
)

echo [INFO] Membangun dan menjalankan container Docker...
docker compose up -d --build
if %errorlevel% neq 0 (
    echo [ERROR] Gagal menjalankan docker compose. Periksa log container untuk detail.
    exit /b 1
)

echo.
echo [SUKSES] Layanan berjalan.
echo Akses antarmuka web : http://localhost:%APP_PORT%
echo Cek status container : docker compose ps
echo Hentikan layanan     : docker compose down
echo.
endlocal
