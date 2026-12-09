@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 3 - dstorage readers: one click, warm-up, then measured run
if not defined DARNER_GAME_DIR set "DARNER_GAME_DIR=E:\games\GTA6"
if not exist "%DARNER_GAME_DIR%\game_scarlett_master.exe" (
  echo Set DARNER_GAME_DIR to your dump folder containing game_scarlett_master.exe. 1>&2
  pause
  exit /b 2
)
set "runner=%~dp0target\release\darner.exe"
if not exist "%runner%" (
  echo Run cargo build --release --locked -p darner in this folder. 1>&2
  pause
  exit /b 2
)
if not defined DARNER_CACHE_DIR set "DARNER_CACHE_DIR=E:\app\victory-cache"
if not defined DARNER_DATA_DIR set "DARNER_DATA_DIR=E:\app\victory-data"
if not defined DARNER_LOG if not defined RUST_LOG set "DARNER_LOG=info"

echo.
echo ============================================================
echo  RUN 3 - dstorage READERS (larpcity 447b9cb port): each
echo  worker reads through its own file handle instead of all
echo  8 workers serializing on one. Settings are EXACTLY the
echo  Run 0 baseline. FRAME_AHEAD is OFF (not set) - this run
echo  measures the dstorage port alone.
echo  Watch: city-entry dips, driving fps recovery, 1% low.
echo ============================================================
echo.
echo ============================================================
echo  STAGE 1 of 2 - WARM-UP (no telemetry, results not counted)
echo.
echo  1. The preload window appears; let it finish or click "Play now".
echo  2. In the game, drive/walk around for 2-3 minutes, anywhere.
echo     This warms the caches so the measured run is not slow
echo     because of first-time work.
echo  3. Close the game normally when done. The measured run
echo     starts by itself.
echo ============================================================
echo.
"%runner%" play "%DARNER_GAME_DIR%\game_scarlett_master.exe" ^
 --fps 60 ^
 --res 1440 ^
 --dlss quality ^
 --reflex off ^
 --set DARNER_RT=hardware ^
 --set DARNER_RT_WHOLE=1 ^
 --set DARNER_MAX_FRAME_LATENCY=1 ^
 --set DARNER_SWAPCHAIN_BUFFERS=3 ^
 --set DARNER_LATE_MOST=512 ^
 --set DARNER_ASYNC_SUBMIT=1 ^
 --set DARNER_EARLY_COPY_FLUSH=1 ^
 --set DARNER_REFRESH_ADD_SIFT=1 ^
 --set DARNER_BUFFER_AHEAD_FRAME_MB=64 ^
 --set DARNER_BUFFER_AHEAD_FRAME_N=64 ^
 --set DARNER_BUFFER_AHEAD_IDLE_MB=256 ^
 --set DARNER_COPY_SLABS=1 ^
 --set DARNER_ONE_MAKER=1 ^
 --set DARNER_CORES=free ^
 --set DARNER_DSTORAGE_WORKERS=8 ^
 --set DARNER_PIPELINE_WAIT_MS=8 ^
 --set DARNER_TEXTURE_AT_CACHE=1 ^
 --set DARNER_PRELOAD=1 ^
 --set DARNER_SKIP_BINK=1 ^
 --set DARNER_HOST_FLOAT=1 ^
 --set DARNER_HOST_NATIVE16=1

echo.
echo ============================================================
echo  STAGE 2 of 2 - MEASURED RUN (this is the one that counts)
echo.
echo  Same settings, plus telemetry (DARNER_CARD_TIMES=1).
echo  Do your normal benchmark route now, then close the game.
echo  When it closes, everything is done - tell the assistant.
echo ============================================================
echo.
"%runner%" play "%DARNER_GAME_DIR%\game_scarlett_master.exe" ^
 --fps 60 ^
 --res 1440 ^
 --dlss quality ^
 --reflex off ^
 --set DARNER_RT=hardware ^
 --set DARNER_RT_WHOLE=1 ^
 --set DARNER_MAX_FRAME_LATENCY=1 ^
 --set DARNER_SWAPCHAIN_BUFFERS=3 ^
 --set DARNER_LATE_MOST=512 ^
 --set DARNER_ASYNC_SUBMIT=1 ^
 --set DARNER_EARLY_COPY_FLUSH=1 ^
 --set DARNER_REFRESH_ADD_SIFT=1 ^
 --set DARNER_BUFFER_AHEAD_FRAME_MB=64 ^
 --set DARNER_BUFFER_AHEAD_FRAME_N=64 ^
 --set DARNER_BUFFER_AHEAD_IDLE_MB=256 ^
 --set DARNER_COPY_SLABS=1 ^
 --set DARNER_ONE_MAKER=1 ^
 --set DARNER_CORES=free ^
 --set DARNER_DSTORAGE_WORKERS=8 ^
 --set DARNER_PIPELINE_WAIT_MS=8 ^
 --set DARNER_TEXTURE_AT_CACHE=1 ^
 --set DARNER_PRELOAD=1 ^
 --set DARNER_SKIP_BINK=1 ^
 --set DARNER_HOST_FLOAT=1 ^
 --set DARNER_HOST_NATIVE16=1 ^
 --set DARNER_CARD_TIMES=1
echo.
echo DONE. Logs are in %DARNER_DATA_DIR%\logs
echo EXIT: %errorlevel%
pause
