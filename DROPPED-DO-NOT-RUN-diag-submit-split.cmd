@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 20 - DIAGNOSTIC submit split (measurement-only), ~4 minutes
if not defined DARNER_GAME_DIR set "DARNER_GAME_DIR=E:\games\GTA6"
if not exist "%DARNER_GAME_DIR%\game_scarlett_master.exe" (
  echo Set DARNER_GAME_DIR to your dump folder containing game_scarlett_master.exe. 1>&2
  pause
  exit /b 2
)
set "runner=%~dp0target\diag\darner.exe"
if not exist "%runner%" (
  echo The diag build is missing. Run this in the Darner v2 folder first: 1>&2
  echo   cargo build --profile diag --locked -p darner --features diagnostics 1>&2
  echo It goes to target\diag and NEVER replaces the release exe of Runs 15-19. 1>&2
  pause
  exit /b 2
)
if not defined DARNER_CACHE_DIR set "DARNER_CACHE_DIR=E:\app\victory-cache"
if not defined DARNER_DATA_DIR set "DARNER_DATA_DIR=E:\app\victory-data"
if not defined DARNER_LOG if not defined RUST_LOG set "DARNER_LOG=debug"

echo.
echo ============================================================
echo  RUN 20 - DIAGNOSTIC SUBMIT SPLIT (MEASUREMENT-ONLY)
echo.
echo  This run MEASURES, it does not test an fps candidate.
echo  It runs the diag build (target\diag\darner.exe - a
echo  separate folder; the release exe of Runs 15-19 is
echo  untouched) with debug-level reports + DARNER_CARD_TIMES=1
echo  so the log captures the worker's submit phase split and
echo  the GPU gap decomposition - the data the code phase
echo  needs to pick the next candidate.
echo.
echo  IMPORTANT:
echo   - fps from this run is NOT comparable to Runs 14-19
echo     (diag build + card-times tax + debug logging). Do not
echo     judge performance from it.
echo   - the log will be VERY verbose (debug reports). That is
echo     the measurement, not a bug.
echo   - same game settings as the baseline: RT on, DLSS
echo     quality, Series X, everything else identical to the
echo     Run 15 base env.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear -
echo       that is normal. No shader rewrites; the runtime
echo       cache already holds Run 15/16/18's.
echo    2. Drive/walk through a BUSY city area for 2-3
echo       minutes. Same route as Run 14/15 if you can. You do
echo       not need to watch anything - the log is the product.
echo    3. Close the game. Done. Tell the assistant.
echo.
echo  DO NOT close this window until you are done playing. If
echo  the game never appears, or this vanishes, tell the
echo  assistant instead of closing anything.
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
  --set DARNER_CARD_TIMES=1 ^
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
  --set DARNER_RESIDENCY_PRIORITY=1 ^
  --set DARNER_HEAP_AHEAD=1 ^
  --set DARNER_SHADER_BADGE=0
set "RC=%errorlevel%"
echo.
echo ============================================================
echo  Run exited with code %RC%.
if not "%RC%"=="0" echo  *** NONZERO EXIT - the run did NOT complete. Tell the assistant.
echo ============================================================
echo DONE. Logs are in %DARNER_DATA_DIR%\logs
echo EXIT: %RC%
pause
