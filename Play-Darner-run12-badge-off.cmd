@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 12 - shader badge OFF, falsifier test, ~4 minutes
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
echo  RUN 12 - SHADER BADGE OFF, FALSIFIER TEST
echo.
echo  NO REBUILD - this is the exact Run 11 exe. The ONLY
echo  change is one env var: DARNER_SHADER_BADGE=0.
echo.
echo  Run 11 verdict: the present op's tail is SUB-PHASE 14,
echo  "the capture, screenshot, overlay and badge" - and inside
echo  it, the shader-compilation badge ("COMPILING SHADERS N",
echo  top-right corner, ON BY DEFAULT). It is drawn every frame
echo  while pipelines are being made: 1.28 ms a frame on
echo  average and a 22-39 ms stall once per ~20 frames - the
echo  burst cadence matches the pipeline-creation cadence
echo  exactly. It scales with queue depth (4.8 ms menu, 26 ms
echo  busy city), not with CPU or VRAM.
echo.
echo  This run turns the badge OFF and nothing else changes.
echo  The falsifier: if the badge is the cause, sub-phase 14
echo  collapses to ~0, the 22-39 ms stalls disappear from the
echo  presents line, and the top-right badge is GONE from the
echo  screen. If sub-phase 14 does NOT collapse, the badge is
echo  exonerated and we split it further.
echo.
echo  NOTE: the badge is a visible diagnostic overlay, so
echo  "off" changes what is drawn on screen (the badge text
echo  goes away) - it does NOT change the game's rendering
echo  quality.
echo.
echo  Same env as Runs 6-11 otherwise - nothing else changed.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       (shader replacement first) - that is normal, wait.
echo    2. Once in, drive/walk through a BUSY city area for
echo       2-3 minutes. That is enough.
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
  --set DARNER_CARD_TIMES=1 ^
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
