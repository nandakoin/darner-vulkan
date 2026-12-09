@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 20 - SYNC submit (async worker OFF), ~4 minutes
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
echo  RUN 20 - SYNC SUBMIT (ASYNC WORKER OFF), CANDIDATE TEST
echo.
echo  ONE CHANGE vs Run 15: DARNER_ASYNC_SUBMIT=0. The
echo  guest's ExecuteCommandLists / Signal / Wait / Present
echo  run on the TITLE's own threads instead of being
echo  offloaded to the serial darner-queue worker
echo  (host.rs:1248-1263, documented switch, 0/off/false).
echo.
echo  WHY: our measurement says the serial worker's submit
echo  latency is the one thing that correlates with the GPU
echo  starving between lists (r=+0.76), and the gap is
echo  7.83 ms/frame = 23%% of the frame (DeepSeek, Run 13).
echo  The sibling fork PegasusVI has NO async worker at all
echo  - the title thread submits directly. This switch has
echo  never been run in 20 runs. Free to test, no build.
echo.
echo  HONEST CAVEAT: with the worker gone the title threads
echo  BLOCK in ExecuteCommandLists instead of waiting on our
echo  worker (10.57 ms/frame of wait today). That is exactly
echo  why the worker was added - the outcome is open.
echo.
echo  Prediction (falsifiable): busy-bin (draws 3000+) mean
echo  fps rises +0.3 or more over Run 15's twin 32.40 on a
echo  comparable segment. Falsifier: below +0.3 = the
echo  architecture lever is dead; a drop = worker stays,
echo  we close this branch.
echo.
echo  THIS MODE HAS NEVER BEEN RUN. If the game crashes,
echo  hangs, or looks broken, close it and tell the
echo  assistant - that is data, not a failure.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       - that is normal. No shader rewrites; the cache
echo       is warm from Runs 15-19 (same exe, same version).
echo    2. Drive/walk through a BUSY city area for 2-3
echo       minutes. Same route as Run 14/15 if you can.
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
  --set DARNER_ASYNC_SUBMIT=0 ^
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