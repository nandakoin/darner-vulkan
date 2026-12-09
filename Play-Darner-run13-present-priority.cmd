@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 13 - present-thread priority ABOVE_NORMAL, ~4 minutes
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
echo  RUN 13 - PRESENT-THREAD PRIORITY, CANDIDATE TEST
echo.
echo  REBUILD - this exe adds DARNER_PRESENT_PRIORITY=1. One
echo  behavior change vs Run 12: the threads that present run
echo  ABOVE_NORMAL priority, once per thread, so the game's
echo  render thread is not preempted by the layer's own worker
echo  threads (bufahead/copyslab/heaps/pipeline are already
echo  BELOW_NORMAL) while the city is busy.
echo.
echo  Why: Run 12 showed a ~22 ms stall inside the present op's
echo  last region EVERY minute of the busy city - but every
echo  overlay source in that region is provably OFF in play
echo  mode (no panel, no advisor past the first minute, badge
echo  off, capture/screenshot unasked). A ~22 ms stall in a
echo  near-empty region = the presenting thread PREEMPTED under
echo  CPU load. This run gives it priority.
echo.
echo  The falsifier: if preemption is the cause, sub-phase 14's
echo  ~22 ms max collapses below 15 ms in most busy windows and
echo  the busy-city fps rises (30.8 -^> 35+). If it stays ~22 ms,
echo  the priority theory is DEAD and the next lever is cutting
echo  CPU load / finding the preempting source.
echo.
echo  Same env as Run 12 otherwise - nothing else changed.
echo  (DARNER_SHADER_BADGE=0 stays - it is part of the base.)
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
  --set DARNER_SHADER_BADGE=0 ^
  --set DARNER_PRESENT_PRIORITY=1
set "RC=%errorlevel%"
echo.
echo ============================================================
echo  Run exited with code %RC%.
if not "%RC%"=="0" echo  *** NONZERO EXIT - the run did NOT complete. Tell the assistant.
echo ============================================================
echo DONE. Logs are in %DARNER_DATA_DIR%\logs
echo EXIT: %RC%
pause
