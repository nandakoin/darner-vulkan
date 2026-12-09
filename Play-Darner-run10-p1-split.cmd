@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 10 - recording-the-copy sub-phase split, measured only, ~4 minutes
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
echo  RUN 10 - RECORDING-THE-COPY SUB-PHASE SPLIT, MEASURED ONLY
echo.
echo  No warm-up stage: the caches are already warm, and a cold
echo  standalone launch is the kind that survives startup.
echo.
echo  Run 9 verdict: the present op's long tail sits inside
echo  "recording the copy" (phase 1). DeepSeek's join of the Run
echo  9 samples rules the CPU OUT (proc CPU is identical in the
echo  long and short windows, r = 0.11) and points at VRAM: it
echo  is the best single predictor of the phase-1 max (partial r
echo  0.518 after gq), the long windows carry +1.3 GB, and VRAM
echo  climbed to 14,962 of 16,303 MiB. So phase 1 stalls on a
echo  memory residency / eviction wait near the VRAM wall - not
echo  on the CPU, and not on the submission lock (measured
echo  exactly zero).
echo.
echo  This build splits phase 1 into five timed sub-phases on
echo  the presents line, to place the stall inside it:
echo    - up to its buffer index (the checks before the swap
echo      chain);
echo    - the swap chain's buffer index (GetCurrentBackBuffer
echo      Index - the top suspect, ties to the VRAM wall);
echo    - the copy list's slot and reset (allocator / ahead
echo      slot);
echo    - recording its commands (barriers + the copy);
echo    - closing it (the list's close path).
echo  Their sums add up to "recording the copy". Compare each
echo  sub-phase's max with VRAM to find the residency wait.
echo.
echo  The trio (priority boost / denormals) is DEFERRED - it is
echo  gated OFF in this build: the join rules out the CPU /
echo  preemption class it targets. Run 9's phase printer
echo  one-slot shift bug is FIXED here, so every phase number
echo  on the presents line is correct.
echo.
echo  Same env as Runs 6/7/8/9 - nothing else changed.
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
  --set DARNER_HEAP_AHEAD=1
set "RC=%errorlevel%"
echo.
echo ============================================================
echo  Run exited with code %RC%.
if not "%RC%"=="0" echo  *** NONZERO EXIT - the run did NOT complete. Tell the assistant.
echo ============================================================
echo DONE. Logs are in %DARNER_DATA_DIR%\logs
echo EXIT: %RC%
pause