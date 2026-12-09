@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 11 - recording-commands split, measured only, ~4 minutes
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
echo  RUN 11 - RECORDING-COMMANDS SPLIT, MEASURED ONLY
echo.
echo  No warm-up stage: the caches are already warm, and a cold
echo  standalone launch is the kind that survives startup.
echo.
echo  Run 10 verdict: the present op's tail is SUB-PHASE 9,
echo  "recording its commands" - 0.98 ms a frame on average and
echo  ~100%% of the phase-1 max, a ~21.5 ms burst once per ~22
echo  frames. Everything else in the split is innocent: the swap
echo  chain's buffer index (the top suspect) measured 0.14 ms,
echo  and the VRAM lead is retracted (r -0.08; Run 9's 0.651 was
echo  a segment confound). In the city, sub-phase 9 records:
echo  the card-zone label, the barrier build + record, then the
echo  picture and the over-plane drawn with planes::record (an
echo  SRV into a rotating descriptor slot + pipeline state +
echo  draw), then the capture/screenshot/overlay/badge checks
echo  (all early-return). NO CopyResource, no fence waits.
echo.
echo  This build splits sub-phase 9 into four timed sub-phases
echo  on the presents line, to place the ~21.5 ms burst:
echo    - the barriers' build and record (with the layer label);
echo    - the picture's copy (CopyResource - expected ~0 in the
echo      city; confirms the draw path);
echo    - the planes' recording (view + pipeline + draw - the
echo      named suspect: an SRV written into a slot the GPU may
echo      still read while earlier copies are in flight);
echo    - the capture, screenshot, overlay and badge.
echo  Their sums add up to "recording its commands". Whichever
echo  of the four carries the burst names the fix. Known false
echo  positive: the first window only - the draw pipeline is
echo  made synchronously on a cache miss.
echo.
echo  The trio (priority boost / denormals) stays DEFERRED and
echo  gated OFF. No FPS change is expected from this build; it
echo  only moves timers.
echo.
echo  Same env as Runs 6/7/8/9/10 - nothing else changed.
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
