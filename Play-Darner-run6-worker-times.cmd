@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 6 - worker-times verdict: warm-up, 15 s pause, then the measured run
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
echo  RUN 6 - THE WORKER-TIMES VERDICT (settings EXACTLY Run 5):
echo  The exe has the queue-worker counters built in. This run
echo  makes them print: "the queue worker's time (DARNER_CARD_TIMES)".
echo  That line settles worker-vs-title-pacing for the light
echo  windows (PLAN.md 1.7 criteria). No settings changed.
echo  DO NOT close this window until the game is up and you are
echo  done playing - if the measured stage vanishes instantly,
echo  tell the assistant instead of closing anything.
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
echo     starts by itself after a 15 second pause.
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
 --set DARNER_RESIDENCY_PRIORITY=1

echo.
echo ============================================================
echo  PAUSE - giving the closed game 15 s to fully exit before
echo  the measured run starts (last time stage 2 launched 2 s
echo  after the game died mid-suspend and never came up).
echo ============================================================
timeout /t 15 /nobreak

echo.
echo ============================================================
echo  STAGE 2 of 2 - MEASURED RUN (this is the one that counts)
echo.
echo  Same settings, plus telemetry (DARNER_CARD_TIMES=1).
echo  Watch for the game window - it takes ~1 minute to appear
echo  (shader replacement first). Do your normal benchmark route,
echo  then close the game. When it closes, everything is done -
echo  tell the assistant.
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
 --set DARNER_CARD_TIMES=1
set "RC=%errorlevel%"
echo.
echo ============================================================
echo  STAGE 2 exited with code %RC%.
if not "%RC%"=="0" echo  *** NONZERO EXIT - the measured run did NOT complete. Tell the assistant.
echo ============================================================
echo DONE. Logs are in %DARNER_DATA_DIR%\logs
echo EXIT: %RC%
pause
