@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 16 - DLSS balanced (quality-side test), ~4 minutes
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
echo  RUN 16 - DLSS BALANCED, QUALITY-SIDE TEST
echo.
echo  The ONE change vs Run 15: the DLSS mode. --dlss balanced
echo  sets DARNER_UPSCALER_SCALE=0.58: internal render drops
echo  1712x960 to 1488x832 (-24.7%% pixels), output stays
echo  2560x1440, UI plane unchanged. Same binary as Run 15 -
echo  no rebuild, shader cache stays warm.
echo.
echo  Why: the code-side well is dry (Runs 13-15 closed every
echo  candidate; GPU binds at p50/p90 = 99%% util). The only
echo  lever left with a PREDICTED gain is pixel count.
echo.
echo  Prediction (falsifiable): busy-bin (draws 3000+) mean
echo  33.72 fps (Run 14 baseline) rises to 38.5-40.8 (+4.8 to
echo  +7.1) at a 0.5-0.7 pixel-bound share. Falsifier: gain
echo  below +1.5 fps - the frame is NOT pixel-bound; the
echo  remaining ~4.7 ms is shader/RT work, and the next
echo  answer is RT off or nothing.
echo.
echo  WHAT YOU WILL SEE: DLSS Balanced at 1440p output - the
echo  picture is slightly softer than Quality, most visible
echo  in motion and fine detail. If it feels unacceptable,
echo  that is data too - tell the assistant.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       - that is normal, wait. No shader rewrites this
echo       time; the runtime cache already holds Run 15's.
echo    2. Once in, drive/walk through a BUSY city area for
echo       2-3 minutes. Same route as Run 14/15 if you can.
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
  --dlss balanced ^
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