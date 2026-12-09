@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 21 - D3D background work OFF (one variable), ~4 minutes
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
echo  RUN 21 - D3D BACKGROUND WORK DISABLED, ONE VARIABLE
echo.
echo  Series X baseline. RT on, DLSS quality, everything else
echo  identical to Run 15. The ONE change vs Run 15:
echo  DARNER_D3D_BG_OPT=1.
echo.
echo  What it does: tells the D3D12 driver to stop dynamic
echo  background shader recompilation. Those "D3D Background
echo  Thread 0..7" workers (nvgpucomp64.dll) burn 3-5 CPU
echo  cores; our logs show submit stalls ~1.5 per frame,
echo  longest ~11.4 ms, and a ~7.8 ms/frame gap between draw
echo  lists. PegasusVI ships this exact call for the same
echo  reason.
echo.
echo  Expected: NO visual change - this is driver thread
echo  scheduling, not rendering. If the stalls shrink, fps
echo  should rise above the Run 15 twin (32.40 / 32.45).
echo.
echo  Falsifier: fps does not rise (draw-matched) - the
echo  background-thread lever is dead; stop.
echo.
echo  Scoring: busy bin (draws^>=3000) vs Run 15 twin
echo  (32.40 / 32.45). Draw-match before comparing. The log
echo  must contain "background shader work control applied"
echo  with bg_processing=Ok - that proves the driver accepted
echo  the call.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       - that is normal, wait. No shader rewrites; the
echo       runtime cache already holds Run 15/16's.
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
  --dlss quality ^
  --reflex off ^
  --set DARNER_D3D_BG_OPT=1 ^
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
