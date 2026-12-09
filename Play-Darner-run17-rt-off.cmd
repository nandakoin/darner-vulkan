@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 17 - RT off (quality-side, GATED), ~4 minutes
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
echo  RUN 17 - RT OFF, QUALITY-SIDE TEST (GATED)
echo.
echo  DO NOT PLAY YET unless the assistant tells you Run 16
echo  was FALSIFIED (gain under +1.5 fps). This run is the
echo  prepared next answer for that case. If Run 16 worked,
echo  this one waits - ask the assistant first.
echo.
echo  The ONE change vs Run 15: DARNER_RT=off. Verified in
echo  code (rt.rs): no structure is built, every ray the
echo  title traces misses, the positions pool shrinks from
echo  512 MiB to 1 MiB. The title's own calls are unchanged
echo  - what disappears is GPU-side BLAS builds, structure
echo  copies and hit shading. Same exe as Run 15/16, no
echo  rebuild, shader cache stays warm.
echo.
echo  Prediction: honest unknown - there is NO on-disk ms
echo  evidence for the RT share of the busy-city frame
echo  (DeepSeek is digging for indirect evidence). Decision
echo  rule: keep only if the busy mean rises +1.5 fps or
echo  more over Run 15's 32.45 (the matched twin, same
echo  exe, same shaders). Cross-check: Run 14's 33.72.
echo.
echo  WHAT YOU WILL SEE: every ray-traced effect disappears
echo  (whatever the title ray-traces - shadows,
echo  reflections and so on). The biggest visual change
echo  yet. If it looks unacceptable even with an fps gain,
echo  that is data too - tell the assistant.
echo.
echo  Log check: the log must show host ray tracing: off -
echo  the assistant verifies that before scoring.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to
echo       appear - that is normal, wait. No shader
echo       rewrites; the runtime cache already holds
echo       Run 15/16's.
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
  --set DARNER_RT=off ^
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