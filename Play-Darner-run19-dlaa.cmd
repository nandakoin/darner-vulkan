@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 19 - DLAA full-res anti-aliased (quality test), ~4 minutes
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
echo  RUN 19 - DLAA FULL-RES ANTI-ALIASED, QUALITY TEST
echo.
echo  This run is DLAA ALONE - one variable. RT on, Series S
echo  OFF, everything else identical to Run 15. Series S is a
echo  SEPARATE run (Run 18) - do not mix them.
echo.
echo  The ONE change vs Run 15: --dlss dlaa. DLAA renders the
echo  WHOLE 2560x1440 (scale 1.0, 2.24x Quality's pixels),
echo  anti-aliased only, no upscaling (play.rs:388, DARNER_
echo  UPSCALER=1). It ADDS pixels, it does not remove any.
echo.
echo  WHY: this is a QUALITY test, not an fps test. Run 16
echo  proved the frame is NOT pixel-bound, so DLAA's extra
echo  pixels should be ~fps-free - you get a sharper,
echo  full-res image at no cost. DLAA CANNOT gain fps toward
echo  40; it does not touch the per-draw term that binds.
echo.
echo  HONEST EXPECTATIONS:
echo   - fps: ~neutral vs Run 15 (maybe a touch lower -
echo     2.24x pixels could eat the small headroom).
echo   - image: sharper / less jagged than DLSS Quality.
echo   - NO UI risk (no console-model change).
echo.
echo  WHAT TO WATCH: fps vs Run 15 (~32.5) and image
echo  sharpness. If fps is ~the same, DLAA is a free quality
echo  win. If fps drops hard, the up-direction pixel cost is
echo  real (new info Run 16 did not cover).
echo.
echo  Scoring: busy bin (draws^>=3000) vs Run 15 (32.45, same
echo  exe twin). Matched-draw bands. Expect ~neutral fps.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       - that is normal, wait. No shader rewrites; the
echo       runtime cache already holds Run 15/16's.
echo    2. Once in, drive/walk through a BUSY city area for
echo       2-3 minutes. Same route as Run 14/15 if you can.
echo       Notice image sharpness vs the earlier runs.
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
  --dlss dlaa ^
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
