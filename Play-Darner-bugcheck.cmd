@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner BUG CHECK - shader lowering OFF (isolate the car-flicker bug)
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
echo  BUG CHECK: normal play, but the two shader-lowering flags
echo  that became live in today's build are turned OFF:
echo    DARNER_HOST_FLOAT=0, DARNER_HOST_NATIVE16=0
echo.
echo  Crash into NPC cars on your usual route.
echo  - Bug GONE  -> lowering flags are the cause.
echo  - Bug STILL -> CPU ports / timing; we bisect the build.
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
 --set DARNER_HOST_FLOAT=0 ^
 --set DARNER_HOST_NATIVE16=0
echo.
echo EXIT: %errorlevel%
pause
