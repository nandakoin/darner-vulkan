@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 15 - RT diagnostic counters off (u252 atomics), ~4 minutes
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
echo  RUN 15 - RT DIAGNOSTIC COUNTERS OFF, CANDIDATE TEST
echo.
echo  NEW BUILD. The one change vs Run 14: the replacement
echo  shaders no longer compile the rt_count() diagnostic
echo  atomics (14 InterlockedAdds into the u252 counter buffer
echo  at byte 34000 in the hot compute pass 6d7fe7745ab9c6d8).
echo  Those counters feed only the debug-level RT report,
echo  which play builds never print - pure instrumentation tax.
echo  VODKA measured the same deletion: pass cost 1.442 peak /
echo  0.425 avg dropped to under 0.10 ms. Our ceiling here is
echo  ~0.75-0.9 ms/frame of GPU time, so it should convert.
echo.
echo  Environment: EXACTLY Run 14's (card times off, no
echo  present priority). No other change - one candidate per
echo  run. The shader cache is untouched by this (replacements
echo  swap after translation), so it stays warm from Run 14.
echo.
echo  Prediction (falsifiable): busy-bin (draws 3000+) mean
echo  33.72 fps rises +0.3 to +0.8 over Run 14 on a comparable
echo  segment. Falsifier: rise below +0.3 - the counters are
echo  cheap on this card, lever dead (the gate stays anyway,
echo  it is zero-risk).
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       (shader replacement first) - that is normal, wait.
echo       First launch also rewrites the 6 changed shader
echo       files in %LOCALAPPDATA%\darner\shader-replace -
echo       also normal.
echo    2. Once in, drive/walk through a BUSY city area for
echo       2-3 minutes. Same route as Run 14 if you can.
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
