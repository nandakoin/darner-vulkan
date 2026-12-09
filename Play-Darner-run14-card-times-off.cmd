@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 14 - profiler tax off (card times), ~4 minutes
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
echo  RUN 14 - PROFILER TAX OFF, CANDIDATE TEST
echo.
echo  NO REBUILD - this is the EXACT Run 13 exe. The only change
echo  is the environment: DARNER_CARD_TIMES is OFF (removed) and
echo  DARNER_PRESENT_PRIORITY is removed (Run 13 verdict: the
echo  priority change was fps-neutral; the code stays, default
echo  off).
echo.
echo  Why: Run 13's card-time report showed that the profiler
echo  itself costs ~1.0 ms per frame - every recorded list gets
echo  its own query heap and one ResolveQueryData recorded into
echo  the list (~4.4 us each, ~220 lists a frame in the busy
echo  city). DARNER_CARD_TIMES=1 was in EVERY play launcher's
echo  base env, so real play has been paying this tax all along.
echo  With the flag off: no marks, no heaps, no per-list resolves
echo  = the tax is gone. Expect busy fps ~+0.8-1.0 over Run 13
echo  (Run 13 busy mean was 29.7-30.8 on its segment).
echo.
echo  This run has NO card-time diagnostic report - that is the
echo  point (the report IS the tax). The fps line still prints
echo  every 5 seconds, which is all we need: busy fps vs Run 13.
echo.
echo  Falsifier: if busy fps does NOT rise ~+1 vs Run 13 on a
echo  comparable busy segment, the tax does not convert to fps
echo  and the next lever is the bind-redundancy / FP16 family.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       (shader replacement first) - that is normal, wait.
echo    2. Once in, drive/walk through a BUSY city area for
echo       2-3 minutes. Same route as Run 13 if you can.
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
