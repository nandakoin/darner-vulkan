@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 24 - GI quality medium (settings cost table), ~3 minutes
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

rem CANDIDATE GUARD: the notch lives in settings.ini, not in the env.
rem Without it this click would play the BASELINE, not the test.
set "INI=%DARNER_DATA_DIR%\7952987A\settings.ini"
if not exist "%INI%" (
  echo settings.ini not found at %INI% - tell the assistant. 1>&2
  pause
  exit /b 3
)
findstr /c:"global_illumination_quality = medium" "%INI%" >nul
if errorlevel 1 (
  echo.
  echo  *** CANDIDATE MISSING: %INI% does not carry
  echo  *** "global_illumination_quality = medium".
  echo  *** This click would be the BASELINE, not the test. DO NOT PLAY.
  echo  *** Tell the assistant instead.
  pause
  exit /b 3
)

echo.
echo ============================================================
echo  RUN 24 - GLOBAL ILLUMINATION QUALITY = MEDIUM
echo.
echo  FIRST ROW OF THE SETTINGS COST TABLE. 22 runs, and nobody
echo  ever priced ONE quality notch in ms at matched draws.
echo  Every fps win on the books was a picture lever; this is
echo  that class, one notch at a time.
echo.
echo  The candidate is in settings.ini, NOT in the env:
echo    global_illumination_quality = medium
echo  (title setting 0x4a8, When::Reset - applied at the first
echo  settings apply, before the renderer starts. Verified in
echo  crates\darner-game\src\settings.rs:611.)
echo.
echo  Everything else is Run 15's env VERBATIM (diff-proven):
echo  Series X, 1440p, DLSS Quality, RT hardware, same exe,
echo  cache warm. One candidate per run.
echo.
echo  WHY GI FIRST: DeepSeek's diag numbers put the compute
echo  block at 3.29 ms/frame (gathers alone 0.918) - compute,
echo  not pixels. Run 16 proved the pixel well is dry (-24.7%%
echo  pixels bought +0.01 fps), so pixel notches are skipped;
echo  RT notches are off-limits (you rejected RT off); density
echo  is off-limits (X is the baseline). GI is the scene-wide
echo  compute lever left.
echo.
echo  CHECK AT STARTUP (log, first minute):
echo    "options set" line must include
echo      global_illumination_quality=medium
echo    "first settings apply" line shows the title's own
echo    default: "global_illumination_quality medium (the
echo    title's X)". If X is ALSO medium, the run is a NO-OP:
echo    close the game, tell the assistant, we switch to low.
echo.
echo  Prediction (falsifiable): busy-bin (draws 3000+) mean
echo  over the Run 15 twin (32.45 fps / 31.33 ms / 8,844
echo  draws) rises +1.0 fps or more draw-matched. Falsifier:
echo  below +0.5 draw-matched - the GI well is dry at this
echo  depth; next rung is priced, not guessed.
echo.
echo  LOOK: GI at medium can read slightly flatter/darker in
echo  ambient light. You decide in-game whether the trade is
echo  worth what the log prices.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. Window takes ~1 minute - normal, wait.
echo    2. Drive the BUSY city route 2-3 minutes (same as
echo       Run 14/15 if you can).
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
