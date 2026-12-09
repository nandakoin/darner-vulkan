@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 25 - compute notches batch (GI + lighting + subsurface = low), ~3 minutes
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

rem CANDIDATE GUARD: the three notches live in settings.ini, not the env.
rem Without ALL THREE this click plays something else, not the test.
set "INI=%DARNER_DATA_DIR%\7952987A\settings.ini"
if not exist "%INI%" (
  echo settings.ini not found at %INI% - tell the assistant. 1>&2
  pause
  exit /b 3
)
findstr /c:"global_illumination_quality = low" "%INI%" >nul
if errorlevel 1 goto :miss
findstr /c:"lighting_quality = low" "%INI%" >nul
if errorlevel 1 goto :miss
findstr /c:"subsurface_scatter_quality = low" "%INI%" >nul
if errorlevel 1 goto :miss
goto :guard_ok

:miss
echo.
echo  *** CANDIDATE MISSING: %INI% does not carry ALL THREE of:
echo  ***   global_illumination_quality = low
echo  ***   lighting_quality = low
echo  ***   subsurface_scatter_quality = low
echo  *** This click would NOT be the test. DO NOT PLAY.
echo  *** Tell the assistant instead.
pause
exit /b 3

:guard_ok
echo.
echo ============================================================
echo  RUN 25 - COMPUTE NOTCHES BATCH: GI + LIGHTING + SSS = LOW
echo.
echo  THE SETTINGS COST TABLE, ASKED AS ONE DOOR QUESTION:
echo  is the compute-notch class alive on this route or dead?
echo  One run, three keys, instead of three runs.
echo.
echo  The candidates are in settings.ini, NOT in the env:
echo    global_illumination_quality = low   (0x4a8, Reset)
echo    lighting_quality           = low   (0x4b4, Now)
echo    subsurface_scatter_quality = low   (0x4c8, Reset)
echo  All verified registered against the title's own settings
echo  struct (crates\darner-game\src\settings.rs).
echo.
echo  WHY THIS BATCH: Run 24 proved the title's GI default is
echo  already MEDIUM - the one-notch row was a no-op. Run 16
echo  proved the pixel well dry. DeepSeek's diag puts the
echo  compute block at 3.29 ms/frame (scattering gather alone
echo  0.918). These three keys are the compute-side notches.
echo  Volumetrics stays default on purpose: it is the
echo  pixel/bandwidth class r16 killed.
echo.
echo  Everything else is Run 15's env VERBATIM (diff-proven):
echo  Series X, 1440p, DLSS Quality, RT hardware, same exe,
echo  cache warm.
echo.
echo  NO-OP NOTE: the startup "first settings apply" line shows
echo  the title's default for each key. If any default is
echo  ALREADY low, that key is a no-op in this run - the log
echo  will say so; the other two still price.
echo.
echo  Baselines on disk:
echo    r24-noop  31.56 fps / 32.10 ms / 9,019 draws (baseline,
echo              the title-default run; fit 20.84+1.249*d)
echo    r15 twin  32.45 fps / 31.33 ms / 8,844 draws
echo              (fit 16.00+1.7334*d)
echo.
echo  Prediction (falsifiable): busy-bin (draws 3000+) mean,
echo  draw-matched against BOTH fits:
echo    >= +1.5 fps  -> door ALIVE: next run decomposes which
echo                       key paid (one per run).
echo    +0.5..1.5    -> weak: judge key by key on the ladder.
echo    < +0.5 fps   -> compute-notch door DEAD on this route:
echo                       next door = DARNER_NO_DOF cherry-pick
echo                       (DeepSeek open item 2) or the FG call.
echo.
echo  LOOK: GI low can read flatter in ambient light; lighting
echo  low and SSS low are subtle. You said fps is the priority
echo  and the look is yours to veto in-game - your call.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. Window takes ~1 minute - normal, wait.
echo    2. Drive the BUSY city route 2-3 minutes (same as
echo       Run 14/15/24 if you can).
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
