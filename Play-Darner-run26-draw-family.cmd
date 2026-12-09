@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 26 - draw-count family batch (grass_lod + lod_scale = 0.5), ~3 minutes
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

rem CANDIDATE GUARD: the two notches live in settings.ini, not the env.
rem Without BOTH this click plays something else, not the test.
set "INI=%DARNER_DATA_DIR%\7952987A\settings.ini"
if not exist "%INI%" (
  echo settings.ini not found at %INI% - tell the assistant. 1>&2
  pause
  exit /b 3
)
findstr /c:"grass_lod = 0.5" "%INI%" >nul
if errorlevel 1 goto :miss
findstr /c:"lod_scale = 0.5" "%INI%" >nul
if errorlevel 1 goto :miss
goto :guard_ok

:miss
echo.
echo  *** CANDIDATE MISSING: %INI% does not carry BOTH of:
echo  ***   grass_lod = 0.5
echo  ***   lod_scale = 0.5
echo  *** This click would NOT be the test. DO NOT PLAY.
echo  *** Tell the assistant instead.
pause
exit /b 3

:guard_ok
echo.
echo ============================================================
echo  RUN 26 - DRAW-COUNT FAMILY: grass_lod + lod_scale = 0.5
echo.
echo  Run 25 PRICED THE QUALITY Rungs AND THEY ARE DEAD -
echo  cutting GI/lighting/SSS to low cost +1.4 to +1.8 ms on
echo  the heavy bands (the low rungs steer the title onto a
echo  SLOWER path in our layer). That door is closed, ini
echo  reverted to default.
echo.
echo  This run prices the OTHER settings family, the one with
echo  the PROVEN mechanism: DRAWS PER FRAME. Run 18 (Series
echo  S declaration, 36.13 fps, biggest win on the books)
echo  worked exactly this way: fewer draws = faster frame.
echo  The fit says ~1.7 ms per 1000 draws. These two keys cut
echo  detail DISTANCE, so the title draws fewer detail
echo  objects and less grass in the busy city.
echo.
echo  The candidates are in settings.ini, NOT in the env:
echo    grass_lod = 0.5   (0x518, Now - grass detail distance halved)
echo    lod_scale = 0.5   (0x524, Now - object detail distance halved)
echo  Both verified registered (crates\darner-game\src\settings.rs).
echo.
echo  WHY NOT SERIES S AGAIN: this is the same mechanism
echo  through the title's OWN settings, on the Series X
echo  baseline - no console declaration, no density logic
echo  change, one lever at a time, revertible.
echo.
echo  Everything else is Run 15's env VERBATIM (diff-proven):
echo  Series X, 1440p, DLSS Quality, RT hardware, same exe,
echo  cache warm.
echo.
echo  NO-OP NOTE: the startup "first settings apply" line shows
echo  the title's default for each key. If the title's default
echo  is already 0.5 or lower, that key is a no-op/reversed -
echo  the log will say so.
echo.
echo  Baselines on disk:
echo    r24-noop  31.56 fps / 32.10 ms / 9,019 draws (fresh
echo              baseline, same evening; fit 20.84+1.249*d)
echo    r15 twin  32.45 fps / 31.33 ms / 8,844 draws
echo              (fit 16.00+1.7334*d)
echo.
echo  Prediction (falsifiable), busy-bin (draws 3000+):
echo    MECHANISM CHECK: busy draws mean must FALL (that is
echo    the whole lever). Draws flat + fps up = investigate,
echo    do not believe it.
echo    >= +1.5 fps vs baseline -> door ALIVE: next run
echo         decomposes (one key, then deeper 0.25).
echo    +0.5..1.5 -> weak: price the deeper rung once.
echo    < +0.5 fps -> settings draw-family DEAD too; the
echo         settings door is then fully priced (quality
echo         rungs dead, draw family dead) and the next
echo         door = DARNER_NO_DOF cherry-pick or FG call.
echo.
echo  LOOK: detail distance halved = objects/lose detail
echo  sooner, distant stuff pops, grass thinner. You said
echo  fps is the priority; the look is yours to veto.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. Window takes ~1 minute - normal, wait.
echo    2. Drive the BUSY city route 2-3 minutes (same as
echo       Run 14/15/24/25 if you can).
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
