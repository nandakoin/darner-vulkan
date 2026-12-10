@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 30 - sendprep LIVE (scored measurement), ~3 minutes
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

rem CANDIDATE GUARD: run 30 tests the SENDPREP env, not the ini. The ini
rem must sit at BASELINE - a leftover candidate would mix two changes into
rem one click and the result be worthless.
set "INI=%DARNER_DATA_DIR%\7952987A\settings.ini"
if not exist "%INI%" (
  echo settings.ini not found at %INI% - tell the assistant. 1>&2
  pause
  exit /b 3
)
findstr /c:"grass_lod = default" "%INI%" >nul
if errorlevel 1 goto :miss
findstr /c:"lod_scale = default" "%INI%" >nul
if errorlevel 1 goto :miss
goto :guard_ok

:miss
echo.
echo  *** INI NOT AT BASELINE: %INI% does not carry BOTH of:
echo  ***   grass_lod = default
echo  ***   lod_scale = default
echo  *** A leftover candidate would make this click test two
echo  *** things at once. DO NOT PLAY.
echo  *** Tell the assistant instead.
pause
exit /b 3

:guard_ok
echo.
echo ============================================================
echo  RUN 30 - SENDPREP LIVE, SCORED MEASUREMENT RUN
echo.
echo  NEW BUILD (sendprep port). This is the SCORED run for
echo  the sendprep candidate. Run 29 (report) must have shown
echo  the mechanism fires first - if it did not, this run is
echo  skipped and sendprep is dead here.
echo.
echo  THE ONE CANDIDATE: DARNER_SEND_AS_PREPARED=1 (live). A
echo  large immediate title submission is split at
echo  dependency-closed list boundaries into 2-3 groups; each
echo  group goes to the queue once prepared, so the GPU runs
echo  one group while the CPU prepares the next (vodka
echo  measured +4-7 fps 1% low from this). The submission and
echo  title-queue locks are held across the groups so the
echo  order is preserved.
echo.
echo  SAFETY GATE (the assistant reads the log): the counters
echo  order_violations and sent_with_unsent_dependency MUST be
echo  zero. If either is nonzero, the split is unsound, the
echo  run is thrown out, and sendprep is reverted here.
echo.
echo  Everything else is Run 15's env VERBATIM: Series X,
echo  1440p, DLSS Quality, RT hardware, reflex off, latency 1.
echo.
echo  Baselines on disk, DRAW-MATCHED verdict (mean-of-window
echo  fps in the busy bin, draws 3000+):
echo    r24-noop  31.56 fps / 32.10 ms / 9,019 draws
echo              (fit 20.84+1.249*d)
echo    r15 twin  32.45 fps / 31.33 ms / 8,844 draws
echo              (fit 16.00+1.7334*d)
echo  Verdict gate: >= +1.0 fps draw-matched -> gain, keep.
echo  +0.3..1.0 -> weak. < +0.3 -> dud, revert.
echo.
echo  LOOK: no visual change expected (same lists, same order,
echo  just sent in groups). If anything looks different, tell
echo  the assistant.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. Window takes ~1 minute - normal, wait.
echo    2. Drive the BUSY city route 2-3 minutes (same as
echo       Run 14/15/24/25/28/29 if you can).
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
  --set DARNER_SHADER_BADGE=0 ^
  --set DARNER_SEND_AS_PREPARED=1
set "RC=%errorlevel%"
echo.
echo ============================================================
echo  Run exited with code %RC%.
if not "%RC%"=="0" echo  *** NONZERO EXIT - the run did NOT complete. Tell the assistant.
echo ============================================================
echo DONE. Logs are in %DARNER_DATA_DIR%\logs
echo EXIT: %RC%
pause
