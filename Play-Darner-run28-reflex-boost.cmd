@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 28 - reflex boost (clock lock + latency cap 2), ~3 minutes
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

rem CANDIDATE GUARD: run 28 tests the REFLEX env, not the ini. The ini
rem must sit at BASELINE - a leftover candidate (run 26's 0.5 values)
rem would mix two changes into one click and the result be worthless.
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
echo  RUN 28 - REFLEX BOOST, CANDIDATE TEST (ENV-ONLY)
echo.
echo  NO NEW BUILD. This is env/flag-only on the current exe
echo  (the run 27 sampler build, which measured fps-neutral).
echo  Nothing is compiled; the shader cache is untouched.
echo.
echo  THE ONE CANDIDATE: NVIDIA Reflex "boost" mode. It hands
echo  the driver NVAPI SetSleepMode with low_latency=1 AND
echo  boost=1 (reflex.rs give()). Two effects:
echo    a. low latency: the update thread sleeps before each
echo       game tick for as long as the driver says (paced).
echo    b. boost: the card is held at its HIGHEST CLOCK
echo       whatever the load (reflex.rs header, lines 53-54).
echo  Paired with DARNER_MAX_FRAME_LATENCY=2 (baseline =1):
echo  with boost, reflex_unpaced=false, so the submission-fence
echo  latency cap defaults to NONE unless it is set explicitly;
echo  =2 lets two frames stay in flight (CPU/GPU overlap).
echo.
echo  Everything else is Run 15's env VERBATIM: Series X,
echo  1440p, DLSS Quality, RT hardware.
echo.
echo  WHAT THIS RUN DECIDES: it is a FALSIFICATION test of the
echo  max(cpu,card) frame-time model. If allowing more CPU/GPU
echo  overlap (2 frames in flight) plus locking the card clock
echo  lifts fps toward max(cpu,card), the model holds and the
echo  pacing/clock lever is worth pulling harder. If flat, the
echo  model is falsified at this fps and card-is-wall stands.
echo.
echo  Baselines on disk:
echo    r24-noop  31.56 fps / 32.10 ms / 9,019 draws (fresh
echo              baseline; fit 20.84+1.249*d)
echo    r15 twin  32.45 fps / 31.33 ms / 8,844 draws
echo              (fit 16.00+1.7334*d)
echo.
echo  Prediction (falsifiable), busy-bin (draws 3000+),
echo  DRAW-MATCHED vs baseline (raw mean alone can mislead):
echo    MECHANISM CHECK: busy draws mean must stay flat (this
echo    changes pacing/clock, not what the title draws).
echo    >= +1.0 fps -> overlap/clock lifts fps: the model
         holds; find which sub-lever (clock vs in-flight).
echo    +0.3..1.0 -> weak: partly the wall.
echo    < +0.3 fps -> FALSIFIED: stacking clock-lock + overlap
         does not lift fps; card-is-wall confirmed, CPU/pacing
         levers dead at this fps.
echo.
echo  LOOK: no visual change expected (clock + pacing only).
echo  If anything looks different, tell the assistant.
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
  --reflex boost ^
  --set DARNER_RT=hardware ^
  --set DARNER_RT_WHOLE=1 ^
  --set DARNER_MAX_FRAME_LATENCY=2 ^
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
