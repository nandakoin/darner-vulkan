@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 27 - sampler readability pair (ds2), ~3 minutes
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

rem CANDIDATE GUARD: run 27 tests CODE (the sampler pair), not the
rem ini. The ini must sit at BASELINE - a leftover candidate (run
rem 26's 0.5 values) would mix two changes into one click and the
rem result would be worthless.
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
echo  RUN 27 - SAMPLER READABILITY PAIR (ds2), CANDIDATE TEST
echo.
echo  NEW BUILD. Four commits on top of the run 24/25 tree:
echo    1. diag: count why a table list rebuilt (instrumentation
echo       only, no behavior change).
echo    2. perf: answer samplers in readable() BEFORE the
echo       classification. A sampler today pays a staged-texture
echo       lookup, placed_texture(), buffer_copy() and
echo       is_buffer(), then falls through returning nothing.
echo       The layer's own report: 37,690 of 65,510 readability
echo       asks a frame are 'others' (57.5%%), 0.619 us each -
echo       about 23 thread-ms a frame of classification that
echo       returns nothing. Samplers now answer at the head of
echo       the function with the same value the fall-through
echo       returned.
echo    3. perf: a steady sampler is answered Steady::Any once
echo       and STOPS being re-asked at every use - the 37,690
echo       re-asks per frame are gone. A descriptor the title
echo       rewrites still reaches the call (the record is
echo       rebuilt with the table), so correctness is unchanged.
echo    4. gate: DARNER_KEEP_ASYNC_COMPUTE exists in this build
echo       but is NOT SET here - async compute stays forced off
echo       exactly as in every measured run. Inert in this click.
echo.
echo  THE ONE CANDIDATE: the sampler pair (2+3). It changes
echo  descriptor bookkeeping only - same draws, same pixels.
echo  Everything else is Run 15's env VERBATIM (diff-proven
echo  29v29): Series X, 1440p, DLSS Quality, RT hardware. The
echo  shader cache is untouched (no shader source changed), so
echo  it stays warm.
echo.
echo  WHAT THIS RUN DECIDES: ds2's arithmetic says the 8
echo  recording threads are the slope (bind alone = 54%% of a
echo  32-fps frame per thread); the research says the card is
echo  the wall (GPU util 92-99%%). Both can be true at once.
echo  This cut is CPU-side: if fps rises, the threads are on
echo  the critical path and the 42.2 ms table-list ask pile
echo  (extent-keyed memo) is worth building. If flat, CPU cuts
echo  are dead at this fps and the next door is GPU-side only
echo  (DOF strip / reflex boost).
echo.
echo  Baselines on disk:
echo    r24-noop  31.56 fps / 32.10 ms / 9,019 draws (fresh
echo              baseline; fit 20.84+1.249*d)
echo    r15 twin  32.45 fps / 31.33 ms / 8,844 draws
echo              (fit 16.00+1.7334*d)
echo.
echo  Prediction (falsifiable), busy-bin (draws 3000+):
echo    MECHANISM CHECK: busy draws mean must stay flat (this
echo    pair changes bookkeeping, not what the title draws).
echo    Draws shifting by more than a few hundred = something
echo    else changed; investigate, do not believe the fps.
echo    >= +1.0 fps vs baseline -> CPU IS on the critical path:
echo         next run = extent-keyed table-list memo.
echo    +0.3..1.0 -> weak: card is partly the wall; only price
echo         the memo once more if the log shows the asks
echo         really dropped.
echo    < +0.3 fps -> sampler lever dead at this fps;
echo         card-is-wall stands at 31 fps; next door =
echo         DARNER_NO_DOF cherry-pick (PR #483) or reflex
echo         boost.
echo.
echo  LOOK: no visual change expected - same answers, less
echo  work. If anything looks different, tell the assistant.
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