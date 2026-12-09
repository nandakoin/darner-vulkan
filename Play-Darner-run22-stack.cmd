@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 22 - THE STACK: Series S + RT off (the only arithmetic that reaches ~40), ~4 minutes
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
echo  RUN 22 - THE STACK: SERIES S + RT OFF
echo.
echo  This is the ONLY candidate left that can reach ~40 fps.
echo  Both levers are measured alone:
echo    Run 18 (Series S, RT on):   36.1 fps busy, 7,954 draws
echo    Run 17 (RT off, Series X):  +3.0 fps draw-matched
echo  Stacked, the estimate is ~38-40 fps (central ~39). It is
echo  an EXTRAPOLATION of two measured runs, never measured
echo  itself. Everything else on the ladder is dead on disk.
echo.
echo  The ONE change vs Run 18: DARNER_RT=off (Run 18 set
echo  DARNER_RT=hardware). Same exe, same flags, same shader
echo  cache. The title runs as Series S (its own density logic)
echo  AND its ray-traced effects are gone (no BLAS builds, no
echo  hit shading - verified in rt.rs, Run 17).
echo.
echo  WHAT YOU ARE TRADING - both already seen:
echo   - Series S: the title spawns less scene density; the
echo     image is softer/emptier in detail. UI RISK at 1440p:
echo     the S UI pool may be left out (aspect.rs) - watch the
echo     HUD and menus for glitches.
echo   - RT off: every ray-traced effect disappears (lighting,
echo     reflections). You rejected this look alone (Run 17).
echo     Stacked, it is the price of the ~39 fps estimate.
echo.
echo  PRE-REGISTERED VERDICT (busy bin, draws^>=3000):
echo   - busy mean ^>= 40.0 fps: TARGET REACHED. You decide
echo     whether the stacked trade is acceptable for real.
echo   - 38.0 - 39.9 fps: the stack works but lands short;
echo     report, you decide.
echo   - busy mean ^< 38.0 fps: FALSIFIED - the levers do not
echo     stack; the ceiling stands; stop for good.
echo  Log check before scoring: the log must show BOTH
echo  "console Xbox Series S" AND "host ray tracing: off".
echo.
echo  Scoring: busy bin vs Run 18 (36.1, the S twin - isolates
echo  the RT-off share on S) and Run 15 (32.45, X twin).
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       - that is normal, wait. No shader rewrites; the
echo       runtime cache already holds Run 15/17/18's.
echo    2. Once in, drive/walk through a BUSY city area for
echo       2-3 minutes. Same route as Run 14/15 if you can.
echo       Watch the HUD/menus for glitches.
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
  --series-s ^
  --reflex off ^
  --set DARNER_RT=off ^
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
