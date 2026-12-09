@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner RUN 18 - Series S console model (density gamble), ~4 minutes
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
echo  RUN 18 - SERIES S CONSOLE MODEL, DENSITY GAMBLE
echo.
echo  This run is Series S ALONE - one variable. RT on, DLSS
echo  quality, everything else identical to Run 15. DLAA is a
echo  SEPARATE run (Run 19) - do not mix them.
echo.
echo  The ONE change vs Run 15: --series-s. The title then
echo  runs as an Xbox Series S and picks its own settings by
echo  device type (console.rs). Darner does NOT cut anything
echo  directly - the title's own logic scales. The hope: a
echo  Series S title spawns less scene density (fewer draws),
echo  and draws are the term that binds (per-draw ~14.7 ms of
echo  a ~30 ms frame).
echo.
echo  HONEST EXPECTATIONS - this is a GAMBLE, not a fix:
echo   - NO on-disk proof the title reduces draws on Series
echo     S. It might just cut resolution/UI instead - dead,
echo     because Run 16 proved pixels do not matter.
echo   - UI RISK: at 1440p the Series S UI pool may be left
echo     out (aspect.rs). Watch for HUD / menu glitches.
echo   - Even if draws drop, reaching 40 fps needs ~36%%
echo     fewer draws. Unknown if Series S goes that far.
echo.
echo  WHAT TO WATCH: the log's draws/frame. If Series S cuts
echo  density, mean draws should DROP vs Run 15's ~8,600. If
echo  draws stay the same, the density lever is dead.
echo.
echo  Scoring: busy bin (draws^>=3000) vs Run 15 (32.45, same
echo  exe twin) and Run 14 (33.72). Matched-draw bands.
echo  Falsifier: draws do not drop AND fps does not rise -
echo  the density lever is dead; stop.
echo.
echo  YOU DO NOT NEED TO PLAY LONG. Plan:
echo    1. Launch. The game window takes ~1 minute to appear
echo       - that is normal, wait. No shader rewrites; the
echo       runtime cache already holds Run 15/16's.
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
