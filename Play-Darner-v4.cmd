@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner v4 (CNF Engine) - 1440p, DLSS Quality, Reflex Boost
rem Branch "v4" on origin/post-merge (28a9b425, CNF engine + Darner player features)
rem + post-merge PRs: #793 (recording CPU / sharded HostHeap / TRACK_TLS / LATE_MOST=512 / layout_hdr),
rem   #782/#781/#780 (preload key/no-warmup/eta), #774 (shader replace),
rem   #778/#779 (RT group clamp + empty geom), #663 (discrete GPU), #787 (range allocator),
rem   #789 p3/p4/p6 (bounded descriptor spin, stack heaps, sweep-with-flights, Blackwell 6x MFG),
rem   #714 (XMA split locks), #712 (GPU hot paths), #702 (DSP conv), #701/#700 (32-lane shadows/water),
rem   #668 (ReBAR direct GPU_UPLOAD), #662, #661, #659, #671, #677/#678/#679, #773/#775-#777
rem + APU worker-thread Opus decode & 46KB buffer reuse + DARNER_SHADER_BADGE + DARNER_PIPELINE_WAIT_MS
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

"%runner%" play "%DARNER_GAME_DIR%\game_scarlett_master.exe" ^
 --fps 60 ^
 --res 1440 ^
 --dlss quality ^
 --reflex boost ^
 --set DARNER_SWEEP_WITH_FLIGHTS=1 ^
 --set DARNER_PIPELINE_WAIT_MS=8 ^
 --set DARNER_SKIP_BINK=1
echo.
echo EXIT: %errorlevel%
pause
