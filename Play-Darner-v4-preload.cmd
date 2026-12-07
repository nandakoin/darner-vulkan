@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner v4 (CNF Engine) - Preload, 1440p, DLSS Quality, Reflex Boost
rem Branch "v4" on origin/post-merge (28a9b425, CNF engine + Darner player features)
rem + post-merge PRs: #793 (recording CPU / sharded HostHeap / TRACK_TLS / LATE_MOST=512 / layout_hdr),
rem   #782/#781/#780 (preload key/no-warmup/eta), #774 (shader replace),
rem   #663 (discrete GPU), #714 (XMA split locks), #712 (GPU hot paths), #702 (DSP conv),
rem   #701/#700 (32-lane shadows/water), #668 (ReBAR direct GPU_UPLOAD),
rem   #662 (shader_cache zero-copy), #661 (bcpack rings), #659 (frame zero-sleep),
rem   #671 (display res), #677/#678/#679 (stability)
rem + APU worker-thread Opus decode & 46KB buffer reuse + DARNER_SHADER_BADGE + DARNER_PIPELINE_WAIT_MS
rem Preload: DARNER_PRELOAD=1 shows the preload window at every start; it builds the
rem title's pipelines from earlier runs (progress bar + ETA, "Play now" to skip,
rem "Quit" to abort without starting). What it does not make is made beside the title.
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
 --set DARNER_RT=hardware ^
 --set DARNER_PIPELINE_WAIT_MS=8 ^
 --set DARNER_TEXTURE_AT_CACHE=1 ^
 --set DARNER_PRELOAD=1 ^
 --set DARNER_SKIP_BINK=1
echo.
echo EXIT: %errorlevel%
pause
