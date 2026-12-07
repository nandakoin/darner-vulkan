@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner - PRELOAD ONLY (click Quit when done)
rem This runs darner play with the preload window. Click "Quit" when preload finishes.
rem The window shows: progress bar, ETA, pipelines made/total, "Play now" (starts game), "Quit" (exits).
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
echo PRELOAD ONLY MODE
echo 1. Window will appear showing pipeline preload progress.
echo 2. Wait for bar to complete (or click "Play now" to start game).
echo 3. Click "Quit" to exit WITHOUT starting the game.
echo 4. Preloaded pipelines are saved; next run starts faster.
echo ============================================================
echo.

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