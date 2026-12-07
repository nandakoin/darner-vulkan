@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Darner v4 - RT FORCED OFF (test)
rem This bat explicitly forces RT off multiple ways to test if it sticks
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

rem Force RT off via env var BEFORE launch (highest priority if play.rs reads env first)
set "DARNER_RT=off"

"%runner%" play "%DARNER_GAME_DIR%\game_scarlett_master.exe" ^
 --fps 60 ^
 --res 1440 ^
 --dlss quality ^
 --reflex boost ^
 --set DARNER_RT=off ^
 --set DARNER_PIPELINE_WAIT_MS=8 ^
 --set DARNER_FULL_WARMUP=1 ^
 --set DARNER_SKIP_BINK=1
echo.
echo EXIT: %errorlevel%
pause