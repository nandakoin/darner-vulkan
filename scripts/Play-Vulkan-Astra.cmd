@echo off
setlocal
set "DARNER_BACKEND=vulkan"
set "DARNER_VULKAN_BRINGUP=1"
set "DARNER_FULLSCREEN=1"
set "DARNER_PRELOAD=1"
set "DARNER_RESOLUTION=2560x1440"
set "DARNER_FRAME_RATE=60"
set "DARNER_SKIP_BINK=1"
set "DARNER_CACHE_DIR=%LOCALAPPDATA%\darner\cache"
set "DARNER_DATA_DIR=%LOCALAPPDATA%\darner\data"
set "DARNER_LOG=info"
cd /d "E:\app\GTA6 Emulator\Master Scarlet\Project\darner-vulkan\target\astra\release"
"E:\app\GTA6 Emulator\Master Scarlet\Project\darner-vulkan\target\astra\release\darner.exe" play "E:\Games\GTA6\game_scarlett_master.exe"
exit /b %errorlevel%
