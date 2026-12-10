<#
.SYNOPSIS
    Launch the GTA6 title through darner with a chosen GPU back end.

.DESCRIPTION
    The launcher `tools\launch-game-safe.ps1` calls this script after it has
    freed VRAM. This is the script that actually sets the switches and starts
    `darner play`.

    The switch set below is the one the last working run used (read from
    `E:\app\victory-data\logs\darner-play-20261210-174427-34864.log`), so a
    Vulkan run and a D3D12 run differ only in `DARNER_BACKEND` -- which is what
    makes an A/B comparison meaningful.

    `DARNER_BACKEND` selects the back end:
      * `vulkan` - the Vulkan host (the port; needs a build made with
        `--features vulkan`).
      * `d3d12`  - the D3D12 host (the default, the ~30 fps reference).
    A build without the `vulkan` feature refuses `vulkan` and says so; it does
    not silently run D3D12.

.PARAMETER Exe
    The title's executable. Default: E:\Games\GTA6\game_scarlett_master.exe

.PARAMETER Backend
    `vulkan` or `d3d12`. Default `vulkan`.

.PARAMETER Resolution
    `2560x1440` by default (the last run's DARNER_RESOLUTION).

.PARAMETER NoPreload
    Skip the shader preload (DARNER_PRELOAD=0). Preload is ON by default: a
    Vulkan run must preload the SPIR-V-bearing shaders or the first frames
    compile on the critical path.

.PARAMETER Extra
    Extra `--set NAME=VALUE` switches for `darner play`. Repeatable.

.PARAMETER DryRun
    Print the environment and command, do not start the title.
#>
param(
    [string]$Exe = "E:\Games\GTA6\game_scarlett_master.exe",
    [ValidateSet("vulkan", "d3d12")]
    [string]$Backend = "vulkan",
    [string]$Resolution = "2560x1440",
    [switch]$NoPreload,
    [string[]]$Extra = @(),
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$repo = "E:\app\GTA6 Emulator\Master Scarlet\Project\darner-vulkan"
$darner = Join-Path $repo "target\release\darner.exe"

if (-not (Test-Path $Exe)) {
    Write-Host "Game exe not found: $Exe" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $darner)) {
    Write-Host "darner.exe not found: $darner" -ForegroundColor Red
    Write-Host "Build it first: cargo build --release -p darner --features vulkan" -ForegroundColor Yellow
    exit 1
}

# --- The switches, from the last working D3D12 run -------------------------
# Set as environment variables: darner reads DARNER_* straight from the
# environment, and the environment overrides the switches file.
$switches = [ordered]@{
    "DARNER_BACKEND"              = $Backend
    "DARNER_RESOLUTION"           = $Resolution
    "DARNER_UPSCALER"             = "dlss"
    "DARNER_UPSCALER_SCALE"       = "0.6667"
    "DARNER_FRAME_GENERATION"     = "2x"
    "DARNER_FRAME_RATE"           = "60"
    "DARNER_REFLEX"               = "off"
    "DARNER_FULLSCREEN"           = "1"
    "DARNER_ASPECT"               = ""
    "DARNER_ASYNC_SUBMIT"         = "1"
    "DARNER_BUFFER_AHEAD_FRAME_MB" = "64"
    "DARNER_BUFFER_AHEAD_FRAME_N" = "64"
    "DARNER_BUFFER_AHEAD_IDLE_MB" = "256"
    "DARNER_COPY_SLABS"           = "1"
    "DARNER_CORES"                = "free"
    "DARNER_DSTORAGE_WORKERS"     = "8"
    "DARNER_EARLY_COPY_FLUSH"     = "1"
    "DARNER_HEAP_AHEAD"           = "1"
    "DARNER_HOST_FLOAT"           = "1"
    "DARNER_HOST_NATIVE16"        = "1"
    "DARNER_LATE_MOST"            = "512"
    "DARNER_MAX_FRAME_LATENCY"    = "1"
    "DARNER_ONE_MAKER"            = "1"
    "DARNER_PIPELINE_WAIT_MS"     = "8"
    "DARNER_PRELOAD"              = if ($NoPreload) { "0" } else { "1" }
    "DARNER_REFRESH_ADD_SIFT"     = "1"
    "DARNER_RESIDENCY_PRIORITY"   = "1"
    "DARNER_RT"                   = "hardware"
    "DARNER_RT_WHOLE"             = "1"
    "DARNER_SHADER_BADGE"         = "0"
    "DARNER_SKIP_BINK"            = "1"
    "DARNER_SWAPCHAIN_BUFFERS"    = "3"
    "DARNER_TEXTURE_AT_CACHE"     = "1"
    "DARNER_LOG"                  = "info"
}

foreach ($k in $switches.Keys) {
    Set-Item -Path "Env:$k" -Value $switches[$k]
}

# Extra `--set NAME=VALUE` switches for `darner play` (e.g. a one-off probe).
$setArgs = @()
foreach ($e in $Extra) {
    $setArgs += @("--set", $e)
}

$playArgs = @("play", $Exe) + $setArgs

Write-Host "=== darner play ===" -ForegroundColor Cyan
Write-Host "backend : $Backend"
Write-Host "exe     : $Exe"
Write-Host "darner  : $darner"
Write-Host "preload : $($switches['DARNER_PRELOAD'])"
Write-Host "res     : $Resolution"
if ($setArgs.Count -gt 0) { Write-Host "extra   : $($setArgs -join ' ')" }
Write-Host ""

if ($DryRun) {
    Write-Host "(dry run) would run: $darner $($playArgs -join ' ')" -ForegroundColor Yellow
    exit 0
}

# Run the title. `play` loads the title's image and runs it; it returns when
# the title exits. Keep the window in the foreground console.
& $darner @playArgs
exit $LASTEXITCODE
