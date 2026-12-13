<#
.SYNOPSIS
    One-command proof run: build (optional), launch the game in a visible
    maximized window on the chosen backend, click "Play now" past the
    pipeline preload splash, take foreground-verified captures at fixed
    offsets after the present trigger, and collect logs, validation
    counts, the module list and a verified artifact summary into a
    dated evidence folder named by commit.

.DESCRIPTION
    Replaces the hand-rolled proof orchestration. Every artifact the
    summary cites is existence-checked on disk before the summary is
    written (the 44b/45 lesson from proof run 1).

    Backend env: vulkan sets DARNER_BACKEND=vulkan +
    DARNER_VULKAN_BRINGUP=1 (without bring-up the host refuses);
    d3d12 unsets both. -Validation adds DARNER_VK_VALIDATION=1 and
    VK_LAYER_PATH=%LOCALAPPDATA%\darner\tools\vvl when that folder
    exists. -KillswitchDraw/-KillswitchClear set the replay toggles.
    -SuppressDraws sets DARNER_VULKAN_SUPPRESS_DRAWS=1 and WARNS in the
    summary if the log shows no consumer honouring it (no such toggle
    exists at the time of writing -- the negative-control pair only
    proves anything once the consumer implements it).

    Captures are screen grabs after SetForegroundWindow is *verified*
    (GetForegroundWindow == game hwnd); a capture with fg=False is
    labelled invalid in the summary, never cited as a window shot.
    PrintWindow is not used (it returns white on swapchain windows).

    The game process launched here is stopped at the end (by pid).
    Nothing else is killed: no model servers, no other processes.

.PARAMETER Backend
    vulkan (default) or d3d12.

.PARAMETER Build
    cargo build -p darner --features vulkan --locked in RepoRoot first
    (binary in TargetDir). Without it, an existing binary is required.

.PARAMETER RepoRoot
    Repo checkout to build/run from. Defaults to the repo root two
    levels above this script. For a clean-commit proof, point this at
    a clean worktree at the named commit.

.PARAMETER TargetDir
    CARGO_TARGET_DIR for the build and the darner.exe location.
    Defaults to <RepoRoot>\target.

.PARAMETER CaptureOffsets
    Seconds after the present trigger (first 'present bridge up' /
    distribution line on Vulkan, first 'swap chain: presenting' on
    D3D12) at which to capture. Default 5 and 35 (early loading-ish
    and steady).

.PARAMETER InjectInput
    At InjectOffsetsSec after the present trigger, focus the game
    window (verified), click its center and tap Enter. The guest's
    phase advancement is input-gated (owner test 2026-12-11: keypress
    flipped the stream 19->20 draws within seconds; no-input runs
    never flip). Events are logged with timestamps in the summary.

.PARAMETER DumpFrames
    Sets DARNER_VULKAN_DUMP_FRAMES to dump-frames\ inside the evidence
    folder (DARNER_VULKAN_DUMP_MAX default 12) for per-frame record
    dumps (RTV handle variety etc).

.PARAMETER CompareRef
    Optional reference PNG (e.g. a D3D12 frame). Each capture is
    pixel-compared against it via imgdiff.py; outputs land in the
    evidence folder.

.PARAMETER Tol
    Per-channel tolerance for imgdiff (default 8).

.EXAMPLE
    .\tools\proof-run\proof-run.ps1 -Backend vulkan -Validation -KillswitchDraw
    .\tools\proof-run\proof-run.ps1 -Backend d3d12 -CaptureOffsets 30,90,150
#>
[CmdletBinding()]
param(
    [ValidateSet('vulkan', 'd3d12')][string]$Backend = 'vulkan',
    [switch]$Build,
    [string]$RepoRoot = '',
    [string]$TargetDir = '',
    [int[]]$CaptureOffsets = @(5, 35),
    [switch]$Validation,
    [switch]$KillswitchDraw,
    [switch]$KillswitchClear,
    [switch]$SuppressDraws,
    [switch]$DumpFrames,
    [switch]$AdvanceProbe,
    [switch]$Trace,
    [switch]$InjectInput,
    [int[]]$InjectOffsetsSec = @(30, 45),
    [string]$CompareRef = '',
    [int]$Tol = 8,
    [switch]$RequireClean
)

$ErrorActionPreference = 'Continue'
if (-not $RepoRoot) { $RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path }
if (-not $TargetDir) { $TargetDir = Join-Path $RepoRoot 'target' }
$exe = Join-Path $TargetDir 'debug\darner.exe'
$imgdiff = Join-Path $PSScriptRoot 'imgdiff.py'

$headFull = (git -C $RepoRoot rev-parse HEAD 2>$null)
if (-not $headFull) { Write-Error "cannot resolve HEAD in $RepoRoot"; exit 1 }
$headShort = $headFull.Substring(0, 7)
$branch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD 2>$null)
$dirty = @(git -C $RepoRoot status --short 2>$null)
if ($RequireClean -and $dirty.Count -gt 0) {
    Write-Error "tree is dirty ($($dirty.Count) entries); -RequireClean set, aborting"
    exit 1
}

if ($Build) {
    $env:CARGO_TARGET_DIR = $TargetDir
    Push-Location $RepoRoot
    cargo build -p darner --features vulkan --locked 2>&1 | Select-Object -Last 5
    $buildExit = $LASTEXITCODE
    Pop-Location
    if ($buildExit -ne 0) { Write-Error "build failed ($buildExit)"; exit 1 }
}
if (-not (Test-Path $exe)) {
    Write-Error "darner.exe not found at $exe (pass -Build or fix -TargetDir)"
    exit 1
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$folder = Join-Path $RepoRoot "evidence\$headShort-$stamp"
New-Item -ItemType Directory -Force -Path $folder | Out-Null
Write-Host "proof run: backend=$Backend commit=$headFull folder=$folder"

# Environment for the game child (inherited by the helper window).
$env:DARNER_GAME_DIR = 'E:\Games\GTA6'
if (-not $env:DARNER_LOG) { $env:DARNER_LOG = 'info' }
if ($Backend -eq 'vulkan') {
    $env:DARNER_BACKEND = 'vulkan'
    $env:DARNER_VULKAN_BRINGUP = '1'
} else {
    Remove-Item Env:DARNER_BACKEND -ErrorAction SilentlyContinue
    Remove-Item Env:DARNER_VULKAN_BRINGUP -ErrorAction SilentlyContinue
}
$vvl = Join-Path $env:LOCALAPPDATA 'darner\tools\vvl'
if ($Validation) {
    $env:DARNER_VK_VALIDATION = '1'
    if (Test-Path $vvl) { $env:VK_LAYER_PATH = $vvl }
}
if ($KillswitchDraw) { $env:DARNER_VULKAN_KILLSWITCH_DRAW = '1' }
if ($KillswitchClear) { $env:DARNER_VULKAN_KILLSWITCH_CLEAR = '1' }
if ($SuppressDraws) { $env:DARNER_VULKAN_SUPPRESS_DRAWS = '1' }
if ($AdvanceProbe) { $env:DARNER_ADVANCE_PROBE = '1' }
if ($Trace) {
    $env:DARNER_DIVERGENCE_TRACE = '1'
    if (-not $env:DARNER_ADVANCE_PROBE) { $env:DARNER_ADVANCE_PROBE = '1' }
}
if ($DumpFrames) {
    $dumpDir = Join-Path $folder 'dump-frames'
    New-Item -ItemType Directory -Force -Path $dumpDir | Out-Null
    $env:DARNER_VULKAN_DUMP_FRAMES = $dumpDir
    if (-not $env:DARNER_VULKAN_DUMP_MAX) { $env:DARNER_VULKAN_DUMP_MAX = '12' }
}

Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class ProofRunNative {
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(uint f, int dx, int dy, uint data, UIntPtr extra);
  [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
  public struct RECT { public int Left, Top, Right, Bottom; }
}
'@

$runLog = Join-Path $folder 'run.log'
$t0 = Get-Date
$childCmd = "`$Host.UI.RawUI.WindowTitle = 'proof-run $Backend $headShort'; & '$exe' play 'E:\Games\GTA6\game_scarlett_master.exe' --fps 60 --res 1440 --set DARNER_SKIP_BINK=1 2>&1 | Tee-Object -FilePath '$runLog'"
$wp = Start-Process powershell.exe -WindowStyle Maximized -PassThru `
    -ArgumentList "-NoExit -ExecutionPolicy Bypass -Command `"$childCmd`""
Write-Host "helper pid=$($wp.Id) t0=$($t0.ToString('HH:mm:ss'))"

$triggerPattern = if ($Backend -eq 'vulkan') { 'present bridge up|per-frame distribution' } else { 'swap chain: presenting to a window' }
$proc = $null; $applog = $null; $tTrig = $null; $clicks = 0; $lastClick = (Get-Date).AddSeconds(-30)
for ($i = 0; $i -lt 120; $i++) {
    Start-Sleep -Seconds 2
    $proc = Get-Process -Name darner -EA SilentlyContinue | Select-Object -First 1
    $cand = Get-ChildItem "$env:LOCALAPPDATA\darner\data\logs\darner-play-*.log" -EA SilentlyContinue |
        Where-Object { $_.LastWriteTime -ge $t0.AddSeconds(-15) } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($cand) {
        $applog = $cand
        try {
            if (Select-String -Path $applog.FullName -Pattern $triggerPattern -Quiet -EA SilentlyContinue) {
                $tTrig = Get-Date; break
            }
        } catch {}
    }
    if ($proc -and $proc.MainWindowHandle -ne 0 -and ((Get-Date) - $lastClick).TotalSeconds -ge 15 -and $clicks -lt 4) {
        $lastClick = Get-Date; $clicks++
        $proc.Refresh()
        [void][ProofRunNative]::ShowWindow($proc.MainWindowHandle, 9)
        [void][ProofRunNative]::SetForegroundWindow($proc.MainWindowHandle)
        Start-Sleep -Milliseconds 700
        $rect = New-Object ProofRunNative+RECT
        [void][ProofRunNative]::GetWindowRect($proc.MainWindowHandle, [ref]$rect)
        $w = $rect.Right - $rect.Left; $hh = $rect.Bottom - $rect.Top
        if ($w -lt 1200) {
            $cx = [int]($rect.Left + $w * 0.75); $cy = [int]($rect.Top + $hh * 0.90)
            [void][ProofRunNative]::SetCursorPos($cx, $cy)
            [ProofRunNative]::mouse_event(0x0002, 0, 0, 0, [UIntPtr]::Zero)
            Start-Sleep -Milliseconds 80
            [ProofRunNative]::mouse_event(0x0004, 0, 0, 0, [UIntPtr]::Zero)
            Write-Host "play-now click#$clicks t+$([int]((Get-Date) - $t0).TotalSeconds)s"
        }
    }
    if (-not $proc -and $wp.HasExited) { break }
}
if (-not $tTrig -or -not $proc) {
    Write-Host 'TRIGGER_NOT_REACHED (see run.log in evidence folder)'
    Stop-Process -Id $wp.Id -Force -EA SilentlyContinue
    if ($proc) { Stop-Process -Id $proc.Id -Force -EA SilentlyContinue }
    exit 1
}
Write-Host "trigger at t+$([int]($tTrig - $t0).TotalSeconds)s clicks=$clicks applog=$($applog.Name)"

# Scripted input injection (guest advancement is input-gated): at each
# offset after the trigger, verify foreground, click window center, tap
# Enter. Events are logged into the summary with timestamps.
$injectLines = @()
if ($InjectInput) {
    foreach ($ioff in @($InjectOffsetsSec | Sort-Object)) {
        $wait = $ioff - [int]((Get-Date) - $tTrig).TotalSeconds
        if ($wait -gt 0) { Start-Sleep -Seconds $wait }
        if (-not (Get-Process -Id $proc.Id -EA SilentlyContinue)) {
            $injectLines += "inject t+$ioff SKIPPED process-exited time=$((Get-Date).ToString('HH:mm:ss'))"
            Write-Host "inject t+$ioff skipped: process exited"
            break
        }
        $proc.Refresh()
        $fgOk = $false
        for ($try = 0; $try -lt 6; $try++) {
            [void][ProofRunNative]::ShowWindow($proc.MainWindowHandle, 9)
            [void][ProofRunNative]::BringWindowToTop($proc.MainWindowHandle)
            [void][ProofRunNative]::SetForegroundWindow($proc.MainWindowHandle)
            Start-Sleep -Seconds 1
            if ([ProofRunNative]::GetForegroundWindow() -eq $proc.MainWindowHandle) { $fgOk = $true; break }
        }
        $rect = New-Object ProofRunNative+RECT
        [void][ProofRunNative]::GetWindowRect($proc.MainWindowHandle, [ref]$rect)
        $cx = [int](($rect.Left + $rect.Right) / 2); $cy = [int](($rect.Top + $rect.Bottom) / 2)
        [void][ProofRunNative]::SetCursorPos($cx, $cy)
        [ProofRunNative]::mouse_event(0x0002, 0, 0, 0, [UIntPtr]::Zero)
        Start-Sleep -Milliseconds 80
        [ProofRunNative]::mouse_event(0x0004, 0, 0, 0, [UIntPtr]::Zero)
        Start-Sleep -Milliseconds 250
        [ProofRunNative]::keybd_event(0x0D, 0, 0, [UIntPtr]::Zero)
        Start-Sleep -Milliseconds 80
        [ProofRunNative]::keybd_event(0x0D, 0, 2, [UIntPtr]::Zero)
        $injectLines += "inject t+$ioff click-center+Enter fg_verified=$fgOk time=$((Get-Date).ToString('HH:mm:ss'))"
        Write-Host "inject t+$ioff click+Enter fg=$fgOk"
    }
}

function Get-FallbackValue([string]$Path) {
    if (-not $Path -or -not (Test-Path $Path)) { return 'no-applog' }
    $m = Select-String -Path $Path -Pattern 'drain-fallback-records[^\d]*(\d+)' -AllMatches -EA SilentlyContinue |
        Select-Object -Last 1
    if ($m -and $m.Matches.Count -gt 0) { return $m.Matches[0].Groups[1].Value }
    return 'not-present'
}

$captureLines = @()
$offsets = @($CaptureOffsets | Sort-Object)
foreach ($off in $offsets) {
    if (-not (Get-Process -Id $proc.Id -EA SilentlyContinue)) {
        $captureLines += "capture t+$off SKIPPED process-exited"
        Write-Host "capture t+$off skipped: process exited"
        break
    }
    $wait = $off - [int]((Get-Date) - $tTrig).TotalSeconds
    if ($wait -gt 0) { Start-Sleep -Seconds $wait }
    if (-not (Get-Process -Id $proc.Id -EA SilentlyContinue)) {
        $captureLines += "capture t+$off SKIPPED process-exited-after-wait"
        Write-Host "capture t+$off skipped: process died during wait"
        break
    }
    $proc.Refresh()
    $fgOk = $false
    for ($try = 0; $try -lt 6; $try++) {
        [void][ProofRunNative]::ShowWindow($proc.MainWindowHandle, 9)
        [void][ProofRunNative]::BringWindowToTop($proc.MainWindowHandle)
        [void][ProofRunNative]::SetForegroundWindow($proc.MainWindowHandle)
        Start-Sleep -Seconds 1
        if ([ProofRunNative]::GetForegroundWindow() -eq $proc.MainWindowHandle) { $fgOk = $true; break }
    }
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap($b.Width, $b.Height)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($b.X, $b.Y, 0, 0, $bmp.Size)
    $shot = Join-Path $folder "capture-t$off.png"
    $bmp.Save($shot, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
    $fb = Get-FallbackValue $applog.FullName
    $captureLines += "capture t+$off file=capture-t$off.png foreground_verified=$fgOk drain_fallback_at_capture=$fb time=$((Get-Date).ToString('HH:mm:ss'))"
    Write-Host "capture t+$off fg=$fgOk fallback=$fb"
    if ($off -eq $offsets[0]) {
        (Get-Process -Id $proc.Id).Modules |
            ForEach-Object { "$($_.ModuleName)`t$($_.FileName)" } |
            Out-File (Join-Path $folder 'modules.txt') -Encoding utf8
    }
}

$null = $proc.CloseMainWindow()
Start-Sleep -Seconds 8
if (Get-Process -Id $proc.Id -EA SilentlyContinue) { Stop-Process -Id $proc.Id -Force }
Start-Sleep -Seconds 3
Stop-Process -Id $wp.Id -Force -EA SilentlyContinue
Start-Sleep -Seconds 1

if ($applog) { Copy-Item $applog.FullName (Join-Path $folder 'applog.log') -Force }
if (Test-Path $runLog) {
    $txt = Get-Content $runLog -EA SilentlyContinue
    if ($txt) { $txt | Set-Content (Join-Path $folder 'run-utf8.log') -Encoding utf8 }
}

$compareLines = @()
if ($CompareRef) {
    foreach ($off in $offsets) {
        $shot = Join-Path $folder "capture-t$off.png"
        $diffPng = Join-Path $folder "diff-vs-ref-t$off.png"
        $compareTxt = Join-Path $folder "compare-t$off.txt"
        if (Test-Path $shot) {
            python $imgdiff $shot $CompareRef $diffPng --tol $Tol --grid 4x4 2>&1 |
                Set-Content $compareTxt -Encoding utf8
            $compareLines += Get-Content $compareTxt | Where-Object { $_ -match 'mean_abs_err|worst_region' }
        }
    }
}

$tee = Get-Content $runLog -EA SilentlyContinue
$errs = @($tee | Select-String -Pattern 'vulkan-validation ERROR').Count
$warns = @($tee | Select-String -Pattern 'vulkan-validation WARNING').Count
$appErrs = 0; $appWarns = 0; $lastDist = ''; $lastBringup = ''; $lastCounters = ''
if ($applog) {
    $appErrs = @(Select-String -Path $applog.FullName -Pattern 'vulkan-validation ERROR' -EA SilentlyContinue).Count
    $appWarns = @(Select-String -Path $applog.FullName -Pattern 'vulkan-validation WARNING' -EA SilentlyContinue).Count
    $lastDist = (Select-String -Path $applog.FullName -Pattern 'per-frame distribution' | Select-Object -Last 1).Line
    $lastBringup = (Select-String -Path $applog.FullName -Pattern 'VULKAN BRING-UP|draws translated' | Select-Object -Last 1).Line
    $lastCounters = (Select-String -Path $applog.FullName -Pattern 'device-level counters' | Select-Object -Last 1).Line
}
$fallbackFinal = Get-FallbackValue ($applog.FullName)
$suppressHonored = 'n/a'
if ($SuppressDraws) {
    $n = @($tee | Select-String -Pattern 'suppress' -CaseSensitive:$false).Count
    $suppressHonored = "applog/tee 'suppress' mentions=$n (0 = toggle not honored by consumer; pair proves nothing)"
}
$gpu = (nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,memory.free --format=csv 2>$null) -join ' '
$expected = @('modules.txt', 'applog.log', 'run.log') + @($offsets | ForEach-Object { "capture-t$_.png" })
$missing = @($expected | Where-Object { -not (Test-Path (Join-Path $folder $_)) })

$summary = @(
    "proof run summary",
    "backend=$Backend commit=$headFull branch=$branch dirty_entries=$($dirty.Count) dirty_first=$($dirty | Select-Object -First 1)",
    "binary=$exe built=$((Get-Item $exe).LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'))",
    "env validation=$Validation killswitch_draw=$KillswitchDraw killswitch_clear=$KillswitchClear suppress_draws=$SuppressDraws dump_frames=$DumpFrames advance_probe=$AdvanceProbe trace=$Trace",
    "gpu: $gpu",
    "t0=$($t0.ToString('yyyy-MM-dd HH:mm:ss')) trigger_offset_s=$([int]($tTrig - $t0).TotalSeconds) playnow_clicks=$clicks",
    "validation tee ERROR=$errs WARNING=$warns applog ERROR=$appErrs WARNING=$appWarns",
    "drain_fallback_final=$fallbackFinal suppress_honored=$suppressHonored",
    "last_distribution=$lastDist",
    "last_bringup=$lastBringup",
    "last_counters=$lastCounters",
    "injected_events:",
    $injectLines,
    "captures:",
    $captureLines,
    "compare_vs_ref=$CompareRef tol=$Tol",
    $compareLines,
    "artifacts_missing=$(if ($missing) { $missing -join ',' } else { 'none' })"
)
$summary | Set-Content (Join-Path $folder 'summary.txt') -Encoding utf8
Write-Host "SUMMARY: $folder\summary.txt"
$summary
