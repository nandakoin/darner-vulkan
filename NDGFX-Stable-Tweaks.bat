@echo off
title NDGFX Stable Tweaks for larp v1.1.0 - by NDGFX
rem One file: the batch part below checks the folder, then runs the PowerShell part after the marker.
if not exist "%~dp0bin\larp.exe" (
  echo.
  echo  Put NDGFX-Stable-Tweaks.bat in your Larp folder ^(the one with series-x.cmd and the bin folder^)
  echo  and double-click it there.
  echo.
  pause
  exit /b 1
)
set "NDGFX_SELF=%~f0"
set "NDGFX_ROOT=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "& ([ScriptBlock]::Create(([IO.File]::ReadAllText($env:NDGFX_SELF) -split ('#__NDGFX'+'_PS__#'), 2)[1])) %*"
echo.
pause
goto :eof
#__NDGFX_PS__#
# NDGFX Stable Tweaks for larp, by NDGFX (original author).
# Reads this PC's graphics card, video memory, processor, memory and screen, picks a profile
# (Ultra, High, Medium or Low) and applies it to this Larp folder. Started by
# NDGFX-Stable-Tweaks.bat (this code is the part of that file after its marker). Every file it changes is backed up first into
# NDGFX-backup\<date-time>\, and NDGFX-Undo-Stable-Tweaks.bat puts the newest backup back.
#
#   -Undo                 restore the newest backup instead
#   -Tier auto|ultra|high|medium|low   (asked when not given; Enter = auto)
#   -FrameRate 30|40|60                   (asked when not given; Enter = 30)
param([switch]$Undo, [string]$Tier, [string]$FrameRate)
$ErrorActionPreference = 'Stop'
$here = $env:NDGFX_ROOT.TrimEnd('\')               # the Larp folder: where the .bat is
$utf8 = New-Object System.Text.UTF8Encoding($false)

$files = [ordered]@{
    'options.ini'  = Join-Path $here 'options.ini'
    'settings.ini' = Join-Path $here 'data\7952987A\settings.ini'
    'launch.ps1'   = Join-Path $here 'bin\launch.ps1'
}
$playCmd = Join-Path $here 'NDGFX-Play.cmd'
$backupRoot = Join-Path $here 'NDGFX-backup'

function Write-Text($path, $text) { [System.IO.File]::WriteAllText($path, $text, $utf8) }
function Read-Text($path) { [System.IO.File]::ReadAllText($path) }

Write-Host ''
Write-Host '=== NDGFX Stable Tweaks for larp v1.1.0 - by NDGFX ==='
Write-Host '    made for LarpCity v1.2.5 (also works with larp v1.2.x and the older CNF build)'
$buildFile = Join-Path $here 'BUILD.txt'
$larpVer = 'unknown'
if (Test-Path $buildFile) {
    $bt = Read-Text $buildFile
    $vm = [regex]::Match($bt, 'v?(\d+\.\d+\.\d+(?:-rc\.\d+)?)')
    if ($vm.Success) { $larpVer = 'v' + $vm.Groups[1].Value } elseif ($bt -match 'commit') { $larpVer = 'older CNF build' }
    if ($bt -match 'LarpCity') { $larpVer = "LarpCity $larpVer" }
}
Write-Host "    your larp: $larpVer"

# ================================================================ undo
if ($Undo) {
    if (-not (Test-Path $backupRoot)) { throw "no backups in $backupRoot" }
    $last = Get-ChildItem $backupRoot -Directory | Sort-Object Name | Select-Object -Last 1
    if (-not $last) { throw "no backups in $backupRoot" }
    foreach ($name in $files.Keys) {
        $saved = Join-Path $last.FullName $name
        if (Test-Path $saved) {
            Copy-Item -LiteralPath $saved -Destination $files[$name] -Force
            Write-Host "restored $name"
        } elseif ($name -eq 'settings.ini' -and (Test-Path (Join-Path $last.FullName 'settings.ini.none'))) {
            Remove-Item -LiteralPath $files[$name] -Force -ErrorAction SilentlyContinue
            Write-Host 'removed settings.ini (there was none before)'
        }
    }
    if (Test-Path $playCmd) { Remove-Item -LiteralPath $playCmd -Force; Write-Host 'removed NDGFX-Play.cmd' }
    # Windows boost: back to the values from before the first boost.
    $bs = Get-ChildItem $backupRoot -Directory | Sort-Object Name |
          ForEach-Object { Join-Path $_.FullName 'boost-state.json' } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($bs) {
        $st = (Read-Text $bs) | ConvertFrom-Json
        if ($st.power) { powercfg /setactive $st.power 2>$null | Out-Null }
        foreach ($r in @($st.regs)) {
            try {
                if ($r.Existed) {
                    if (-not (Test-Path $r.Path)) { New-Item -Path $r.Path -Force | Out-Null }
                    New-ItemProperty -Path $r.Path -Name $r.Name -Value $r.Old -PropertyType $r.Type -Force | Out-Null
                } else { Remove-ItemProperty -Path $r.Path -Name $r.Name -ErrorAction SilentlyContinue }
            } catch {}
        }
        Write-Host 'restored the Windows boost settings and power plan'
    }
    Write-Host "undone from backup $($last.Name)"
    return
}

# ================================================================ checks
if (-not (Test-Path (Join-Path $here 'bin\larp.exe'))) {
    throw "bin\larp.exe not found: put NDGFX-Stable-Tweaks.bat in your Larp folder (the one with series-x.cmd)"
}
if (-not (Test-Path $files['launch.ps1'])) { throw 'bin\launch.ps1 not found' }

# ================================================================ read the PC
function Get-Gpus {
    $list = @()
    # NVIDIA's own tool gives the exact memory.
    try {
        $smi = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>$null
        foreach ($l in @($smi)) {
            $p = "$l" -split ','
            if ($p.Count -ge 2 -and $p[1].Trim() -match '^\d+$') {
                $list += [pscustomobject]@{ Name = $p[0].Trim(); VramMB = [int]$p[1].Trim() }
            }
        }
    } catch {}
    # Every card's driver entry in the registry (64-bit memory size; WMI stops at 4 GB).
    $class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    foreach ($k in @(Get-ChildItem $class -ErrorAction SilentlyContinue)) {
        if ($k.PSChildName -notmatch '^\d{4}$') { continue }
        $p = Get-ItemProperty $k.PSPath -ErrorAction SilentlyContinue
        if (-not $p -or -not $p.DriverDesc) { continue }
        $mem = $p.'HardwareInformation.qwMemorySize'
        if (-not $mem) {
            $m2 = $p.'HardwareInformation.MemorySize'
            if ($m2 -is [byte[]] -and $m2.Length -ge 4) { $mem = [BitConverter]::ToUInt32($m2, 0) }
            elseif ($m2) { $mem = $m2 }
        }
        if ($mem) { $list += [pscustomobject]@{ Name = "$($p.DriverDesc)"; VramMB = [int]([uint64]$mem / 1MB) } }
    }
    if (-not $list.Count) {
        foreach ($c in @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue)) {
            $list += [pscustomobject]@{ Name = "$($c.Name)"; VramMB = [int]([uint64]$c.AdapterRAM / 1MB) }
        }
    }
    return $list
}

$gpus = @(Get-Gpus)
$gpu = $gpus | Sort-Object VramMB -Descending | Select-Object -First 1     # the dedicated card, not the built-in one
$gpuName = if ($gpu) { $gpu.Name } else { 'unknown' }
$vramGB = if ($gpu) { [math]::Round($gpu.VramMB / 1024, 1) } else { 0 }
$vendor = if ($gpuName -match 'NVIDIA|GeForce|RTX|Quadro') { 'nvidia' }
          elseif ($gpuName -match 'AMD|Radeon') { 'amd' }
          elseif ($gpuName -match 'Intel|Arc') { 'intel' } else { 'unknown' }

$cpus = @(Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue)
$cpuName = if ($cpus.Count) { ($cpus[0].Name -replace '\s+', ' ').Trim() } else { 'unknown' }
$threads = ($cpus | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum
if (-not $threads) { $threads = [Environment]::ProcessorCount }
$cs = Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue
$ramGB = if ($cs) { [math]::Round($cs.TotalPhysicalMemory / 1GB) } else { 0 }
$screenH = (@(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue) |
            Measure-Object -Property CurrentVerticalResolution -Maximum).Maximum
if (-not $screenH) { $screenH = 1080 }

Write-Host ''
Write-Host "Graphics card : $gpuName ($vramGB GB)"
Write-Host "Processor     : $cpuName ($threads threads)"
Write-Host "Memory        : $ramGB GB"
Write-Host "Screen height : $screenH pixels"

# Cards that cannot run the game's ray tracing / Shader Model 6.6.
$warn = @()
if ($gpuName -match 'GTX') { $warn += 'GTX cards have no ray-tracing hardware: larp stops with exit code 78 or runs very badly.' }
if ($vendor -eq 'amd' -and $gpuName -match 'RX\s*5\d{3}|RX\s*[45]\d{2}\b|Vega') { $warn += 'This Radeon has no ray tracing: larp does not support it.' }
if ($vendor -eq 'intel' -and $gpuName -notmatch 'Arc') { $warn += 'Built-in Intel graphics cannot run larp.' }
if ($vendor -eq 'amd') { $warn += 'AMD: use the AMD Radeon [Test] build of larp, not the NVIDIA one.' }
if ($ramGB -gt 0 -and $ramGB -lt 16) { $warn += 'Under 16 GB of memory: set the Windows pagefile to System managed on an SSD.' }

# ================================================================ pick the profile
$auto = 'low'
if ($vramGB -ge 15) { $auto = 'ultra' } elseif ($vramGB -ge 11) { $auto = 'high' } elseif ($vramGB -ge 7.5) { $auto = 'medium' }
$order = @('low', 'medium', 'high', 'ultra')
# larp's translation is heavy on the processor: fewer threads, fewer objects drawn.
if ($threads -lt 12 -and $order.IndexOf($auto) -gt 1) { $auto = 'medium' }
if ($threads -lt 8) { $auto = 'low' }
if ($ramGB -gt 0 -and $ramGB -lt 16) { $auto = 'low' }

if (-not $Tier) {
    Write-Host ''
    Write-Host "Profile for this PC: $($auto.ToUpper())"
    Write-Host '  [Enter] use it    [1] Ultra    [2] High    [3] Medium    [4] Low'
    $c = Read-Host 'Choose'
    $Tier = switch ($c) { '1' { 'ultra' } '2' { 'high' } '3' { 'medium' } '4' { 'low' } default { 'auto' } }
}
$Tier = $Tier.ToLowerInvariant()
if ($Tier -eq 'auto') { $Tier = $auto }
if ($Tier -notin $order) { throw "profile is auto, ultra, high, medium or low, not $Tier" }

if (-not $FrameRate) {
    Write-Host ''
    Write-Host 'Frame-rate cap (frame generation 2x shows double):'
    Write-Host '  [Enter] 30 - steadiest, 60 shown (recommended)    [2] 40 - 80 shown    [3] 60 - up to 120 shown'
    $c = Read-Host 'Choose'
    $FrameRate = switch ($c) { '2' { '40' } '3' { '60' } default { '30' } }
}
if ($FrameRate -notin '30', '40', '60') { throw "frame rate is 30, 40 or 60, not $FrameRate" }

# ================================================================ the profiles
$launch = Read-Text $files['launch.ps1']
$newLauncher = $launch -match 'game-dir\.txt'     # larp v1.2.x; older builds crash at a custom size

$seriesS = $Tier -in 'medium', 'low'           # smaller console preset: less memory, 1080p output
$resolution = 'default'
if ($newLauncher -and -not $seriesS) {
    if ($screenH -ge 2160) { $resolution = 'default' }        # 4K screen: the console's own 4K
    elseif ($screenH -ge 1440) { $resolution = '2560x1440' }
    else { $resolution = '1920x1080' }
}
$upscaler = if ($vendor -eq 'nvidia') { 'dlss' } else { 'fsr' }
# texture budgets from LarpCity's own VRAM table (setup guide, step 4)
$budget = 'default'
if ($Tier -eq 'high') { $budget = '3000' }      # 12 GB on Series X
if ($Tier -eq 'medium') { $budget = '2500' }    # 8-10 GB
if ($Tier -eq 'low') { $budget = '1500' }       # 6 GB

# Values per profile. 'default' leaves the game's own console value.
$p = @{
    ultra  = @{ mode = 'quality';     tex = 'default';       lod = 'default'; grass = 'default'; tree = 'default'; gshadow = 'default'; sun = 'default'; vol = 'default'; cars = 'default'; fx = 'default' }
    high   = @{ mode = 'balanced';    tex = '1 level down';  lod = 'default'; grass = 'default'; tree = 'default'; gshadow = 'default'; sun = 'default'; vol = 'default'; cars = 'default'; fx = 'default' }
    medium = @{ mode = 'quality';     tex = '1 level down';  lod = '0.75';    grass = '0.75';    tree = 'low';     gshadow = 'low';     sun = 'medium';  vol = 'medium';  cars = '1';       fx = 'low' }
    low    = @{ mode = 'performance'; tex = '2 levels down'; lod = '0.5';     grass = '0.5';     tree = 'low';     gshadow = 'low';     sun = 'low';     vol = 'low';     cars = '0';       fx = 'low' }
}[$Tier]
# At the 4K output (Series X default) one step lighter, as the upscaler's input is larger there.
if (-not $seriesS -and $resolution -eq 'default') {
    if ($Tier -eq 'ultra') { $p.mode = 'balanced' } elseif ($Tier -eq 'high') { $p.mode = 'performance' }
} elseif ($Tier -eq 'high') { $p.mode = 'balanced' }

$wanted = @(
    @('picture',  'resolution',                 $resolution),
    @('picture',  'upscaler',                   $upscaler),
    @('picture',  'upscaler_mode',              $p.mode),
    @('picture',  'frame_generation',           '2x'),
    @('picture',  'reflex',                     $(if ($vendor -eq 'nvidia') { 'on' } else { 'default' })),
    @('picture',  'texture_detail',             $p.tex),
    @('untested', 'rt_local_shadows',           'low'),     # blocky-shadow workaround (larp docs)
    @('untested', 'rt_directional_shadows',     'low'),
    @('untested', 'shadow_soft_shadows',        'low'),
    @('untested', 'lod_scale',                  $p.lod),    # fewer objects: less work for the processor
    @('untested', 'grass_lod',                  $p.grass),
    @('untested', 'tree_quality',               $p.tree),
    @('untested', 'shadow_grass_shadows',       $p.gshadow),
    @('untested', 'directional_shadow_quality', $p.sun),
    @('untested', 'volumetrics_quality',        $p.vol),
    @('untested', 'vehicle_hd_count',           $p.cars),
    @('untested', 'particle_quality',           $p.fx)
)

Write-Host ''
Write-Host "Applying $($Tier.ToUpper()): $(if ($seriesS) { 'Series S' } else { 'Series X' }) mode, output $resolution, $($upscaler.ToUpper()) $($p.mode), textures $($p.tex), cap $FrameRate (+ frame generation 2x)"
foreach ($w in $warn) { Write-Host "  ! $w" }

# ================================================================ backup
$stamp = Get-Date -Format 'yyyy-MM-dd_HH-mm-ss'
$backup = Join-Path $backupRoot $stamp
New-Item -ItemType Directory -Force $backup | Out-Null
foreach ($name in $files.Keys) {
    if (Test-Path $files[$name]) { Copy-Item -LiteralPath $files[$name] -Destination (Join-Path $backup $name) }
    elseif ($name -eq 'settings.ini') { New-Item -ItemType File (Join-Path $backup 'settings.ini.none') | Out-Null }
}
$report = "NDGFX Stable Tweaks for larp - by NDGFX`r`n$stamp`r`n" +
          "GPU: $gpuName ($vramGB GB, $vendor)`r`nCPU: $cpuName ($threads threads)`r`nRAM: $ramGB GB`r`nScreen height: $screenH`r`n" +
          "Suggested: $auto  Applied: $Tier  Frame cap: $FrameRate`r`n" + (($warn | ForEach-Object { "! $_" }) -join "`r`n") + "`r`n"
Write-Text (Join-Path $backup 'pc-report.txt') $report
Write-Host "backup: NDGFX-backup\$stamp"

# ================================================================ options.ini
$optPath = $files['options.ini']
$opt = if (Test-Path $optPath) { Read-Text $optPath } else { '' }
if ($newLauncher) {
    # v1.2.x reads only frame_rate and stream_budget here (anything else stops the launcher).
    $g = [regex]::Match($opt, '(?m)^\s*game_dir\s*=\s*(.+?)\s*$')
    $gameFile = Join-Path $here 'game-dir.txt'
    if ($g.Success -and -not (Test-Path $gameFile)) { Write-Text $gameFile ($g.Groups[1].Value + "`r`n") }
    $opt = "; options.ini (larp v1.2.x) - set by NDGFX Stable Tweaks ($Tier profile).`r`n" +
           "; Only frame_rate and stream_budget are read here; the game folder is in game-dir.txt.`r`n`r`n" +
           "; 30, 40 or 60. Wins over the F10 frame-rate cap.`r`n" +
           "frame_rate = $FrameRate`r`n`r`n" +
           "; default, or a number of MB (as 2000) for a card whose memory fills.`r`n" +
           "stream_budget = $budget`r`n"
} else {
    # Older CNF launcher: options.ini also holds game_dir, resolution and licenses.
    foreach ($kv in @(@('frame_rate', $FrameRate), @('resolution', 'default'), @('stream_budget', $budget))) {
        $k, $v = $kv
        if ($opt -match "(?m)^\s*$k\s*=") { $opt = [regex]::Replace($opt, "(?m)^(\s*$k\s*=).*$", "`$1 $v") }
        else { $opt = $opt.TrimEnd() + "`r`n$k = $v`r`n" }
    }
}
Write-Text $optPath $opt
Write-Host "options.ini : frame_rate $FrameRate, stream_budget $budget"

# ================================================================ settings.ini
# key = value in its [section]: a key that is there is changed in place, one that is not goes at the
# end of its section. Everything else in the file is kept.
$setPath = $files['settings.ini']
New-Item -ItemType Directory -Force (Split-Path -Parent $setPath) | Out-Null
$lines = New-Object System.Collections.Generic.List[string]
if (Test-Path $setPath) { foreach ($l in ((Read-Text $setPath) -split "`r?`n")) { $lines.Add($l) } }
while ($lines.Count -gt 0 -and $lines[$lines.Count - 1] -eq '') { $lines.RemoveAt($lines.Count - 1) }

$newNames = @($lines | Where-Object { $_ -match '^\s*object_detail_distance\s*=' }).Count -gt 0
foreach ($w in $wanted) {
    $section = $w[0]; $key = $w[1]; $value = $w[2]
    if ($key -eq 'lod_scale' -and $newNames) { $key = 'object_detail_distance' }   # LarpCity 1.2.5+ name
    $line = "$key = $value"
    $at = -1
    for ($i = $lines.Count - 1; $i -ge 0; $i--) {
        if ($lines[$i] -match ('^\s*' + [regex]::Escape($key) + '\s*=')) { $at = $i; break }
    }
    if ($at -ge 0) { $lines[$at] = $line; continue }
    $head = -1
    for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i].Trim() -eq "[$section]") { $head = $i; break } }
    if ($head -lt 0) {
        if ($lines.Count -gt 0) { $lines.Add('') }
        $lines.Add("[$section]"); $lines.Add($line); continue
    }
    $end = $lines.Count
    for ($i = $head + 1; $i -lt $lines.Count; $i++) { if ($lines[$i].Trim().StartsWith('[')) { $end = $i; break } }
    $after = $head
    for ($i = $end - 1; $i -gt $head; $i--) {
        $t = $lines[$i].Trim()
        if ($t -and -not $t.StartsWith(';') -and -not $t.StartsWith('#')) { $after = $i; break }
    }
    $lines.Insert($after + 1, $line)
}
Write-Text $setPath (($lines -join "`r`n") + "`r`n")
Write-Host "settings.ini: $($wanted.Count) options set for $Tier"

# ================================================================ launch.ps1
$added = @()
$extra = @(
    @('LARP_DISPLAY_MODE',     'borderless', 'borderless window that fills the screen (no Alt+Enter)'),
    @('LARP_PIPELINE_WAIT_MS', '8',          'fewer shader-compile hitches while driving')
)
$nl = if ($launch -match "`r`n") { "`r`n" } else { "`n" }
foreach ($e in $extra) {
    $name = $e[0]; $val = $e[1]; $why = $e[2]
    if ($launch -match ('\$env:' + $name + '\s*=')) { continue }
    $anchor = [regex]::Match($launch, '(?m)^\$env:LARP_FRAME_RATE\s*=.*$')
    if (-not $anchor.Success) { Write-Host "launch.ps1  : no LARP_FRAME_RATE line, $name not added"; continue }
    $launch = $launch.Insert($anchor.Index + $anchor.Length, "$nl# NDGFX: $why$nl`$env:$name = '$val'")
    $added += $name
}
if ($added.Count) { Write-Text $files['launch.ps1'] $launch; Write-Host "launch.ps1  : added $($added -join ', ')" }
else { Write-Host 'launch.ps1  : already had the extra switches' }

# ================================================================ Windows boost
# Settings that help a game on Windows, all for this user only (no administrator rights needed) and all
# put back by NDGFX-Undo-Stable-Tweaks.bat. Things that only look like they help (memory "cleaners"
# that force programs out of memory, deleting shader caches) are left out on purpose: they cause more
# stutter, not less.
function Get-RegValue($path, $name) { try { (Get-ItemProperty -Path $path -Name $name -ErrorAction Stop).$name } catch { $null } }
function Test-RegValue($path, $name) { try { $null = Get-ItemProperty -Path $path -Name $name -ErrorAction Stop; $true } catch { $false } }

Write-Host ''
Write-Host 'Windows boost for gaming (Game Mode, high-performance power plan, Game Bar recording off,'
Write-Host 'larp on the fast graphics card, higher priority for the game). Undo puts it all back.'
$c = Read-Host '[Enter] apply (recommended)   [N] skip'
if ($c -notmatch '^[Nn]') {
    $larpExe = Join-Path $here 'bin\larp.exe'
    $regs = @(
        @{ Path = 'HKCU:\Software\Microsoft\GameBar'; Name = 'AutoGameModeEnabled'; Value = 1; Type = 'DWord'; Why = 'Game Mode on' },
        @{ Path = 'HKCU:\System\GameConfigStore'; Name = 'GameDVR_Enabled'; Value = 0; Type = 'DWord'; Why = 'Game Bar background recording off' },
        @{ Path = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\GameDVR'; Name = 'AppCaptureEnabled'; Value = 0; Type = 'DWord'; Why = 'Game Bar capture off' },
        @{ Path = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'; Name = $larpExe; Value = 'GpuPreference=2;'; Type = 'String'; Why = 'larp.exe on the high-performance graphics card' }
    )
    $highPerf = '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c'

    # The values from before the FIRST boost are kept, so Undo always goes back to how the PC was.
    $first = Get-ChildItem $backupRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name |
             ForEach-Object { Join-Path $_.FullName 'boost-state.json' } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($first) {
        Copy-Item -LiteralPath $first -Destination (Join-Path $backup 'boost-state.json')
    } else {
        $state = @{ power = ''; regs = @() }
        $m = [regex]::Match("$(powercfg /getactivescheme 2>$null)", '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}')
        if ($m.Success) { $state.power = $m.Value }
        foreach ($r in $regs) {
            $state.regs += @{ Path = $r.Path; Name = $r.Name; Type = $r.Type; Existed = (Test-RegValue $r.Path $r.Name); Old = (Get-RegValue $r.Path $r.Name) }
        }
        Write-Text (Join-Path $backup 'boost-state.json') ($state | ConvertTo-Json -Depth 4)
    }

    foreach ($r in $regs) {
        try {
            if (-not (Test-Path $r.Path)) { New-Item -Path $r.Path -Force | Out-Null }
            New-ItemProperty -Path $r.Path -Name $r.Name -Value $r.Value -PropertyType $r.Type -Force | Out-Null
            Write-Host "  + $($r.Why)"
        } catch { Write-Host "  - $($r.Why): could not set it ($($_.Exception.Message))" }
    }
    if ("$(powercfg /list 2>$null)" -match $highPerf) {
        powercfg /setactive $highPerf 2>$null | Out-Null
        Write-Host '  + Power plan: High performance'
    } else {
        Write-Host '  - Power plan: this PC has no High performance plan (common on laptops); set Best performance'
        Write-Host '    in Settings > System > Power & battery > Power mode.'
    }

    # Above-normal priority for the game while it runs, set by larp's own launcher.
    $l2 = Read-Text $files['launch.ps1']
    if ($l2 -notmatch 'NDGFX: game priority') {
        $hm = [regex]::Match($l2, '(?m)^\$null = \$p\.Handle.*$')
        if ($hm.Success) {
            $n2 = if ($l2 -match "`r`n") { "`r`n" } else { "`n" }
            $l2 = $l2.Insert($hm.Index + $hm.Length, "$n2# NDGFX: game priority above normal, so background programs get the processor after it$n2" + 'try { $p.PriorityClass = ''AboveNormal'' } catch {}')
            Write-Text $files['launch.ps1'] $l2
            Write-Host '  + Game priority: above normal'
        }
    }
}

# ---------------------------------------------------------------- checks that need you
$tips = @()
if ((Get-RegValue 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' 'HwSchMode') -ne 2) {
    $tips += 'Hardware-accelerated GPU scheduling is off: Settings > System > Display > Graphics > Change default'
    $tips += '  graphics settings > turn it on, then restart (DLSS frame generation needs it on RTX 40/50).'
}
if ($cs -and -not $cs.AutomaticManagedPagefile) {
    $pf = (@(Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue) | Measure-Object -Property AllocatedBaseSize -Sum).Sum
    if ($pf -lt ($ramGB * 1024)) {
        $tips += "Your pagefile is small ($pf MB): larp uses a lot of memory and freezes for seconds when it runs out."
        $tips += '  Win+R > SystemPropertiesPerformance > Advanced > Virtual memory > Change > System managed size.'
    }
}
$drive = Get-PSDrive -Name ($here.Substring(0, 1)) -ErrorAction SilentlyContinue
if ($drive -and $drive.Free -lt 20GB) {
    $tips += "Only $([math]::Round($drive.Free / 1GB)) GB free on drive $($drive.Name): larp's shader cache needs several GB; free some space."
}
if ($tips.Count) { Write-Host ''; Write-Host 'Worth doing yourself:'; foreach ($t in $tips) { Write-Host "  ! $t" } }

# ---------------------------------------------------------------- free memory: programs running beside the game
# The honest way to free memory is to close what uses it. Each program is asked to close normally (like
# its X button), never killed, and only if you say yes.
$heavy = 'chrome', 'msedge', 'firefox', 'opera', 'brave', 'Discord', 'wallpaper32', 'wallpaper64', 'obs64',
         'Spotify', 'EpicGamesLauncher', 'Teams', 'ms-teams', 'slack', 'Overwolf', 'iCUE', 'MEGAsync',
         'qbittorrent', 'utorrent', 'BitTorrent', 'transmission-qt', 'Photoshop', 'AfterFX', 'Premiere Pro'
$running = @(Get-Process -Name $heavy -ErrorAction SilentlyContinue)
if ($running.Count) {
    $groups = $running | Group-Object ProcessName | ForEach-Object {
        [pscustomobject]@{ Name = $_.Name; MB = [math]::Round((($_.Group | Measure-Object WorkingSet64 -Sum).Sum) / 1MB) }
    } | Sort-Object MB -Descending
    $total = ($groups | Measure-Object MB -Sum).Sum
    Write-Host ''
    Write-Host "Programs using memory beside the game ($total MB in all):"
    foreach ($g in $groups) { Write-Host ("  {0,-20} {1,6} MB" -f $g.Name, $g.MB) }
    $c = Read-Host 'Close them now? They close normally, save your work first. [y/N]'
    if ($c -match '^[Yy]') {
        $left = @()
        foreach ($p2 in $running) {
            if ($p2.MainWindowHandle -ne 0) { $null = $p2.CloseMainWindow() } else { $left += $p2.ProcessName }
        }
        Write-Host '  closing...'
        $left = $left | Sort-Object -Unique
        if ($left) { Write-Host "  close these from the taskbar's hidden icons (^): $($left -join ', ')" }
    }
}

# ---------------------------------------------------------------- old temporary files (disk space)
$old = @(Get-ChildItem $env:TEMP -Recurse -File -Force -ErrorAction SilentlyContinue |
         Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-2) })
$oldMB = [math]::Round((($old | Measure-Object Length -Sum).Sum) / 1MB)
if ($oldMB -ge 100) {
    Write-Host ''
    $c = Read-Host "Delete $($old.Count) old temporary files ($oldMB MB, older than 2 days)? This frees disk space, not frames. [y/N]"
    if ($c -match '^[Yy]') {
        $freed = 0
        foreach ($f in $old) { try { $len = $f.Length; Remove-Item -LiteralPath $f.FullName -Force -ErrorAction Stop; $freed += $len } catch {} }
        Write-Host "  freed $([math]::Round($freed / 1MB)) MB (files in use were left)"
    }
}

# ================================================================ the play shortcut
$target = if ($seriesS) { 'series-s.cmd' } else { 'series-x.cmd' }
Write-Text $playCmd ("@echo off`r`nrem NDGFX Stable Tweaks for larp - by NDGFX ($Tier profile)`r`ncall `"%~dp0$target`" %*`r`n")
Write-Host "NDGFX-Play.cmd starts $target"

Write-Host ''
Write-Host "Done. Start the game with NDGFX-Play.cmd (it runs $target)."
if ($vendor -eq 'nvidia') { Write-Host 'NVIDIA: logs\play.log should say "the shader heap setting is set" (configure.cmd sets it).' }
Write-Host 'Low-end PC? The goal is a steady 30 with frame generation = a smooth 60 on screen.'
Write-Host 'Still stuttering? Run this again and choose one profile lower.'
Write-Host 'To undo: NDGFX-Undo-Stable-Tweaks.bat'
