<#
.SYNOPSIS
  Samples system / GPU / per-thread metrics while darner.exe runs, into CSV files.

.DESCRIPTION
  Read-only: installs nothing, changes no setting, does not touch the game or darner.exe.
  Every -IntervalS seconds it writes one row to <OutDir>\system.csv with:
    - nvidia-smi: GPU util, memory-controller util, SM/mem clocks, board power, temperature,
      VRAM used, PCIe gen/width now, and the active clock-throttle reasons bitmask
    - Windows counters: GPU engine utilization of darner.exe split by engine type (3D, Compute,
      Copy) - Task Manager's "GPU %" shows only the busiest single engine - committed bytes,
      commit limit, available RAM, hard page faults (Pages Input/sec), paging-file usage,
      and per-logical-core CPU %
  and one row per busy thread to <OutDir>\threads.csv (CPU % of ONE core per thread, so a
  value near 100 means that thread alone is saturated - the usual reason a "24% CPU"
  process can still be CPU-bound).
  If PresentMon (console build) is already on PATH it is started alongside, writing
  <OutDir>\presentmon.csv; it is not downloaded.

.EXAMPLE
  # start the game, get into the world, then:
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\perf\capture-darner-metrics.ps1 -DurationS 90 -OutDir .\darner-capture\baseline
#>
param(
    [int]$DurationS = 90,
    [double]$IntervalS = 1,
    [string]$OutDir = (Join-Path (Get-Location) ("darner-capture-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))),
    [string]$ProcessName = 'darner',
    [int]$TopThreads = 12
)

$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$proc = Get-Process $ProcessName -ErrorAction SilentlyContinue | Sort-Object WorkingSet64 -Descending | Select-Object -First 1
if (-not $proc) { throw "process '$ProcessName' is not running: start the game first" }
$darnerPid = $proc.Id
$cores = [Environment]::ProcessorCount
"capturing pid $darnerPid for $DurationS s every $IntervalS s into $OutDir"

$smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
$smiFields = 'utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active'

$pm = $null
$pmExe = (Get-Command PresentMon*.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if ($pmExe) {
    $pm = Start-Process -FilePath $pmExe -PassThru -WindowStyle Hidden -ArgumentList @(
        '--process_id', $darnerPid, '--output_file', (Join-Path $OutDir 'presentmon.csv'), '--timed', $DurationS, '--terminate_after_timed', '--no_console_stats')
    "PresentMon started: $pmExe"
} else { "PresentMon not on PATH: skipped (frame times still come from play.log)" }

$gpuPattern = "\GPU Engine(pid_$($darnerPid)_*)\Utilization Percentage"

$sysCsv = Join-Path $OutDir 'system.csv'
$thrCsv = Join-Path $OutDir 'threads.csv'
$prevThreads = @{}
$prevAt = Get-Date
foreach ($t in (Get-Process -Id $darnerPid).Threads) { try { $prevThreads[$t.Id] = $t.TotalProcessorTime.TotalMilliseconds } catch {} }

$end = (Get-Date).AddSeconds($DurationS)
while ((Get-Date) -lt $end) {
    Start-Sleep -Milliseconds ([int]($IntervalS * 1000))
    $now = Get-Date
    $row = [ordered]@{ time = $now.ToString('o') }

    if ($smi) {
        $v = (& $smi --query-gpu=$smiFields --format=csv,noheader,nounits) -split ',\s*'
        $names = $smiFields -split ','
        for ($i = 0; $i -lt $names.Count; $i++) { $row["smi_" + ($names[$i] -replace '\.', '_')] = $v[$i] }
    }

    # Performance-counter paths are localized (a pt-BR Windows names them in Portuguese),
    # so memory and CPU come from the locale-independent WMI perf classes instead.
    $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction SilentlyContinue
    if ($mem) {
        $row.commit_used_mb = [int]($mem.CommittedBytes / 1MB)
        $row.commit_limit_mb = [int]($mem.CommitLimit / 1MB)
        $row.ram_available_mb = [int]$mem.AvailableMBytes
        $row.hard_faults_pages_s = [int]$mem.PagesInputPersec
        $row.all_faults_s = [int]$mem.PageFaultsPersec
    }
    foreach ($cpu in (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -ErrorAction SilentlyContinue)) {
        $row["cpu_" + $cpu.Name] = [int]$cpu.PercentProcessorTime
    }
    $g = Get-Counter -Counter $gpuPattern -ErrorAction SilentlyContinue
    $eng = @{}
    foreach ($s in $g.CounterSamples) {
        if ($s.InstanceName -match 'engtype_(\w+)') { $eng[$Matches[1]] = [math]::Max([double]$eng[$Matches[1]], $s.CookedValue) }
    }
    foreach ($k in $eng.Keys) { $row["gpu_engine_$k"] = [math]::Round($eng[$k], 1) }

    $p = Get-Process -Id $darnerPid -ErrorAction SilentlyContinue
    if (-not $p) { "darner.exe exited"; break }
    $row.darner_private_mb = [int]($p.PrivateMemorySize64 / 1MB)
    $row.darner_working_set_mb = [int]($p.WorkingSet64 / 1MB)
    $elapsedMs = ($now - $prevAt).TotalMilliseconds
    $busy = foreach ($t in $p.Threads) {
        try {
            $ms = $t.TotalProcessorTime.TotalMilliseconds
            $before = $prevThreads[$t.Id]; $prevThreads[$t.Id] = $ms
            if ($null -ne $before) { [pscustomobject]@{ time = $row.time; tid = $t.Id; core_pct = [math]::Round(100 * ($ms - $before) / $elapsedMs, 1); priority = $t.PriorityLevel; state = $t.ThreadState } }
        } catch {}
    }
    $busy = @($busy | Sort-Object core_pct -Descending | Select-Object -First $TopThreads)
    $row.darner_cpu_cores_used_top = [math]::Round(($busy | Measure-Object core_pct -Sum).Sum / 100, 2)
    $row.darner_hottest_thread_pct = if ($busy.Count) { $busy[0].core_pct } else { 0 }
    $prevAt = $now

    [pscustomobject]$row | Export-Csv -Append -NoTypeInformation -Encoding UTF8 $sysCsv -Force
    $busy | Export-Csv -Append -NoTypeInformation -Encoding UTF8 $thrCsv -Force
    "{0:HH:mm:ss}  gpu {1}%  3D {2}%  compute {3}%  {4} W  hottest thread {5}%  commit {6}/{7} MB  hard faults {8}/s" -f $now, $row.smi_utilization_gpu, $row.gpu_engine_3D, $row.gpu_engine_Compute, $row.smi_power_draw, $row.darner_hottest_thread_pct, $row.commit_used_mb, $row.commit_limit_mb, $row.hard_faults_pages_s
}

if ($pm -and -not $pm.HasExited) { $pm.WaitForExit(10000) | Out-Null }
"done: $sysCsv, $thrCsv"
