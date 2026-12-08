<#
.SYNOPSIS
  Records a CPU sampling profile of the running darner.exe with samply for a fixed time and
  saves it for offline analysis (tools/perf/profile-summary). Asks for an administrator
  prompt once (ETW kernel tracing needs it).

.DESCRIPTION
  On Windows, `samply record -p <pid>` ignores its duration and waits for Ctrl+C, and it keeps
  the "NT Kernel Logger" session (and a growing <out>.kernel.etl) alive until then. So the
  elevated part starts samply, waits -DurationS, stops samply and the kernel session itself,
  and the trace is then converted with `samply import`, which needs no elevation.

  Output in -OutDir: darner-cpu.kernel.etl (raw trace, deleted unless -KeepEtl),
  darner-cpu.json.gz (profile), darner-cpu.json.syms.json (symbols, where samply finds PDBs:
  a darner.exe built locally has its darner.pdb next to it; the official package has none).
  Read-only towards the game: it only samples.

.EXAMPLE
  powershell -File tools\perf\profile-darner-cpu.ps1 -DurationS 60 -OutDir .\darner-profile\candidate
#>
param(
    [int]$DurationS = 60,
    [string]$OutDir = (Join-Path (Get-Location) ("darner-profile-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))),
    [int]$RateHz = 1000,
    [switch]$KeepEtl
)
$ErrorActionPreference = 'Stop'
$samply = (Get-Command samply -ErrorAction SilentlyContinue).Source
if (-not $samply) { throw "samply is not on PATH (cargo install samply --locked)" }
$p = Get-Process darner -ErrorAction SilentlyContinue | Sort-Object WorkingSet64 -Descending | Select-Object -First 1
if (-not $p) { throw "darner.exe is not running" }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$out = Join-Path $OutDir 'darner-cpu.json.gz'
$etl = Join-Path $OutDir 'darner-cpu.kernel.etl'
$log = Join-Path $OutDir 'samply-record.log'

# The elevated part: record, wait, stop. Written to a file so quoting stays simple.
$elevated = Join-Path $OutDir 'record-elevated.ps1'
@"
`$ErrorActionPreference = 'Continue'
Start-Transcript -Path '$log' -Force | Out-Null
`$s = Start-Process -FilePath '$samply' -PassThru -WindowStyle Hidden -ArgumentList @('record', '-p', '$($p.Id)', '-r', '$RateHz', '-s', '-o', '$out')
"samply pid `$(`$s.Id) recording pid $($p.Id) for $DurationS s"
Start-Sleep -Seconds $DurationS
Get-Process samply -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
logman stop 'NT Kernel Logger' -ets
Get-ChildItem '$OutDir' | ForEach-Object { "`$(`$_.Name) `$(`$_.Length)" }
Stop-Transcript | Out-Null
"@ | Set-Content -Encoding UTF8 $elevated

"recording pid $($p.Id) for $DurationS s (an administrator prompt opens once)"
Start-Process powershell -Verb RunAs -Wait -WindowStyle Minimized -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $elevated) | Out-Null
if (-not (Test-Path $etl)) { throw "no trace at $etl; see $log" }

"converting $etl ($([int]((Get-Item $etl).Length / 1MB)) MB) with samply import"
& $samply import $etl -s -n --unstable-presymbolicate -o $out 2>&1 | Select-Object -Last 3
if (-not $KeepEtl -and (Test-Path $out)) { Remove-Item $etl -Force }
Get-ChildItem $OutDir | Select-Object Name, Length | Format-Table -AutoSize | Out-String
