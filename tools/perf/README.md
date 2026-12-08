# CPU profile and live-metrics tools (Windows)

Two helpers for questions the frame line and `DARNER_CARD_TIMES` cannot answer: which threads and
functions of `darner.exe` use the CPU, and what the GPU engines, threads and memory do while the game
runs. Nothing here changes darner's code, settings or caches. For A/B runs use the
`Play-Darner-*.cmd` launchers in the repo root; their logs land in `%DARNER_DATA_DIR%\logs`.

| Tool | What it does |
|---|---|
| `profile-darner-cpu.ps1` | Records a CPU sampling profile of the running `darner.exe` with [samply](https://github.com/mstange/samply) for a fixed time, then converts it with `samply import`. Asks for one administrator prompt (ETW). |
| `profile-summary/` | Standalone Rust crate: the busiest threads of a samply profile and their hottest functions by self and inclusive CPU time, weighted by `threadCPUDelta`, filtered by process name. |
| `capture-darner-metrics.ps1` | While the game runs, every second: `nvidia-smi`, GPU engine utilisation of `darner.exe` by engine type (3D / Compute / Copy), commit and hard faults, per-core CPU and per-thread CPU of `darner.exe`, into CSV. |

## CPU profile

```powershell
cargo install samply --locked
cargo build --release --manifest-path tools\perf\profile-summary\Cargo.toml
# in the world, in a heavy scene:
powershell -File tools\perf\profile-darner-cpu.ps1 -DurationS 60 -OutDir .\darner-profile\candidate
tools\perf\profile-summary\target\release\profile-summary.exe .\darner-profile\candidate\darner-cpu.json.gz 6 25 darner
```

- `samply record -p <pid>` on Windows ignores its duration and waits for Ctrl+C, and keeps the
  "NT Kernel Logger" session and its `.kernel.etl` growing until then (7 GB in 6 minutes here). The
  script therefore stops samply and the kernel session itself after `-DurationS` and converts the
  trace with `samply import`.
- An ETW import samples every thread of the system, sleeping ones too. `profile-summary` weights by
  `threadCPUDelta` (CPU time actually used) and filters by process name, so idle threads do not
  dominate.
- Function names need the build's `darner.pdb` next to its `darner.exe` (a local `cargo build` has it;
  packaged builds do not, and show `darner.exe+0x...`).

## Live metrics

```powershell
powershell -File tools\perf\capture-darner-metrics.ps1 -DurationS 90 -OutDir .\darner-capture\baseline
```

- Task Manager's "GPU %" is the busiest single engine. The per-engine split shows whether the 3D
  engine is really saturated, and `nvidia-smi` power and clocks next to it show whether it is
  computing or waiting (e.g. 3D engine 92% busy at 100 W of a 170 W limit, no throttle reason).
- Memory and CPU come from the locale-independent WMI performance classes, because
  `Get-Counter` paths are localized on non-English Windows.
- If a console PresentMon is on `PATH` it is started alongside; it is not downloaded.
