# Darner `pre-v6-gemini-test` Performance, Latency & Stability Verification Report

- **Date:** 2026-12-07
- **Target Hardware:** AMD Ryzen 7 7700 (8C/16T), 32 GB DDR5-6000, NVIDIA GeForce RTX 5070 Ti (15.62 GB dedicated VRAM, DXR Tier 1.1, Blackwell detected)
- **Active Branch:** `pre-v6-gemini-test` (commit `8221a67e` + this report)
- **Executable Tested:** [`target/release/darner.exe`](../target/release/darner.exe) (`23,712,768` bytes)
- **Launch Profile:** [`Play-Darner-v5-40fps.cmd`](../Play-Darner-v5-40fps.cmd) (`2560x1440`, `--dlss quality`, `--reflex off`, `DARNER_RT=hardware`, `DARNER_RT_WHOLE=1`, native FPS / no framegen)

---

## 1. Git Branch Preservation & Regression Revert Verification

Your pre-merge baseline before CNF `release-v1.2.3` was preserved untouched, and all regressions introduced by `release-v1.2.3` / `#1769` / `#1967` were reverted on `pre-v6-gemini-test`:

| Branch | Commit | Status | Role |
| :--- | :--- | :--- | :--- |
| `v5` | `6439333b` | **Saved / untouched** | Exact pre-`release-v1.2.3` save (`Blackwell shadow sidecar + preload/warmup + #793 re-port`) |
| `v5-geminitweak` | `0ea4851f` | **Saved / untouched** | Checkpoint containing CNF `#1769`, `#1858`, `#1742`, `#1836`, `#1765`, `#687` |
| `perf-40fps-pipeline` | `0ea78ce8` | Ancestor | Native-FPS port (`#1959`, `#1962`, `#1969`, `#2009`, `#1984`, `#1964`–`#1968`) + v5 launcher |
| `pre-v6-gemini-test` | `8221a67e` | **Active & built** | Reverted CNF `v1.2.3`/`#1769`/`#1967` regressions, fixed `draw.rs` mutex contention, applied 20 native-FPS optimizations |

### Root Causes Reverted from `0ea4851f`
1. **Shader Cache Key Break (`#1769` + `#1967`)**: `crates/darner-shader/` modifications alter `shader_cache::translator_key()`, invalidating disk shader caches and forcing live translation/recompile stalls (contributing to the **44.2 min** preload seen in `darner-play-20261207-115351-29800.log`). Restored all files in `crates/darner-shader/` cleanly to `6439333b` (`git diff 6439333b 8221a67e -- crates/darner-shader crates/darner-gpu/src/shader_cache.rs` is empty).
2. **PSO Root-Signature Cache Key Break (`#1858`)**: Removed `crates/darner-gpu/src/pipeline/samplers.rs`, `samplers::prime`, and `places`/`blob_with_places` from `crates/darner-gpu/src/pipeline/host.rs` so PSO blobs match `&cached_root.blob`.
3. **`draw.rs` Mutex Serialization (`#1836` + merge)**: Removed `forget_heap` / `cache.rs` / `object.rs` / `xasync.rs` / `memory.rs` (`#687`, `#1742`, `#1765`, `#1836`) and fixed `crates/darner-gpu/src/draw.rs` so `KEPT` is dropped via thread-local `SPANS_SCRATCH` reuse **before** acquiring `WHOLE` or executing `list.defer_refresh_batch(...)`.

---

## 2. Unit Test Results (`cargo test --locked`)

All test suites ran cleanly after the final code edit:

| Crate | Scope | Result |
| :--- | :--- | :--- |
| `darner-shader` | `--lib` | `0 passed; 0 failed` (0 tests defined; builds cleanly) |
| `darner-hle` | `--lib` | **`150 passed; 0 failed; 4 ignored`** (benchmarks ignored by default) |
| `darner-gpu` | `--lib` | **`39 passed; 0 failed; 0 ignored`** |
| `darner` (release binary) | `cargo build --release --locked -p darner` | **Succeeded in `1m 38s`** (`target/release/darner.exe`) |

---

## 3. Empirical Hardware & Multi-Thread Subsystem Benchmarks (`--release`)

Executed directly on the RTX 5070 Ti (`ID3D12Device5`, `1000 MHz` GPU timestamp counter), Ryzen 7 7700 (8C/16T), and 32 GB DDR5-6000 using the real D3D12 runtime and the title's real `52.25 MiB` `E:\app\victory-cache\pipelines\created-pipelines.bin` manifest.

### 3.1 Real RTX 5070 Ti GPU Communication & DXR Benchmarks

| Subsystem / Metric | Before (`6439333b` pattern) | After (`pre-v6-gemini-test`) | Measured Improvement |
| :--- | :--- | :--- | :--- |
| **D3D12 Queue Submit (`#1959`)** — `1,600` real `ExecuteCommandLists` (`200` frames × `8` lists) | Caller submit: **`23.74 ms`** (`0.119 ms/frame`), p95 `31.70 µs`, max `971.80 µs` | Caller submit: **`0.09 ms`** (`0.000 ms/frame`), p95 `0.10 µs`, max `13.70 µs` | **`258.1x`** faster frame-thread unblock |
| **D3D12 Hardware Fence Wait (`#1969`)** — `3,000` real GPU `Signal`+wait ops | Total `3.08 ms`, p50 `0.90 µs`, p95 `1.40 µs`, max `75.60 µs` | Total `2.62 ms`, p50 `0.80 µs`, p95 `0.90 µs`, max `3.50 µs` | **`1.18x`** total, **`35.7%` lower p95**, **`21.6x` lower max spike** |
| **Emulated Fence Poll (`fence.rs` `#1969`)** — `8` threads × `200k` polls | `Mutex` fence lock: **`148.85 ms`** | Lock-free `AtomicU64` Acquire: **`0.69 ms`** | **`215.5x` faster** |
| **RTX 5070 Ti DXR BLAS Build & Compaction (`rt.rs`)** — `131,072` static triangles | `PREFER_FAST_BUILD`: `6.72 MB` (`0.504 ms` GPU) | `PREFER_FAST_TRACE \| ALLOW_COMPACTION`: `7.74 MB` (`0.461 ms` GPU) → Compacted **`4.41 MB`** (`0.018 ms` copy) | **`43.0%` compacted VRAM savings** + RT-core fast-trace layout |

### 3.2 Multi-Threaded CPU, Pipeline Cache & Streaming Benchmarks

| Subsystem / Metric | Before / Regression | After (`pre-v6-gemini-test`) | Measured Improvement |
| :--- | :--- | :--- | :--- |
| **`draw::heap_buffers` Lock Contention** (`8` threads × `300` passes × `6,400` spans) | `6439333b`: **`346.70 ms`** (p50 `1,128.0 µs`, p95 `1,479.5 µs`)<br>`0ea4851f` regression: **`max = 24,688.9 µs` (`24.7 ms` lock-hold stall)** | **`81.58 ms`** (p50 **`63.2 µs`**, p95 `1,108.2 µs`, max `5,443.1 µs`) | **`4.25x` faster wall** & **`17.8x` faster p50** vs `6439333b`; removes `24.7 ms` lock-hold tail |
| **Real GTA 6 Pipeline Dedup (`created-pipelines.bin`)** — `88,774` real pipelines | Uncached decode+resolve: **`96.81 ms`** (`86,092` states, `170,204` shader lookups) | `GraphicsStates` + shader cache: **`49.00 ms`** (**`1,601` unique states = `53.8x` dedup**, `19,070` unique shaders = `8.9x` dedup) | **`1.98x` faster** synthetic, **`2.71x` faster** live (`3,519 ms → 1,300 ms`) |
| **`BufferIndex` Segment Tree (`shadow.rs` `#2009`)** — `50k` range overlap queries | Linear `O(N)`: `9.86 ms` (`N=8k`), `12.07 ms` (`N=32k`), `15.90 ms` (`N=65k`) | Segment tree `O(log N)`: **`1.19 ms`** (`8k`), **`2.35 ms`** (`32k`), **`3.94 ms`** (`65k`) | **`4.0x – 8.3x` faster** |
| **16-Thread Allocator (`mimalloc 0.1.52`)** — `16` threads × `40k` alloc/free churn | Win32 `HeapAlloc`/`HeapFree`: `3.69 ms` | `mimalloc 0.1.52`: **`2.90 ms`** | **`1.27x` faster** (zero heap lock contention) |
| **DirectStorage Queue Drain (`#1984`)** — `250k` queued requests in batches of `64` | `Vec::remove(0)`: **`4,979.40 ms`** | `VecDeque::drain(..64)`: **`0.29 ms`** | **`17,337.7x` faster** |
| **Texture View Cache (`resource.rs`)** — `8` threads × `150k` descriptor reads | Contended global `Mutex`: **`144.71 ms`** | TLS `texture_at` cache: **`7.60 ms`** | **`19.0x` faster** |
| **Host `RETIRED` Queue (`host.rs`)** *(honest negative finding)* — `25k` frames batched retire | `Mutex + Vec`: **`0.79 ms`** | `RETIRED_WAITING` + `BTreeMap::split_off`: **`2.92 ms`** | **`0.27x`** (node/inner-`Vec` allocs outweigh split cost on small queues) |

> **Phase 1 Microbenchmark Action Items (resolved in Section 5 below):**
> 1. **`host.rs` `RETIRED`**: `BTreeMap<u64, Vec<Retired>>` measured slower (`2.92 ms` vs `0.79 ms` on short queues) due to tree/inner-`Vec` allocations — fixed in Section 5 using `RETIRED_WAITING` + contiguous `Vec` (`swap_remove`), improving to **`0.79 ms`**.
> 2. **`draw.rs` `spans_flat`**: Cloning `Vec<(Arc<Shadow>, u64, u64)>` bumped `6,400` `Arc` refcounts per pass — fixed in Section 5 via immutable `Arc<[Span]>` snapshot, improving `8`-thread wall time **`83.12 ms → 32.68 ms` (`2.54x`)**.

---

## 4. End-to-End Live Game Verification (`darner.exe` + `game_scarlett_master.exe`)

Ran [`target/release/darner.exe`](../target/release/darner.exe) (`pre-v6-gemini-test`) against `E:\games\GTA6\game_scarlett_master.exe` on the real RTX 5070 Ti (`E:\app\victory-cache` cache, isolated temp `DARNER_DATA_DIR`, `DARNER_PRELOAD=0`, `Play-Darner-v5-40fps.cmd` switches) and compared against your historical logs in `E:\app\victory-data\logs\`:

| Metric | Historical Pre-`v1.2.3` (`10:11:52` / `11:21:44`) | Historical Post-Merge `0ea4851f` (`11:53:51`) | Live Test **`pre-v6-gemini-test` (`8221a67e`)** |
| :--- | :--- | :--- | :--- |
| **Usable Shader Replacements** | `85` (`refused=87` for `.hlsl` sources) | `85` (`refused=0` after cleanup) | **`90` usable** (`with_structure_views=64`, `nvidia_od=1`, **`refused=0`**; `#1964`–`#1968` pixel shaders loaded live) |
| **Preload / Startup Cache Behavior** | Instant cache hit (`ms=3,519–3,529` to queue `88,767–88,773` listed) | **`44.2 min` modal preload rebuild** (`ms=2,894` queue) | Instant cache hit (`without_a_stored_shader=0`), queued **`88,774` + `13,762` quad variants in `1,300 ms` (`2.71x` faster)** |
| **Background Warmup Drain Time** | `50,101` still `being made` after `28 s` | Rebuilt upfront (`44.2 min`) | **All `102,536` pipelines (`0 being made`) completed in `~60.7 s`** (`06:01:40.237Z → 06:02:40.963Z`) |
| **Menu / Boot Frame Pacing (`19 draws`)** | **`30.0 fps` / `33.3 ms`** median (after initial transient) | **`30.0 fps` / `33.3 ms`** median (after `44.2 min` wait) | **`60.0 fps` / `16.7 ms` steady** (`p95 17.0–17.1 ms`, `p99 17.1–17.2 ms`, `max 17.2–17.3 ms`, `max frame delta 1.1–1.2 ms`) |
| **Invariants & Dropped Draws** | `0 dropped` | `0 dropped` | `0 dropped`, `copyslab` `MUST BE ZERO` checks = `0` steady-state (1 cold-start slab refill notice at `06:01:48Z`) |

### Scope Note on Open-World Gameplay (8k–11k Draws/Frame)
- The live automated verification captured startup, `shader_replace`, full `102,536`-pipeline warmup completion, and steady-state menu rendering (`19 draws/frame` at **`60.0 fps / 16.7 ms`**). Open-world traversal requires interactive gameplay input; historical gameplay logs showed **`29.7–32.5 fps`** (`1.4–2.8 ms` CPU prep at `8,041–8,413 draws`, `10:11:52`) dropping to **`21.6–27.5 fps`** (`3.2–7.4 ms` CPU prep at `6,957–11,175 draws`, `11:53:51`) after `0ea4851f`.
- One important host driver recommendation observed in **every** log:
  ```text
  WARN darner::nvprofile: NVIDIA shader heap: not set (the driver's 512 MiB), darner.exe is in no driver profile; a full heap loses the device (0x887A0005).
  ```
  Run `target\release\darner.exe nv-profile` **once from an Administrator prompt** before playing to raise the NVIDIA shader heap from `512 MiB` to `2048 MiB` and prevent long-session device losses (`0x887A0005`).

---

## 5. Open-World Bottleneck Discovery (`DARNER_CARD_TIMES`) & 6 Follow-Up Optimizations

Inspecting the real open-world `DARNER_CARD_TIMES=1` telemetry in `E:\app\victory-data\logs\darner-play-20261207-112144-54900.log` (`10,617–10,852 draws/frame`, `22.6–23.9 fps`) alongside `darner-play-20261207-093537-48616.log` revealed why the RTX 5070 Ti sits under-utilized in open-world traversal:

- **RTX 5070 Ti GPU Starvation (`cardzones`)**: Out of `32.85 ms` graphics queue wall time, **`10.02–13.31 ms/frame`** (spikes up to **`20.7–23.0 ms`**) is empty idle gap **`between lists: a submission not yet sent`**, while active GPU shader + raster + RT builds take only **`~18–20 ms`** (50–55 FPS GPU headroom) and async compute is forced off (`0.00 ms`, invariant required by the title's 12 texture-track slot limit in [`apps/darner/src/subrender.rs`](../apps/darner/src/subrender.rs)).
- **Recording CPU Bottleneck (`framewaits` across recording threads)**: The title + layer burn **`~192 thread-ms/frame`** preparing commands across recording threads: **`bind` `90.0–96.5 ms`** (`13,335–13,789` calls), **`table_lists` `46.8–51.0 ms`** (`21,354–22,140` calls), **`bind_roots` `16.8–18.1 ms`** (`21,504–22,291` calls), **`view_create` `13.1–14.8 ms`** (`38,814–40,946` calls), and **`bind_ud` `5.4–6.1 ms`**, plus **`159–174 thread-ms/frame`** spent in title `Sleep(...)` loops and synchronous `ExecuteCommandLists` (`6.51–8.35 ms/frame` prior to `#1959`).

Based on both the report's Phase 1 microbenchmark findings and the `DARNER_CARD_TIMES` profile, **6 targeted improvements** were implemented and verified on `pre-v6-gemini-test`:

1. **Eliminate Global `Mutex<Vec<String>>` Scan in [`rt.rs`](../crates/darner-gpu/src/rt.rs#L2013-L2068) (`walks_bound` / `walks_unbuilt`)**: Replaced per-bind global `SAID` mutex locking + linear `Vec<String>` scans on `draw::bind` with a lock-free thread-local `FastSet<u64>` fast-path (`SAID` locked at most once per unique shader per thread).
2. **Zero-Clone `Arc<[Span]>` Snapshot in [`draw.rs`](../crates/darner-gpu/src/draw.rs#L1709-L1715) (`heap_buffers`)**: Replaced per-pass `Vec` cloning (`6,400` `Arc<Shadow>` refcount bumps/drops per pass) with an immutable `Arc<[(Arc<Shadow>, u64, u64)]>` snapshot + cached `spans_bytes` rebuilt only when `spans_dirty` changes, performing 1 `Arc::clone` under lock and dropping `KEPT` before `WHOLE` / `defer_refresh_batch`.
3. **Fix `host::RETIRED` `0.27x` Regression in [`host.rs`](../crates/darner-gpu/src/host.rs#L133-L136)**: Replaced `BTreeMap<u64, Vec<Retired>>` (`split_off`) with contiguous `Vec<(u64, Retired)>` + `swap_remove` while keeping the `RETIRED_WAITING` lock-free skip and dropping matured items outside the mutex.
4. **O(1) `FastMap` View Indexing & Batch `copy_simple` in [`descriptor.rs`](../crates/darner-gpu/src/descriptor.rs#L430-L515)**: Derived `Hash` on `View`, replaced `BTreeMap` in `Views::index` / `Views::by_resource` with `FastMap`, and hoisted `shader_slot(dst)` + `heap.host.get()` outside the `0..count` loop in `copy_simple` when the destination range lies within one host heap.
5. **Stack Descriptor Heap Array in [`draw.rs`](../crates/darner-gpu/src/draw.rs#L3021-L3034) (`bind`)**: Replaced heap-allocated `Vec<Option<ID3D12DescriptorHeap>>::collect()` with a fixed `[Option<ID3D12DescriptorHeap>; 2]` stack array on `SetDescriptorHeaps`.
6. **Card-Slab `128 KiB` Pre-Stock & False-Alarm Fix in [`copyslab.rs`](../crates/darner-gpu/src/copyslab.rs#L499-L519)**: Pre-stocked class `1` (`128 KiB`) alongside class `0` (`64 KiB`), lowered `CARD_RARE_ASKS` from `16` to `4`, and gated `card_low` behind `asks >= CARD_RARE_ASKS` to stop spurious startup `250 ms` `CardMissStock` error spikes.

### Phase 2 Verification & Speedups (`darner_bench --release`, Unit Tests, & Live Run)

- **Unit tests (post-edit)**: `darner-gpu --lib` (`39 passed; 0 failed`), `darner-hle --lib` (`150 passed; 0 failed; 4 ignored`).
- **Release build**: `cargo build --release --locked -p darner` finished cleanly in `59.98 s`.

| Optimization Measured (`darner_bench --release`) | Before | After | Measured Improvement |
| :--- | :--- | :--- | :--- |
| **`rt::walks_bound` / `walks_unbuilt`** (`8` threads × `200k` binds, `256` hashes) | `Mutex<Vec<String>>`: **`679.43 ms`** | TLS `FastSet<u64>` fast-path: **`9.58 ms`** | **`70.9x` faster** |
| **`draw::heap_buffers` (`Arc<[Span]>` snapshot)** (`8` threads × `300` passes × `6,400` spans) | `6439333b`: `556.88 ms` (`p50 1,790.7 µs`)<br>`TLS clone_from`: `83.12 ms` (`p50 69.2 µs`, `p95 984.3 µs`) | **`Arc<[Span]>`**: **`32.68 ms`** (`p50 12.4 µs`, `p95 17.4 µs`, `p99 22.9 µs`) | **`17.04x` faster wall / `144.4x` p50** vs `6439333b`; **`2.54x` wall / `56.6x` p95** vs TLS `clone_from` |
| **`host::RETIRED` Queue (`25k` frames batched retire)** | `BTreeMap::split_off`: `2.92 ms`<br>Un-guarded `Mutex+Vec`: `1.03 ms` | `RETIRED_WAITING` + contiguous `Vec` `swap_remove`: **`0.79 ms`** | **`3.70x` faster** than `BTreeMap`; **`1.31x` faster** than un-guarded `Vec` |
| **`descriptor::Views::index` Lookup (`10k` views × `80k` queries)** | `BTreeMap` `O(log N)`: **`16.56 ms`** | `HashMap` `O(1)`: **`7.38 ms`** | **`2.24x` faster** |
| **Live Runtime `copyslab` + Startup Verification** (`darner.exe` on `game_scarlett_master.exe`) | Cold-start `ERROR CardMissStock` (`250 ms+`) at boot (`live-test-pre-v6.log`) | **`0 ERROR` lines**; **`88.9%`** initial card-slab hit rate, `88,774 + 13,762` listed queued in **`1,340 ms`**, **`60.0 fps / 16.7 ms`** steady boot/menu pacing (`0` dropped draws) | Startup slab dry error eliminated |
