# LARP PR #2456 + #2457 — CPU-side frame-time fixes

Ports of two LARP PRs into darner (manual port: repo history is pruned, cherry-pick not possible). Both target the CPU-bound frame path (~34 ms of ~39 ms in draw recording/translation; GPU idle 0–2 ms), so the gains are on the CPU side.

## Baseline to compare against

PR #2586-only binary (commit `e5c7b522`): 46 fps on a ~3k-draw scene (up from ~25–34), still jittery.

# PR #2456 — heap scatter (batched descriptor writes)

## Why

The title writes tens of thousands of descriptor records per frame; each went through a per-record mirror path. The LARP fix batches the "changed buffer slot" work so the drain does one pass over the changed set instead of per-handle lock acquisitions.

## What changes (darner)

- `crates/darner-gpu/src/heapfeed.rs`: `send` now tries the scatter path first, falls back to `copy_send`.
- `crates/darner-gpu/src/host.rs`: new `Host::heap_scatter_send` plus a static `HEAP_SCATTER` instance.
- `crates/darner-gpu/src/descriptor/host.rs` (and related): `ScatterEntry`, `MAX_SCATTER_ENTRIES`, `checked_scatter_range` (with unit test), `ScatterBuf`.

## Verify

```sh
cargo test --release --locked -p darner-gpu
```

New test: `scatter_range_tests::scatter_range_accepts_in_bounds_and_rejects_32bit_byte_overflow`.

# PR #2457 — async pipeline builds + texture drain pacing

## Why

Two CPU stalls: (1) the pipeline builder waited synchronously every frame until non-lasting graphics pipelines were ready, causing multi-second stutters on world load; (2) the texture-event drain uploaded all pending textures in one submit, spiking WDDM `MakeResident` work inside a single `ExecuteCommandLists`.

## What changes (darner)

- **`pipeline/make.rs`**
  - `ready()`: when `waits_for_all()`, only wait synchronously for `lasting()` pipelines or while the world is not loaded (`world_loaded()` = >= 120 gameplay frames). Otherwise non-lasting pipelines build on the background workers.
  - New `GAMEPLAY_FRAMES` / `NON_GAMEPLAY_WINDOWS` statics with `note_gameplay_frames`, `note_non_gameplay_window`, `world_loaded`. Three consecutive <500-draw windows (menu/loading) reset the counter so a newly loaded world gets synchronous first-frame waits again.
  - New unit test `world_load_tests::world_loaded_resets_across_menu_and_world_reload`.
  - Worker cap change from LARP not portable: darner's workers are condvar-blocked loops (no `leaves()`); they already idle.

- **`host.rs`**
  - `Host::texture_send`: drain loop now does `tried_batch(&due)` (single lock for all due handles) instead of one `tried(handle)` per handle.
  - `Meter::frame`: after draws are computed, notes gameplay frames (`draws >= 500`) or a non-gameplay window.

- **`pipeline.rs`**
  - Pass-throughs: `note_gameplay_frames`, `note_non_gameplay_window`, `world_loaded`.

- **`texevents.rs`**
  - `send_late`: single texture thread replaced with a pool of `(logical/4).clamp(2, 4)` workers (VecDeque + Condvar, named `darner-textures-{i}`).
  - `tried(handle)` replaced by `tried_batch(&[u64])` (single `HELD` lock for the batch). Only caller: `host.rs` drain.
  - `take()` drain pacing: on cards with <10 GB VRAM in steady gameplay (`world_loaded()`), uploads are paced to at most 32 MiB per frame; the rest carry over to the next frame. Byte accounting uses the same `q.bytes` semantics (thread reads add `f.total`, drain reads add 0).

- **`descriptor.rs`**
  - `VIEWS`: `Mutex` → `RwLock`; read-only paths (`views_kept`, record lookups) use `read()`.

- **`descriptor/host.rs`**
  - New `By::Pass` variant: used by the `draw::State::heap_buffers` sweep — behaves like `By::Draw` without echoing visited slots into `HostHeap::changed`.
  - `note_buffer` takes `record_change: bool`; `make_from` uses `for_draw = matches!(by, By::Draw | By::Pass)`, `record_change = by != By::Pass`.

- **`draw.rs`**
  - Heap buffer sweep mirrors with `By::Pass` instead of the draw path.

- **`mips.rs`**
  - Pre-create host textures in `issued()` (when a change has no pending storage reads) and in the `landed()` `Work::Change` arm, so `Host::mips_send` never stalls the submit thread on D3D12MA / CreateHeap.

## Verify

```sh
cargo check --release --locked -p darner-gpu
cargo test --release --locked -p darner-gpu
```

Expected: 41 tests pass (40 pre-existing + 1 new world-load test; the scatter range test is from #2456).

## Build

Run in a visible window. Do not run the game in the same terminal.

```sh
cargo build --release --locked -p darner
```

## Result

To be filled in after the user's test run (`Play-Darner-v5-40fps.cmd`, 5–10 min; logs in `E:\app\victory-data\logs/`; compare with `compare_all.py` / `fps_stats.py`). City = draws < 3000, driving = draws >= 3000.
