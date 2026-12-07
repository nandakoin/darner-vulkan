# PR #2586 — Tiled shadow shaders as LanePairs

Applies LARP PR #2586 so unreplaced tiled shadow shaders use `Rule::LanePairs` on 32-lane hosts (NVIDIA).

## Why

Before this fix, `CS_ShadowRenderTiledMisc*` and `CS_ShadowRenderTiledCascadesAlpha*` were emitted in the stripped form. That kept 45–89 group barriers per shader behind per-console-wave early-outs.

With `Rule::LanePairs`, each host thread carries two console lanes. The cross-lane code runs with only 1 group barrier, reducing GPU serialization inside the shadow pass.

## What changes

- `crates/darner-shader/src/emit/by_hash/stripped_gone.rs`: removes 11 redundant `CS_ShadowRenderTiled*` hash entries so the existing `whole.rs` LanePairs rules take effect.
- Note: this patch only removes the `stripped_gone.rs` entries; it relies on the matching `Rule::LanePairs` entries in `whole.rs`, which are present from base `65881241` (pre-v6) onward. Do not apply to an older base that lacks those entries.
- `0x191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) stays: it has a hand-written HLSL replacement.
- `crates/darner-shader/tests/tiled_shadows.rs`: new regression test with:
  - `every_unreplaced_tiled_shadow_uses_lane_pairs` — all 17 unreplaced tiled shadow hashes are `Rule::LanePairs` in `WHOLE`.
  - `lane_pairs_programs_do_not_overlap_stripped_gone` — no LanePairs entry also appears in `STRIPPED_GONE`.

## How to apply

Use a clean checkout of the base (`65881241`, "pre-v6", or later without this change).

1. Check whether the patch is already applied:

```sh
git grep -n "0xd7db57731ada919b" crates/darner-shader/src/emit/by_hash/stripped_gone.rs
```

No output means it is already applied. A matching line means the patch is still needed.

2. Check the patch applies:

```sh
git apply --check docs/pr2586-tiled-shadow-lanepairs/fix.patch
```

3. Apply it:

```sh
git apply docs/pr2586-tiled-shadow-lanepairs/fix.patch
```

4. Commit (one PR per commit):

```sh
git commit -m "perf(shader): apply PR #2586 — CS_ShadowRenderTiled* as LanePairs on 32-lane hosts"
```

## Verify

```sh
cargo test --release --locked -p darner-shader --test tiled_shadows
```

Expected:

```text
test result: ok. 2 passed; 0 failed
```

## Build

Run in a visible window. Do not run the game in the same terminal.

```sh
cargo build --release --locked -p darner
```

## Critical caveat: shader cache

Any change under `crates/darner-shader/` voids EVERY cached shader translation (the cache keys on the translator fingerprint).

A full shader preload is MANDATORY before any benchmark, otherwise you will get ~0.2 fps from live translation. Use the preload launcher.

## Result

Measured by the user on 2026-12-07:

- RTX 5070 Ti / Ryzen 7 7700 / DDR5-6000
- 2560x1440
- ~3000 draws/frame
- Driving FPS went from ~25–34 fps to 46 fps

FPS is not stable; it still jumps. Stabilizing it is follow-up work.
