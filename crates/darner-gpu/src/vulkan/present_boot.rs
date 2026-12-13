//! M0's last mile: the guest's `Present` reaching a Vulkan window.
//!
//! # What this is
//!
//! Everything under `vulkan/` can make a device, a swapchain and present a
//! clear, but until now nothing on the **guest's** path called it. The guest's
//! `Present` (`queue::present_copied`) asks `host::host()` for a D3D12 host and
//! draws nothing when there is none — which is correct, because under the
//! Vulkan backend there is no D3D12 device.
//!
//! So the Vulkan present needs a path of its own, taken *before* the D3D12 one,
//! and this module is it. When the backend is Vulkan and bring-up is on, the
//! guest's `Present` calls [`show`], which:
//!
//! * makes a [`Driver`] on the title's real window the first time (lazily, on
//!   the presenting thread, because a surface belongs to the window's thread);
//! * presents a **near-black** clear whose brightness breathes slightly each frame,
//!   so a moving picture proves the present loop is live rather than a still image
//!   left on screen, while still reading as "nothing drawn yet".
//!
//! # What this is not
//!
//! It does not draw the title. The guest's draws are still counted no-ops (see
//! [`super::coverage`]); the frame is a clear, and the coverage line says so.
//! This is M0: *the guest boots, its `Present` shows a cleared frame in a
//! Vulkan window, and the coverage numbers are on the line.* It is the rung
//! that proves the present path is wired to the real guest — not that the game
//! renders.
//!
//! # Why the colour moves
//!
//! A still clear and a hung frame look identical on screen. A clear whose
//! brightness advances with the frame number cannot be mistaken for a frozen
//! process: if the window is changing, `Present` is being called and the swapchain
//! is turning over. That is the cheapest honest "it is alive" signal there is, and
//! it costs one `sin` per frame.
//!
//! It used to be a **hue wheel**, which was a bad choice for the same reason it was
//! a good liveness signal: it looks like a broken picture. The user saw it and read
//! it as a colour bug, which is the most expensive kind of false signal -- it sends
//! people looking at shaders. Black reads as "nothing drawn", which is the truth,
//! and the breathing keeps the liveness proof without the false alarm.

use std::sync::Mutex;

use super::device::Runtime;
use super::frame::Driver;
use super::record::Clear;

/// The window's driver, made on the first present and kept for the window's
/// life.
///
/// `Mutex<Option<..>>` rather than a `OnceLock` because the driver is created
/// with a window handle that only exists once the title has a window: the first
/// present may come before the window is enumerable, and the next must retry.
/// A `OnceLock` would latch the first failure forever.
static DRIVER: Mutex<Option<WindowDriver>> = Mutex::new(None);

struct WindowDriver {
    driver: Driver,
    has_frame: bool,
}

fn hold_previous_frame(
    has_frame: bool,
    stream: &[super::guest_cmds::Record],
    diagnostic_clear: bool,
) -> bool {
    has_frame && stream.is_empty() && !diagnostic_clear
}

/// A visible helper window can precede the title in the Z order. Use the
/// largest drawable client area, measuring the very HWND the surface will use.
fn drawable_window() -> Option<(windows::Win32::Foundation::HWND, u32, u32)> {
    use windows::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetClientRect, GetPropW, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
    };
    type Candidate = Option<(HWND, u32, u32)>;
    extern "system" fn visit(hwnd: HWND, param: LPARAM) -> windows::core::BOOL {
        let mut pid = 0;
        let mut rect = RECT::default();
        // SAFETY: EnumWindows is synchronous. The parameter points to the
        // caller's live Candidate for the duration of this enumeration.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == std::process::id() && IsWindowVisible(hwnd).as_bool()
                // The HLE tags guest windows in lifecycle::CreateWindowExW.
                && !GetPropW(hwnd, windows::core::w!("darner.wndproc")).is_invalid()
                && !IsIconic(hwnd).as_bool() && GetClientRect(hwnd, &mut rect).is_ok()
            {
                let best = &mut *(param.0 as *mut Candidate);
                let w = (rect.right - rect.left).max(0) as u32;
                let h = (rect.bottom - rect.top).max(0) as u32;
                let area = u64::from(w) * u64::from(h);
                if area > best.map_or(0, |(_, x, y)| u64::from(x) * u64::from(y)) {
                    *best = Some((hwnd, w, h));
                }
            }
        }
        true.into()
    }
    let mut best: Candidate = None;
    // SAFETY: visit receives only the address of this local during the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut best as isize)) };
    best
}

/// How many frames have been shown through this path. Also the phase the clear
/// colour advances on, so the two cannot disagree.
static SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Previous frame's shape (draws, dispatches, clears, pipes) for change detection.
static PREV_SHAPE: std::sync::Mutex<Option<(u32, u32, u32, u32)>> = std::sync::Mutex::new(None);

/// The colour for frame `n`, in linear space.
///
/// **Near-black, with a slow, slight brightness pulse.** It used to cycle the hue
/// wheel, which proved the present loop was live but read on screen as a corrupted
/// image: the user reported "it show rainbow instead" and reasonably took it for a
/// colour bug. A rainbow is the wrong signal for "nothing has been drawn yet".
///
/// Black is the right colour, because it is what an empty frame *is* -- but a
/// perfectly static black cannot be told from a frozen process, which was the
/// original point of moving. So the brightness breathes between 0.02 and 0.06 on a
/// slow cycle: dark enough to read as "empty", not static enough to read as "hung".
/// The coverage line carries the numbers that say why it is empty.
fn colour(n: u64) -> [f32; 4] {
    let t = n as f32 * 0.05;
    let v = 0.04 + 0.02 * t.sin();
    [v, v, v, 1.0]
}

/// The last colour the guest asked a render target to be cleared to, when it
/// asked for one under the Vulkan backend.
///
/// # Why this exists (M1, first rung)
///
/// The guest's `ClearRenderTargetView` (`list::clear_rtv`) asks for a D3D12
/// host and a host texture and returns early when either is missing — which,
/// under Vulkan, is always. So the guest's own clear never reaches a Vulkan
/// image. But the *colour* it asked for is real information the guest produced,
/// and it is the first thing the title draws each frame.
///
/// M0 shows a breathing near-black. That proves the present loop is live but it
/// is not the guest's picture. This is the next honest step: when the guest
/// clears a render target, its colour is recorded here, and [`show`] presents
/// **that** colour instead of the invented one. It is still not the title's
/// picture (nothing is drawn into the target), but it is the first pixel value
/// the guest chose, shown on a Vulkan window — which is exactly the M1 line
/// "the first real colours from the game could come earlier, once the game
/// clears its own screen buffer and that gets shown".
///
/// A `Mutex<Option<[f32; 4]>>` rather than an atomic because a colour is four
/// floats and a torn read would be a wrong picture; the lock is taken once per
/// guest clear and once per present, both once a frame, so it is not a hot path.
static GUEST_CLEAR: Mutex<Option<[f32; 4]>> = Mutex::new(None);

/// Records the colour the guest cleared a render target to. Called from
/// `list::clear_rtv` **before** it returns early for lack of a D3D12 host, so
/// the colour survives even though the clear itself does not reach an image.
///
/// `colour` is linear RGBA, as the title passed it. Only the first clear of a
/// frame matters for what is on screen (later clears are of off-screen targets),
/// but every clear is recorded: the last one before `Present` is what the
/// back buffer most recently was, and recording all of them costs one lock.
pub(crate) fn record_guest_clear(colour: [f32; 4]) {
    *GUEST_CLEAR.lock().unwrap_or_else(|e| e.into_inner()) = Some(colour);
}

/// The guest's last clear colour, if it has cleared anything yet.
fn guest_clear() -> Option<[f32; 4]> {
    *GUEST_CLEAR.lock().unwrap_or_else(|e| e.into_inner())
}

/// Presents one cleared frame on the title's Vulkan window.
///
/// Returns `Some(true)` when a frame was shown, `Some(false)` when the chain
/// had to be rebuilt, and `None` when there is nothing to show on yet (no
/// window, no device, or a driver that could not be made) — the same three
/// states [`Driver::present_clear`] returns, so the caller can log a miss
/// distinctly from a rebuild.
///
/// # Thread
///
/// Must be called on the title's presenting thread. The first call makes the
/// surface, which belongs to the window's thread; a later call from another
/// thread would present from the wrong thread and is a validation error.
pub(crate) fn show() -> Option<bool> {
    let runtime = Runtime::get()?;
    let mut held = DRIVER.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_none() {
        let Some((hwnd, width, height)) = drawable_window() else {
            // Do not accumulate stale commands while waiting for a window.
            let _ = super::guest_cmds::take_frame_stream();
            return Some(false);
        };
        // SAFETY: `hwnd` is the title's live window on this thread, and the
        // driver is dropped before the window is (the process outlives both).
        let driver = unsafe { Driver::new(runtime, hwnd.0 as isize, width, height, true) }?;
        tracing::info!(
            width,
            height,
            "vulkan: replay surface ready on the title window"
        );
        *held = Some(WindowDriver { driver, has_frame: false });
    }
    let Some(WindowDriver { driver, has_frame }) = held.as_mut() else {
        return None;
    };
    // The format the executor's pipelines must be made for: this driver's
    // swapchain selected it, so it cannot disagree with the image drawn.
    // Set every frame, so a resize/rebuild is picked up without a rebuild
    // hook having to remember.
    super::replay::set_present_format(driver.format());
    let n = SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    // Replay: take the recorded command stream in **execute order** and walk
    // it. The last ClearRtv before Present is almost always the backbuffer
    // clear (games clear the backbuffer last, then present); it now only
    // chooses the pass's *initial fill*. The ordered replay itself lands
    // every in-stream clear between draws (`replay::execute`), so draws
    // before the first clear paint over this fill — the honest stand-in
    // for previous-frame contents this rung does not have.
    //
    // The order is `ExecuteCommandLists`' argument order (Claude 1150 Q1,
    // option (b)): `queue::execute` pushes the submitted list pointers onto
    // the order vector, and [`super::guest_cmds::take_frame_stream`] drains
    // in that order (plus a counted HashMap-order fallback for any list
    // that recorded but was never submitted this frame).
    let stream = super::guest_cmds::take_frame_stream();
    let fc = super::guest_cmds::frame_counts();
    // The guest sometimes presents again without submitting work. Acquiring
    // another image here would replace the last picture with a stale clear.
    // Keep the queue's Present hook running, and preserve explicit clears.
    if hold_previous_frame(*has_frame, &stream, super::replay::magenta_clear_on()) {
        return Some(false);
    }
    // Replay scaffold: walk the drained stream once (state + blocked-reason
    // counts into coverage) and optionally dump it. This decides nothing
    // about the picture yet — the clear below is what shows — but it is
    // the consumer's first rung, and the dump is Claude's proof-4 evidence
    // (records, order, skipped draws and their pipeline hashes).
    {
        let rep = super::replay::walk(n, &stream);
        super::replay::maybe_dump(n, &stream, &rep);
    }
    let last_guest_clear = stream
        .iter()
        .rev()
        .find_map(|r| match r {
            super::guest_cmds::Record::ClearRtv { colour, .. } => Some(*colour),
            _ => None,
        });

    // The initial fill colour: the last guest clear if we found one, else
    // the recorded `record_guest_clear` (which may be from an earlier
    // list), else the breathing near-black. In-stream clears replay in
    // order on top of it (see above).
    //
    // Proof 2a (Claude 1040 Q1): with the magenta kill-switch clear on, the
    // frame presented is magenta regardless of the guest's clear. That is
    // the weaker proof on purpose — it needs no draw at all, only the
    // present path — and it is named as 2a so nobody mistakes it for the
    // draw proof (2). The magenta branch is chosen here, at the one place
    // the presented colour is decided, so `from_guest` stays false and the
    // log does not claim the guest chose it.
    let (colour, from_guest) = if super::replay::magenta_clear_on() {
        (super::replay::MAGENTA, false)
    } else if let Some(c) = last_guest_clear {
        (c, true)
    } else {
        match guest_clear() {
            Some(c) => (c, true),
            None => (colour(n), false),
        }
    };

    let clear = Clear { colour, store: true };

    // Proof 2 (Claude 1150 Q1/Q2): the frame is drawn into the acquired
    // image (option (b)) by `replay::execute` walking the drained stream
    // in order — in-stream clears and draws interleaved. With the draw
    // kill-switch on, only the first resolvable draw records (solid pair,
    // diagnostic); with it off, every resolvable draw attempts the guest's
    // own translated shaders, refusals named, `not_recorded` stays 0.
    // The `052a` counting and the blocked-reason counts run in `walk`
    // either way.
    let solid_on = super::replay::solid_draw_asked();
    let stream_ref = &stream;
    // One path for both toggle states: `execute` reads the kill-switches
    // itself. The fill above has already chosen this frame's initial
    // colour; replay lands on top of it in stream order. The report
    // escapes through the cell; the present result is the
    // `Option<bool>` the rest of `show` consumes.
    let mut captured: Option<super::replay::ExecReport> = None;
    let shown = if super::frame::Driver::segmented_on() {
        // Per-draw readback segmentation (Claude MSG-0650 item 4):
        // debug path only; the aggregate report feeds the same log.
        match driver.present_segmented(runtime, clear, |rt, cmd, extent, window| {
            super::replay::execute(rt, cmd, extent, stream_ref, window)
        }) {
            Some(rep) => {
                captured = Some(rep);
                Some(true)
            }
            None => None,
        }
    } else {
        driver.present_drawn(runtime, clear, |rt, cmd, extent| {
            let rep = super::replay::execute(rt, cmd, extent, stream_ref, None);
            captured = Some(rep.clone());
            rep
        })
    };
    // A new or rebuilt swapchain needs a successful present of its own.
    *has_frame = shown == Some(true);
    // The drawn path returns false on an out-of-date swapchain. Without
    // a rebuild it would keep skipping every subsequent frame as well.
    if shown == Some(false)
        && let Some((_, width, height)) = drawable_window()
    {
        driver.resize(width, height);
        driver.rebuild(runtime);
    }
    if let Some(rep) = &captured {
        tracing::info!(
            frame = n,
            drawn = rep.drawn,
            solid_replaced = rep.solid_replaced,
            refused = rep.refused,
            not_recorded = rep.not_recorded,
            clears_replayed = rep.clears_replayed,
            pushes_replayed = rep.pushes_replayed,
            roots_written = rep.roots_written,
            suppressed = rep.suppressed,
            skipped_refused_dispatches = rep.skipped_refused_dispatches,
            approximate = rep.approximate,
            kill_switch = if solid_on { "draw-solid" } else { "off" },
            "vulkan: replay execute report (draws translated: {}): first_draw={:?}",
            rep.drawn,
            rep.first_draw_pipeline
        );
    }

    // Claude's 0520 order: log whenever the frame shape changes, with frame
    // index and pipeline hashes per shape. Also log every 60 frames as a
    // heartbeat so the log carries coverage even in steady state.
    let shape = (fc.draw + fc.draw_indexed, fc.dispatch, fc.clear_rtv + fc.clear_dsv, fc.set_pipeline);
    let mut prev_shape = PREV_SHAPE.lock().unwrap_or_else(|e| e.into_inner());
    let shape_changed = *prev_shape != Some(shape);
    if shape_changed {
        *prev_shape = Some(shape);
    }
    drop(prev_shape);

    if shape_changed || n % 60 == 0 {
        if shape_changed {
            let pipe_summary = if fc.pipelines.is_empty() {
                "none".to_string()
            } else {
                fc.pipelines.iter().map(|(h, d, c)| format!("{h}: {d}d/{c}c")).collect::<Vec<_>>().join(", ")
            };
            tracing::info!(
                frame = n,
                draws = fc.draw + fc.draw_indexed,
                dispatches = fc.dispatch,
                clears = fc.clear_rtv + fc.clear_dsv,
                pipes = fc.set_pipeline,
                stream_len = stream.len(),
                pipelines = %pipe_summary,
                "vulkan: frame shape changed"
            );
        }
        tracing::info!(
            from_guest,
            colour = ?colour,
            "vulkan: presented the guest's own clear colour (M1 first rung)"
        );
        tracing::info!("{}", super::coverage::Coverage::read().line());
        // Claude's 0520 order: resource/map/fence/descriptor counters.
        let named = super::coverage::all_named();
        if !named.is_empty() {
            tracing::info!("vulkan: device-level counters: {named}");
        }
        // The record/replay histogram: what the guest actually called.
        let hist = super::guest_cmds::histogram();
        if !hist.is_empty() {
            let total = super::guest_cmds::total();
            let summary = hist
                .iter()
                .map(|(k, c)| format!("{k}={c}"))
                .collect::<Vec<_>>()
                .join(" ");
            tracing::info!(
                total,
                "vulkan: guest command histogram (cumulative): {summary}"
            );
        }
        // Per-frame distribution (Claude's 0430: "report per-frame, not only
        // totals"). 55,560 draws / 4,201 presents ≈ 13 draws/frame — menu/logo
        // volume, not a 3D scene.
        let fc = super::guest_cmds::frame_counts();
        tracing::info!(
            stream_len = stream.len(),
            draws = fc.draw + fc.draw_indexed,
            dispatches = fc.dispatch,
            clears = fc.clear_rtv + fc.clear_dsv,
            pipes = fc.set_pipeline,
            "vulkan: per-frame distribution (drained at Present)"
        );
        // Pipeline ranking: which pipelines got the most draws/dispatches.
        // Claude's 0380 directive: "log the shader/pipeline hash on every
        // SetPipeline, with draw and dispatch counts per hash."
        if !fc.pipelines.is_empty() {
            let mut ranked = fc.pipelines.clone();
            ranked.sort_by(|a, b| (b.1 + b.2).cmp(&(a.1 + a.2)));
            let top = ranked.iter().take(5).map(|(h, d, c)| format!("{h}: {d}d/{c}c")).collect::<Vec<_>>().join(", ");
            tracing::info!(
                pipelines = fc.pipelines.len(),
                "vulkan: top pipelines by shader hash (draws/dispatches): {top}"
            );
        }
    }
    shown
}

/// Whether the bridge has a window and a driver up yet.
///
/// For the overlay and the exit path, neither of which is wired in M0: the
/// process exits through `std::process::exit`, which skips `Drop`, so the
/// driver is released by the OS at exit rather than here. Kept because the
/// overlay will ask it, and because a caller reading the coverage line wants to
/// know whether the present bridge is actually up.
#[allow(dead_code)]
pub(crate) fn ready() -> bool {
    DRIVER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
}

/// Drops the window's driver. Called when the window goes away, so the surface
/// and swapchain are released before the window handle is reused by the OS.
///
/// Not called in M0 (the process exits without unwinding); the OS reclaims the
/// device, swapchain and surface at process teardown. Wired here for the frame
/// loop that outlives its window, which M0 does not have.
#[allow(dead_code)]
pub(crate) fn shutdown() {
    let Some(runtime) = Runtime::get() else {
        return;
    };
    let mut held = DRIVER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(WindowDriver { driver, .. }) = held.take() {
        driver.destroy(runtime);
    }
}

/// A zeroed block of system RAM standing in for a texture's readback buffer,
/// for the guest's CPU to read by address when there is no D3D12 host.
///
/// # Why this exists
///
/// Under the Vulkan backend, `buffers::texture_buffer` refuses every texture
/// ("no host copy of the texture") because there is no D3D12 host to copy from.
/// On D3D12 that refusal is a real fault and the app stops. But M0 is the rung
/// where the guest boots and presents a cleared frame, and the water target
/// asking for a readback it cannot get must not end the run before the boot has
/// shown anything.
///
/// So the guest gets **zeros**: the water reads a block of zeros — the wrong
/// picture, but a running one. That is exactly "counted and skipped" at this
/// rung. The block is cached by `resource`, so the same target gets the same
/// memory every time it asks, as a real readback buffer would; a fresh block per
/// ask would hand the guest a pointer that changes under it.
///
/// `case` is only for the log: which of the title's readbacks asked.
///
/// # Size
///
/// A fixed, generous block. The water's region maps and targets are a few MiB
/// at most; 16 MiB is chosen so a read past the real size lands in our own zeroed
/// memory rather than past it, while staying far under the bring-up VRAM budget
/// (this is system RAM, not GPU memory, so it does not count against that budget
/// at all). A block that the title reads beyond will read zeros, which is the
/// same answer it gets everywhere else in this mode.
///
/// # Leak
///
/// The blocks are never freed. M0 is a boot that ends; the OS reclaims system
/// RAM at process teardown, and a cache that outlives its textures is what keeps
/// a re-ask returning the same address. A real readback buffer would be released
/// with its texture; this is the stand-in, and it is deliberately simple.
pub(crate) fn bringup_buffer(resource: usize, case: u32) -> u64 {
    const BLOCK: usize = 16 * 1024 * 1024;
    static BUFFERS: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);
    static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    let mut held = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let map = held.get_or_insert_with(std::collections::HashMap::new);
    if let Some(&address) = map.get(&resource) {
        return address as u64;
    }
    // A zeroed block: `vec![0u8; BLOCK]` is zero by construction. Leaked on
    // purpose (see the doc): the address must stay valid for the process.
    let block: Vec<u8> = vec![0u8; BLOCK];
    let address = Box::into_raw(block.into_boxed_slice()) as *mut u8 as usize;
    map.insert(resource, address);
    if FIRST.swap(false, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(
            resource,
            case,
            bytes = BLOCK,
            "vulkan: M0 gives a texture's CPU readback a zeroed block of system RAM (no D3D12 host \
             to copy from). The water reads zeros — the wrong picture, but a running one. Said once."
        );
    }
    address as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_present_only_holds_a_successfully_shown_frame() {
        assert!(!hold_previous_frame(false, &[], false));
        assert!(hold_previous_frame(true, &[], false));
    }

    #[test]
    fn explicit_and_diagnostic_clears_still_present() {
        let clear = super::super::guest_cmds::Record::ClearRtv {
            handle: 1,
            colour: [0.0; 4],
        };
        assert!(!hold_previous_frame(true, &[clear], false));
        assert!(!hold_previous_frame(true, &[], true));
    }

    /// The colour advances with the frame, so a live window cannot be mistaken
    /// for a still one: two frames apart the colour must differ.
    #[test]
    fn the_clear_colour_advances_with_the_frame() {
        let a = colour(0);
        let b = colour(5);
        assert_ne!(a, b, "frame 5 must not be the same colour as frame 0");
        // And it stays in range and opaque.
        for n in [0u64, 1, 17, 100, 1000] {
            let c = colour(n);
            assert_eq!(c[3], 1.0, "the clear is opaque at frame {n}");
            for ch in &c[..3] {
                assert!(
                    (0.0..=1.0).contains(ch),
                    "channel {ch} out of range at frame {n}"
                );
            }
        }
    }

    /// The clear is a **dark neutral grey**, not a colour, and it still breathes.
    ///
    /// This replaces a test that asserted the opposite -- that the three channels
    /// separate enough to be "seen as a colour". That was the hue wheel's intent, and
    /// it was the wrong intent: on screen it read as a corrupted picture and sent the
    /// user looking at shaders for a bug that was not there. So the test now asserts
    /// what the picture should be: near-black, grey (all channels equal), and still
    /// changing so a frozen process is distinguishable.
    ///
    /// Both halves matter. Without "grey" the rainbow could come back; without
    /// "changing" a static black would pass and lose the liveness proof.
    #[test]
    fn the_clear_is_a_dark_grey_that_still_breathes() {
        let mut lowest = f32::MAX;
        let mut highest = 0.0f32;
        for n in 0..400u64 {
            let c = colour(n);
            assert_eq!(c[3], 1.0, "the clear is opaque at frame {n}");
            assert_eq!(c[0], c[1], "frame {n} must be grey, not a colour");
            assert_eq!(c[1], c[2], "frame {n} must be grey, not a colour");
            assert!(
                (0.0..0.1).contains(&c[0]),
                "frame {n} must be near-black, got {}",
                c[0]
            );
            lowest = lowest.min(c[0]);
            highest = highest.max(c[0]);
        }
        assert!(
            highest - lowest > 0.01,
            "the clear must still change, or a frozen process looks identical: \
             range {lowest}..{highest}"
        );
    }

    /// The same texture gets the **same** address every time it is asked, as a
    /// real readback buffer would. A fresh block per ask would hand the guest a
    /// pointer that changes under it — a read that lands in different memory
    /// than the one it was told to read.
    #[test]
    fn the_bringup_buffer_is_stable_per_resource() {
        let first = bringup_buffer(0xAAAA_0001, 3);
        let again = bringup_buffer(0xAAAA_0001, 3);
        assert_eq!(first, again, "the same resource must get the same address");
        // And a different resource gets a different block, so two textures do
        // not share one buffer and read each other's bytes.
        let other = bringup_buffer(0xAAAA_0002, 3);
        assert_ne!(first, other, "two resources must not share a buffer");
        // Both are non-null: a null address is what the guest would memcpy into
        // and crash, which is the whole thing this stands in for.
        assert_ne!(first, 0);
        assert_ne!(other, 0);
    }

    /// The block is **zeroed**: the first byte and a byte deep inside it read
    /// back as zero, because `vec![0u8; N]` is zero by construction and the
    /// guest relies on that being the "nothing written yet" answer.
    #[test]
    fn the_bringup_buffer_is_zeroed() {
        let address = bringup_buffer(0xBBBB_0001, 0);
        // SAFETY: `bringup_buffer` hands back a live 16 MiB block of our own
        // memory, and reading its first and a deep byte stays inside it.
        unsafe {
            let p = address as *const u8;
            assert_eq!(*p, 0, "the first byte is zero");
            assert_eq!(*p.add(1024 * 1024), 0, "a byte 1 MiB in is zero");
        }
    }

    /// The guest's own clear colour is what the present shows once it has cleared
    /// anything, and the invented breathing grey only stands in before that.
    ///
    /// This is the M1 first rung: the first pixel value the *guest* chose reaching
    /// a Vulkan window. If the recorder were wrong — not stored, or overwritten by
    /// the invented colour — the picture would be the wrong one and the log would
    /// claim `from_guest: true` while showing a colour the title never asked for.
    #[test]
    fn the_guest_clear_colour_is_what_is_presented_once_recorded() {
        // Before any guest clear, there is no guest colour to show.
        assert_eq!(guest_clear(), None, "no clear recorded yet");
        // The guest clears to a known colour; that is now what the present shows.
        let wanted = [0.25, 0.5, 0.75, 1.0];
        record_guest_clear(wanted);
        assert_eq!(
            guest_clear(),
            Some(wanted),
            "the guest's clear colour must be what is presented"
        );
        // A later clear replaces it: the last clear before Present is the one on
        // screen, so the recorder must not keep the first.
        let later = [0.1, 0.2, 0.3, 1.0];
        record_guest_clear(later);
        assert_eq!(guest_clear(), Some(later), "the latest clear wins");
    }
}
