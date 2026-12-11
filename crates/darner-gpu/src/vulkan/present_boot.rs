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
//! * presents a **clear** whose colour advances each frame, so a moving picture
//!   proves the present loop is live rather than a still image left on screen.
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
//! A still clear and a hung frame look identical on screen. A clear whose hue
//! advances with the frame number cannot be mistaken for a frozen process: if
//! the window is changing, `Present` is being called and the swapchain is
//! turning over. That is the cheapest honest "it is alive" signal there is, and
//! it costs one `sin` per frame.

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
static DRIVER: Mutex<Option<Driver>> = Mutex::new(None);

/// How many frames have been shown through this path. Also the phase the clear
/// colour advances on, so the two cannot disagree.
static SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The colour for frame `n`, in linear space.
///
/// A slow cycle through the hue wheel at low saturation: bright enough to see,
/// dim enough not to burn an OLED left on the boot screen. The three channels
/// are out of phase so the colour is never grey for long.
fn colour(n: u64) -> [f32; 4] {
    let t = n as f32 * 0.05;
    [
        0.35 + 0.25 * t.sin(),
        0.35 + 0.25 * (t + 2.094).sin(),
        0.35 + 0.25 * (t + 4.188).sin(),
        1.0,
    ]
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
        let Some(hwnd) = crate::host::title_window() else {
            // The title has no window yet; the next present will try again.
            // Not an error: at boot the window appears a frame or two in.
            return None;
        };
        let (width, height) = crate::host::title_client_size().unwrap_or((1280, 720));
        // SAFETY: `hwnd` is the title's live window on this thread, and the
        // driver is dropped before the window is (the process outlives both).
        let driver = unsafe { Driver::new(runtime, hwnd.0 as isize, width, height, true) }?;
        tracing::info!(
            width,
            height,
            "vulkan: M0 present bridge up on the title's window; the frame is a clear, \
             not the title's picture (the draws are counted no-ops)"
        );
        *held = Some(driver);
    }
    let Some(driver) = held.as_mut() else {
        return None;
    };
    let n = SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let clear = Clear {
        colour: colour(n),
        store: true,
    };
    let shown = driver.present_clear(runtime, clear);
    // Report the coverage line once in a while so the log carries it even when
    // no overlay is drawn (M0 has no overlay path yet).
    if n % 60 == 0 {
        tracing::info!("{}", super::coverage::Coverage::read().line());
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
    if let Some(driver) = held.take() {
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

    /// The three channels are out of phase, so the colour is not grey for long:
    /// at the frame where one channel peaks the others do not all match it.
    #[test]
    fn the_clear_colour_is_never_a_dull_grey_for_long() {
        // Over one full cycle, at least one frame must have visible spread
        // between channels — otherwise the "moving picture" is a moving grey.
        let mut widest = 0.0f32;
        for n in 0..200u64 {
            let c = colour(n);
            let spread = (c[0] - c[1]).abs().max((c[1] - c[2]).abs());
            widest = widest.max(spread);
        }
        assert!(
            widest > 0.2,
            "the colour never separates enough to be seen as a colour: {widest}"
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
}
