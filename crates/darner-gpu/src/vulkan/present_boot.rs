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
}
