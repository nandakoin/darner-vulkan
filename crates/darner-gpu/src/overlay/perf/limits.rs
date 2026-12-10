//! The performance panel's rows of what limits the frame rate, the
//! processor's use and the PC's free memory, from the layer's own counters
//! (the card's busy share of the frame line, the host pipelines being made,
//! the card's memory) and the system's (process and system times, memory
//! status).
//!
//! What limits, first that holds: host pipelines being made (stutter and
//! missing objects are the compiling then); the card, busy 85% of the time
//! or more; a frame-rate cap (a rate within 2% of 30, 40 or 60 with the card
//! less busy: the title's own cap); else the processor (the title's threads
//! and the layer's). With the card's memory at 97% of its budget or more,
//! a row says so too.
//!
//! Ported from Darner's darner-gpu/src/host/panel.rs (`advice`, `cpu_times`,
//! `cpu_percent`, `pc_memory`; its F2 advisor's verdict as one row).

use std::sync::Mutex;
use std::time::Instant;

use super::super::Tone;

/// The card is the limit when busy this share of the time or more.
const GPU_BUSY: f32 = 85.0;
/// The card's memory is called full at this share of its budget.
const VRAM_FULL: f64 = 0.97;
/// The processor's use is measured over at least this long.
const CPU_EVERY_S: f64 = 1.0;

/// CPU time in 100 ns units: this process's (kernel and user), and the
/// whole PC's idle and busy-or-idle (kernel, which holds idle, and user).
fn cpu_times() -> (u64, u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
    let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    let z = || FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (z(), z(), z(), z());
    // SAFETY: our own process; room for the answers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    let (mut idle, mut sys_kernel, mut sys_user) = (z(), z(), z());
    // SAFETY: room for the answers.
    unsafe { GetSystemTimes(&mut idle, &mut sys_kernel, &mut sys_user) };
    (t(kernel) + t(user), t(idle), t(sys_kernel) + t(sys_user))
}

/// The game's and the PC's CPU use in percent between two [`cpu_times`]
/// `seconds` apart on `cores` logical processors.
fn cpu_percent(before: (u64, u64, u64), now: (u64, u64, u64), seconds: f64, cores: f64) -> (f64, f64) {
    let ours = now.0.saturating_sub(before.0) as f64 / 1e7;
    let game = 100.0 * ours / (seconds * cores).max(1e-9);
    let (idle, all) = (now.1.saturating_sub(before.1) as f64, now.2.saturating_sub(before.2) as f64);
    let pc = if all > 0.0 { 100.0 * (all - idle) / all } else { 0.0 };
    (game.clamp(0.0, 100.0), pc.clamp(0.0, 100.0))
}

/// The last sample of [`cpu_times`] and the use measured up to it.
struct Cpu {
    at: Instant,
    times: (u64, u64, u64),
    used: Option<(f64, f64)>,
}

static CPU: Mutex<Option<Cpu>> = Mutex::new(None);

/// The game's and the PC's CPU use in percent, measured anew once a
/// second; `None` until the first second.
pub(in crate::overlay) fn cpu_use() -> Option<(f64, f64)> {
    let mut held = CPU.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let times = cpu_times();
    let Some(c) = held.as_mut() else {
        *held = Some(Cpu { at: now, times, used: None });
        return None;
    };
    let seconds = now.duration_since(c.at).as_secs_f64();
    if seconds >= CPU_EVERY_S {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        c.used = Some(cpu_percent(c.times, times, seconds, cores));
        c.at = now;
        c.times = times;
    }
    c.used
}

/// The PC's memory in bytes: physical free and in all.
pub(in crate::overlay) fn pc_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullTotalPhys)
}

/// What limits the frame rate: the verdict and its tone.
/// Names what limits the frame rate.
///
/// `cap` is the frame-rate cap the title's settings hold (`frame::rate_cap`):
/// 0 or 1000 mean "none known" / "no cap". It is a **parameter, not a global
/// read**, so the verdict is a pure function of its inputs and can be tested
/// without racing the process-wide rate atomic.
pub(in crate::overlay) fn limit(fps: Option<f32>, busy: f32, making: u64, cap: u32) -> (String, Tone) {
    if making > 0 {
        return (format!("shaders ({making} compiling)"), Tone::Fixed);
    }
    if busy.is_nan() {
        return ("-".to_owned(), Tone::Dim);
    }
    if busy >= GPU_BUSY {
        return (format!("GPU (busy {busy:.0}%)"), Tone::Fixed);
    }
    // The cap the title's settings actually hold, when it is known. This is
    // authoritative: comparing the frame rate against the real cap tells a
    // capped run apart from a slow one. A proximity test alone cannot -- a
    // genuinely GPU-limited 29.4 fps sits within 2 % of 30 and would be read as
    // "frame cap 30", which is the one misreading that would send a port in the
    // wrong direction. A cap of 0 or 1000 is "none" and is not a cap.
    let capped_by = if matches!(cap, 1..=999) { Some(cap as f32) } else { None };
    if let Some(cap) = capped_by
        && let Some(fps) = fps
        && (fps - cap).abs() <= cap * 0.02
    {
        return (format!("frame cap {cap:.0}"), Tone::Value);
    }
    if capped_by.is_none()
        && let Some(fps) = fps
        && let Some(cap) = [30.0f32, 40.0, 60.0].into_iter().find(|cap| (fps - cap).abs() <= cap * 0.02)
    {
        // No cap is known yet (the title has not applied its settings): fall
        // back to the rate itself, and say so, because a slow frame near 30 is
        // indistinguishable from a 30 cap without the settings.
        return (format!("~frame cap {cap:.0} (unconfirmed)"), Tone::Dim);
    }
    (format!("CPU (GPU {busy:.0}%)"), Tone::Fixed)
}

/// The rows, as `(label, value, tone)`: `fps` the last second's rate,
/// `busy` the card's busy share in percent (NaN before the frame line's
/// first second), `vram` the card's memory in use and its budget, `making`
/// the host pipelines being made now.
pub(super) fn lines(fps: Option<f32>, busy: f32, vram: Option<(u64, u64)>, making: u64, cap: u32) -> Vec<(&'static str, String, Tone)> {
    let mut out = Vec::new();
    let (verdict, tone) = limit(fps, busy, making, cap);
    out.push(("limit", verdict, tone));
    if let Some((used, budget)) = vram
        && budget > 0
        && used as f64 >= budget as f64 * VRAM_FULL
    {
        out.push(("also", "VRAM nearly full".to_owned(), Tone::Fixed));
    }
    match cpu_use() {
        Some((game, pc)) => out.push(("CPU", format!("game {game:.0}%  PC {pc:.0}%"), Tone::Value)),
        None => out.push(("CPU", "-".to_owned(), Tone::Dim)),
    }
    let gb = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
    let (free, total) = pc_memory();
    // Little free memory in the note's colour.
    let tone = if free < 3 << 30 { Tone::Fixed } else { Tone::Value };
    out.push(("RAM free", format!("{:.1} / {:.0} GB", gb(free), gb(total)), tone));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A compiling shader is named first: while pipelines are being made, the
    /// frame rate is the compiler's, not the driver's.
    #[test]
    fn compiling_shaders_are_named_before_anything_else() {
        let (what, _) = limit(Some(30.0), 99.0, 7, 30);
        assert_eq!(what, "shaders (7 compiling)");
    }

    /// A busy card is the GPU, whatever the rate happens to be. This is the
    /// reading that gives the port a case, so it must win over a cap guess.
    #[test]
    fn a_busy_card_is_the_gpu() {
        let (what, _) = limit(Some(30.0), 97.0, 0, 30);
        assert_eq!(what, "GPU (busy 97%)");
    }

    /// **The ambiguity that matters.** A genuinely GPU-limited run at 29.4 fps
    /// is within 2 % of 30. With the real cap known to be 60, it must be read as
    /// the CPU, not as a 30 cap -- misreading this is what would send the port
    /// in the wrong direction.
    #[test]
    fn a_slow_frame_near_thirty_is_not_a_thirty_cap_when_the_cap_is_sixty() {
        let (what, _) = limit(Some(29.4), 40.0, 0, 60);
        assert_eq!(what, "CPU (GPU 40%)", "29.4 fps under a 60 cap is slow, not capped");
    }

    /// With no cap known yet, a rate near 30 is only a guess, and the row says
    /// so rather than asserting a cap it cannot know.
    #[test]
    fn an_unknown_cap_makes_the_rate_a_guess() {
        for cap in [0u32, 1000] {
            // 29.8 is inside 2 % of 30 with margin; 29.4 sits exactly on the
            // boundary and is a floating-point coin toss, not a test.
            let (what, _) = limit(Some(29.8), 40.0, 0, cap);
            assert!(
                what.starts_with("~frame cap 30 (unconfirmed)"),
                "cap {cap} is not known, so the rate is a guess and must say so: {what}"
            );
        }
    }

    /// With the cap genuinely at 30, a rate at 30 is the cap.
    #[test]
    fn a_rate_at_the_known_cap_is_the_cap() {
        let (what, _) = limit(Some(30.0), 20.0, 0, 30);
        assert_eq!(what, "frame cap 30");
        let (what, _) = limit(Some(143.0), 60.0, 0, 144);
        assert_eq!(what, "frame cap 144", "a cap other than 30/40/60 counts too");
    }

    /// A known cap of 1000 is the title's "no cap", and 0 is "not known yet":
    /// neither may be reported as a cap.
    #[test]
    fn no_cap_is_not_a_cap() {
        for cap in [0u32, 1000] {
            let (what, _) = limit(Some(120.0), 50.0, 0, cap);
            assert_eq!(what, "CPU (GPU 50%)", "cap {cap} is no cap");
        }
    }

    /// Before the first second the card's busy share is unknown, and a verdict
    /// must not be invented from a number that is not there.
    #[test]
    fn an_unknown_busy_share_says_nothing() {
        let (what, _) = limit(Some(30.0), f32::NAN, 0, 30);
        assert_eq!(what, "-");
    }
}
