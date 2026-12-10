//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
//!
//! A frame-rate cap other than the title's own 30, 40 and 60 (the settings'
//! `frame_rate`, any rate from 1 to 1000; [`ask_rate`]) sets the clock's
//! interval itself: the title asks the display for no shorter interval than
//! its refresh (a sixtieth here), whatever its cap. Ported from Darner's
//! frame_rate.rs and frame clock (`DARNER_FRAME_INTERVAL_MS`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    ASKED_US.store(interval.as_micros() as u64, Ordering::Relaxed);
    let used = interval_for(interval, RATE.load(Ordering::Relaxed));
    if used == interval {
        tracing::info!(?interval, "frame interval: asked by the title");
    } else {
        tracing::info!(?interval, ?used, "frame interval: asked by the title; the frame-rate cap's is used");
    }
    restart(used);
    S_OK
}

/// The clock ticks at `interval` from now, after the last tick handed out.
fn restart(interval: Duration) {
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
}

/// The frame-rate cap the title's settings hold now ([`ask_rate`]), 0
/// before it is known.
static RATE: AtomicU32 = AtomicU32::new(0);

/// The frame-rate cap the title's settings hold now: 0 before it is known,
/// 1000 for none (the stats panel's advisor, `crate::overlay::stats`).
pub(crate) fn rate_cap() -> u32 {
    RATE.load(Ordering::Relaxed)
}
/// The interval the title last asked for, in microseconds (0: none yet).
static ASKED_US: AtomicU64 = AtomicU64::new(0);

/// Whether the clock keeps the title's interval at cap `rate`: the title's
/// own caps (30, 40, 60) and its "no cap" 0 pace as they always did.
fn titles_own(rate: u32) -> bool {
    matches!(rate, 0 | 30 | 40 | 60)
}

/// The clock's interval for the title's asked `interval` at cap `rate`:
/// the title's, or a frame every `1 / rate` seconds (1000 and more: a
/// millisecond, which is no cap).
fn interval_for(interval: Duration, rate: u32) -> Duration {
    if titles_own(rate) {
        interval
    } else {
        Duration::from_nanos(1_000_000_000 / u64::from(rate.clamp(1, 1000)))
    }
}

/// The frame-rate cap the title makes current (`darner_hle::settings`, at
/// each of its settings applies): with a cap other than the title's own
/// ([`titles_own`]) the clock ticks at it; back at one of those, at the
/// interval the title asked for.
pub fn ask_rate(rate: u32) {
    let rate = rate.min(1000);
    let was = RATE.swap(rate, Ordering::Relaxed);
    if was == rate || (titles_own(was) && titles_own(rate)) {
        return;
    }
    let asked = match ASKED_US.load(Ordering::Relaxed) {
        0 => SIXTIETH,
        us => Duration::from_micros(us),
    };
    let used = interval_for(asked, rate);
    tracing::info!(rate, ?used, "frame interval: the frame-rate cap changed");
    restart(used);
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), how long until it, and the
/// interval the tick was computed from (the wait's poll decision uses this
/// one snapshot, so a second clock lock is not taken and the two cannot
/// disagree if the title sets a new interval between them).
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    darner_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    if limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let (hr, advanced) = sleep_until_tick(wait, limit);
    if advanced {
        last(kind).fetch_max(tick, Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        darner_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Sleeps for `min(wait, limit)` when non-zero; returns `(S_OK, true)` if the
/// tick was reached (`wait <= limit`), or `(TIMEOUT, false)` if it timed out.
/// Skipping `std::thread::sleep(Duration::ZERO)` avoids yielding the OS quantum
/// on zero-timeout polls and already-passed ticks (ported from Darner PR #538).
fn sleep_until_tick(wait: Duration, limit: Duration) -> (HRESULT, bool) {
    if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        (TIMEOUT, false)
    } else {
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        (S_OK, true)
    }
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_wait_and_zero_limit_do_not_block() {
        assert_eq!(sleep_until_tick(Duration::ZERO, Duration::from_millis(16)), (S_OK, true));
        assert_eq!(sleep_until_tick(Duration::ZERO, Duration::ZERO), (S_OK, true));
        assert_eq!(sleep_until_tick(Duration::from_millis(16), Duration::ZERO), (TIMEOUT, false));
    }
}
