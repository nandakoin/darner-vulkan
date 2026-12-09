//! `DARNER_FRAME_AHEAD = report | verify | 1` (unset or `0`: off, nothing here
//! runs and no hook is placed): the title's render thread goes on into its
//! next frame before the card and the landing have finished the frame before,
//! as a PC game runs one frame ahead of its card.
//!
//! What the title waits on: at the end of render frame N, its
//! `Frame_WaitPrevFrameFence` (0x142474740) stores frame N's tagged present
//! fence value in a 2-slot ring (0x1475ddb60) and waits for the older one,
//! frame N-1's, through `Gfx_FenceWaitTagged` (call at 0x1424747aa), which
//! spins on the fence's memory. The value is signalled by the submit thread
//! after the present; in this layer that signal goes into the line behind the
//! flights before it (`crate::host::late_signal`) and the fence is set when
//! the relay has LANDED them (card done, shaders' writes merged into title
//! memory, read-backs copied): "done".
//!
//! The release point ("strict"): the signal of the value is in the line, and
//! no flight ahead of it still has anything to land in title memory (no
//! declared shader writes, card compare, card-copy ranges, texture or buffer
//! read-backs; `crate::host::ahead_strict`). From there on the title cannot
//! see anything of frame N-1 that is not yet in its memory: the fence itself
//! is NOT told early (it is still set at landing), so every other reader of
//! the present fence (the drain, the synchronous read-back wait, the wait-all,
//! the hang watchdog's polls, the command-chunk reuse) still sees the card's
//! real completion. What may still run on the card are flights with nothing to
//! land: their reads of copies in the card's memory are protected by a queue
//! wait put before the first copy-queue send and the first send on the other
//! host queue after a release (`crate::host` `copy_send` / `behind_copies`);
//! a GPU-side wait, the CPU does not wait.
//!
//! - `report`: nothing changes. Per armed frame end (the render thread's own,
//!   not the drain's): the wait, the time it still held the thread after the
//!   release point (and after the looser point "signal in the line" that the
//!   donor layer used), frames that would have been released, how many frames
//!   would be unlanded and unpresented then, the copies the barrier would hold.
//! - `verify`: as `report`; the release decision is made (depth 1) and the
//!   must-be-zero counters are kept as if it had been taken, the old wait still
//!   acts.
//! - `1`: the frame-end wait returns at the release point, at most one frame
//!   released and not landed (depth 1); with the frame before still unlanded it
//!   waits as before. A must-be-zero counter going up puts the rest of the run
//!   back on the old wait (one error line).
//!
//! Must-be-zero (`verify`, `1`): `ahead_copy_over_unread` (a copy-queue send
//! after a release, with the released frame's card work unfinished and no
//! barrier in front of it), `ahead_landing_after_release` (a flight ahead of
//! the released value landed something in title memory after the release),
//! `ahead_marker_out_of_order` (a present's low-latency frame number not above
//! the last while a frame is released), `ahead_over_depth` (a release with
//! another released frame unlanded), `ahead_fence_moved_outside_landing` (the
//! present fence's value moved by anything but our landing or our direct set:
//! the one assumption that keeps the title's other fence readers safe).

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::This;

pub const OFF: u8 = 0;
pub const REPORT: u8 = 1;
pub const VERIFY: u8 = 2;
pub const ONE: u8 = 3;

static SWITCH: AtomicU8 = AtomicU8::new(0);

/// `DARNER_FRAME_AHEAD`: [`OFF`], [`REPORT`], [`VERIFY`] or [`ONE`]; read once.
pub fn mode() -> u8 {
    match SWITCH.load(Relaxed) {
        0 => {
            let m = match std::env::var("DARNER_FRAME_AHEAD").as_deref().map(str::trim) {
                Err(_) | Ok("" | "0" | "off") => OFF,
                Ok("report") => REPORT,
                Ok("verify") => VERIFY,
                Ok("1") => ONE,
                Ok(other) => {
                    tracing::warn!("frame ahead (DARNER_FRAME_AHEAD): `{other}` is not report, verify or 1; off");
                    OFF
                }
            };
            SWITCH.store(m + 1, Relaxed);
            if m != OFF {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    crate::stall::on_exit(at_exit);
                    tracing::info!(
                        "frame ahead (DARNER_FRAME_AHEAD={}): {}",
                        name(m),
                        match m {
                            REPORT => "measuring only; the title's frame-end wait is unchanged",
                            VERIFY => "release decided and checked; the title's frame-end wait still acts",
                            _ => "the frame-end wait returns at the release point, one frame ahead at most",
                        }
                    );
                });
            }
            m
        }
        v => v - 1,
    }
}

fn name(m: u8) -> &'static str {
    ["off", "report", "verify", "1"][usize::from(m).min(3)]
}

/// Whether the switch is set at all (the cheap test every caller makes first).
#[inline]
pub fn on() -> bool {
    mode() != OFF
}

static FALLBACK: AtomicBool = AtomicBool::new(false);

/// `1`, and no hazard seen.
fn live() -> bool {
    mode() == ONE && !FALLBACK.load(Relaxed)
}

/// Whether `value` has reached `target` as the title compares fence values
/// (56 bits, wrapping).
pub(crate) fn reached(value: u64, target: u64) -> bool {
    value.wrapping_sub(target) & (1u64 << 55) == 0
}

// ---------------------------------------------------------------------------
// The title's image (the build the hooks checked).
// ---------------------------------------------------------------------------

/// The 2-slot ring of tagged values, its wait index (tail) and write index
/// (head), u32 each.
const RING: usize = 0x075d_db60;
const RING_TAIL: usize = 0x075d_db74;
const RING_HEAD: usize = 0x075d_db78;
/// Where the title keeps its present fence's `ID3D12Fence*` (fence object
/// 0x1475e0e98, id 0, +0x10).
const PRESENT_FENCE_GLOBAL: usize = 0x075e_0ea8;

static IMAGE: AtomicUsize = AtomicUsize::new(0);
/// The title's present fence (our fence object), once a frame end read it.
static PRESENT: AtomicUsize = AtomicUsize::new(0);
/// Whether the frame-end pair of hooks is in place (`1` refuses without it).
static FRAME_END_HOOKED: AtomicBool = AtomicBool::new(false);

/// The hooks are placed in the image mapped at `base` (a build whose bytes
/// were checked at every place used here).
pub fn image(base: usize) {
    IMAGE.store(base, Relaxed);
}

/// What the hooks made of the frame-end pair (the call of the wait replaced
/// and its one armed caller redirected).
pub fn frame_end_hooked(placed: bool) {
    FRAME_END_HOOKED.store(placed, Relaxed);
    if !placed && mode() == ONE {
        tracing::warn!("frame ahead (DARNER_FRAME_AHEAD=1): the frame-end wait is not hooked; nothing is released");
    }
}

fn present() -> usize {
    PRESENT.load(Relaxed)
}

/// The present fence's value now (`None`: not known yet).
fn present_value() -> Option<u64> {
    match present() {
        0 => None,
        p => Some(crate::fence::value(p as This)),
    }
}

/// The tagged values `Frame_WaitPrevFrameFence(param)` will wait for (older
/// first, `u64::MAX` none): it stores `param` at slot `head & 1`, then waits
/// for entries `tail..head`, skipping -1. In the steady state that is one,
/// frame N-1's.
fn ring_waits(head: u32, tail: u32, slots: [u64; 2], param: u64) -> [u64; 2] {
    let mut out = [u64::MAX; 2];
    if head.wrapping_add(1).wrapping_sub(tail) < 2 {
        return out;
    }
    let (mut n, mut i) = (0, tail);
    while i != head && n < 2 {
        let value = if i & 1 == head & 1 { param } else { slots[(i & 1) as usize] };
        if value != u64::MAX {
            out[n] = value;
            n += 1;
        }
        i = i.wrapping_add(1);
    }
    out
}

// ---------------------------------------------------------------------------
// Time and counters.
// ---------------------------------------------------------------------------

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

/// Nanoseconds since [`epoch`], 1 at least (0 stands for "none").
fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64 + 1
}

const ENDS: usize = 0; // armed frame-end waits returned
const WAIT_NS: usize = 1;
const RELEASES: usize = 2; // released early (`1`) or would have been
const HOLD_NS: usize = 3; // of the waits: after the release point
const LOOSE_N: usize = 4;
const LOOSE_NS: usize = 5;
const UNLANDED_SUM: usize = 6;
const UNLANDED_MAX: usize = 7;
const UNPRESENTED_SUM: usize = 8;
const UNPRESENTED_MAX: usize = 9;
const FULL: usize = 10; // release point reached with the frame before unlanded
const CARD_BUSY: usize = 11; // released with its card work unfinished
const COPY_BARRIERS: usize = 12;
const COPY_HELD: usize = 13;
const QUEUE_BARRIERS: usize = 14;
const QUEUE_HELD: usize = 15;
const OTHER_WAITS: usize = 16;
const OTHER_POLLS: usize = 17;
const OTHER_WHILE_AHEAD: usize = 18;
const OOO_OTHER: usize = 19;
const GAVE_UP: usize = 20; // live: 2 s without the release point, the old wait
const Z_COPY: usize = 21;
const Z_LANDING: usize = 22;
const Z_MARKER: usize = 23;
const Z_DEPTH: usize = 24;
const Z_FENCE: usize = 25;
const SAVED_N: usize = 26; // releases whose frame landed since
const SAVED_NS: usize = 27; // from the release to that landing
const COUNT: usize = 28;

static PERIOD: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static TOTAL: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

fn add(i: usize, n: u64) {
    PERIOD[i].fetch_add(n, Relaxed);
    TOTAL[i].fetch_add(n, Relaxed);
}

fn most(i: usize, n: u64) {
    PERIOD[i].fetch_max(n, Relaxed);
    TOTAL[i].fetch_max(n, Relaxed);
}

/// A must-be-zero counter went up.
fn hazard(i: usize, what: std::fmt::Arguments) {
    add(i, 1);
    if mode() == ONE {
        if !FALLBACK.swap(true, Relaxed) {
            tracing::error!(
                "frame ahead (DARNER_FRAME_AHEAD=1): HAZARD: {what}; from here on the frame-end wait waits for the landing, as without the switch"
            );
        }
    } else if mode() == VERIFY && TOTAL[i].load(Relaxed) <= 8 {
        tracing::warn!("frame ahead (DARNER_FRAME_AHEAD={}): must be zero: {what}", name(mode()));
    }
}

// ---------------------------------------------------------------------------
// The run's state.
// ---------------------------------------------------------------------------

/// One present-fence value (a frame's).
#[derive(Default, Clone, Copy)]
struct Rec {
    value: u64,
    /// When its signal went into the line (0: not seen), and each host
    /// queue's fence value signalled by then (what the card must finish).
    pushed: u64,
    targets: [u64; 2],
    /// When the armed frame-end wait for it began, when the release point
    /// was reached (0: not while it waited), when the wait returned.
    armed: u64,
    strict: u64,
    returned: u64,
    /// Released (`1`) or would have been (`report`, `verify`).
    released: bool,
}

#[derive(Default)]
struct State {
    recs: VecDeque<Rec>,
    /// Per release this period: the microseconds the wait held after it.
    holds: Vec<u32>,
    last_line: u64,
    presented_at_line: u64,
}

impl State {
    fn rec(&mut self, value: u64) -> &mut Rec {
        let at = match self.recs.iter().position(|r| r.value == value) {
            Some(at) => at,
            None => {
                self.recs.push_back(Rec { value, ..Rec::default() });
                while self.recs.len() > 64 {
                    self.recs.pop_front();
                }
                self.recs.len() - 1
            }
        };
        &mut self.recs[at]
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

/// The frame released (or, `report` / `verify`, that would have been) and
/// not known to have landed yet (0: none), and its host queues' targets.
static RELEASED: AtomicU64 = AtomicU64::new(0);
static RELEASED_TARGETS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// When the last release was made (ns, 0 once its landing was counted).
static RELEASED_AT: AtomicU64 = AtomicU64::new(0);
/// `crate::queue::presented()` at the first armed frame end.
static PRESENTED_BASE: AtomicU64 = AtomicU64::new(u64::MAX);
/// The release whose copy-queue barrier is in place, and per host queue the
/// release whose barrier on that queue is (in-order queues: one each).
static COPY_BARRIER_FOR: AtomicU64 = AtomicU64::new(0);
static QUEUE_BARRIER_FOR: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Presents since the last release (frame numbers checked while it is small).
static PRESENTS_SINCE: AtomicU64 = AtomicU64::new(u64::MAX);
/// The last low-latency frame number a present carried.
static LAST_NUMBER: AtomicU64 = AtomicU64::new(0);
/// Armed frame ends begun (for the unpresented count).
static FRAME_ENDS: AtomicU64 = AtomicU64::new(0);
/// The present fence's highest value set by our landing or direct set.
static LANDED: AtomicU64 = AtomicU64::new(0);
static LANDED_KNOWN: AtomicBool = AtomicBool::new(false);

/// The released frame, if it has not landed.
fn outstanding() -> Option<(u64, [u64; 2])> {
    let v = RELEASED.load(Relaxed);
    if v == 0 {
        return None;
    }
    match present_value() {
        Some(now) if reached(now, v) => {
            let _ = RELEASED.compare_exchange(v, 0, Relaxed, Relaxed);
            None
        }
        _ => Some((v, RELEASED_TARGETS.each_ref().map(|t| t.load(Relaxed)))),
    }
}

/// Wakes the frame-end wait of `1` (a landing, a signal, a direct set).
static WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

fn wake() {
    if mode() != ONE {
        return;
    }
    *WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    WAKE.1.notify_all();
}

thread_local! {
    /// The values the armed frame end on this thread waits for.
    static ARMED: Cell<[u64; 2]> = const { Cell::new([u64::MAX; 2]) };
    /// This thread is in the title's wait called from our frame-end hook.
    static IN_OURS: Cell<bool> = const { Cell::new(false) };
}

// ---------------------------------------------------------------------------
// From the hooks (apps `hooks.rs`).
// ---------------------------------------------------------------------------

/// `Frame_RenderEndOfFrame` calls `Frame_WaitPrevFrameFence(param)` (the one
/// call that is armed; the drain's is not): the values it will wait for.
pub fn armed(param: u64) {
    if !on() {
        return;
    }
    let base = IMAGE.load(Relaxed);
    if base == 0 {
        return;
    }
    // SAFETY: words of the title's data in its image (the build checked), read
    // as its own function is about to read them, on its render thread.
    let (head, tail, slots, fence) = unsafe {
        (
            ((base + RING_HEAD) as *const u32).read_volatile(),
            ((base + RING_TAIL) as *const u32).read_volatile(),
            [((base + RING) as *const u64).read_volatile(), ((base + RING + 8) as *const u64).read_volatile()],
            ((base + PRESENT_FENCE_GLOBAL) as *const usize).read_volatile(),
        )
    };
    if fence != 0 && PRESENT.swap(fence, Relaxed) != fence && !LANDED_KNOWN.swap(true, Relaxed) {
        LANDED.store(crate::fence::value(fence as This), Relaxed);
    }
    let waits = ring_waits(head, tail, slots, param).map(|w| if w >> 56 == 0 { w } else { u64::MAX });
    ARMED.set(waits);
    if FRAME_ENDS.fetch_add(1, Relaxed) == 0 {
        PRESENTED_BASE.store(crate::queue::presented(), Relaxed);
    }
    let now = now_ns();
    with(|s| {
        for &w in waits.iter().filter(|&&w| w != u64::MAX) {
            let r = s.rec(w);
            if r.armed == 0 {
                r.armed = now;
            }
        }
    });
    evaluate();
}

/// The title's frame-end wait for `value` is about to run (in place of its
/// call): whether it is met now without the title's wait (`1` at the release
/// point; the caller then does not call it). Otherwise the caller calls the
/// title's wait, between [`our_wait`] `(true)` and `(false)`.
pub fn frame_end(value: u64) -> bool {
    if !on() {
        return false;
    }
    let waits = ARMED.get();
    if value == u64::MAX || !waits.contains(&value) {
        return false;
    }
    check_fence();
    if !live() || !FRAME_END_HOOKED.load(Relaxed) {
        return false;
    }
    // `1`: wait here, for the release point or for the landing.
    let began = Instant::now();
    loop {
        let generation = *WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        match present_value() {
            Some(now) if reached(now, value) => return false,
            None => return false,
            _ => {}
        }
        if try_release(value, true) {
            return true;
        }
        if began.elapsed() >= Duration::from_secs(2) {
            add(GAVE_UP, 1);
            return false;
        }
        let lock = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        if *lock == generation {
            let _ = WAKE.1.wait_timeout(lock, Duration::from_millis(1));
        }
    }
}

/// Around the title's own wait called from the frame-end hook.
pub fn our_wait(inside: bool) {
    IN_OURS.set(inside);
}

/// The frame-end wait for `value` returned: met early (`early`) or by the
/// landing.
pub fn frame_end_returned(value: u64, early: bool) {
    if !on() {
        return;
    }
    let waits = ARMED.get();
    if !waits.contains(&value) {
        return;
    }
    ARMED.set(waits.map(|w| if w == value { u64::MAX } else { w }));
    let now = now_ns();
    let presented = crate::queue::presented();
    with(|s| {
        let r = s.rec(value);
        if r.armed == 0 || r.returned != 0 {
            return;
        }
        r.returned = now;
        let rec = *r;
        add(ENDS, 1);
        add(WAIT_NS, now.saturating_sub(rec.armed));
        if rec.released && !early {
            // Decided (`report` / `verify`) while the wait went on.
            let hold = now.saturating_sub(rec.strict.max(rec.armed));
            add(HOLD_NS, hold);
            s.holds.push((hold / 1000).min(u64::from(u32::MAX)) as u32);
        } else if early {
            s.holds.push(0);
        }
        // The looser point: the signal in the line.
        if rec.pushed != 0 && rec.pushed < now {
            add(LOOSE_N, 1);
            add(LOOSE_NS, now.saturating_sub(rec.pushed.max(rec.armed)));
        }
        if now.saturating_sub(s.last_line) >= 5_000_000_000 {
            let since = presented.saturating_sub(s.presented_at_line);
            s.presented_at_line = presented;
            s.last_line = now;
            let mut holds = std::mem::take(&mut s.holds);
            line(&PERIOD, since, &mut holds, false);
        }
    });
}

/// Another title wait (`which` 0: `Gfx_FenceWaitTagged` not from the frame
/// end; 1: a poll, `Gfx_FenceIsComplete`) for the tagged value `tagged`.
pub fn other_read(which: usize, tagged: u64) {
    if !on() || IN_OURS.get() || tagged >> 56 != 0 || tagged == u64::MAX {
        return;
    }
    add(if which == 0 { OTHER_WAITS } else { OTHER_POLLS }, 1);
    if outstanding().is_some() {
        add(OTHER_WHILE_AHEAD, 1);
    }
    check_fence();
}

// ---------------------------------------------------------------------------
// From the queues and the host.
// ---------------------------------------------------------------------------

/// (`crate::host::late_signal`) A signal of `fence` to `value` went into the
/// line, with `targets` each host queue's fence value signalled by then.
pub(crate) fn pushed(fence: usize, value: u64, targets: [u64; 2]) {
    if fence != present() || fence == 0 {
        return;
    }
    let now = now_ns();
    with(|s| {
        let r = s.rec(value);
        r.pushed = now;
        r.targets = targets;
    });
    evaluate();
    wake();
}

/// The present fence (or another) was set to `value` by our landing or at
/// once at its signal: what the title may now see.
pub(crate) fn fence_set(fence: usize, value: u64) {
    if fence == 0 || fence != present() {
        return;
    }
    // Called BEFORE the fence takes the value, so that no reader finds it
    // ahead of this.
    let _ = LANDED.fetch_update(Relaxed, Relaxed, |landed| (!reached(landed, value)).then_some(value));
    LANDED_KNOWN.store(true, Relaxed);
    let released = RELEASED.load(Relaxed);
    if released != 0 && reached(value, released) {
        let at = RELEASED_AT.swap(0, Relaxed);
        if at != 0 {
            add(SAVED_N, 1);
            add(SAVED_NS, now_ns().saturating_sub(at));
        }
    }
}

/// After the relay landed a batch of flights (and set what was behind
/// them): the release point may have come, a wait may be over.
pub(crate) fn relay_landed() {
    evaluate();
    wake();
}

/// The present fence's value must never be ahead of what our landing set.
fn check_fence() {
    if !LANDED_KNOWN.load(Relaxed) || mode() == REPORT {
        return;
    }
    let (Some(now), landed) = (present_value(), LANDED.load(Relaxed)) else { return };
    if now != landed && !reached(landed, now) {
        // Moved again by our landing meanwhile?
        let landed = LANDED.load(Relaxed);
        if now != landed && !reached(landed, now) {
            hazard(Z_FENCE, format_args!("the present fence holds {now:#x}, ahead of the {landed:#x} our landing set"));
            LANDED.store(now, Relaxed);
        }
    }
}

/// (report / verify) The newest armed wait that has not returned: whether it
/// is at the release point now; records the would-release.
fn evaluate() {
    if mode() == ONE {
        return;
    }
    let pending = with(|s| s.recs.iter().rev().find(|r| r.armed != 0 && r.returned == 0 && !r.released).map(|r| r.value));
    if let Some(value) = pending {
        try_release(value, false);
    }
}

/// Whether `value`'s frame is at the release point now; if so (depth 1
/// allowing) it is released (`take`: `1`, the caller returns) or recorded as
/// would-be (`report` / `verify`, the counters as if).
fn try_release(value: u64, take: bool) -> bool {
    let fence = present();
    if fence == 0 {
        return false;
    }
    if crate::host::ahead_strict(fence, value) != Some(true) {
        return false;
    }
    // Depth 1: another released frame unlanded waits.
    if let Some((other, _)) = outstanding()
        && other != value
    {
        add(FULL, 1);
        return false;
    }
    let completed = crate::host::ahead_completed();
    let now = now_ns();
    let released = with(|s| {
        let r = s.rec(value);
        // (Its signal not seen with the present fence known: no targets for
        // the barriers, so not released.)
        if r.released || r.armed == 0 || r.returned != 0 || r.pushed == 0 {
            return None;
        }
        r.released = true;
        r.strict = now;
        let targets = r.targets;
        let unlanded = s.recs.iter().filter(|r| r.pushed != 0 && present_value().is_some_and(|p| !reached(p, r.value))).count() as u64;
        Some((targets, unlanded))
    });
    let Some((targets, unlanded)) = released else { return false };
    // The render thread's frame ends (this one counted) against the presents
    // made since the first armed one: the frames it has finished that are
    // not on the screen yet, as it goes on into the next.
    let presented = crate::queue::presented();
    let unpresented = FRAME_ENDS.load(Relaxed).saturating_sub(presented.saturating_sub(PRESENTED_BASE.load(Relaxed).min(presented)));
    add(UNPRESENTED_SUM, unpresented);
    most(UNPRESENTED_MAX, unpresented);
    add(RELEASES, 1);
    add(UNLANDED_SUM, unlanded);
    most(UNLANDED_MAX, unlanded);
    if completed.iter().zip(targets).any(|(&c, t)| c < t) {
        add(CARD_BUSY, 1);
    }
    if let Some((other, _)) = outstanding()
        && other != value
    {
        hazard(Z_DEPTH, format_args!("frame value {value:#x} released with {other:#x} released and not landed"));
    }
    for (t, v) in RELEASED_TARGETS.iter().zip(targets) {
        t.store(v, Relaxed);
    }
    RELEASED.store(value, Relaxed);
    RELEASED_AT.store(now, Relaxed);
    PRESENTS_SINCE.store(0, Relaxed);
    take
}

/// (`crate::host::copy_send`, `completed` the host queues' fence values) A
/// send to the copy queue: the host queues' values it must wait for first
/// (`1`: the barrier after a release; once per release, the queue keeps
/// order).
pub(crate) fn copy_barrier(completed: [u64; 2]) -> Option<[u64; 2]> {
    let (value, targets) = outstanding()?;
    if COPY_BARRIER_FOR.load(Relaxed) == value {
        return None;
    }
    COPY_BARRIER_FOR.store(value, Relaxed);
    add(COPY_BARRIERS, 1);
    let unfinished = completed.iter().zip(targets).any(|(&c, t)| c < t);
    if !unfinished {
        return None;
    }
    add(COPY_HELD, 1);
    // `verify` / `report` put none (nothing was released); `1` puts it even
    // after a fall back (a frame released before it is still in the air).
    (mode() == ONE).then_some(targets)
}

/// (`crate::host::copy_send`, after [`copy_barrier`]) A copy-queue send with
/// the released frame's card work unfinished and no barrier in front of it.
pub(crate) fn copy_sent(completed: [u64; 2]) {
    let Some((value, targets)) = outstanding() else { return };
    if COPY_BARRIER_FOR.load(Relaxed) != value && completed.iter().zip(targets).any(|(&c, t)| c < t) {
        hazard(Z_COPY, format_args!("a copy-queue send after the release of {value:#x}, its card work unfinished, with no wait in front"));
    }
}

/// (`crate::host` `behind_copies`) A send to host queue `queue`: the other
/// queue's value it must wait for first (`1`, once per release).
pub(crate) fn queue_barrier(queue: usize, completed: [u64; 2]) -> Option<u64> {
    let (value, targets) = outstanding()?;
    let slot = QUEUE_BARRIER_FOR.get(queue)?;
    if slot.load(Relaxed) == value {
        return None;
    }
    slot.store(value, Relaxed);
    let other = crate::queues::other(queue);
    add(QUEUE_BARRIERS, 1);
    if completed[other] >= targets[other] {
        return None;
    }
    add(QUEUE_HELD, 1);
    (mode() == ONE).then_some(targets[other])
}

/// (`crate::host` relay, as a batch is taken to land) `effects_before`:
/// whether the batch lands something in title memory from a flight ahead of
/// the released value's signal (`signal_in`: whether that signal is in it).
pub(crate) fn landing(effects_before: impl FnOnce(usize, u64) -> bool) {
    let Some((value, _)) = outstanding() else { return };
    let fence = present();
    if fence != 0 && effects_before(fence, value) {
        hazard(Z_LANDING, format_args!("a flight ahead of the released value {value:#x} landed into title memory after the release"));
    }
}

/// (`crate::queue` present) The low-latency frame number the present carries
/// (0: the mode is off).
pub(crate) fn present_number(number: u64) {
    let since = PRESENTS_SINCE.load(Relaxed);
    if since != u64::MAX {
        PRESENTS_SINCE.store(since.saturating_add(1), Relaxed);
    }
    if number == 0 {
        return;
    }
    let last = LAST_NUMBER.swap(number, Relaxed);
    if last != 0 && number <= last {
        // While a frame is released or was within the last two presents.
        if outstanding().is_some() || since < 3 {
            hazard(Z_MARKER, format_args!("a present carries frame number {number} after {last} while a frame is released"));
        } else {
            add(OOO_OTHER, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Lines.
// ---------------------------------------------------------------------------

fn line(c: &[AtomicU64; COUNT], frames: u64, holds: &mut [u32], total: bool) {
    let v: Vec<u64> = c.iter().map(|x| if total { x.load(Relaxed) } else { x.swap(0, Relaxed) }).collect();
    let m = mode();
    let per = |n: u64, d: u64| if d == 0 { 0.0 } else { n as f64 / d as f64 };
    holds.sort_unstable();
    let p90 = holds.get((holds.len() * 9 / 10).min(holds.len().saturating_sub(1))).copied().unwrap_or(0);
    let max = holds.last().copied().unwrap_or(0);
    let what = if m == ONE { "released early" } else { "would be released" };
    let zero = if m == REPORT {
        String::new()
    } else {
        format!(
            "; must be zero: ahead_copy_over_unread={} ahead_landing_after_release={} ahead_marker_out_of_order={} ahead_over_depth={} ahead_fence_moved_outside_landing={}",
            v[Z_COPY], v[Z_LANDING], v[Z_MARKER], v[Z_DEPTH], v[Z_FENCE]
        )
    };
    tracing::info!(
        "frame ahead (DARNER_FRAME_AHEAD={}){}: presents={frames} frame_end_waits={} wait_mean_ms={:.2} {what}={} \
         hold_after_release_mean_ms={:.2} p90_ms={:.2} max_ms={:.2} hold_ms_a_frame={:.2}; looser point (signal in the line): \
         hold_mean_ms={:.2} hold_ms_a_frame={:.2}; release_to_landing_mean_ms={:.2}; release point with the frame before unlanded={} released_card_busy={} \
         unlanded_at_release_mean={:.2} max={} unpresented_at_release_mean={:.2} max={}; copy_barriers={} copy_barriers_holding={} \
         queue_barriers={} queue_barriers_holding={}; title's other present-fence waits={} polls={} of them while a frame is \
         released={}; out_of_order_presents_not_ahead={} gave_up_2s={}{zero}{}",
        name(m),
        if total { " summary at exit" } else { " last 5 s" },
        v[ENDS],
        per(v[WAIT_NS], v[ENDS]) / 1e6,
        v[RELEASES],
        per(v[HOLD_NS], v[RELEASES]) / 1e6,
        f64::from(p90) / 1e3,
        f64::from(max) / 1e3,
        per(v[HOLD_NS], frames) / 1e6,
        per(v[LOOSE_NS], v[LOOSE_N]) / 1e6,
        per(v[LOOSE_NS], frames) / 1e6,
        per(v[SAVED_NS], v[SAVED_N]) / 1e6,
        v[FULL],
        v[CARD_BUSY],
        per(v[UNLANDED_SUM], v[RELEASES]),
        v[UNLANDED_MAX],
        per(v[UNPRESENTED_SUM], v[RELEASES]),
        v[UNPRESENTED_MAX],
        v[COPY_BARRIERS],
        v[COPY_HELD],
        v[QUEUE_BARRIERS],
        v[QUEUE_HELD],
        v[OTHER_WAITS],
        v[OTHER_POLLS],
        v[OTHER_WHILE_AHEAD],
        v[OOO_OTHER],
        v[GAVE_UP],
        if FALLBACK.load(Relaxed) { " (fallen back to the old wait)" } else { "" },
    );
}

fn at_exit() {
    exit_summary();
}

/// The `frame ahead ... summary at exit` line (totals since the start; the
/// p90 and max of the hold are those of the last period). Once a run; also
/// registered with the crate's exit summaries when the switch is on.
pub fn exit_summary() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if !on() || DONE.swap(true, Relaxed) {
        return;
    }
    let mut holds = with(|s| std::mem::take(&mut s.holds));
    line(&TOTAL, crate::queue::presented(), &mut holds, true);
}

#[cfg(test)]
mod tests {
    use super::{reached, ring_waits};

    #[test]
    fn the_frame_end_waits_for_the_previous_value() {
        assert_eq!(ring_waits(7, 6, [60, 50], 70), [60, u64::MAX]);
        assert_eq!(ring_waits(0, 0, [u64::MAX; 2], 1), [u64::MAX; 2]);
        assert_eq!(ring_waits(7, 6, [u64::MAX, 50], 70), [u64::MAX; 2]);
    }

    #[test]
    fn values_compare_on_56_bits() {
        assert!(reached(5, 5));
        assert!(reached(6, 5));
        assert!(!reached(4, 5));
    }
}
