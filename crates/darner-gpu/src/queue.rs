//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod ahead;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    held: std::sync::Mutex<Vec<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in; and per
    /// host queue (`crate::queues`) the fence value from which the card has
    /// run what came before the bottom-of-pipe write that met a wait before
    /// it ([`value_met`]; 0: none).
    Run(Vec<crate::list::Detached>, Vec<usize>, [u64; 2]),
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
}

/// The queues that hold something (their addresses). A queue is taken off
/// it and freed with this lock and [`RELEASING`] held ([`release`]): who
/// reads a queue through it holds one of the two.
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// One pass of [`release_held`] at a time. A queue's own submissions keep
/// their order without it: a pass holds the queue's `held` lock from
/// taking a submission off its front until the submission is sent, so a
/// second pass cannot send the one behind it first. What it orders is the
/// pass's last word, [`STANDS_AT_VALUE`]: each pass says whether a queue
/// is left standing at an unmet memory value, and with two passes at once
/// an older pass's "no" could land after a newer pass's "yes", and the
/// watcher ([`watch_values`]) would sleep while a queue stands at the gate.
/// It is held for the whole pass, waits for the card included, and is not
/// narrowed: every wait for the card inside a pass is also under the host's
/// submission lock (a submission sent or waited for, a settle for a value
/// wait), which any caller that could send work needs as well, so a
/// narrower lock would free no one to send. It also keeps a queue from
/// being freed while a pass reads it from its copy of [`WAITING`]
/// ([`release`]).
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Who waits to take [`RELEASING`] ([`RELEASE_WAITED`]'s places).
#[derive(Clone, Copy)]
pub(crate) enum Releaser {
    /// The title's queue calls: a submission, a wait, the release of a
    /// queue.
    Queue = 0,
    /// The title's present.
    Present = 1,
    /// A fence set at once by a signal (`crate::fence`): the title's
    /// signal on the fence, or a queue's that nothing holds back.
    Fence = 2,
    /// The thread that looks at the queues after a landing
    /// (`crate::host`).
    Helper = 3,
    /// The thread that watches the memory value a queue stands at
    /// ([`watch_values`]).
    Watcher = 4,
}

/// Since the last frame-rate line: microseconds spent waiting to take
/// [`RELEASING`], by [`Releaser`].
static RELEASE_WAITED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`RELEASING`], taken for `by`, its wait counted.
fn releasing(by: Releaser) -> std::sync::MutexGuard<'static, ()> {
    let waiting = std::time::Instant::now();
    let one = lock(&RELEASING);
    RELEASE_WAITED[by as usize].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    one
}

/// For the frame-rate line: [`RELEASE_WAITED`] since the last one, and
/// zeroed.
pub(crate) fn release_waited() -> [u64; 5] {
    RELEASE_WAITED.each_ref().map(|w| w.swap(0, Ordering::Relaxed))
}

/// Since the last frame-rate line: microseconds the present op spent
/// running the held lists (`release_held`) before presenting — what of
/// the present's own time is not the swap chain ([`present_copied`]).
static PRESENT_RELEASED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the frame-rate line: [`PRESENT_RELEASED`] since the last one, and
/// zeroed (microseconds: summed, the longest).
pub(crate) fn present_released() -> [u64; 2] {
    PRESENT_RELEASED.each_ref().map(|w| w.swap(0, Ordering::Relaxed))
}

/// Whether a queue stands at a wait for a memory value that is not met
/// ([`release_held`] says so each time it has looked), and the word for the
/// thread that watches such memory ([`watch_values`]).
static STANDS_AT_VALUE: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// How often the memory of a value wait a queue stands at is read.
const VALUE_WATCH: std::time::Duration = std::time::Duration::from_micros(100);

/// The thread that reads the memory value a queue stands at, while one
/// does, and has the queues looked at once it is met.
///
/// A queue's wait for a memory value is the card's on the console: the
/// card goes on when the value is there, whoever stored it. The title
/// stores one such value with its CPU, with no call of ours behind the
/// store: its CPU gate word, by a job that nothing on its CPU waits for.
/// Everything else that
/// looks at the queues is a call of the title's or a landing of ours
/// ([`release_held`]'s callers), and the title need not make one: its
/// render thread, in a synchronous texture read-back, submits and then
/// spins on its fence's memory, the signal of which the queue holds behind
/// the gate's wait. With the store after the last look, no frame followed
/// (five runs, the first frame of the world at a cap of
/// 60).
fn watch_values() {
    crate::host::frame_thread();
    loop {
        {
            let mut stands = lock(&STANDS_AT_VALUE.0);
            while !*stands {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                stands = STANDS_AT_VALUE.1.wait(stands).unwrap_or_else(|e| e.into_inner());
            }
        }
        std::thread::sleep(VALUE_WATCH);
        // Without a wait for a lock a looker holds: it looks itself.
        let met = WAITING.try_lock().is_ok_and(|waiting| {
            waiting.iter().any(|&q| {
                // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
                let held = unsafe { &(*(q as *const Queue)).held };
                held.try_lock().is_ok_and(|held| matches!(held.first(), Some(Held::Value(wait)) if wait.met()))
            })
        });
        if met {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
            if seen <= 4 || seen.is_power_of_two() {
                tracing::debug!(
                    times = seen,
                    "queues: a memory value a queue stood at was stored with no call behind it; the queues are looked at"
                );
            }
            release_held(false, Releaser::Watcher);
        }
    }
}

/// Says whether a queue stands at an unmet wait for a memory value
/// ([`STANDS_AT_VALUE`]), and starts the thread that watches for it.
fn stands_at_value(stands: bool) {
    let mut now = lock(&STANDS_AT_VALUE.0);
    if *now == stands {
        return;
    }
    *now = stands;
    drop(now);
    if stands {
        static WATCHER: std::sync::Once = std::sync::Once::new();
        WATCHER.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("darner-value-wait".into()).spawn(watch_values) {
                tracing::warn!(error = %e, "queues: no thread to watch the memory values they wait for");
            }
        });
        STANDS_AT_VALUE.1.notify_one();
    }
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// RAII COM reference guard (`AddRef` on creation, `IUnknown::Release` via
/// vtable slot 2 on drop) keeping guest `Queue`, `Fence`, and `Resource`
/// objects alive while an operation sits in `darner-queue`.
struct ComHold(usize);

impl ComHold {
    #[inline]
    fn retain(this: This) -> Self {
        if !this.is_null() {
            object::add_ref(this);
        }
        Self(this as usize)
    }

    #[inline]
    fn as_this(&self) -> This {
        self.0 as This
    }
}

impl Drop for ComHold {
    fn drop(&mut self) {
        if self.0 != 0 {
            let this = self.0 as This;
            // SAFETY: every non-null `This` retained via `ComHold::retain` starts
            // with `Object` whose static function table has `IUnknown::Release`
            // at slot 2.
            unsafe {
                let release_fn: extern "system" fn(This) -> u32 =
                    std::mem::transmute(*(*this).table().add(2));
                release_fn(this);
            }
        }
    }
}

/// Owned snapshot of a `Plane` passed to `PresentX` so `darner-queue` can run
/// `Host::present` after the title's stack/ring `Plane` array has been reused.
struct CopiedPlane {
    count: u32,
    has_resources_ptr: bool,
    resource: ComHold,
}

enum QueueOp {
    SubmitCut {
        queue: ComHold,
        head: Option<(Vec<crate::list::Detached>, Vec<usize>)>,
        tail: Option<crate::list::Parts>,
    },
    Signal {
        queue: ComHold,
        fence: ComHold,
        value: u64,
    },
    Wait {
        queue: ComHold,
        fence: ComHold,
        value: u64,
    },
    Present {
        planes: Vec<CopiedPlane>,
    },
}

// SAFETY: `Detached` holds closed, single-owner `HostList` / `draw::State`
// values whose `windows_core::IUnknown` handles wrap free-threaded D3D12 COM
// objects (the same invariant as `list::Idle` and `host::Flight`); `ComHold`
// retains atomic COM reference counts.
unsafe impl Send for QueueOp {}

struct AsyncQueueState {
    /// Each operation with the time its thread queued it (`DARNER_CARD_TIMES`
    /// on; `None` otherwise), so the worker can count how long the title's
    /// operations waited for it to take them.
    ops: std::collections::VecDeque<(u64, bool, Option<std::time::Instant>, QueueOp)>,
    pending_presents: usize,
    next_seq: u64,
    done_seq: u64,
}

/// Since the last frame-rate line: the queue worker's own accounting
/// (`DARNER_CARD_TIMES`): [0] operations taken; [1] microseconds the
/// title's operations waited for the worker to take them; [2] the longest
/// such wait; [3] microseconds the worker spent in the operations it took;
/// [4] the longest such operation; [5] of it, microseconds submitting (a
/// queue's held empty, its lists run at once); [6] microseconds releasing
/// what the queues held; [7] operations that found a queue holding.
/// Which kind of operation the long ones are: [8..12] microseconds in each
/// kind (submits, signals, waits, presents), [12..16] the longest of each.
static WORKER_STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// For the frame-rate line: [`WORKER_STATS`] since the last one, printed
/// when the title's operations went through the worker (`DARNER_CARD_TIMES`
/// set).
pub(crate) fn worker_report(frames: f64) {
    if !crate::cardzones::times() {
        return;
    }
    let s: Vec<f64> = WORKER_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64).collect();
    if s[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the queue worker's time (DARNER_CARD_TIMES), per frame over {frames:.0} frames: the title's {:.1} operations \
         a frame waited {:.3} ms a frame for the worker to take them (each {:.3} ms a frame, {:.3} ms at most); the \
         worker spent {:.3} ms a frame in them ({:.3} ms at most), of it {:.3} submitting and {:.3} releasing what \
         the queues held; {:.1} operations a frame found a queue holding; of the worker's time by the operation's \
         kind a frame: submits {:.3} ms (at most {:.3} ms), signals {:.3} (at most {:.3}), waits {:.3} (at most {:.3}), \
         presents {:.3} (at most {:.3})",
        s[0] / frames,
        s[1] / 1000.0 / frames,
        s[1] / 1000.0 / s[0],
        s[2] / 1000.0,
        s[3] / 1000.0 / frames,
        s[4] / 1000.0,
        s[5] / 1000.0 / frames,
        s[6] / 1000.0 / frames,
        s[7] / frames,
        s[8] / 1000.0 / frames,
        s[12] / 1000.0,
        s[9] / 1000.0 / frames,
        s[13] / 1000.0,
        s[10] / 1000.0 / frames,
        s[14] / 1000.0,
        s[11] / 1000.0 / frames,
        s[15] / 1000.0,
    );
}

static ASYNC_STATE: std::sync::Mutex<AsyncQueueState> = std::sync::Mutex::new(AsyncQueueState {
    ops: std::collections::VecDeque::new(),
    pending_presents: 0,
    next_seq: 0,
    done_seq: 0,
});
static ASYNC_WORK_READY: std::sync::Condvar = std::sync::Condvar::new();
static ASYNC_STATE_CHANGED: std::sync::Condvar = std::sync::Condvar::new();
/// Count of `SubmitCut` + `Present` operations currently queued or executing on
/// `darner-queue` so `host::retire` never drops resources inline before an
/// enqueued submission has incremented `STARTED`.
static ASYNC_PENDING_WORK: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static ON_ASYNC_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub(crate) fn has_pending_async_work() -> bool {
    ASYNC_PENDING_WORK.load(Ordering::Acquire) > 0
}

#[inline]
fn use_async_submit() -> bool {
    crate::host::opt_async_submit()
        && crate::host::late()
        && crate::host::host().is_some()
        && !ON_ASYNC_WORKER.get()
}

fn ensure_async_worker() {
    static WORKER: std::sync::Once = std::sync::Once::new();
    WORKER.call_once(|| {
        if let Err(e) = std::thread::Builder::new()
            .name("darner-queue".into())
            .spawn(async_queue_worker)
        {
            tracing::error!(error = %e, "queues: failed to spawn darner-queue worker");
        }
    });
}

fn enqueue_async_op(op: QueueOp, is_present: bool, tracks_work: bool) {
    ensure_async_worker();
    if tracks_work {
        ASYNC_PENDING_WORK.fetch_add(1, Ordering::AcqRel);
    }
    let mut st = lock(&ASYNC_STATE);
    if is_present {
        while st.pending_presents >= 1 {
            st = ASYNC_STATE_CHANGED.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.pending_presents += 1;
    }
    st.next_seq += 1;
    let seq = st.next_seq;
    let enqueued = crate::cardzones::times().then(std::time::Instant::now);
    st.ops.push_back((seq, tracks_work, enqueued, op));
    drop(st);
    ASYNC_WORK_READY.notify_one();
}

fn wait_no_pending_present() {
    let mut st = lock(&ASYNC_STATE);
    while st.pending_presents > 0 {
        st = ASYNC_STATE_CHANGED.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

/// Drains all operations queued on `darner-queue` up to this point when called
/// from any thread other than `darner-queue` itself (`settle_now`, `queue::release`).
pub(crate) fn flush_async_if_external() {
    if ON_ASYNC_WORKER.get() {
        return;
    }
    let mut st = lock(&ASYNC_STATE);
    let target = st.next_seq;
    while st.done_seq < target {
        st = ASYNC_STATE_CHANGED.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

fn async_queue_worker() {
    ON_ASYNC_WORKER.set(true);
    crate::host::frame_thread();
    loop {
        let (seq, tracks_work, enqueued, op) = {
            let mut st = lock(&ASYNC_STATE);
            loop {
                if let Some(item) = st.ops.pop_front() {
                    break item;
                }
                let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                st = ASYNC_WORK_READY.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some(enqueued) = enqueued {
            let waited = enqueued.elapsed().as_micros() as u64;
            WORKER_STATS[0].fetch_add(1, Ordering::Relaxed);
            WORKER_STATS[1].fetch_add(waited, Ordering::Relaxed);
            WORKER_STATS[2].fetch_max(waited, Ordering::Relaxed);
        }
        let began = crate::cardzones::times().then(std::time::Instant::now);
        // The kind of this operation, for the per-kind op-time split
        // (`WORKER_STATS` [8..16]): which kind the long ones are.
        let kind = match &op {
            QueueOp::SubmitCut { .. } => 0,
            QueueOp::Signal { .. } => 1,
            QueueOp::Wait { .. } => 2,
            QueueOp::Present { .. } => 3,
        };
        let mut is_present = false;
        match op {
            QueueOp::SubmitCut { queue, head, tail } => {
                submit_cut_detached(queue.as_this(), head, tail);
            }
            QueueOp::Signal { queue, fence, value } => {
                signal_inner(queue.as_this(), fence.as_this(), value);
            }
            QueueOp::Wait { queue, fence, value } => {
                wait_inner(queue.as_this(), fence.as_this(), value);
            }
            QueueOp::Present { planes } => {
                is_present = true;
                present_copied(&planes);
            }
        }
        if tracks_work {
            ASYNC_PENDING_WORK.fetch_sub(1, Ordering::AcqRel);
        }
        let mut st = lock(&ASYNC_STATE);
        if is_present {
            st.pending_presents = st.pending_presents.saturating_sub(1);
        }
        st.done_seq = seq;
        drop(st);
        ASYNC_STATE_CHANGED.notify_all();
        if let Some(began) = began {
            let took = began.elapsed().as_micros() as u64;
            WORKER_STATS[3].fetch_add(took, Ordering::Relaxed);
            WORKER_STATS[4].fetch_max(took, Ordering::Relaxed);
            WORKER_STATS[8 + kind].fetch_add(took, Ordering::Relaxed);
            WORKER_STATS[12 + kind].fetch_max(took, Ordering::Relaxed);
        }
    }
}

fn submit_cut_detached(
    this: This,
    head: Option<(Vec<crate::list::Detached>, Vec<usize>)>,
    tail: Option<crate::list::Parts>,
) {
    let Some(host) = crate::host::host() else {
        if let Some((taken, order)) = head {
            crate::list::recycle(taken, &order);
        }
        if let Some(parts) = tail {
            for (_, taken, order) in parts {
                crate::list::recycle(taken, &order);
            }
        }
        return;
    };
    let times = crate::cardzones::times();
    let held_empty = lock(&queue(this).held).is_empty();
    let mut queued_any = false;
    if held_empty {
        if let Some((taken, order)) = head {
            let began = times.then(std::time::Instant::now);
            host.execute_late(taken, order, crate::queues::for_kind(queue(this).kind), [0; 2]);
            if let Some(began) = began {
                WORKER_STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    } else if let Some((taken, order)) = head {
        lock(&queue(this).held).push(Held::Run(taken, order, [0; 2]));
        queued_any = true;
        if times {
            WORKER_STATS[7].fetch_add(1, Ordering::Relaxed);
        }
    }
    if let Some(parts) = tail {
        let mut held = lock(&queue(this).held);
        for (waits, taken, order) in parts {
            held.extend(waits.into_iter().map(Held::Value));
            held.push(Held::Run(taken, order, [0; 2]));
        }
        queued_any = true;
    }
    if queued_any {
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    let began = times.then(std::time::Instant::now);
    release_held(false, Releaser::Queue);
    if let Some(began) = began {
        WORKER_STATS[6].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

// Queues wait for fences, and a list is cut into host lists at its waits
// for memory values (`crate::list::cut`): a queue runs a submission part by
// part ([`submit_cut`]), standing at each wait until the value is in
// memory, with everything recorded before the wait run and its
// bottom-of-pipe writes done, as on the console.
//
// Holding a submission whole made the title's queues wait for each other:
// a graphics submission was held for a value a compute list writes, and
// that compute list for a value an earlier list of the same graphics
// submission writes. Nothing moved until the present forced it, and the
// title reached its present only after waiting about 2.5 s, every frame
// (four runs: 2.4-2.9 s from the last submission to the present call,
// 13-32 ms before waits were honoured; the frame's main graphics
// submissions, 88 lists, ran forced, the compute lists before them).
// Held list by list a wait still held its whole list: the title's lists
// are chains of jobs, each behind a wait for a value another queue's list
// writes in the middle of its own chain (one frame: a compute
// list of 433 commands with 13 waits; graphics lists of the form "341
// dispatches, wait, draws"), so two lists each waited for a write behind
// the other's wait and only the present moved them, in the wrong order.
//
// A present runs what queues still hold: a wait is not kept across frames.

/// A submission to a queue whose lists are cut at their waits.
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let held = lock(&queue(this).held);
    let first = if held.is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    let late = first > 0 && crate::host::late();
    // A concurrent signal or wait on this title queue goes after every
    // group of the immediate submission.
    let sent = late && crate::host::sendprep::execute(host, &lists[..first], crate::queues::for_kind(queue(this).kind));
    drop(held);
    if late && !sent {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order, crate::queues::for_kind(queue(this).kind), [0; 2]);
    } else if first > 0 && !late {
        let now: Vec<_> = lists[..first]
            .iter()
            .flat_map(|&l| crate::list::host_lists_of(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (one run: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    // An upscaler dispatch among them is the one the next present's frame
    // generation goes by, whether its list runs now or is held at a wait:
    // the present runs what the queues still hold before it shows anything.
    crate::dlssfg::submitted(lists);
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::debug!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "queues: a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order, [0; 2]));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false, Releaser::Queue);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one. `by` says who calls, for the count of waits to take
/// [`RELEASING`].
pub(crate) fn release_held(all: bool, by: Releaser) {
    if lock(&WAITING).is_empty() {
        return;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Release);
    let _one = releasing(by);
    // Whether a queue is left standing at a memory value: the last pass
    // over the queues says (it moves nothing).
    let mut at_value;
    loop {
        at_value = false;
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one is freed and taken off the list
            // only with `RELEASING` held, which this pass holds
            // ([`release`]).
            let held = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(held);
            loop {
                let met = match held.first() {
                    None => break,
                    Some(&Held::Wait(fence, value))
                        if !all && crate::fence::value(fence as This) < value =>
                    {
                        break;
                    }
                    Some(Held::Value(wait)) => match value_met(wait) {
                        None if !all => {
                            at_value = true;
                            break;
                        }
                        met => met,
                    },
                    Some(_) => None,
                };
                match held.remove(0) {
                    Held::Wait(..) => {}
                    Held::Value(wait) => {
                        // The part behind the wait goes behind the write
                        // that meets it, on whichever host queue.
                        if let Some(after) = met
                            && let Some(Held::Run(_, _, behind)) = held.iter_mut().find(|h| matches!(h, Held::Run(..)))
                        {
                            for (b, a) in behind.iter_mut().zip(after) {
                                *b = (*b).max(a);
                            }
                        }
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && met.is_none() {
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "queues: a wait for a memory value was not met at a present; the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order, after) => {
                        // Diagnostics: the fed heap's check names the
                        // lists a released part (`crate::heapfeed::Released`).
                        #[cfg(feature = "diagnostics")]
                        let _released = crate::heapfeed::Released::part();
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            // SAFETY: a live queue, as above.
                            let kind = unsafe { (*(q as *const Queue)).kind };
                            host.execute_late(lists, order, crate::queues::for_kind(kind), after);
                        } else {
                            let _ = after;
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "queues: a queue still held a submission at a present; its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        if !crate::host::late_signal(fence, value) {
                            if ahead::on() {
                                ahead::fence_set(fence, value);
                            }
                            crate::fence::set(fence as This, value);
                            if ahead::on() {
                                ahead::relay_landed();
                            }
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            break;
        }
    }
    stands_at_value(at_value);
}

/// What each waiting queue holds, for the stall report (`crate::stall`):
/// its kind, what it stands at with the value there now, and what is
/// behind that. A title thread that waits for a fence a queue holds a
/// signal of, before the present that would run the queue on, waits for
/// good (the title's synchronous texture read-back does, in three runs).
/// Looks without waiting: a lock found held is said.
pub(crate) fn held_report() -> Vec<String> {
    let Ok(waiting) = WAITING.try_lock() else {
        return vec!["queues: the list of waiting queues is locked".into()];
    };
    let mut lines = Vec::new();
    for &q in waiting.iter() {
        // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
        let queue = unsafe { &*(q as *const Queue) };
        let Ok(held) = queue.held.try_lock() else {
            lines.push(format!("queue {q:#x} kind {}: what it holds is locked", queue.kind));
            continue;
        };
        let stands = match held.first() {
            None => "nothing".to_string(),
            Some(&Held::Wait(fence, value)) => {
                format!("a wait for the fence {fence:#x} to reach {value} (now {})", crate::fence::value(fence as This))
            }
            Some(Held::Value(wait)) => format!("{wait:?} (in memory now: {:?})", wait.now()),
            Some(Held::Run(_, order, _)) => format!("a submission of {} lists", order.len()),
            Some(&Held::Signal(fence, value)) => format!("a signal of the fence {fence:#x} to {value}"),
        };
        let count = |f: fn(&Held) -> bool| held.iter().filter(|h| f(h)).count();
        let signals: Vec<String> = held
            .iter()
            .filter_map(|h| match h {
                &Held::Signal(fence, value) => {
                    Some(format!("{fence:#x} to {value} (now {})", crate::fence::value(fence as This)))
                }
                _ => None,
            })
            .take(4)
            .collect();
        lines.push(format!(
            "queue {q:#x} kind {} stands at {stands}; behind it {} fence waits, {} value waits, {} submissions, {} signals {signals:?}",
            queue.kind,
            count(|h| matches!(h, Held::Wait(..))),
            count(|h| matches!(h, Held::Value(_))),
            count(|h| matches!(h, Held::Run(..))),
            count(|h| matches!(h, Held::Signal(..))),
        ));
    }
    lines
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run. If it may, per host queue the
/// fence value from which the card has run what came before the
/// bottom-of-pipe write that meets it (0: none), which the part behind the
/// wait goes behind.
fn value_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    if wait.met() {
        return Some([0; 2]);
    }
    if crate::host::late() { crate::host::late_met(wait) } else { None }
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "queues: command queue made");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        held: Default::default(),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "queues: console command queue made");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
/// The title's release of a queue reference. The last one frees the queue,
/// which may still be in [`WAITING`]; whoever reads a queue through that
/// list holds [`RELEASING`] (a pass of [`release_held`], from its copy of
/// the list to its end) or the list's own lock (the memory value watcher,
/// the stall report). So the last release takes both, in a pass's order,
/// takes the queue off the list and frees it before either is let go: no
/// one finds it there freed. A release that leaves a reference takes
/// neither.
extern "system" fn release(this: This) -> u32 {
    object::release_boxed_held::<Queue, _>(this, || {
        flush_async_if_external();
        let one = releasing(Releaser::Queue);
        let mut waiting = lock(&WAITING);
        waiting.retain(|&q| q != this as usize);
        (one, waiting)
    })
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _timed = crate::framewaits::call(crate::framewaits::Call::Execute);
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        darner_tracy::title_thread_name("title: submits");
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Queue);
        #[cfg(feature = "diagnostics")]
        crate::passes::submitted(
            this as usize,
            if this.is_null() { u32::MAX } else { queue(this).kind },
            lists.iter().flat_map(|&l| crate::list::host_parts(l)),
        );
        if !this.is_null() {
            if use_async_submit() {
                if crate::dlssfg::asked_at_start() > 0 {
                    wait_no_pending_present();
                }
                let first_cut = lists
                    .iter()
                    .position(|&l| crate::list::cut_list(l))
                    .unwrap_or(lists.len());
                let head = (first_cut > 0).then(|| crate::list::detach(&lists[..first_cut]));
                crate::dlssfg::submitted(lists);
                let tail = (first_cut < lists.len()).then(|| crate::list::detach_parts(&lists[first_cut..]));
                enqueue_async_op(
                    QueueOp::SubmitCut {
                        queue: ComHold::retain(this),
                        head,
                        tail,
                    },
                    false,
                    true,
                );
                return;
            }
            submit_cut(this, lists);
            return;
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order, [0; 2])
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .flat_map(|&l| crate::list::host_lists_of(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false, Releaser::Queue);
        return;
    }
    let _ = this;
    #[cfg(feature = "vulkan")]
    {
        crate::vulkan::coverage::did("ExecuteCommandLists");
        // Claude 1150 Q1 (option (b)): replay runs at Present for bring-up,
        // *into the acquired swapchain image*, so nothing is recorded here.
        // But the order matters even when the replay does not: two lists
        // per frame interleave their state (a state call in list B is not
        // a reset of list A's — it is a later call that overrides it), and
        // replaying them in `HashMap` order would silently swap the
        // override. So the submitted list pointers go onto a per-frame
        // vector, in submission order, and the Present drain takes the
        // streams in that order (`take_streams_in_order`). When a draw
        // starts reading guest memory (buffer uploads through the heap),
        // this moves to option (a) — replay at execute, where guest
        // memory is still what the title wrote it as.
        crate::vulkan::guest_cmds::submitted_lists(&crate::list::pointers_of(
            unsafe { std::slice::from_raw_parts(lists, count as usize) },
        ));
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "queues: command lists submitted with no host device to run them");
    }
}

/// A present's plane as the title fills it (`frame_submit_thread_main`,
/// 72 bytes each): frame token, the plane's resources, then the part of
/// each that is shown and where on the screen (the title gives the whole
/// of one resource over the whole screen, `crate::planes`) and its colour
/// space.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _source: *const u8,
    _placement: *const u8,
    colour_space: u32,
    _rest: [u32; 7],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 72);

/// The order the planes of a present are shown in, the scene first. With
/// HDR output (`crate::hdr`) the title gives its interface first (SDR,
/// colour space 0) and its HDR10 scene second: the two change places. The
/// scene's colour space goes to the swap chain's (`crate::hdr`).
fn plane_order(planes: u32, parameters: *const Plane) -> Vec<usize> {
    let mut order: Vec<usize> = (0..planes as usize).collect();
    if parameters.is_null() || planes == 0 {
        return order;
    }
    // SAFETY: the title passes `planes` plane descriptions.
    let space = |i: usize| unsafe { (*parameters.add(i)).colour_space };
    if planes >= 2 && crate::hdr::display_info().is_some() && space(0) == 0 && space(1) == crate::hdr::HDR10 {
        order.swap(0, 1);
    }
    crate::hdr::set_plane_color_space(Some(space(order[0])));
    order
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
fn signal_inner(this: This, fence: This, value: u64) -> HRESULT {
    // A queue that waits signals after what it holds.
    if hold(this, || Held::Signal(fence as usize, value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    // `DARNER_FRAME_AHEAD`: nothing in the air, the fence is set at once.
    if ahead::on() {
        ahead::fence_set(fence as usize, value);
    }
    let result = crate::fence::signal(fence, value);
    if ahead::on() {
        ahead::relay_landed();
    }
    result
}

extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(feature = "vulkan")]
    crate::vulkan::coverage::did("QueueSignal");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Signal);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Signal);
    crate::framewaits::signalled(fence as usize, value);
    if use_async_submit() {
        enqueue_async_op(
            QueueOp::Signal {
                queue: ComHold::retain(this),
                fence: ComHold::retain(fence),
                value,
            },
            false,
            false,
        );
        return S_OK;
    }
    signal_inner(this, fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
fn wait_inner(this: This, fence: This, value: u64) {
    if !this.is_null() {
        let now = crate::fence::value(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::debug!(kind = queue(this).kind, now, value, "queues: a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind {
                held.push(Held::Wait(fence as usize, value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::debug!(
                    kind = queue(this).kind,
                    now,
                    value,
                    "queues: a queue waits for a fence not reached yet"
                );
            }
        }
        if behind {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false, Releaser::Queue);
        }
    }
}

extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Wait);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Wait);
    if !this.is_null() && use_async_submit() {
        enqueue_async_op(
            QueueOp::Wait {
                queue: ComHold::retain(this),
                fence: ComHold::retain(fence),
                value,
            },
            false,
            false,
        );
        return S_OK;
    }
    wait_inner(this, fence, value);
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// The qword at this address of a mapped host buffer the list keeps,
    /// as the list's work left it (a host structure's compacted size).
    Mapped(usize),
    /// The answer of a title query at this address (`crate::query`), as
    /// the lists that counted it left it.
    Answer(usize),
    /// Into the layer's own memory, not the title's (`crate::query`'s
    /// answers): this value.
    Own(u64),
    /// Into the layer's own memory: the qword there plus the one at this
    /// address of a mapped host buffer the list keeps (a host query's
    /// count).
    Add(usize),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        // The layer's own words: an aligned qword held while the list that
        // writes it is.
        let own = || {
            // SAFETY: as above.
            unsafe { &*at.cast::<std::sync::atomic::AtomicU64>() }
        };
        match self {
            Written::Own(v) => {
                own().store(v, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            Written::Add(from) => {
                // SAFETY: a qword of a mapping the list keeps.
                let n = unsafe { std::ptr::read_volatile(from as *const u64) };
                own().fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            _ => {}
        }
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
            // SAFETY: a mapped buffer the list keeps until its reset.
            Written::Mapped(from) => unsafe { std::ptr::read_volatile(from as *const u64) },
            Written::Answer(from) => crate::query::landed(from),
            Written::Own(_) | Written::Add(_) => return,
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        // Into a live piece's system copy: the piece does not see it
        // (counted).
        #[cfg(feature = "diagnostics")]
        crate::pieces::ours(at as usize, bytes, crate::pieces::Ours::BottomOfPipe);
        // Into the heap fed in the card's memory: likewise.
        crate::heapfeed::layer_wrote(at as usize, bytes);
    }
}

fn system_timestamp() -> u64 {
    let mut count = 0;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
    count as u64
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// What runs after each present, on the presenting thread, once the host's
/// Present has returned (`darner-hle` gameinput: the time from a change of
/// pad state to the presents after it).
static ON_PRESENT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs after each present.
pub fn on_present(hook: fn()) {
    let _ = ON_PRESENT.set(hook);
}

/// Frames presented so far ([`FRAMES`]).
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

fn copy_planes(planes: u32, plane_parameters: *const Plane) -> Vec<CopiedPlane> {
    if planes == 0 || plane_parameters.is_null() {
        return Vec::new();
    }
    let order = plane_order(planes, plane_parameters);
    order
        .into_iter()
        .map(|i| {
            // SAFETY: `order` contains indices in `0..planes` and `plane_parameters` is valid for `planes`.
            let plane = unsafe { &*plane_parameters.add(i) };
            let has_resources_ptr = !plane.resources.is_null();
            let first = if plane.count > 0 && has_resources_ptr {
                // SAFETY: the plane lists `count` resources.
                unsafe { *plane.resources }
            } else {
                std::ptr::null()
            };
            CopiedPlane {
                count: plane.count,
                has_resources_ptr,
                resource: ComHold::retain(first),
            }
        })
        .collect()
}

fn present_copied(all: &[CopiedPlane]) {
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Present);
    #[cfg(feature = "diagnostics")]
    crate::copystat::present_begins();
    #[cfg(feature = "diagnostics")]
    crate::passrec::present_begins();
    let released = std::time::Instant::now();
    if crate::host::late() {
        release_held(false, Releaser::Present);
    }
    release_held(true, Releaser::Present);
    if crate::cardzones::times() {
        let took = released.elapsed().as_micros() as u64;
        PRESENT_RELEASED[0].fetch_add(took, Ordering::Relaxed);
        PRESENT_RELEASED[1].fetch_max(took, Ordering::Relaxed);
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        tracing::debug!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "present: draws and dispatches since the last line, and those run on the host"
        );
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::debug!(hits, misses, "shaders: from the cache and translated so far");
        }
    }
    crate::capture::frame_drew(frame, crate::draw::drawn());
    #[cfg(feature = "diagnostics")]
    if crate::capture::listed(frame) {
        crate::capture::dump_targets(frame);
    }
    // The Vulkan backend's present, taken before the D3D12 one because there is
    // no D3D12 host under it. It shows a clear (M0: the guest's Present reaching
    // a Vulkan window), not the title's picture -- the draws are counted no-ops.
    #[cfg(feature = "vulkan")]
    if matches!(crate::backend::active(), Ok(crate::backend::Backend::Vulkan))
        && crate::backend::bringup()
    {
        crate::vulkan::coverage::did("Present");
        let shown = crate::vulkan::present_boot::show();
        #[cfg(feature = "diagnostics")]
        blinks(frame, std::ptr::null_mut(), shown);
        let _ = shown;
        // The D3D12 present path below is skipped entirely: there is no host.
        #[cfg(feature = "diagnostics")]
        crate::passrec::presented(frame);
        if let Some(hook) = ON_PRESENT.get() {
            hook();
        }
        return;
    }
    if let Some(plane) = all.first()
        && plane.count > 0
        && plane.has_resources_ptr
        && let resource = plane.resource.as_this()
        && !resource.is_null()
        && let Some((texture, _)) = crate::resource::host_side(resource)
        && let Some(host) = crate::host::host()
    {
        #[cfg(feature = "diagnostics")]
        if crate::capture::listed(frame) {
            tracing::debug!(frame, resource = ?resource, layouts = ?texture.layouts(), "present: a captured frame's picture");
        }
        let over: Vec<_> = all[1..]
            .iter()
            .filter(|plane| plane.count > 0 && plane.has_resources_ptr)
            .filter_map(|plane| {
                let res = plane.resource.as_this();
                (!res.is_null()).then(|| crate::resource::host_copy(res)).flatten()
            })
            .collect();
        let reflex = crate::reflex::present_begin();
        // `DARNER_FRAME_AHEAD`: the numbers must still rise present by present.
        if ahead::on() {
            ahead::present_number(reflex);
        }
        let shown = host.present(&texture, &over, frame);
        crate::reflex::present_end(reflex);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    }
    #[cfg(feature = "diagnostics")]
    crate::passrec::presented(frame);
    if let Some(hook) = ON_PRESENT.get() {
        hook();
    }
    darner_tracy::frame_mark();
}

/// Shows the planes' first resources in our window, the later planes laid
/// over the first (`crate::planes`).
extern "system" fn present(
    _: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    darner_tracy::title_thread_name("title: presents");
    let _timed = crate::framewaits::call(crate::framewaits::Call::Present);
    let copied = copy_planes(planes, plane_parameters);
    if use_async_submit() {
        enqueue_async_op(QueueOp::Present { planes: copied }, true, true);
        return S_OK;
    }
    present_copied(&copied);
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(feature = "diagnostics")]
fn blinks(frame: u64, resource: This, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::debug!(
            frame,
            resource = ?resource,
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "present: a black frame after a frame that was not"
        );
        for d in draws {
            tracing::trace!("present: black frame {frame}, draw: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::debug!(frame, levels = ?crate::capture::recent_levels(), "present: levels six frames after the black frame");
    }
    *last = (black, drawn, last.2);
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 14] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    // 29 (0xe8) `CopyPageMappingsBatchX`: the title's streaming pager calls
    // it, and it does not run (`crate::pager`); a call is said by the
    // slot's report.
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// The table has the newer queues' length, 38 methods (to 0x128): a call of
/// one we do not have is answered and said, not a jump past the table.
const fn queue_table(newer: bool) -> [*const (); 38] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 38>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<38> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<38> = Table(queue_table(true));
