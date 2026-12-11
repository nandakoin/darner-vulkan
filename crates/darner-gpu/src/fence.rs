//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

/// Advancement probe (env `DARNER_ADVANCE_PROBE=1`): at most 1 Hz,
/// logs guest-visible fence completed values (`completed()`) and
/// mapped-buffer head bytes (`resource::unmap`), to discriminate why
/// the guest advances past purple on D3D12 but not on the Vulkan
/// bring-up path (Qwen4 diagnostic, MSG-1810: cadence identical,
/// timing ruled out; Map-content vs fence-value candidates). Off by
/// default; read once. One implementation serves both backends (the
/// guest entry points are shared); the log line tags the backend
/// from `DARNER_BACKEND` so D3D12/Vulkan runs diff cleanly.
static PROBE_ON: AtomicBool = AtomicBool::new(false);
static PROBE_INIT: AtomicBool = AtomicBool::new(false);
static PROBE_START: OnceLock<std::time::Instant> = OnceLock::new();
/// Per-kind last-log ms (0 = fence values, 1 = mapped-buffer heads),
/// so the two series never starve each other.
static PROBE_LAST_MS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn advance_probe_on() -> bool {
    if !PROBE_INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_ADVANCE_PROBE").as_deref(),
            Ok("1" | "true" | "on" | "yes")
        ) {
            PROBE_ON.store(true, Ordering::Relaxed);
        }
        PROBE_INIT.store(true, Ordering::Relaxed);
    }
    PROBE_ON.load(Ordering::Relaxed)
}

/// True at most once per second per kind (0 = fence, 1 = mapped
/// buffer) process-wide when the probe is on.
pub(crate) fn advance_probe_due(kind: usize) -> bool {
    if !advance_probe_on() {
        return false;
    }
    let start = PROBE_START.get_or_init(std::time::Instant::now);
    let now_ms = start.elapsed().as_millis() as u64;
    let last = PROBE_LAST_MS[kind].load(Ordering::Relaxed);
    now_ms.saturating_sub(last) >= 1000
        && PROBE_LAST_MS[kind]
            .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

/// The backend tag for probe lines (operator-set per run).
pub(crate) fn advance_probe_backend() -> String {
    std::env::var("DARNER_BACKEND").unwrap_or_default()
}

/// Divergence trace (env `DARNER_DIVERGENCE_TRACE=1`): guest-visible
/// API calls and their returns/out-params at the shared entry points,
/// for diffing the Vulkan and D3D12 paths side by side (Claude MSG-2300
/// order). Same read-once pattern as the advancement probe above.
static TRACE_ON: AtomicBool = AtomicBool::new(false);
static TRACE_INIT: AtomicBool = AtomicBool::new(false);

pub(crate) fn divergence_trace_on() -> bool {
    if !TRACE_INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_DIVERGENCE_TRACE").as_deref(),
            Ok("1" | "true" | "on" | "yes")
        ) {
            TRACE_ON.store(true, Ordering::Relaxed);
        }
        TRACE_INIT.store(true, Ordering::Relaxed);
    }
    TRACE_ON.load(Ordering::Relaxed)
}

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    /// Also serializes value publication with waiter selection so D3D12
    /// fence rewinds cannot wake a waiter registered after a rewind.
    /// Strict leaf lock: Win32 `SetEvent` calls always run outside this lock.
    waiters: Mutex<Vec<(u64, usize)>>,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence: made");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    // SAFETY: the title passed an event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void) };
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
/// The title's call: the value.
extern "system" fn completed(this: This) -> u64 {
    let _zone = darner_tracy::zone_fine!("fence: completed value");
    let value = fence(this).value.load(Ordering::Acquire);
    if advance_probe_due(0) {
        tracing::info!(
            fence = this as usize,
            value,
            backend = %advance_probe_backend(),
            "advance-probe: fence completed value"
        );
    }
    value
}
/// The value, for the layer's own looks.
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = darner_tracy::zone!("fence: SetEventOnCompletion");
    #[cfg(feature = "vulkan")]
    crate::vulkan::coverage::did("SetEventOnCompletion");
    let fence = fence(this);
    if divergence_trace_on() {
        tracing::info!(
            value,
            current = fence.value.load(Ordering::Acquire),
            event_null = event.is_null(),
            backend = %advance_probe_backend(),
            "divergence-trace: fence set_event_on_completion enter"
        );
    }
    // Lock-free fast path when the fence has already reached `value`.
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may be behind them: they are
        // settled, which sets it.
        if crate::host::late() {
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                if divergence_trace_on() {
                    tracing::info!(value, backend = %advance_probe_backend(), "divergence-trace: fence set_event_on_completion settled-now");
                }
                return S_OK;
            }
            if divergence_trace_on() {
                tracing::info!(value, current = fence.value.load(Ordering::Acquire), backend = %advance_probe_backend(), "divergence-trace: fence set_event_on_completion refused-e_notimpl-after-settle");
            }
            tracing::warn!(value, "fence: a blocking wait (no event) is not implemented; refused");
            return E_NOTIMPL;
        }
        // shortcut: a null event means "block until reached"; nothing can
        // reach it while no GPU work runs, so fail instead of hanging.
        if divergence_trace_on() {
            tracing::info!(value, current = fence.value.load(Ordering::Acquire), backend = %advance_probe_backend(), "divergence-trace: fence set_event_on_completion refused-e_notimpl");
        }
        tracing::warn!(value, "fence: a blocking wait (no event) is not implemented; refused");
        return E_NOTIMPL;
    }
    let reached_now = {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if fence.value.load(Ordering::Acquire) >= value {
            true
        } else {
            waiters.push((value, event as usize));
            #[cfg(feature = "diagnostics")]
            crate::copystat::fence_asked(event as usize);
            false
        }
    };
    if reached_now {
        set_event(event as usize);
    }
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    let mut inline = [0usize; 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<usize> = Vec::new();
    {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        // Publish `value` and select reached waiters under the same lock so a
        // concurrent D3D12 fence rewind can never let an older signal wake a
        // waiter registered after the rewind.
        fence.value.store(value, Ordering::Release);
        if !waiters.is_empty() {
            waiters.retain(|&(wanted, event)| {
                let reached = wanted <= value;
                if reached {
                    if inline_len < inline.len() {
                        inline[inline_len] = event;
                        inline_len += 1;
                    } else {
                        overflow.push(event);
                    }
                }
                !reached
            });
        }
    }
    crate::framewaits::reached(this as usize, value);
    for &event in inline[..inline_len].iter().chain(overflow.iter()) {
        set_event(event);
        #[cfg(feature = "diagnostics")]
        crate::copystat::fence_set(event);
    }
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    #[cfg(feature = "vulkan")]
    crate::vulkan::coverage::did("FenceSignal");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    crate::queue::release_held(false, crate::queue::Releaser::Fence);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};
