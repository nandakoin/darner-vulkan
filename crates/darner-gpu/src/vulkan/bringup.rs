//! M0 of the bring-up ladder: the real guest reaching the Vulkan host.
//!
//! # Where this stands
//!
//! The ladder (`P2.4` in the to-do list) puts M0 first: `DARNER_BACKEND=vulkan`
//! starts the **actual game**, a Vulkan host is constructed, the guest boots,
//! its calls land on the Vulkan host (most as counted no-ops), fences signal,
//! and the guest's `Present` shows a **cleared colour** in the Vulkan window,
//! with its coverage numbers on screen.
//!
//! That is not what this module does yet, and the reason is worth writing down
//! rather than discovering at the first crash:
//!
//! * [`crate::host::Host`] is **built around `ID3D12Device`** — `create()`
//!   calls `D3D12CreateDevice` and every field below the struct is a D3D12
//!   object. A `Host` cannot exist without a D3D12 device, so a Vulkan host
//!   cannot be "the same `Host` with a different back end" without first
//!   taking the D3D12 types out of it.
//! * 77 call sites do `host::host()` and then D3D12 work directly. They are the
//!   guest's entry points. Claude's §7 says the right shape here is
//!   **duplicate first, abstract later**: a parallel Vulkan host implementing
//!   the same guest-facing entry points, sharing only the backend-agnostic
//!   pieces (`crate::object`, `translate()`). That is the M0 work, and it is
//!   many ticks, not one.
//!
//! So this module is the **seam and the bookkeeping**, which is what M0 needs
//! first and what every later rung reuses:
//!
//! * [`crate::backend::bringup`] — the opt-in that says "boot as far as you
//!   can and count what you cannot".
//! * [`crate::vulkan::coverage`] — the counters and the status line, so a
//!   frame from a bring-up run carries its own coverage numbers and cannot be
//!   mistaken for the game working.
//!
//! # What it says when asked to start
//!
//! It **refuses, naming the gate it is at**. The alternative — returning
//! something that lets the run continue with no device behind it — is the
//! silent-fallback failure the port exists to avoid, and it would make a
//! "Vulkan" run that is really nothing at all. A named refusal that says
//! "M0 is not built yet, here is what it needs" is the honest report of the
//! state we are actually in.

/// Whether the Vulkan host can construct a host the guest can boot against.
///
/// `true` since M0 landed: the guest boots against this backend, its calls are
/// counted and skipped, and its `Present` shows a cleared frame in a Vulkan
/// window (`vulkan::present_boot`, on the guest's Present path). It is not the
/// game rendering — the draws are still no-ops — but it is the rung the ladder
/// puts first, and the coverage line says so.
pub(crate) const READY: bool = true;

/// The reason a bring-up run cannot start yet, in one line, naming the gate
/// and what it needs. Logged as an error by [`crate::host::host`] and shown to
/// the player, so it must read as a state of the work, not a bug.
pub(crate) const NOT_READY: &str = "DARNER_VULKAN_BRINGUP=1: M0 is not built yet. The Vulkan host has a device, \
     memory, command buffers, sync, swapchain, barriers, descriptors, pipelines, a texture upload path and a \
     present chain, but the guest's 77 entry points still call into the D3D12 host directly. M0 needs a \
     parallel Vulkan host beside it (duplicate first, abstract later). The counters that will report M0's \
     coverage are built and tested; the host they report on is not.";

#[cfg(test)]
mod tests {
    use super::*;

    /// While `READY` is false the reason must be present and must name the
    /// gate: a refusal that does not say what is missing is a bug report with
    /// no information in it.
    #[test]
    fn a_host_that_is_not_ready_says_which_gate_it_is_at() {
        if READY {
            return;
        }
        assert!(NOT_READY.contains("M0"), "{NOT_READY}");
        assert!(
            NOT_READY.contains("parallel Vulkan host"),
            "the reason must say what M0 needs: {NOT_READY}"
        );
        assert!(
            NOT_READY.contains("77 entry points"),
            "the reason must say what stands in the way: {NOT_READY}"
        );
    }

    /// The reason must not read as "the port is broken": it is a state of the
    /// work, and the wording is what stops a reader thinking otherwise.
    #[test]
    fn the_reason_is_a_state_of_the_work_not_a_fault() {
        assert!(!NOT_READY.contains("failed"), "{NOT_READY}");
        assert!(!NOT_READY.contains("error"), "{NOT_READY}");
        assert!(NOT_READY.contains("not built yet"), "{NOT_READY}");
    }
}
