//! How much GPU memory the Vulkan host has allocated, and the budget it must
//! stay inside during bring-up.
//!
//! # Why this exists
//!
//! Milestone M0 boots the real guest against a Vulkan host whose calls are
//! mostly counted no-ops. The claim that makes M0 testable **while the local
//! model holds 15 GB of the card** is that a bring-up run allocates almost
//! nothing: no title textures, no render targets, just the device, the
//! swapchain and its images.
//!
//! A claim like that is worth nothing as an assertion. So it is made
//! **self-verifying** here:
//!
//! * every `vkAllocateMemory` goes through one place, which adds the size to a
//!   running total;
//! * the total is compared against a budget that is small on purpose;
//! * an allocation that would cross the budget is **refused loudly**, naming
//!   the request and the total — so the run cannot quietly become the
//!   full-VRAM title and make the claim look true when it is not;
//! * the total is reported, so `nvidia-smi` before and after can be compared
//!   with a number the process itself computed.
//!
//! # The budget is not a limit on the product
//!
//! It is a limit on **this mode**. The title needs gigabytes; bring-up is
//! supposed to need megabytes. A budget of a few hundred MiB that the guest
//! never approaches is evidence the no-op host is doing what it says. If the
//! guest *does* approach it, that is the interesting result and the refusal is
//! how it gets reported rather than crashing the card out from under the model.
//!
//! Off by default. `DARNER_VULKAN_BRINGUP=1` turns it on with
//! [`DEFAULT_BRINGUP_BUDGET`]; `DARNER_VULKAN_VRAM_BUDGET_MIB=<n>` overrides the
//! number for an experiment.

use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use ash::vk::Handle;

/// The budget a bring-up run gets, in MiB.
///
/// Chosen from evidence, not taste: three frames of an uploaded texture were
/// presented on a live window at **931 MiB free** on this machine, so a Vulkan
/// device, a swapchain and its images fit under that. 256 MiB leaves the
/// bring-up host a real margin over what the primitives have been shown to
/// need while staying far below what the model leaves free.
pub(crate) const DEFAULT_BRINGUP_BUDGET: u64 = 256 * 1024 * 1024;

/// Bytes allocated so far, and the ceiling (0 = no ceiling).
static ALLOCATED: AtomicU64 = AtomicU64::new(0);
static BUDGET: AtomicU64 = AtomicU64::new(0);
/// The largest single allocation seen, for the log: a bring-up run that asks
/// for one huge block is a different finding from one that asks for many small
/// ones.
static LARGEST: AtomicU64 = AtomicU64::new(0);
/// How many allocations were refused.
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Each live allocation's size, by handle, so [`release`] can be told how much
/// to give back by the caller that only has the `vk::DeviceMemory`.
///
/// A handle is a `u64` and is never reused while it is live, so this cannot
/// confuse two allocations. Entries are removed when freed; the map only grows
/// while memory is outstanding.
static SIZES: std::sync::Mutex<Option<std::collections::HashMap<u64, u64>>> =
    std::sync::Mutex::new(None);

fn sizes() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<u64, u64>>> {
    SIZES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets the budget. Called once, from the bring-up host, when it starts.
///
/// A budget of 0 means "no ceiling" and is the default, so a normal D3D12 run
/// and the ordinary Vulkan tests are unaffected.
pub(crate) fn set_budget(bytes: u64) {
    BUDGET.store(bytes, Ordering::Relaxed);
}

/// Reads `DARNER_VULKAN_VRAM_BUDGET_MIB`, falling back to
/// [`DEFAULT_BRINGUP_BUDGET`]. Returns 0 (no ceiling) unless bring-up is on.
pub(crate) fn budget_from_env() -> u64 {
    if !crate::backend::bringup() {
        return 0;
    }
    match std::env::var("DARNER_VULKAN_VRAM_BUDGET_MIB") {
        Ok(text) => match text.trim().parse::<u64>() {
            Ok(mib) if mib > 0 => mib * 1024 * 1024,
            _ => {
                tracing::warn!(
                    "DARNER_VULKAN_VRAM_BUDGET_MIB={text:?} is not a positive number of MiB; \
                     using the bring-up default of {} MiB",
                    DEFAULT_BRINGUP_BUDGET / (1024 * 1024)
                );
                DEFAULT_BRINGUP_BUDGET
            }
        },
        Err(_) => DEFAULT_BRINGUP_BUDGET,
    }
}

/// The current budget in bytes, 0 when there is none.
pub(crate) fn budget() -> u64 {
    BUDGET.load(Ordering::Relaxed)
}

/// Bytes allocated so far.
pub(crate) fn allocated() -> u64 {
    ALLOCATED.load(Ordering::Relaxed)
}

/// How many allocations were refused for crossing the budget.
pub(crate) fn refused() -> u64 {
    REFUSED.load(Ordering::Relaxed)
}

/// Reserves `bytes` against the budget.
///
/// Returns `true` when the allocation may go ahead. `false` means it would
/// cross the budget: the caller must **not** allocate, and the refusal has
/// already been counted and logged. The name is the caller's, so the log says
/// which resource wanted the memory.
///
/// This is a check, not a lock: two threads can both pass and then both
/// allocate, overshooting by at most the smaller request. That is deliberate —
/// the budget is a diagnostic, and serialising every allocation behind a mutex
/// to make a diagnostic exact would be the wrong trade. The overshoot is
/// bounded and reported.
pub(crate) fn reserve(bytes: u64, name: &str) -> bool {
    let budget = budget();
    let now = ALLOCATED.load(Ordering::Relaxed);
    let after = now.saturating_add(bytes);
    if budget != 0 && after > budget {
        REFUSED.fetch_add(1, Ordering::Relaxed);
        tracing::error!(
            name,
            request = bytes,
            allocated = now,
            would_be = after,
            budget,
            "vulkan: REFUSED — this allocation would cross the bring-up VRAM budget. A bring-up \
             run is supposed to allocate almost nothing; something is asking for real memory. \
             Raise DARNER_VULKAN_VRAM_BUDGET_MIB if this is expected."
        );
        return false;
    }
    ALLOCATED.store(after, Ordering::Relaxed);
    // Track the largest single request, so the log can say what the guest
    // actually wanted rather than only that it was refused.
    LARGEST.fetch_max(bytes, Ordering::Relaxed);
    true
}

/// Records `bytes` against a live `memory` handle, so a later
/// [`release_handle`] can give exactly that much back.
///
/// Called after the allocation succeeds. Reserving first and recording the
/// handle after keeps the order the driver wants: nothing is tracked that was
/// never allocated.
pub(crate) fn remember(memory: vk::DeviceMemory, bytes: u64) {
    let mut held = sizes();
    held.get_or_insert_with(std::collections::HashMap::new)
        .insert(memory.as_raw(), bytes);
}

/// Gives back what [`remember`] recorded for `memory`, if it recorded one.
pub(crate) fn release_handle(memory: vk::DeviceMemory) {
    let bytes = {
        let mut held = sizes();
        held.as_mut().and_then(|map| map.remove(&memory.as_raw()))
    };
    if let Some(bytes) = bytes {
        release(bytes);
    }
}

/// Gives `bytes` back when memory is freed.
///
/// Saturating: a free that the process did not account for must not wrap the
/// total to a huge number and make every later allocation look over budget.
pub(crate) fn release(bytes: u64) {
    let _ = ALLOCATED.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |now| {
        Some(now.saturating_sub(bytes))
    });
}

/// The one-line report for the coverage/status output.
///
/// Reads as a state of the run, not a verdict: with no budget it says so
/// rather than pretending the number means something.
pub(crate) fn line() -> String {
    let budget = budget();
    let allocated = allocated();
    let largest = LARGEST.load(Ordering::Relaxed);
    let refused = refused();
    if budget == 0 {
        format!(
            "VRAM: {} MiB allocated (no budget)",
            allocated / (1024 * 1024)
        )
    } else {
        format!(
            "VRAM: {} / {} MiB allocated, largest {} KiB, refused {}{}",
            allocated / (1024 * 1024),
            budget / (1024 * 1024),
            largest / 1024,
            refused,
            if refused > 0 {
                "  <-- OVER BUDGET: this is not a no-op run"
            } else {
                ""
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters and the budget are process-wide, so the budget tests take
    /// a lock: a test that changed the ceiling while another was mid-assertion
    /// would make both meaningless. This is the same class of race that bit
    /// `coverage.rs` — a `before`/`after` pair around other threads' work.
    static BUDGET_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Sets a budget for the body and restores the previous one after.
    fn with_budget(bytes: u64, body: impl FnOnce()) {
        let _held = BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let previous = budget();
        set_budget(bytes);
        body();
        set_budget(previous);
    }

    /// An allocation inside the budget goes ahead and is counted.
    #[test]
    fn an_allocation_inside_the_budget_is_allowed_and_counted() {
        with_budget(1_000, || {
            let before = allocated();
            assert!(reserve(400, "test"));
            assert_eq!(allocated() - before, 400);
            release(400);
            assert_eq!(allocated(), before);
        });
    }

    /// An allocation that would cross the budget is refused, counted as a
    /// refusal, and does **not** change the total. The second half matters:
    /// a refused allocation that still counted would make the next one look
    /// like it fits when it does not.
    #[test]
    fn an_allocation_past_the_budget_is_refused_and_not_counted() {
        with_budget(1_000, || {
            let before = allocated();
            let refused_before = refused();
            assert!(reserve(600, "test"));
            assert!(
                !reserve(600, "test"),
                "600 + 600 is past a 1000-byte budget"
            );
            assert_eq!(refused() - refused_before, 1, "the refusal is counted");
            assert_eq!(
                allocated() - before,
                600,
                "the refused allocation must not be counted, or the next check lies"
            );
            release(600);
        });
    }

    /// Exactly the budget fits: the comparison is `>`, not `>=`, so a request
    /// that lands on the line is allowed. An off-by-one here would refuse the
    /// allocation that exactly fills the budget.
    #[test]
    fn an_allocation_that_exactly_fills_the_budget_fits() {
        with_budget(1_000, || {
            let before = allocated();
            assert!(reserve(1_000, "test"), "the budget is a ceiling, not a wall");
            assert_eq!(allocated() - before, 1_000);
            assert!(!reserve(1, "test"), "one byte more does not fit");
            release(1_000);
        });
    }

    /// No budget means no ceiling: every allocation is allowed, which is what
    /// keeps the D3D12 path and the ordinary Vulkan tests unaffected.
    #[test]
    fn without_a_budget_nothing_is_refused() {
        with_budget(0, || {
            let before = allocated();
            assert!(reserve(u64::MAX / 4, "test"));
            release(u64::MAX / 4);
            assert_eq!(allocated(), before);
        });
    }

    /// Releasing more than was reserved cannot wrap the total. A wrap would
    /// make the total enormous and every later allocation look over budget —
    /// a bug that would look exactly like a real memory problem.
    #[test]
    fn releasing_more_than_was_reserved_cannot_wrap_the_total() {
        with_budget(1_000, || {
            // Saturates at zero rather than wrapping to a huge number. Asserted
            // as "small", not "exactly zero": other tests in this binary hold
            // live allocations, so the process total is not this test's alone.
            release(u64::MAX / 2);
            assert!(
                allocated() < 1_000,
                "the total must saturate, not wrap: {}",
                allocated()
            );
            // And the budget still works afterwards: a fresh reservation is
            // judged against a small total, not a wrapped one.
            assert!(reserve(1_000, "test"), "the budget must still be usable");
            release(1_000);
        });
    }

    /// The line says the state honestly: over budget is called out, and a run
    /// with no budget does not pretend the number is a measurement against
    /// one.
    ///
    /// The counters are process-wide and other tests in this binary allocate,
    /// so this asserts on **what the line does with the numbers it is given**,
    /// not on the numbers being a particular value: a `quiet` assertion that
    /// refused was zero would race another test's refusal. The `OVER BUDGET`
    /// marker is driven by `refused()`, which this test forces and then
    /// observes.
    #[test]
    fn the_line_says_when_a_run_went_over_budget() {
        with_budget(1_000_000, || {
            // Force at least one refusal in this budget.
            let _ = reserve(2_000_000, "test");
            assert!(refused() > 0, "the forced allocation must have been refused");
            let loud = line();
            assert!(loud.contains("OVER BUDGET"), "{loud}");
            assert!(
                loud.contains("this is not a no-op run"),
                "the line must say why that matters: {loud}"
            );
        });
        // With no budget the line must say so rather than implying a ceiling.
        with_budget(0, || {
            assert!(line().contains("no budget"), "{}", line());
        });
    }
}
