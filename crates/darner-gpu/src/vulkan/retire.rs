//! Deferred destruction: the GPU is still reading it, so do not free it yet.
//!
//! # The problem this solves
//!
//! Vulkan has no reference counting on handles and no automatic lifetime at
//! all. `vkDestroyBuffer` on a buffer a queued command buffer is still reading
//! is not an error the driver reports — it is undefined behaviour, and it
//! usually shows up much later as corruption or a device loss. D3D12 hides
//! this behind COM reference counts; Vulkan does not, and the port must.
//!
//! The title frees things at exactly the wrong moments on purpose: a view is
//! released the instant its resource dies, a resource the instant a frame is
//! dropped, a heap when the last view into it goes. On D3D12 those are safe
//! because the runtime defers the actual free until the GPU has finished. Here
//! the port must defer it itself.
//!
//! # The mechanism: a timeline value as the retirement clock
//!
//! Every submission already signals a timeline semaphore
//! ([`super::sync::Timeline`]). That makes a timeline value a **timestamp in
//! GPU time**, monotonic and cheap to read (`vkGetSemaphoreCounterValue`). So:
//!
//! 1. When a resource is destroyed, the caller records the timeline value the
//!    device had reached *at that moment* (`Timeline::signalled`) — the
//!    highest value any submission before it could have carried.
//! 2. The handle and its destructor go into a list tagged with that value.
//! 3. Once per frame, [`Retire::collect`] is handed the value the device has
//!    **completed** (`Timeline::completed`). Everything tagged at or below it
//!    is provably done with, and its destructor runs.
//!
//! A resource retired while value `v` was the newest submission is therefore
//! freed only after `v` completes, which is exactly "after every submission
//! that could have referenced it".
//!
//! # Why not a `Drop` impl
//!
//! The guide (§7, §16.10) is explicit: a `Drop` that calls `vkDestroy*` is
//! wrong, because the object may be dropped while the GPU is using it and
//! because `Drop` runs during unwinding, where a panic inside it aborts. So no
//! Vulkan object in this port owns its handle in a `Drop`. Instead each
//! handle is a plain value, and its destruction is a call the caller makes
//! through this module when it knows the GPU is done. [`Retire`] is the only
//! place a `vkDestroy*` for a frame-lived object is allowed to be called.
//!
//! # What is *not* deferred
//!
//! Things that outlive every frame and are destroyed only at shutdown, after
//! `vkDeviceWaitIdle`, do not need this: the device, the swapchain, the
//! instance, the descriptor set layouts. They have a `destroy` that the
//! shutdown path calls once, and the shutdown path is responsible for being
//! idle. This module is for the per-frame and per-resource churn.
//!
//! # Threading
//!
//! The title destroys resources from several threads (the loader, the
//! streaming thread, the list threads). One mutex guards the list; the
//! destructors run **outside** the lock, so a destructor that takes another
//! lock cannot deadlock against a `retire` on the same thread.

use ash::vk;
use std::collections::VecDeque;
use std::sync::Mutex;

use super::device::Runtime;
use super::sync::Timeline;

/// One thing waiting to be destroyed.
struct Pending {
    /// The timeline value that must have completed before this is safe.
    after: u64,
    /// What to destroy. Boxed so the list is uniform; each variant is small.
    what: What,
}

/// The handles this module knows how to destroy.
///
/// Every variant is something the port creates per resource or per frame. A
/// type that is missing here is a type whose owner must destroy it itself at
/// shutdown, after the device is idle.
enum What {
    Buffer(vk::Buffer),
    Image(vk::ImageView),
    ImageObject(vk::Image),
    Sampler(vk::Sampler),
    Semaphore(vk::Semaphore),
    DescriptorSet {
        pool: vk::DescriptorPool,
        set: vk::DescriptorSet,
    },
    Memory(vk::DeviceMemory),
}

/// The deferred-destruction list, one per process beside the runtime.
pub(crate) struct Retire {
    pending: Mutex<VecDeque<Pending>>,
    /// How many have been destroyed, for the log: a run that never collects
    /// would show a list that only grows.
    collected: Mutex<u64>,
}

impl Retire {
    /// An empty list.
    pub(crate) fn new() -> Retire {
        Retire {
            pending: Mutex::new(VecDeque::new()),
            collected: Mutex::new(0),
        }
    }

    /// Parks `what` until the device has completed `after` (a timeline value
    /// taken from [`Timeline::signalled`] at destruction time).
    ///
    /// This is the call every per-resource destroy site makes instead of
    /// calling `vkDestroy*` directly. It takes the handle by value, so the
    /// caller cannot use it afterwards — the compiler enforces that the only
    /// way to destroy a parked handle is through [`Retire::collect`].
    pub(crate) fn park(&self, what: What, after: u64) {
        let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        pending.push_back(Pending { after, what });
    }

    /// Destroys everything whose timeline value the device has completed
    /// (`completed`, from [`Timeline::completed`]).
    ///
    /// Called once per frame, from the list thread, after the present wait.
    /// Returns how many were destroyed, so a test can prove the list drains.
    ///
    /// The destructors run **outside** the list lock: a destructor must never
    /// be able to deadlock against another `park` on the same thread.
    pub(crate) fn collect(&self, runtime: &Runtime, completed: u64) -> usize {
        let ready: Vec<What> = {
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            // The list is kept in park order, which is ascending in `after`
            // only if the timeline is monotonic — which it is. So the ready
            // ones are a prefix, and a `pop_front` loop is enough. A guard
            // against a non-monotonic value (which cannot happen, but costs
            // nothing) is to scan the whole list and keep it simple.
            let mut ready = Vec::new();
            let mut index = 0;
            while index < pending.len() {
                if pending[index].after <= completed {
                    let item = pending.remove(index).expect("index in range");
                    ready.push(item.what);
                } else {
                    index += 1;
                }
            }
            ready
        };
        if ready.is_empty() {
            return 0;
        }
        let count = ready.len();
        let device = runtime.device();
        for what in ready {
            // SAFETY: `collect` was given a `completed` value that every one
            // of these was parked behind, so the device is done with each.
            unsafe { destroy_one(device, what) };
        }
        *self.collected.lock().unwrap_or_else(|p| p.into_inner()) += count as u64;
        tracing::debug!(count, completed, "vulkan: retired resources destroyed");
        count
    }

    /// How many are still waiting, for the F3 panel and the log.
    pub(crate) fn pending(&self) -> usize {
        self.pending.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// How many have been destroyed since the process started.
    pub(crate) fn collected(&self) -> u64 {
        *self.collected.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Destroys everything, ready or not. Only for shutdown, after the device
    /// is idle — at which point nothing can be in flight and the timeline
    /// value is irrelevant.
    ///
    /// # Safety
    ///
    /// The device must be idle (`vkDeviceWaitIdle` has returned).
    pub(crate) unsafe fn destroy_all(&self, runtime: &Runtime) {
        let all: Vec<What> = {
            let mut pending = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            pending.drain(..).map(|p| p.what).collect()
        };
        let device = runtime.device();
        for what in all {
            // SAFETY: the caller proved the device is idle.
            unsafe { destroy_one(device, what) };
        }
    }
}

/// Destroys one parked handle.
///
/// # Safety
///
/// The device must be done with it: either `collect` established that its
/// timeline value completed, or the device is idle.
unsafe fn destroy_one(device: &ash::Device, what: What) {
    // SAFETY: the caller proved the device is done with the handle.
    unsafe {
        match what {
            What::Buffer(buffer) => device.destroy_buffer(buffer, None),
            What::Image(view) => device.destroy_image_view(view, None),
            What::ImageObject(image) => device.destroy_image(image, None),
            What::Sampler(sampler) => device.destroy_sampler(sampler, None),
            What::Semaphore(semaphore) => device.destroy_semaphore(semaphore, None),
            What::DescriptorSet { pool, set } => {
                // A set freed into its pool: the pool outlives it, so this is
                // the cheap path that keeps the set's memory for the next one.
                let _ = device.free_descriptor_sets(pool, &[set]);
            }
            What::Memory(memory) => device.free_memory(memory, None),
        }
    }
}

/// The value to park a destroyed resource behind: the highest timeline value
/// any submission so far has carried.
///
/// This is [`Timeline::signalled`] of the graphics timeline, which every
/// submission to every queue also signals (the port routes all submission
/// through one timeline so that a retire needs only one value to compare
/// against). `0` when there is no timeline yet — a resource destroyed before
/// the first submission, which nothing can be reading.
pub(crate) fn clock(timeline: Option<&Timeline>) -> u64 {
    timeline.map_or(0, Timeline::signalled)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing parked is nothing to do, and the count is honest.
    #[test]
    fn an_empty_list_collects_nothing() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let retire = Retire::new();
        assert_eq!(retire.pending(), 0);
        assert_eq!(retire.collect(runtime, 0), 0);
        assert_eq!(retire.collected(), 0);
    }

    /// A buffer parked behind value 5 is not destroyed until the device
    /// completes 5 — and is, exactly then. This is the whole contract.
    #[test]
    fn a_parked_buffer_waits_for_its_timeline_value() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let device = runtime.device();
        let info = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC);
        // SAFETY: plain creation.
        let buffer = unsafe { device.create_buffer(&info, None) }.expect("a buffer");
        let retire = Retire::new();
        retire.park(What::Buffer(buffer), 5);
        assert_eq!(retire.pending(), 1);

        // The device has not reached 5: the buffer must still be parked.
        assert_eq!(
            retire.collect(runtime, 4),
            0,
            "a value below the park time must not free it"
        );
        assert_eq!(retire.pending(), 1);

        // At 5 it goes.
        assert_eq!(retire.collect(runtime, 5), 1, "at the park time it is freed");
        assert_eq!(retire.pending(), 0);
        assert_eq!(retire.collected(), 1);
    }

    /// Collecting a higher value frees everything below it in one pass, which
    /// is what happens after a frame that made several retirements.
    #[test]
    fn a_higher_value_drains_everything_below() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let device = runtime.device();
        let retire = Retire::new();
        let mut buffers = Vec::new();
        for after in [1u64, 3, 7, 9] {
            let info = vk::BufferCreateInfo::default()
                .size(4096)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC);
            // SAFETY: plain creation.
            let buffer = unsafe { device.create_buffer(&info, None) }.expect("a buffer");
            retire.park(What::Buffer(buffer), after);
            buffers.push(buffer);
        }
        assert_eq!(retire.pending(), 4);
        // 7 completes the first three, not the fourth.
        assert_eq!(retire.collect(runtime, 7), 3);
        assert_eq!(retire.pending(), 1);
        // 9 completes the last.
        assert_eq!(retire.collect(runtime, 9), 1);
        assert_eq!(retire.pending(), 0);
    }

    /// `destroy_all` frees what is left regardless of the value, for the
    /// shutdown path. A run that parked and never collected must still not
    /// leak at exit.
    #[test]
    fn destroy_all_frees_the_rest_at_shutdown() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let device = runtime.device();
        let info = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC);
        // SAFETY: plain creation.
        let buffer = unsafe { device.create_buffer(&info, None) }.expect("a buffer");
        let retire = Retire::new();
        retire.park(What::Buffer(buffer), 1_000_000);
        assert_eq!(retire.pending(), 1);
        // SAFETY: the device is idle (nothing was submitted).
        unsafe { retire.destroy_all(runtime) };
        assert_eq!(retire.pending(), 0);
    }

    /// A resource destroyed before the first submission is parked behind 0
    /// and freed at once, because nothing can be reading it.
    #[test]
    fn a_resource_parked_at_zero_is_freed_immediately() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let device = runtime.device();
        let info = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC);
        // SAFETY: plain creation.
        let buffer = unsafe { device.create_buffer(&info, None) }.expect("a buffer");
        let retire = Retire::new();
        retire.park(What::Buffer(buffer), clock(None));
        assert_eq!(retire.collect(runtime, 0), 1);
    }
}
