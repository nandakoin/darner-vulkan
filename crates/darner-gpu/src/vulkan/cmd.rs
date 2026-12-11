//! Command pools and command buffers: the place of D3D12's command allocators
//! and command lists.
//!
//! The title's model and Vulkan's line up more closely than they look:
//!
//! * `ID3D12CommandAllocator` + `ID3D12GraphicsCommandList` are *one pair* per
//!   list thread, reset together between frames. That is exactly a
//!   `VkCommandPool` (reset by pool) and the buffers allocated from it, so a
//!   [`Pool`] here is a pool plus the buffers it hands out, and
//!   [`Pool::reset`] is `vkResetCommandPool` — one call, no per-buffer reset.
//! * D3D12 bundles have no Vulkan equivalent, and Darner never used them for
//!   anything but grouping: the title's inlined code writes packets into one
//!   list, so every list is a primary buffer.
//!
//! **Threading.** A `VkCommandPool` is externally synchronised: two threads
//! must not record from the same pool, and resetting a pool requires that
//! nothing recorded from it is in flight. The title runs one list thread per
//! `ID3D12GraphicsCommandList` (`darner-list-{i}`), so each [`Pool`] is owned
//! by exactly one thread and guarded here by the borrow — [`Pool`] is `!Sync`
//! by construction (`VkCommandPool` is not `Sync`), which is what stops a
//! caller from sharing one by accident.
//!
//! **Lifetime.** A pool is not reset while a submission that used it is still
//! running; [`Pool::reset`] says so in its contract and the submission side
//! (`super::sync`) is what proves it, through the timeline value the pool was
//! last recorded into.

use ash::vk;

use super::device::{Family, Runtime};

/// A command pool for one list thread, and the primary buffers it hands out.
pub(crate) struct Pool {
    pool: vk::CommandPool,
    family: Family,
    /// Buffers given back for reuse, each with the fence its submission
    /// signals (null for a buffer returned without one, e.g. never
    /// submitted). [`Pool::begin`] waits that fence before re-beginning
    /// the buffer, so a buffer still pending on the GPU is never
    /// re-begun (`VkCommandBuffer is still in use`). The fence is
    /// **borrowed** from the caller (a frame slot's fence, reused every
    /// cycle): the pool waits it but never destroys or resets it.
    free: Vec<(vk::CommandBuffer, vk::Fence)>,
    /// Buffers currently recording or recorded and not yet submitted. Kept so
    /// the caller can see the count in the log and the F3 panel.
    in_use: u32,
}

impl Pool {
    /// Makes a pool on `family`. `transient` tells the driver the buffers are
    /// short-lived, which is what a per-frame list is; `protected` is false
    /// everywhere the title runs (there is no protected memory on the console).
    pub(crate) fn new(runtime: &Runtime, family: Family) -> Option<Pool> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(runtime.family_index(family))
            // Every buffer from this pool is re-recorded each frame, so let
            // the driver recycle its internal storage. RESET_COMMAND_BUFFER
            // lets `begin` implicitly reset a buffer in executable state
            // (recorded+submitted once) instead of erroring with "must
            // call vkResetCommandBuffer before vkBeginCommandBuffer
            // again" -- safe here because `begin` waits the buffer's
            // retirement fence before re-beginning it.
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: `info` outlives the call and the family was checked when the
        // device was made.
        let pool = match unsafe { runtime.device().create_command_pool(&info, None) } {
            Ok(pool) => pool,
            Err(e) => {
                tracing::error!(
                    family = family.name(),
                    "vulkan: a command pool could not be made ({e})"
                );
                return None;
            }
        };
        Some(Pool {
            pool,
            family,
            free: Vec::new(),
            in_use: 0,
        })
    }

    /// The family this pool records for.
    pub(crate) fn family(&self) -> Family {
        self.family
    }

    /// Takes a buffer, already begun. A buffer returned by [`Pool::give_back`]
    /// is reused; otherwise a new one is allocated.
    ///
    /// The caller must not call this from two threads at once; the `&mut self`
    /// is what enforces it.
    pub(crate) fn begin(&mut self, runtime: &Runtime) -> Option<vk::CommandBuffer> {
        let buffer = match self.free.pop() {
            Some((buffer, fence)) => {
                if fence != vk::Fence::null() {
                    let device = runtime.device();
                    // SAFETY: the fence was signalled by this pool's last
                    // submission of `buffer`; waiting it proves that
                    // submission complete, so the buffer may be begun again.
                    // The fence is borrowed (the caller's slot fence) and
                    // is neither destroyed nor reset here.
                    if let Err(e) = unsafe { device.wait_for_fences(&[fence], true, u64::MAX) } {
                        tracing::error!("vulkan: waiting a retired buffer's fence failed ({e})");
                        self.free.push((buffer, fence));
                        return None;
                    }
                }
                buffer
            }
            None => {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: `info` outlives the call; the pool is ours.
                match unsafe { runtime.device().allocate_command_buffers(&info) } {
                    Ok(mut made) => made.pop()?,
                    Err(e) => {
                        tracing::error!("vulkan: a command buffer could not be allocated ({e})");
                        return None;
                    }
                }
            }
        };
        let info = vk::CommandBufferBeginInfo::default()
            // One-shot: the list is recorded once and submitted once.
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `buffer` is ours, not recording, and not in flight (a
        // retired buffer's fence was waited above; a fresh one never ran).
        if let Err(e) = unsafe { runtime.device().begin_command_buffer(buffer, &info) } {
            tracing::error!("vulkan: vkBeginCommandBuffer failed ({e})");
            self.free.push((buffer, vk::Fence::null()));
            return None;
        }
        self.in_use += 1;
        Some(buffer)
    }

    /// Ends recording on `buffer` and returns it for submission. The buffer
    /// stays checked out until [`Pool::give_back`].
    pub(crate) fn end(&mut self, runtime: &Runtime, buffer: vk::CommandBuffer) -> bool {
        // SAFETY: `buffer` is recording, from this pool.
        match unsafe { runtime.device().end_command_buffer(buffer) } {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("vulkan: vkEndCommandBuffer failed ({e})");
                false
            }
        }
    }

    /// Returns a buffer whose submission has completed (or that was never
    /// submitted), ready to be begun again with no fence wait.
    pub(crate) fn give_back(&mut self, buffer: vk::CommandBuffer) {
        self.in_use = self.in_use.saturating_sub(1);
        self.free.push((buffer, vk::Fence::null()));
    }

    /// Returns a buffer whose submission signals `fence` when it
    /// completes. The fence is **borrowed** (the caller's frame-slot
    /// fence, reused every cycle and owned by the caller):
    /// [`Pool::begin`] waits it before reusing the buffer but never
    /// destroys or resets it, and [`Pool::reset`]/[`Pool::destroy`] simply
    /// drop the association. This is the present path's retirement: the
    /// submit that signals the fence is queued before this call, and the
    /// buffer must not be begun again until that fence fires.
    pub(crate) fn give_back_fenced(&mut self, buffer: vk::CommandBuffer, fence: vk::Fence) {
        self.in_use = self.in_use.saturating_sub(1);
        self.free.push((buffer, fence));
    }

    /// Resets the pool, which returns every buffer in it to the initial state
    /// and keeps the allocation. The caller must have proved that nothing
    /// recorded from this pool is in flight.
    pub(crate) fn reset(&mut self, runtime: &Runtime) -> bool {
        // SAFETY: the caller proved nothing recorded here is in flight, and
        // `&mut self` means no thread is recording from it.
        match unsafe {
            runtime
                .device()
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
        } {
            Ok(()) => {
                self.in_use = 0;
                // Drop retired buffers' borrowed-fence associations; the
                // fences themselves belong to callers (frame slots) and
                // are neither destroyed nor reset here.
                self.free.clear();
                true
            }
            Err(e) => {
                tracing::error!("vulkan: vkResetCommandPool failed ({e})");
                false
            }
        }
    }

    /// How many buffers are checked out (recorded or recording, not yet given
    /// back).
    pub(crate) fn in_use(&self) -> u32 {
        self.in_use
    }

    /// How many buffers are ready to be begun again.
    pub(crate) fn ready(&self) -> usize {
        self.free.len()
    }

    /// Destroys the pool and every buffer in it. Nothing may be in flight.
    ///
    /// # Safety
    ///
    /// The caller must have waited for every submission that used this pool.
    pub(crate) unsafe fn destroy(&mut self, runtime: &Runtime) {
        // SAFETY: the caller proved nothing is in flight; the pool and its
        // buffers are ours.
        unsafe { runtime.device().destroy_command_pool(self.pool, None) };
        self.pool = vk::CommandPool::null();
        // Borrowed fences are dropped with the associations, not destroyed.
        self.free.clear();
        self.in_use = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pool comes up on the real device, hands out a buffer that records and
    /// ends, and resets so the same buffer can be recorded again.
    #[test]
    fn a_pool_records_ends_and_resets() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            return;
        };
        assert_eq!(pool.in_use(), 0);
        assert_eq!(pool.ready(), 0);

        let buffer = pool.begin(runtime).expect("a buffer");
        assert_eq!(pool.in_use(), 1);
        assert!(pool.end(runtime, buffer));

        // Resetting with nothing in flight is legal and keeps the buffer.
        assert!(pool.reset(runtime));
        assert_eq!(pool.in_use(), 0);

        // The pool still hands out a buffer after the reset.
        let again = pool.begin(runtime).expect("a buffer after reset");
        assert!(pool.end(runtime, again));

        // SAFETY: nothing was submitted.
        unsafe { pool.destroy(runtime) };
    }

    /// The same buffer is handed back and reused rather than a new one being
    /// allocated each time, and `ready` counts it.
    #[test]
    fn a_given_back_buffer_is_reused() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let Some(mut pool) = Pool::new(runtime, Family::Compute) else {
            return;
        };
        let first = pool.begin(runtime).expect("a buffer");
        assert!(pool.end(runtime, first));
        assert_eq!(pool.ready(), 0, "checked out until given back");
        pool.give_back(first);
        assert_eq!(pool.ready(), 1);

        let second = pool.begin(runtime).expect("the same buffer");
        assert_eq!(second, first, "the returned buffer is the one handed out again");

        // SAFETY: nothing was submitted.
        unsafe { pool.destroy(runtime) };
    }
}
