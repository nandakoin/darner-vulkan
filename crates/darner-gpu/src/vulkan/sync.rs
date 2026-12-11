//! Submission and waiting: the place of D3D12 fences, events and
//! `ExecuteCommandLists`.
//!
//! D3D12 fences are values: the title signals one with a `u64`, waits for it
//! to reach a value, and reads the completed value. Vulkan has exactly that in
//! a **timeline semaphore** (1.2 core), so every `ID3D12Fence` the title makes
//! becomes one semaphore and every `Signal`/`SetEventOnCompletion`/
//! `GetCompletedValue` becomes `vkQueueSubmit2`'s signal, `vkWaitSemaphores`
//! and `vkGetSemaphoreCounterValue`. No binary semaphore, no `VkFence` in the
//! title's path.
//!
//! Why not `VkFence` for the title's fences: a `VkFence` is a one-shot binary
//! state and cannot carry a value, so `GetCompletedValue` would have to be
//! emulated with a CPU-side counter that the submission thread has to keep in
//! step with the device. The timeline semaphore is the value, in the driver,
//! and a wait on it is one call.
//!
//! **The submission.** One [`Submit`] is one `vkQueueSubmit2` of one or more
//! command buffers with:
//!
//! * a `VkSemaphoreSubmitInfo` per buffer that must finish before the next
//!   stage of the batch starts (the title's own dependency graph, from
//!   `ExecuteCommandLists`'s ordering);
//! * the timeline signal that ends it.
//!
//! **Present pacing (decision D6).** The present path waits the *previous*
//! present rather than its own: the queue's own serialisation already orders
//! presents, and waiting for your own present stalls the CPU behind a flip that
//! has not been shown yet. Longshot measured +5.9 % fps below the refresh rate
//! from exactly this change (`findings.md` A4, its #3431); a 40 cap on a 60 Hz
//! panel lives in that regime, so it is built in from the start rather than
//! retrofitted.

use ash::vk;

use super::device::{Family, Runtime};

/// A timeline semaphore, the shape the title's `ID3D12Fence` has.
pub(crate) struct Timeline {
    semaphore: vk::Semaphore,
    /// The value the host has signalled so far. Not read from the driver: it
    /// is the host's own bookkeeping, so a signal never has to ask the device.
    signalled: u64,
}

impl Timeline {
    /// Makes a timeline starting at 0, as a D3D12 fence does.
    pub(crate) fn new(runtime: &Runtime, name: &str) -> Option<Timeline> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: `info` and its chain outlive the call.
        let semaphore = match unsafe { runtime.device().create_semaphore(&info, None) } {
            Ok(semaphore) => semaphore,
            Err(e) => {
                tracing::error!(name, "vulkan: a timeline semaphore could not be made ({e})");
                return None;
            }
        };
        Some(Timeline {
            semaphore,
            signalled: 0,
        })
    }

    /// The handle, for a `VkSemaphoreSubmitInfo`.
    pub(crate) fn semaphore(&self) -> vk::Semaphore {
        self.semaphore
    }

    /// The value the host has signalled.
    pub(crate) fn signalled(&self) -> u64 {
        self.signalled
    }

    /// What the device has reached (`ID3D12Fence::GetCompletedValue`).
    /// `0` when the device cannot be asked, which a caller treats as "not yet".
    pub(crate) fn completed(&self, runtime: &Runtime) -> u64 {
        // SAFETY: the semaphore is ours and alive.
        unsafe { runtime.device().get_semaphore_counter_value(self.semaphore) }.unwrap_or(0)
    }

    /// Waits on the CPU for the device to reach `value`
    /// (`ID3D12Fence::SetEventOnCompletion`, without the event).
    ///
    /// `timeout_ns` is a `VkTimeout` in nanoseconds; `u64::MAX` waits for ever.
    /// Returns whether the value was reached.
    pub(crate) fn wait_for(&self, runtime: &Runtime, value: u64, timeout_ns: u64) -> bool {
        let semaphores = [self.semaphore];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the arrays outlive the call and the semaphore is alive.
        match unsafe { runtime.device().wait_semaphores(&info, timeout_ns) } {
            Ok(()) => true,
            Err(vk::Result::TIMEOUT) => false,
            Err(e) => {
                tracing::warn!("vulkan: vkWaitSemaphores failed ({e})");
                false
            }
        }
    }

    /// Notes that the host has queued a signal of `value`. Called by the
    /// submission, never by a caller directly.
    pub(crate) fn note_signalled(&mut self, value: u64) {
        self.signalled = self.signalled.max(value);
    }

    /// Destroys the semaphore. Nothing may be waiting on it.
    ///
    /// # Safety
    ///
    /// No submission may still signal this semaphore.
    pub(crate) unsafe fn destroy(&mut self, runtime: &Runtime) {
        // SAFETY: the caller proved nothing is in flight.
        unsafe { runtime.device().destroy_semaphore(self.semaphore, None) };
        self.semaphore = vk::Semaphore::null();
    }
}

/// One command buffer's place in a submission: what it waits for, and on what
/// stage.
pub(crate) struct Batch<'a> {
    pub(crate) buffer: vk::CommandBuffer,
    /// Semaphores that must be reached before this buffer runs.
    pub(crate) waits: &'a [(vk::Semaphore, u64, vk::PipelineStageFlags2)],
}

/// Submits `batches` to `family` and has the device signal `signal` (if given)
/// with `value` when they are done.
///
/// Returns whether the submit was queued. The caller is responsible for
/// having recorded the buffers and for the ordering it wants.
pub(crate) fn submit(
    runtime: &Runtime,
    family: Family,
    batches: &[Batch<'_>],
    signal: Option<(&mut Timeline, u64)>,
) -> bool {
    // The waits of all batches are collected into one list: a `VkSubmitInfo2`
    // waits as a batch, and the title's ordering is a chain anyway.
    let mut wait_semaphores: Vec<vk::Semaphore> = Vec::new();
    let mut wait_values: Vec<u64> = Vec::new();
    let mut wait_stages: Vec<vk::PipelineStageFlags2> = Vec::new();
    for batch in batches {
        for &(semaphore, value, stage) in batch.waits {
            wait_semaphores.push(semaphore);
            wait_values.push(value);
            wait_stages.push(stage);
        }
    }
    let wait_infos: Vec<vk::SemaphoreSubmitInfo> = wait_semaphores
        .iter()
        .zip(&wait_values)
        .zip(&wait_stages)
        .map(|((&semaphore, &value), &stage)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(semaphore)
                .value(value)
                .stage_mask(stage)
        })
        .collect();

    let buffers: Vec<vk::CommandBuffer> = batches.iter().map(|b| b.buffer).collect();
    let buffer_infos: Vec<vk::CommandBufferSubmitInfo> = buffers
        .iter()
        .map(|&b| vk::CommandBufferSubmitInfo::default().command_buffer(b))
        .collect();

    // Built before the borrow so the slice below outlives `submit`.
    let signal_info = signal.as_ref().map(|(timeline, value)| {
        vk::SemaphoreSubmitInfo::default()
            .semaphore(timeline.semaphore())
            .value(*value)
            // The signal lands when everything the batch did is done.
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
    });
    let signal_infos: &[vk::SemaphoreSubmitInfo] = match &signal_info {
        Some(info) => std::slice::from_ref(info),
        None => &[],
    };

    let submit = vk::SubmitInfo2::default()
        .wait_semaphore_infos(&wait_infos)
        .command_buffer_infos(&buffer_infos)
        .signal_semaphore_infos(signal_infos);

    // SAFETY: every handle in `submit` is alive and recorded, and the arrays
    // it points at outlive the call. The guard makes the queue exclusive, as
    // Vulkan requires; it is released before the caller waits.
    let _queue = runtime.submission();
    let result = unsafe { runtime.device().queue_submit2(runtime.queue(family), &[submit], vk::Fence::null()) };
    match result {
        Ok(()) => {
            if let Some((timeline, value)) = signal {
                timeline.note_signalled(value);
            }
            true
        }
        Err(e) => {
            tracing::error!(
                family = family.name(),
                buffers = buffers.len(),
                "vulkan: vkQueueSubmit2 failed ({e})"
            );
            false
        }
    }
}

/// Submits one command buffer as a **frame**: it waits on a binary semaphore
/// (the swapchain image is ready) and signals another (the image is drawn).
///
/// This is the present path's submit, and it cannot go through [`submit`],
/// which signals only a [`Timeline`] with a value. A `VkPresentInfoKHR` wait
/// must be a **binary** semaphore — a timeline cannot be a present wait — so
/// [`Frame`](super::swapchain::Frame)'s two semaphores are binary, and this is
/// the only function that can drive them.
///
/// The wait stage is `COLOR_ATTACHMENT_OUTPUT`: the image acquire is ordered
/// against the writes that colour it, not against the whole of the command
/// buffer. Waiting earlier (`ALL_COMMANDS`) would stall vertex fetch and the
/// draw's setup on a semaphore that only needs to gate the attachment writes —
/// the narrowing is the same principle as the barrier stages (guide A1).
///
/// Returns whether the submit was queued.
pub(crate) fn submit_frame(
    runtime: &Runtime,
    family: Family,
    buffer: vk::CommandBuffer,
    wait: vk::Semaphore,
    signal: vk::Semaphore,
    fence: vk::Fence,
) -> bool {
    let wait_info = vk::SemaphoreSubmitInfo::default()
        .semaphore(wait)
        // A binary semaphore's value is ignored, but the field is read by some
        // drivers; 0 is the only correct thing to put there.
        .value(0)
        .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
    let buffer_info = vk::CommandBufferSubmitInfo::default().command_buffer(buffer);
    let signal_info = vk::SemaphoreSubmitInfo::default()
        .semaphore(signal)
        .value(0)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .wait_semaphore_infos(std::slice::from_ref(&wait_info))
        .command_buffer_infos(std::slice::from_ref(&buffer_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal_info));
    // SAFETY: `buffer` is recorded, both semaphores are live, and every array
    // the submit points at outlives the call. The guard makes the queue
    // exclusive, as Vulkan requires.
    let _queue = runtime.submission();
    match unsafe { runtime.device().queue_submit2(runtime.queue(family), &[submit], fence) } {
        Ok(()) => true,
        Err(e) => {
            tracing::error!(family = family.name(), "vulkan: a frame submit failed ({e})");
            false
        }
    }
}

/// Waits for the device to finish everything queued on `family`
/// (`ID3D12CommandQueue` with an empty submission, the "device idle" call).
pub(crate) fn wait_idle(runtime: &Runtime, family: Family) -> bool {
    // SAFETY: the queue belongs to this runtime.
    let _queue = runtime.submission();
    match unsafe { runtime.device().queue_wait_idle(runtime.queue(family)) } {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(family = family.name(), "vulkan: vkQueueWaitIdle failed ({e})");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A timeline starts at 0, and a submission that signals 1 reaches it.
    #[test]
    fn a_timeline_counts_up_with_a_submission() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if crate::vulkan::device::too_starved_to_submit() {
            return;
        }
        let Some(mut timeline) = Timeline::new(runtime, "test") else {
            return;
        };
        assert_eq!(timeline.signalled(), 0);
        assert_eq!(timeline.completed(runtime), 0);

        // An empty submission is legal and still carries the signal.
        assert!(submit(runtime, Family::Graphics, &[], Some((&mut timeline, 1))));
        assert_eq!(timeline.signalled(), 1);
        assert!(timeline.wait_for(runtime, 1, 5_000_000_000), "reaches 1");
        assert_eq!(timeline.completed(runtime), 1);
        assert!(wait_idle(runtime, Family::Graphics));

        // SAFETY: waited idle above.
        unsafe { timeline.destroy(runtime) };
    }

    /// A wait on a value nobody signals times out rather than hanging.
    #[test]
    fn a_wait_on_an_unreached_value_times_out() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let Some(mut timeline) = Timeline::new(runtime, "test") else {
            return;
        };
        assert!(
            !timeline.wait_for(runtime, 7, 1_000_000),
            "one millisecond, nothing signals 7"
        );
        // SAFETY: nothing was submitted.
        unsafe { timeline.destroy(runtime) };
    }

    /// A recorded command buffer reaches the device through a submission and
    /// its signal proves it ran.
    #[test]
    fn a_recorded_buffer_is_submitted_and_waited_for() {
        let _device_guard = super::super::device::device_test_guard();
        use super::super::cmd::Pool;

        let Some(runtime) = Runtime::get() else {
            return;
        };
        if crate::vulkan::device::too_starved_to_submit() {
            return;
        }
        let (Some(mut pool), Some(mut timeline)) = (
            Pool::new(runtime, Family::Graphics),
            Timeline::new(runtime, "test"),
        ) else {
            return;
        };

        let buffer = pool.begin(runtime).expect("a buffer");
        assert!(pool.end(runtime, buffer));
        let batch = [Batch {
            buffer,
            waits: &[],
        }];
        assert!(submit(runtime, Family::Graphics, &batch, Some((&mut timeline, 1))));
        assert!(timeline.wait_for(runtime, 1, 5_000_000_000));

        pool.give_back(buffer);
        // SAFETY: waited for above.
        unsafe {
            pool.destroy(runtime);
            timeline.destroy(runtime);
        }
    }

    /// The present path's submit: a buffer waits on one **binary** semaphore and
    /// signals another, and the host sees the signal.
    ///
    /// This is the shape `Frame::present` requires and [`submit`] cannot
    /// produce (it signals a timeline, and a timeline cannot be a
    /// `VkPresentInfoKHR` wait). Here the first semaphore is signalled by a
    /// *previous* submission, so the buffer genuinely waits, and the second is
    /// waited on by the host — the same round trip a present makes, minus the
    /// window.
    #[test]
    fn a_frame_submit_waits_on_one_binary_semaphore_and_signals_another() {
        let _device_guard = super::super::device::device_test_guard();
        use super::super::cmd::Pool;

        let Some(runtime) = Runtime::get() else {
            return;
        };
        if crate::vulkan::device::too_starved_to_submit() {
            return;
        }
        let device = runtime.device();
        let info = vk::SemaphoreCreateInfo::default();
        // SAFETY: plain creation of two binary semaphores.
        let (Some(ready), Some(done)) = (
            unsafe { device.create_semaphore(&info, None) }.ok(),
            unsafe { device.create_semaphore(&info, None) }.ok(),
        ) else {
            return;
        };
        // The fence the frame submit signals: the host waits THIS, because
        // `vkWaitSemaphores` accepts only timeline semaphores and `done`
        // is binary -- waiting `done` that way synchronises nothing, and
        // destroying the pool/semaphores right after is use-after-free on
        // the GPU timeline (the driver faults later, in the next test).
        let fence = match unsafe {
            device.create_fence(&vk::FenceCreateInfo::default(), None)
        } {
            Ok(fence) => fence,
            Err(_) => {
                // SAFETY: nothing uses the semaphores.
                unsafe {
                    device.destroy_semaphore(ready, None);
                    device.destroy_semaphore(done, None);
                }
                return;
            }
        };
        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            // SAFETY: nothing uses the semaphores or the fence.
            unsafe {
                device.destroy_semaphore(ready, None);
                device.destroy_semaphore(done, None);
                device.destroy_fence(fence, None);
            }
            return;
        };

        // A first submission signals `ready`, standing in for the image
        // acquire. Signalling a binary semaphore needs no value.
        let first = pool.begin(runtime).expect("a buffer");
        assert!(pool.end(runtime, first));
        let first_info = vk::CommandBufferSubmitInfo::default().command_buffer(first);
        let ready_signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(ready)
            .value(0)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let first_submit = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&first_info))
            .signal_semaphore_infos(std::slice::from_ref(&ready_signal));
        // SAFETY: the buffer is recorded and both handles are live.
        let queued = unsafe {
            let _queue = runtime.submission();
            device.queue_submit2(runtime.queue(Family::Graphics), &[first_submit], vk::Fence::null())
        };
        if queued.is_err() {
            eprintln!("vulkan: the priming submit failed; skipping the frame-submit check");
            // SAFETY: nothing in flight.
            unsafe {
                pool.destroy(runtime);
                device.destroy_semaphore(ready, None);
                device.destroy_semaphore(done, None);
                device.destroy_fence(fence, None);
            }
            return;
        }

        // The frame submit: wait `ready`, signal `done`.
        let second = pool.begin(runtime).expect("a buffer");
        assert!(pool.end(runtime, second));
        assert!(
            submit_frame(runtime, Family::Graphics, second, ready, done, fence),
            "the frame submit must queue"
        );

        // The host waits the fence the submit signalled — what present
        // would do with the image. (`vkWaitSemaphores` on the binary
        // `done` is invalid: timeline semaphores only. Waiting the fence
        // also proves the priming submit done, since the second submit
        // waited on its signal.)
        // SAFETY: the fence is live; the wait times out if the submit
        // never lands.
        let reached = unsafe { device.wait_for_fences(&[fence], true, 5_000_000_000) };
        assert_eq!(reached, Ok(()), "the frame submit must complete (fence signalled)");

        // SAFETY: both submissions are done (the fence was waited on).
        unsafe {
            pool.destroy(runtime);
            device.destroy_semaphore(ready, None);
            device.destroy_semaphore(done, None);
            device.destroy_fence(fence, None);
        }
    }
}


