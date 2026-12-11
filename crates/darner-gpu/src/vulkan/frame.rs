//! The frame driver: the window's surface, its swapchain, and one presented
//! frame per call.
//!
//! Every other Vulkan module is a piece -- [`device`](super::device) makes the
//! device, [`swapchain`](super::swapchain) makes the surface and the
//! swapchain, [`cmd`](super::cmd) makes command buffers,
//! [`record::present_clear_frame`](super::record::present_clear_frame) composes
//! one frame. This module is the piece that **owns** them together and runs
//! the loop the title needs: take the window's `HWND`, stand the chain up on
//! it, and present a frame each time the title asks for one.
//!
//! # Why this exists before the title's textures are Vulkan images
//!
//! The full draw path needs the title's D3D12 resources to become `VkBuffer`s
//! and `VkImage`s, which is the resource bridge and is not here yet. But the
//! present chain -- surface, swapchain, acquire, record, submit, present -- can
//! be proven **now**, on a live window, with a cleared frame. That is what
//! this module does: it is the whole chain the title's `Present` will use,
//! minus the draws in the middle. Proving it on a real `HWND` is what turns
//! "the pieces pass their own tests" into "a window opens and a frame reaches
//! the screen".
//!
//! # Ownership
//!
//! The swapchain, the frame's semaphores and the command pool have no `Drop`:
//! each is torn down by an explicit `unsafe destroy(self, runtime)` so that a
//! destroy site is visible and cannot run at a moment the GPU still reads the
//! handle. This driver therefore **owns** them explicitly -- the swapchain
//! sits in an `Option` so a rebuild can take the old one out, destroy it and
//! put a fresh one in, and [`Driver::destroy`] takes each one out and destroys
//! it in the right order (swapchain, then semaphores, then pool, then the
//! surface last).

use ash::vk;

use super::device::{Family, Runtime};
use super::record::{self, Clear};
use super::swapchain::{self, Frame, Present};

/// How many images the swapchain asks for. The title's own swapchain is a
/// triple buffer (`DARNER_SWAPCHAIN_BUFFERS=3`), so three is what the port
/// matches; the driver may give fewer or more and [`Present`] uses what it
/// got.
const IMAGES: u32 = 3;

/// One window's present chain, owned together: the surface, the swapchain, the
/// frame's semaphores and the command pool that records into it.
///
/// Made once per window ([`Driver::new`]) and used for the window's life;
/// [`Driver::present_clear`] runs one frame. A stale swapchain is handled
/// inside `present_clear` by rebuilding it on the same surface, so the caller
/// only ever holds this one object.
pub(crate) struct Driver {
    /// The window's surface, made from the title's `HWND`. Destroyed last, by
    /// [`Driver::destroy`].
    surface: vk::SurfaceKHR,
    /// The swapchain and its images. An `Option` only so a rebuild can take
    /// the old one out and destroy it before the new one is made (the surface
    /// must not briefly carry two swapchains). It is `Some` except in the
    /// middle of [`Driver::rebuild`].
    present: Option<Present>,
    /// The two binary semaphores a frame needs (acquire-signal, present-wait).
    frame: Option<Frame>,
    /// The command pool the frame's buffer is recorded from.
    pool: Option<super::cmd::Pool>,
    /// The queue family that presents (the graphics family).
    family: Family,
    /// The window's size, kept so an out-of-date swapchain is rebuilt at the
    /// same size the caller last asked for. Updated by [`Driver::resize`].
    width: u32,
    height: u32,
    /// Whether the present mode does not pace to the refresh rate (mailbox).
    uncapped: bool,
}

impl Driver {
    /// Stands the present chain up on `hwnd`, a live window handle the caller
    /// owns. `width`/`height` are the window's client size.
    ///
    /// Returns `None` (having logged why) when the card has no present path or
    /// the surface/swapchain cannot be made. The `HWND` must outlive the
    /// driver; the surface is destroyed by [`Driver::destroy`].
    ///
    /// # Safety
    ///
    /// `hwnd` must be a live window on the thread that owns it, and must
    /// outlive the returned driver.
    pub(crate) unsafe fn new(
        runtime: &Runtime,
        hwnd: isize,
        width: u32,
        height: u32,
        uncapped: bool,
    ) -> Option<Driver> {
        // A null window cannot carry a surface; say so rather than let the
        // loader make a surface on nothing.
        if hwnd == 0 {
            tracing::error!("vulkan: the frame driver was given a null window");
            return None;
        }
        // SAFETY: the caller promised `hwnd` is a live window outliving this
        // driver.
        let surface = unsafe { swapchain::create_surface(runtime, hwnd, 0) }?;
        // SAFETY: the surface was just made from this instance on this window.
        let Some(present) = (unsafe {
            swapchain::Present::new(runtime, surface, width, height, IMAGES, uncapped)
        }) else {
            tracing::error!("vulkan: the swapchain could not be made on the window");
            // SAFETY: the surface was just made and nothing else holds it.
            unsafe { swapchain::destroy_surface(runtime, surface) };
            return None;
        };
        let Some(frame) = Frame::new(runtime, present.image_count()) else {
            tracing::error!("vulkan: the frame's semaphores could not be made");
            // SAFETY: `present` is not in use.
            unsafe { present.destroy(runtime) };
            // SAFETY: the surface is ours and nothing else holds it.
            unsafe { swapchain::destroy_surface(runtime, surface) };
            return None;
        };
        let Some(pool) = super::cmd::Pool::new(runtime, Family::Graphics) else {
            tracing::error!("vulkan: the frame's command pool could not be made");
            // SAFETY: neither is in use.
            unsafe {
                frame.destroy(runtime);
                present.destroy(runtime);
            }
            // SAFETY: as above.
            unsafe { swapchain::destroy_surface(runtime, surface) };
            return None;
        };
        Some(Driver {
            surface,
            present: Some(present),
            frame: Some(frame),
            pool: Some(pool),
            family: Family::Graphics,
            width,
            height,
            uncapped,
        })
    }

    /// The surface the chain presents on, for a caller that needs to query it.
    pub(crate) fn surface(&self) -> vk::SurfaceKHR {
        self.surface
    }

    /// The format the chain presents at (may differ from what was asked).
    /// A caller making a pipeline for the acquired image needs this before
    /// it can know the pipeline's colour format; zero when there is no
    /// chain. [`Self::present_drawn`]'s caller reads it here, not from a
    /// static, so the format and the image can never disagree.
    pub(crate) fn format(&self) -> vk::Format {
        self.present
            .as_ref()
            .map(|p| p.format)
            .unwrap_or(vk::Format::UNDEFINED)
    }

    /// The extent the swapchain is presenting at, or zero when the swapchain
    /// is being rebuilt.
    pub(crate) fn extent(&self) -> vk::Extent2D {
        self.present
            .as_ref()
            .map(|p| p.extent)
            .unwrap_or(vk::Extent2D {
                width: 0,
                height: 0,
            })
    }

    /// Records and presents one frame cleared to `clear`.
    ///
    /// Returns `true` when a frame reached the screen, `false` when the
    /// swapchain was rebuilt (a resize or a stale surface) and the caller
    /// should present again, and `None` on a real failure (submit or present
    /// failed), which the caller must not treat as a shown frame.
    pub(crate) fn present_clear(&mut self, runtime: &Runtime, clear: Clear) -> Option<bool> {
        let (Some(present), Some(frame), Some(pool)) =
            (self.present.as_mut(), self.frame.as_mut(), self.pool.as_mut())
        else {
            // Only reachable if a previous rebuild failed and left the chain
            // torn down; treat as "not shown" so the caller retries.
            return Some(false);
        };
        // A zero extent is a minimised window: there is nothing to present,
        // and asking the swapchain for a zero-sized image is an error. Treat
        // it as "not shown" without touching the chain.
        if present.extent.width == 0 || present.extent.height == 0 {
            return Some(false);
        }
        match record::present_clear_frame(runtime, frame, present, self.family, pool, clear) {
            Some(true) => Some(true),
            // The swapchain is out of date: rebuild it on the same surface and
            // report "not shown, try again".
            Some(false) => {
                self.rebuild(runtime);
                Some(false)
            }
            None => None,
        }
    }

    /// Records and presents one frame whose picture is `source`, blitted into
    /// the swapchain's image.
    ///
    /// This is [`Self::present_clear`]'s sibling for a caller that already has
    /// a picture: the title's composed frame, or a texture a test uploaded.
    /// `source_from` is the layout the image is in on entry (it is moved to
    /// `TRANSFER_SRC_OPTIMAL` and left there), so the caller does not have to
    /// barrier it first.
    ///
    /// Returns `true` when a frame reached the screen, `false` when the
    /// swapchain was rebuilt and the caller should try again, and `None` on a
    /// real failure — the same contract as [`Self::present_clear`], because a
    /// caller should not have to tell the two apart.
    pub(crate) fn present_image(
        &mut self,
        runtime: &Runtime,
        source: vk::Image,
        source_from: vk::ImageLayout,
        source_extent: vk::Extent2D,
    ) -> Option<bool> {
        let (Some(present), Some(frame), Some(pool)) =
            (self.present.as_mut(), self.frame.as_mut(), self.pool.as_mut())
        else {
            return Some(false);
        };
        // A zero extent is a minimised window: nothing to present, and asking
        // the swapchain for a zero-sized image is an error.
        if present.extent.width == 0 || present.extent.height == 0 {
            return Some(false);
        }
        // Retire the previous frame on this slot before anything reuses it.
        if !frame.wait_slot_fence(runtime) {
            return None;
        }
        // Acquire the next image index.
        let index = match frame.acquire(runtime, present) {
            Ok(index) => index,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Some(false),
            Err(e) => {
                tracing::warn!("vulkan: acquiring a swapchain image failed ({e})");
                return None;
            }
        };
        let target = present.image(index);
        // Record the blit.
        let cmd = pool.begin(runtime)?;
        record::blit_frame(
            runtime,
            cmd,
            source,
            source_from,
            source_extent,
            target,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::Extent2D {
                width: present.extent.width,
                height: present.extent.height,
            },
        );
        if !pool.end(runtime, cmd) {
            tracing::error!("vulkan: a frame's command buffer did not close");
            return None;
        }
        if !frame.reset_slot_fence(runtime) {
            pool.give_back(cmd);
            return None;
        }
        // Submit: wait for the image, signal that it is drawn.
        let queued = super::sync::submit_frame(
            runtime,
            self.family,
            cmd,
            frame.wait_semaphore(),
            frame.signal_semaphore(index),
            frame.slot_fence(),
        );
        pool.give_back_fenced(cmd, frame.slot_fence());
        if !queued {
            return None;
        }
        // Present, waiting on the signal the submit just made.
        match frame.present(runtime, present, self.family) {
            Ok(()) => Some(true),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Some(false),
            Err(e) => {
                tracing::warn!("vulkan: presenting a frame failed ({e})");
                None
            }
        }
    }

    /// Records and presents one frame that is *drawn*, not cleared: the
    /// guest's clear first, then the caller's draws into the same pass.
    ///
    /// This is [`Self::present_clear`]'s sibling for the replay consumer
    /// In-process readback switch (`DARNER_VULKAN_READBACK=1`): copy
    /// the presented image to staging before present and log
    /// min/max/mean + centre pixel — ground truth for "on screen"
    /// independent of screenshot capture (Claude MSG-0650 item 1).
    fn readback_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            matches!(
                std::env::var("DARNER_VULKAN_READBACK").as_deref(),
                Ok(v) if !v.is_empty() && v != "0"
            )
        })
    }

    /// Grow-only staging buffer for the readback copy (replaced
    /// allocations leak, like the replay scratch buffers: a prior
    /// frame's copy may still be in flight when growth happens).
    fn readback_staging(
        runtime: &Runtime,
        bytes: u64,
    ) -> Option<(vk::Buffer, vk::DeviceMemory)> {
        static STAGING: std::sync::LazyLock<
            std::sync::Mutex<Option<(vk::Buffer, vk::DeviceMemory, u64)>>,
        > = std::sync::LazyLock::new(|| std::sync::Mutex::new(None));
        let device = runtime.device();
        let mut held = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((b, m, cap)) = *held
            && cap >= bytes
        {
            return Some((b, m));
        }
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: plain creation.
        let buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory = super::memory::allocate(
            runtime,
            &req,
            super::memory::Kind::Upload,
            false,
            false,
            "readback staging",
        )?;
        // SAFETY: fresh buffer, fits its requirements.
        unsafe { device.bind_buffer_memory(buffer, memory.0, 0) }.ok()?;
        *held = Some((buffer, memory.0, bytes));
        Some((buffer, memory.0))
    }

    /// Records present-src -> transfer-src, the full-image copy to
    /// staging, and back — all in the frame's own command buffer,
    /// after the drawn pass has ended (image back in PRESENT_SRC).
    fn record_readback(
        runtime: &Runtime,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Option<(vk::Buffer, vk::DeviceMemory)> {
        let bpp: u64 = match format {
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB => 4,
            _ => return None,
        };
        let bytes = u64::from(extent.width) * u64::from(extent.height) * bpp;
        let (buffer, memory) = Self::readback_staging(runtime, bytes)?;
        let device = runtime.device();
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_transfer = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let back = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .dst_access_mask(vk::AccessFlags2::empty())
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        // SAFETY: `cmd` is recording; the copy sits between the two
        // barriers and the image is live and exclusively ours.
        unsafe {
            let dep = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&to_transfer));
            device.cmd_pipeline_barrier2(cmd, &dep);
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            let dep = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&back));
            device.cmd_pipeline_barrier2(cmd, &dep);
        }
        Some((buffer, memory))
    }

    /// Logs staging statistics after the slot fence has passed
    /// (caller waits). Byte-channel stats; format named by raw id.
    fn log_readback(
        runtime: &Runtime,
        memory: vk::DeviceMemory,
        extent: vk::Extent2D,
        format: vk::Format,
    ) {
        let device = runtime.device();
        let bytes = u64::from(extent.width) * u64::from(extent.height) * 4;
        // SAFETY: staging is host-visible (Kind::Upload); the caller
        // waited the frame fence before this call.
        let Ok(mapped) = (unsafe {
            device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())
        }) else {
            return;
        };
        let (mut mn, mut mx, mut sum) = ([255u8; 4], [0u8; 4], [0u64; 4]);
        let mut n = 0u64;
        let px = unsafe { std::slice::from_raw_parts(mapped as *const u8, bytes as usize) };
        for c in px.chunks_exact(4) {
            for i in 0..4 {
                mn[i] = mn[i].min(c[i]);
                mx[i] = mx[i].max(c[i]);
                sum[i] += u64::from(c[i]);
            }
            n += 1;
        }
        let mean = [
            sum[0] / n.max(1),
            sum[1] / n.max(1),
            sum[2] / n.max(1),
            sum[3] / n.max(1),
        ];
        let ci = (((extent.height / 2) as usize) * (extent.width as usize)
            + (extent.width / 2) as usize)
            * 4;
        let center = [px[ci], px[ci + 1], px[ci + 2], px[ci + 3]];
        // SAFETY: mapping above is live.
        unsafe { device.unmap_memory(memory) };
        tracing::info!(
            "vulkan: readback {}x{} fmt={:#x} min={mn:?} max={mx:?} mean={mean:?} center={center:?}",
            extent.width,
            extent.height,
            format.as_raw()
        );
    }

    /// (Claude 1150 option (b)): replay at Present, straight into the
    /// acquired swapchain image. `record` runs inside the open pass, after
    /// the clear and before the pass ends, and returns what it recorded;
    /// the caller counts refusals from that. A consumer that records
    /// nothing (no resolvable draw) still presents the clear, exactly as
    /// [`Self::present_clear`] would.
    ///
    /// Returns `true` when a frame reached the screen, `false` when the
    /// swapchain was rebuilt and the caller should try again, and `None` on
    /// a real failure — the same contract as [`Self::present_clear`],
    /// because a caller should not have to tell the two apart.
    pub(crate) fn present_drawn<F>(
        &mut self,
        runtime: &Runtime,
        clear: Clear,
        record: F,
    ) -> Option<bool>
    where
        F: FnOnce(&Runtime, vk::CommandBuffer, vk::Extent2D) -> super::replay::ExecReport,
    {
        let (Some(present), Some(frame), Some(pool)) =
            (self.present.as_mut(), self.frame.as_mut(), self.pool.as_mut())
        else {
            return Some(false);
        };
        // A zero extent is a minimised window: nothing to present.
        if present.extent.width == 0 || present.extent.height == 0 {
            return Some(false);
        }
        // Retire the previous frame on this slot before anything reuses it.
        if !frame.wait_slot_fence(runtime) {
            return None;
        }
        let index = match frame.acquire(runtime, present) {
            Ok(index) => index,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Some(false),
            Err(e) => {
                tracing::warn!("vulkan: acquiring a swapchain image failed ({e})");
                return None;
            }
        };
        let image = present.image(index);
        let view = present.view(index);
        let extent = present.extent;
        let cmd = pool.begin(runtime)?;
        record::drawn_frame(runtime, cmd, image, view, extent, clear, |rt, c| {
            let _ = record(rt, c, extent);
        });
        let staging = if Self::readback_on() {
            Self::record_readback(runtime, cmd, image, extent, present.format)
        } else {
            None
        };
        if !pool.end(runtime, cmd) {
            tracing::error!("vulkan: a frame's command buffer did not close");
            return None;
        }
        if !frame.reset_slot_fence(runtime) {
            pool.give_back(cmd);
            return None;
        }
        let queued = super::sync::submit_frame(
            runtime,
            self.family,
            cmd,
            frame.wait_semaphore(),
            frame.signal_semaphore(index),
            frame.slot_fence(),
        );
        pool.give_back_fenced(cmd, frame.slot_fence());
        if !queued {
            return None;
        }
        if let Some((_, memory)) = staging {
            // Debug readback: wait this frame's fence, then read the
            // staging copy (still before present, same submit).
            // SAFETY: the fence was just signalled by the submit above.
            let _ = unsafe {
                runtime
                    .device()
                    .wait_for_fences(&[frame.slot_fence()], true, u64::MAX)
            };
            Self::log_readback(runtime, memory, extent, present.format);
        }
        match frame.present(runtime, present, self.family) {
            Ok(()) => Some(true),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Some(false),
            Err(e) => {
                tracing::warn!("vulkan: presenting a frame failed ({e})");
                None
            }
        }
    }

    /// Rebuilds the swapchain at the current size after a resize or a stale
    /// surface.
    ///
    /// The old `Present` is taken out and destroyed (its images and views go
    /// with it) **before** the new one is made, so the surface never carries
    /// two swapchains. The new one is made on the same surface. A rebuild that
    /// fails leaves the driver without a swapchain; the next `present_clear`
    /// reports "not shown" and this runs again, and the failure is logged, not
    /// silent.
    pub(crate) fn rebuild(&mut self, runtime: &Runtime) {
        // Take the old swapchain out and destroy it first. Wait idle
        // before destroying it: the failed present may still be queued
        // on the queue, and destroying a swapchain in use is UB.
        if let Err(e) = unsafe { runtime.device().device_wait_idle() } {
            tracing::warn!("vulkan: device idle before swapchain rebuild failed ({e})");
        }
        if let Some(old) = self.present.take() {
            // SAFETY: nothing is presenting to it or rendering into it; the
            // frame's submission that just finished has completed, and the
            // caller only rebuilds between frames.
            unsafe { old.destroy(runtime) };
        }
        // SAFETY: the surface is alive and outlives this call.
        let made = unsafe {
            swapchain::Present::new(
                runtime,
                self.surface,
                self.width,
                self.height,
                IMAGES,
                self.uncapped,
            )
        };
        match made {
            Some(present) => {
                let count = present.image_count();
                self.present = Some(present);
                if let Some(frame) = self.frame.as_mut() {
                    frame.resize_images(runtime, count);
                }
                tracing::debug!(
                    width = self.width,
                    height = self.height,
                    "vulkan: the swapchain was rebuilt"
                );
            }
            None => {
                tracing::warn!(
                    width = self.width,
                    height = self.height,
                    "vulkan: the swapchain could not be rebuilt; the frame is skipped"
                );
            }
        }
    }

    /// Tells the driver the window is now `width` by `height`. The swapchain is
    /// rebuilt on the next `present_clear` (the surface reports the new size,
    /// the next acquire returns `ERROR_OUT_OF_DATE_KHR`, and `present_clear`
    /// rebuilds).
    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
    }

    /// Destroys the whole chain in the right order: swapchain, then the frame's
    /// semaphores, then the command pool, and the surface last.
    ///
    /// Must be called before the window is destroyed and while the device is
    /// alive.
    pub(crate) fn destroy(mut self, runtime: &Runtime) {
        // Wait the device idle first: destroying the swapchain, the frame
        // semaphores/fences or the pool while a submit/present is still
        // in flight is undefined behaviour (validation: "can't be called
        // on ... that is currently in use"), and the presents just queued
        // are exactly that. Teardown is not a hot path, so the wait costs
        // nothing the caller can observe.
        if let Err(e) = unsafe { runtime.device().device_wait_idle() } {
            tracing::warn!("vulkan: device idle before driver teardown failed ({e})");
        }
        // SAFETY: the driver owns every handle and this consumes it, so each
        // is destroyed exactly once. The order matches the dependency: the
        // swapchain (which the frame presented into) before the semaphores
        // that paced it, the semaphores before the pool, and the surface last
        // of all. Nothing else is in flight: `destroy` is called between
        // frames.
        unsafe {
            if let Some(present) = self.present.take() {
                present.destroy(runtime);
            }
            if let Some(frame) = self.frame.take() {
                frame.destroy(runtime);
            }
            if let Some(mut pool) = self.pool.take() {
                pool.destroy(runtime);
            }
            swapchain::destroy_surface(runtime, self.surface);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::device::Runtime;

    /// A plain Win32 window for the test, destroyed when the returned guard
    /// drops. Kept minimal: the test only needs a real `HWND` for the surface.
    #[cfg(windows)]
    struct TestWindow(windows::Win32::Foundation::HWND);

    #[cfg(windows)]
    impl TestWindow {
        fn new(width: i32, height: i32) -> Option<TestWindow> {
            use windows::Win32::Graphics::Gdi::HBRUSH;
            use windows::Win32::System::LibraryLoader::GetModuleHandleW;
            use windows::Win32::UI::WindowsAndMessaging::{
                CreateWindowExW, RegisterClassExW, CW_USEDEFAULT, WNDCLASSEXW,
                WS_OVERLAPPEDWINDOW,
            };
            use windows::core::w;
            static CLASS: std::sync::Once = std::sync::Once::new();
            let class = w!("darner-vulkan-frame-test");
            // SAFETY: registers a plain class once and makes one window of it;
            // plain calls on windows of this thread.
            unsafe {
                let Ok(instance) = GetModuleHandleW(None) else {
                    return None;
                };
                CLASS.call_once(|| {
                    let wc = WNDCLASSEXW {
                        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                        lpfnWndProc: Some(test_proc),
                        hInstance: instance.into(),
                        hbrBackground: HBRUSH(std::ptr::null_mut()),
                        lpszClassName: class,
                        ..Default::default()
                    };
                    RegisterClassExW(&wc);
                });
                let hwnd = CreateWindowExW(
                    Default::default(),
                    class,
                    w!("vulkan frame test"),
                    WS_OVERLAPPEDWINDOW,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    width,
                    height,
                    None,
                    None,
                    Some(instance.into()),
                    None,
                )
                .ok()?;
                Some(TestWindow(hwnd))
            }
        }

        fn hwnd(&self) -> isize {
            self.0 .0 as isize
        }
    }

    #[cfg(windows)]
    impl Drop for TestWindow {
        fn drop(&mut self) {
            // SAFETY: the window is ours and this is its thread.
            unsafe {
                let _ = windows::Win32::UI::WindowsAndMessaging::DestroyWindow(self.0);
            }
        }
    }

    #[cfg(windows)]
    extern "system" fn test_proc(
        hwnd: windows::Win32::Foundation::HWND,
        message: u32,
        wparam: windows::Win32::Foundation::WPARAM,
        lparam: windows::Win32::Foundation::LPARAM,
    ) -> windows::Win32::Foundation::LRESULT {
        // SAFETY: the default handling for our window.
        unsafe {
            windows::Win32::UI::WindowsAndMessaging::DefWindowProcW(hwnd, message, wparam, lparam)
        }
    }

    /// The whole present chain on a live window: a real `HWND`, a surface from
    /// it, a swapchain, and several cleared frames presented. This is the
    /// first time `create_surface`, `Present::new` and `present_clear_frame`
    /// run against a window on this machine, not just against each other.
    #[cfg(windows)]
    #[test]
    fn a_cleared_frame_presents_on_a_real_window() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            eprintln!("skip: no Vulkan device (the card or the loader is not available)");
            return;
        };
        let Some(window) = TestWindow::new(320, 240) else {
            eprintln!("skip: a test window could not be made");
            return;
        };
        // SAFETY: the window is live and outlives the driver (dropped after).
        let Some(mut driver) = (unsafe { Driver::new(runtime, window.hwnd(), 320, 240, true) })
        else {
            panic!("the frame driver could not stand up on a real window");
        };
        let clear = Clear::colour([0.0, 1.0, 0.0, 1.0]);
        let mut shown = 0u32;
        // Present a handful of frames. A swapchain rebuild (a stale surface,
        // common right after creation on some drivers) returns `Some(false)`
        // and is retried; a `None` is a real failure and fails the test.
        for _ in 0..8 {
            match driver.present_clear(runtime, clear) {
                Some(true) => shown += 1,
                Some(false) => continue,
                None => panic!("a cleared frame failed to submit or present"),
            }
            if shown >= 3 {
                break;
            }
        }
        println!(
            "frame driver: {shown} cleared frames presented on a live window ({}x{})",
            driver.extent().width,
            driver.extent().height
        );
        assert!(
            shown >= 3,
            "expected at least 3 presented frames on a live window, got {shown}"
        );
        driver.destroy(runtime);
    }

    /// **The first frame whose picture came through the texture path.**
    ///
    /// A texture is created the way a title's would be (a `Desc`), pixels are
    /// staged into it by [`resource::upload_image`] — the same function the
    /// resource bridge will call for every title texture — and the result is
    /// blitted to a real window and presented.
    ///
    /// This is the whole chain in one test: `Desc` -> `VkImage` -> bytes ->
    /// `VkImage` -> swapchain -> screen. What it is **not** is the game: no
    /// guest shader ran and no draw from the title reached it. It proves the
    /// path a title's texture will take, end to end, on this machine.
    #[cfg(windows)]
    #[test]
    fn a_frame_whose_picture_came_through_the_texture_path_presents() {
        let _device_guard = super::super::device::device_test_guard();
        use super::super::memory::Kind;
        use super::super::resource::{
            self, Desc, Resource, DIMENSION_TEXTURE2D, FLAG_ALLOW_RENDER_TARGET,
        };
        use super::super::suballoc::Allocator;

        let Some(runtime) = Runtime::get() else {
            eprintln!("skip: no Vulkan device (the card or the loader is not available)");
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let Some(window) = TestWindow::new(320, 240) else {
            eprintln!("skip: a test window could not be made");
            return;
        };
        // SAFETY: the window is live and outlives the driver (dropped after).
        let Some(mut driver) = (unsafe { Driver::new(runtime, window.hwnd(), 320, 240, true) })
        else {
            panic!("the frame driver could not stand up on a real window");
        };

        let allocator = Allocator::new(runtime);
        let (width, height, texel) = (16u32, 16u32, 4u64);
        // 28 = R8G8B8A8_UNORM, as the title's colour targets arrive.
        let (resource, slot) = resource::create(
            runtime,
            &allocator,
            &Desc {
                dimension: DIMENSION_TEXTURE2D,
                alignment: 0,
                width: u64::from(width),
                height,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: 28,
                sample_count: 1,
                flags: FLAG_ALLOW_RENDER_TARGET,
            },
            Kind::Default,
            false,
        )
        .expect("a texture the way a title's arrives");
        let image = match resource {
            Resource::Image { image, .. } => image,
            Resource::Buffer { .. } => panic!("a texture desc must make an image"),
        };

        // Four quadrants, so the picture on screen is unmistakably this data
        // and not a clear colour that happened to be there.
        let mut source = Vec::with_capacity((width * height) as usize * texel as usize);
        for y in 0..height {
            for x in 0..width {
                let (r, g, b) = match (x < width / 2, y < height / 2) {
                    (true, true) => (0xff, 0x00, 0x00),   // top left red
                    (false, true) => (0x00, 0xff, 0x00),  // top right green
                    (true, false) => (0x00, 0x00, 0xff),  // bottom left blue
                    (false, false) => (0xff, 0xff, 0x00), // bottom right yellow
                };
                source.extend_from_slice(&[r, g, b, 0xff]);
            }
        }
        // SAFETY: the image was made for TRANSFER_DST and nothing else is
        // using it.
        let uploaded =
            unsafe { resource::upload_image(runtime, &allocator, image, width, height, texel, &source) };
        assert!(uploaded, "the upload should have run to completion");

        let extent = vk::Extent2D { width, height };
        let mut shown = 0u32;
        for _ in 0..8 {
            match driver.present_image(
                runtime,
                image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                extent,
            ) {
                Some(true) => shown += 1,
                Some(false) => continue,
                None => panic!("a textured frame failed to submit or present"),
            }
            if shown >= 3 {
                break;
            }
        }
        println!(
            "texture path: {shown} frames of an uploaded {width}x{height} texture presented on a live window"
        );
        assert!(
            shown >= 3,
            "expected at least 3 presented frames of an uploaded texture, got {shown}"
        );

        driver.destroy(runtime);
        // SAFETY: the driver is destroyed, so nothing is reading the image.
        unsafe { resource::destroy(runtime, &allocator, resource, slot) };
    }
}
