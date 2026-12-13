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
    /// The last drawn frame, retained so an empty-stream present can
    /// re-present it instead of flashing the clear colour (flicker guard
    /// in `present_drawn`). Made lazily at the swapchain's extent/format.
    retained: Option<Retained>,
}

/// The retained copy of the last drawn swapchain frame.
struct Retained {
    image: vk::Image,
    memory: vk::DeviceMemory,
    extent: vk::Extent2D,
    format: vk::Format,
    /// Whether a drawn frame has been copied in yet.
    filled: bool,
    /// Whether the one-time UNDEFINED → GENERAL transition has run.
    general: bool,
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
            retained: None,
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
    /// Readback interval in frames: `DARNER_VULKAN_READBACK=N` copies
    /// every Nth frame (the per-frame fence wait otherwise serializes
    /// the pipeline and starves phase advancement in short windows);
    /// `=1`/bare = every frame; unset/0 = off.
    fn readback_interval() -> u64 {
        static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *N.get_or_init(|| match std::env::var("DARNER_VULKAN_READBACK").as_deref() {
            Ok("1" | "true" | "on" | "yes") => 1,
            Ok(v) => v.trim().parse().unwrap_or(0),
            Err(_) => 0,
        })
    }

    fn readback_on() -> bool {
        Self::readback_interval() > 0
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
        // Optional visual evidence from the very same pixels as the statistics.
        // Keep only the latest sampled frame, including when it goes black again.
        let snapshot = std::env::var_os("DARNER_VULKAN_READBACK_PNG")
            .filter(|path| !path.is_empty())
            .map(|path| {
                let bgra = matches!(format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
                (path, crate::screenshot::swapchain_png(extent.width, extent.height, bgra, px))
            });
        // SAFETY: mapping above is live.
        unsafe { device.unmap_memory(memory) };
        if let Some((path, png)) = snapshot
            && let Err(error) = std::fs::write(&path, png)
        {
            tracing::warn!(?path, %error, "vulkan: readback PNG could not be saved");
        }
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
        let Self {
            present,
            frame,
            pool,
            retained,
            family,
            ..
        } = self;
        let family = *family;
        let (Some(present), Some(frame), Some(pool)) =
            (present.as_mut(), frame.as_mut(), pool.as_mut())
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
        let mut drawn_here = 0u32;
        record::drawn_frame(runtime, cmd, image, view, extent, clear, |rt, c| {
            drawn_here = record(rt, c, extent).drawn;
        });
        if Self::hold_last_frame_on() {
            Self::hold_step(
                runtime,
                cmd,
                image,
                extent,
                present.format,
                drawn_here,
                retained,
            );
        }
        let staging = if Self::readback_on()
            && {
                static SEQ: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    % Self::readback_interval()
                    == 0
            } {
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
            family,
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
        match frame.present(runtime, present, family) {
            Ok(()) => Some(true),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Some(false),
            Err(e) => {
                tracing::warn!("vulkan: presenting a frame failed ({e})");
                None
            }
        }
    }

    /// Whether an empty-stream present re-presents the last drawn frame
    /// instead of the clear colour (`DARNER_VULKAN_HOLD_LAST_FRAME=0`
    /// restores the clear-only frame for A/B).
    fn hold_last_frame_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("DARNER_VULKAN_HOLD_LAST_FRAME").as_deref(),
                Ok("0" | "false" | "off" | "no")
            )
        })
    }

    fn drop_retained(&mut self, runtime: &Runtime) {
        if let Some(r) = self.retained.take() {
            // SAFETY: the driver owns the image; `destroy` waits idle first.
            unsafe {
                runtime.device().destroy_image(r.image, None);
                super::memory::free(runtime, r.memory);
            }
        }
    }

    fn make_retained(
        runtime: &Runtime,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Option<Retained> {
        let device = runtime.device();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation.
        let image = unsafe { device.create_image(&info, None) }.ok()?;
        let req = unsafe { device.get_image_memory_requirements(image) };
        let Some((memory, _)) = super::memory::allocate(
            runtime,
            &req,
            super::memory::Kind::Default,
            false,
            false,
            "hold-retained",
        ) else {
            // SAFETY: the image was just made and is ours.
            unsafe { device.destroy_image(image, None) };
            return None;
        };
        // SAFETY: requirements queried before binding.
        if unsafe { device.bind_image_memory(image, memory, 0) }.is_err() {
            // SAFETY: both handles are ours and unused yet.
            unsafe {
                device.destroy_image(image, None);
                super::memory::free(runtime, memory);
            }
            return None;
        }
        Some(Retained {
            image,
            memory,
            extent,
            format,
            filled: false,
            general: false,
        })
    }

    fn hold_barrier(
        runtime: &Runtime,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        let dependency = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&barrier));
        // SAFETY: `cmd` is recording and the barrier names a live image.
        unsafe { runtime.device().cmd_pipeline_barrier2(cmd, &dependency) };
    }

    /// Flicker guard: guest presents sometimes drain an empty stream
    /// (drawn=0) between drawn frames; presenting the clear colour then
    /// flashes black. Retain each drawn frame and copy it over empty
    /// presents instead. No-op until the first drawn frame exists.
    fn hold_step(
        runtime: &Runtime,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        extent: vk::Extent2D,
        format: vk::Format,
        drawn: u32,
        retained: &mut Option<Retained>,
    ) {
        let stale = match retained {
            Some(r) => r.extent != extent || r.format != format,
            None => true,
        };
        if stale {
            if let Some(old) = retained.take() {
                let device = runtime.device();
                // SAFETY: the previous submit is fence-complete (slot wait
                // at the top of `present_drawn`) before anything reuses it.
                unsafe {
                    device.destroy_image(old.image, None);
                    super::memory::free(runtime, old.memory);
                }
            }
            *retained = Self::make_retained(runtime, extent, format);
        }
        let Some(r) = retained.as_mut() else {
            return;
        };
        let device = runtime.device();
        let copy = vk::ImageCopy::default()
            .src_subresource(
                vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                    ..Default::default()
                },
            )
            .dst_subresource(
                vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                    ..Default::default()
                },
            )
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        if !r.general {
            Self::hold_barrier(
                runtime,
                cmd,
                r.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::empty(),
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
            );
            r.general = true;
        }
        if drawn > 0 {
            Self::hold_barrier(
                runtime,
                cmd,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            // SAFETY: layouts match the copy; both images are live.
            unsafe {
                device.cmd_copy_image(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    r.image,
                    vk::ImageLayout::GENERAL,
                    &[copy],
                )
            };
            Self::hold_barrier(
                runtime,
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::empty(),
            );
            r.filled = true;
        } else if r.filled {
            Self::hold_barrier(
                runtime,
                cmd,
                image,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            // SAFETY: layouts match the copy; both images are live.
            unsafe {
                device.cmd_copy_image(
                    cmd,
                    r.image,
                    vk::ImageLayout::GENERAL,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[copy],
                )
            };
            Self::hold_barrier(
                runtime,
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::empty(),
            );
        }
    }

    /// Segmented debug present switch (`DARNER_VULKAN_DRAW_READBACK=1`).
    pub(crate) fn segmented_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            matches!(
                std::env::var("DARNER_VULKAN_DRAW_READBACK").as_deref(),
                Ok(v) if !v.is_empty() && v != "0"
            )
        })
    }

    /// Per-draw readback segmentation (Claude MSG-0650 item 4):
    /// replay one draw per rendering segment into the acquired
    /// image, copying the centre 64x64 region to staging after
    /// each segment in the same submit, then log centre pixel +
    /// changed-vs-previous per segment after the fence. Names the
    /// first draw that changes the picture (or proves none do).
    /// Debug only; segment cap 64.
    pub(crate) fn present_segmented<F>(
        &mut self,
        runtime: &Runtime,
        clear: Clear,
        mut record: F,
    ) -> Option<super::replay::ExecReport>
    where
        F: FnMut(
            &Runtime,
            vk::CommandBuffer,
            vk::Extent2D,
            Option<(u32, u32)>,
        ) -> super::replay::ExecReport,
    {
        let (Some(present), Some(frame), Some(pool)) =
            (self.present.as_mut(), self.frame.as_mut(), self.pool.as_mut())
        else {
            return None;
        };
        if present.extent.width == 0 || present.extent.height == 0 {
            return None;
        }
        if !frame.wait_slot_fence(runtime) {
            return None;
        }
        let index = match frame.acquire(runtime, present) {
            Ok(index) => index,
            Err(_) => return None,
        };
        let image = present.image(index);
        let view = present.view(index);
        let extent = present.extent;
        let device = runtime.device();
        let seg_w = extent.width.min(64);
        let seg_h = extent.height.min(64);
        let seg_bytes = u64::from(seg_w) * u64::from(seg_h) * 4;
        let (staging_buf, staging_mem) = Self::readback_staging(runtime, seg_bytes * 64)?;
        let cmd = pool.begin(runtime)?;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL (as drawn_frame).
        let to_colour = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let dependency =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_colour));
        // SAFETY: `cmd` is recording and the barrier names a live image.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        let centre_x = ((extent.width - seg_w) / 2) as i32;
        let centre_y = ((extent.height - seg_h) / 2) as i32;
        let mut total = super::replay::ExecReport::default();
        let mut seg = 0u32;
        loop {
            let colour = record::Colour {
                view,
                resolve: vk::ImageView::null(),
                load: if seg == 0 {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                },
                store: vk::AttachmentStoreOp::STORE,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                clear: vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear.colour,
                    },
                },
            };
            record::begin_rendering(runtime, cmd, area, &[colour], None);
            record::set_viewport(
                runtime,
                cmd,
                0.0,
                0.0,
                extent.width as f32,
                extent.height as f32,
                0.0,
                1.0,
            );
            record::set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
            let rep = record(runtime, cmd, extent, Some((seg, seg + 1)));
            record::end_rendering(runtime, cmd);
            total.drawn += rep.drawn;
            total.solid_replaced += rep.solid_replaced;
            total.refused += rep.refused;
            total.not_recorded += rep.not_recorded;
            total.clears_replayed += rep.clears_replayed;
            total.pushes_replayed += rep.pushes_replayed;
            total.roots_written += rep.roots_written;
            total.skipped_refused_dispatches += rep.skipped_refused_dispatches;
            total.suppressed += rep.suppressed;
            total.approximate |= rep.approximate;
            if total.first_draw_pipeline.is_none() {
                total.first_draw_pipeline = rep.first_draw_pipeline.clone();
            }
            seg += 1;
            // No early break on an empty segment: a blocked draw
            // (draw_block_reason) also reports an empty segment, and
            // suppressed counts out-of-window draws either way. The
            // 64-segment cap bounds the debug path; trailing
            // identical segments log changed=0% harmlessly.
            // Centre copy to this segment's staging slice.
            let to_transfer = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);
            let back = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range);
            // SAFETY: pass ended above; barriers + copy ride this
            // same recording command buffer.
            unsafe {
                let dep = vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&to_transfer));
                device.cmd_pipeline_barrier2(cmd, &dep);
                let region = vk::BufferImageCopy::default()
                    .buffer_offset((seg - 1) as u64 * seg_bytes)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D {
                        x: centre_x,
                        y: centre_y,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: seg_w,
                        height: seg_h,
                        depth: 1,
                    });
                device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging_buf,
                    &[region],
                );
                let dep = vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&back));
                device.cmd_pipeline_barrier2(cmd, &dep);
            }
            if seg >= 64 {
                break;
            }
        }
        // COLOR_ATTACHMENT -> PRESENT_SRC (as drawn_frame).
        let from_colour = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .dst_access_mask(vk::AccessFlags2::empty())
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let dependency =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&from_colour));
        // SAFETY: `cmd` is recording and the barrier names a live image.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
        if !pool.end(runtime, cmd) {
            tracing::error!("vulkan: a segmented frame's command buffer did not close");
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
        // SAFETY: the fence was just signalled by the submit above.
        let _ = unsafe {
            runtime
                .device()
                .wait_for_fences(&[frame.slot_fence()], true, u64::MAX)
        };
        Self::log_segments(runtime, staging_mem, seg, seg_w, seg_h, seg_bytes);
        match frame.present(runtime, present, self.family) {
            Ok(()) => Some(total),
            Err(_) => None,
        }
    }

    /// Per-segment centre-region stats from the segmented staging
    /// buffer: centre pixel, mean, and % bytes changed vs the
    /// previous segment (the per-draw dump Claude asked for).
    fn log_segments(
        runtime: &Runtime,
        memory: vk::DeviceMemory,
        segs: u32,
        seg_w: u32,
        seg_h: u32,
        seg_bytes: u64,
    ) {
        let device = runtime.device();
        let total_bytes = seg_bytes * u64::from(segs.max(1));
        // SAFETY: staging is host-visible; caller waited the fence.
        let Ok(mapped) = (unsafe {
            device.map_memory(memory, 0, total_bytes, vk::MemoryMapFlags::empty())
        }) else {
            return;
        };
        let px = unsafe { std::slice::from_raw_parts(mapped as *const u8, total_bytes as usize) };
        let sb = seg_bytes as usize;
        let mut prev: Option<&[u8]> = None;
        for s in 0..segs as usize {
            let slice = &px[s * sb..(s + 1) * sb];
            let ci = (((seg_h / 2) as usize) * (seg_w as usize) + (seg_w / 2) as usize) * 4;
            let center = [slice[ci], slice[ci + 1], slice[ci + 2], slice[ci + 3]];
            let changed_pct = match prev {
                Some(p) => {
                    let diff = p.iter().zip(slice.iter()).filter(|(a, b)| a != b).count();
                    100.0 * diff as f64 / slice.len().max(1) as f64
                }
                None => 100.0,
            };
            let mut sum = [0u64; 4];
            let mut n = 0u64;
            for c in slice.chunks_exact(4) {
                for i in 0..4 {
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
            tracing::info!(
                "vulkan: drawseg seg={s} center={center:?} mean={mean:?} changed_vs_prev={changed_pct:.2}%"
            );
            prev = Some(slice);
        }
        // SAFETY: mapping above is live.
        unsafe { device.unmap_memory(memory) };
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
        self.drop_retained(runtime);
        // SAFETY: see above; the retained image is ours and now idle.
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
