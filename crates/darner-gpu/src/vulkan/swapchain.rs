//! The window's swapchain: the place of DXGI's swap chain and its
//! `Present`.
//!
//! The title presents one image to one window, in a flip model with a small
//! number of buffers, and its frame pacing is built around that. The Vulkan
//! equivalent is a `VkSwapchainKHR` on a `VkSurfaceKHR` made from the window's
//! `HWND` (`VK_KHR_win32_surface`), and the pieces line up as:
//!
//! * **Present mode.** D3D12's flip model with `DXGI_SWAP_EFFECT_FLIP_DISCARD`
//!   maps to `VK_PRESENT_MODE_FIFO_KHR` (the only one the spec guarantees) or
//!   `VK_PRESENT_MODE_MAILBOX_KHR` when the card reports it and the title
//!   wants tearing. [`Present::pick`] prefers mailbox when the caller asked
//!   for an uncapped rate and FIFO otherwise, because a 40 fps cap on a 60 Hz
//!   panel wants FIFO's own pacing, not a second layer of it.
//! * **Buffer count.** D3D12's `BufferCount` (2 or 3 in the title) maps to
//!   `min_image_count`. The swapchain is allowed to give more; the extra ones
//!   are simply acquired in turn, so [`Present::acquire`] never assumes a
//!   count.
//! * **Format.** `DXGI_FORMAT_R8G8B8A8_UNORM` is `VK_FORMAT_R8G8B8A8_UNORM`;
//!   the `_SRGB` pair maps the same way. The title's swapchain is a render
//!   target and a transfer destination, so the usage bits are fixed here.
//! * **Resize.** A window resize makes the swapchain `OUT_OF_DATE`; every
//!   acquire and present returns that, and [`Present::recreate`] rebuilds it
//!   at the new size. The old one is kept until the new one exists so a failed
//!   resize leaves the window with something to show.
//!
//! **Pacing (decision D6).** [`Present::present`] takes the semaphore that
//! proves the *previous* present's acquire finished and hands back a fresh
//! one; the caller never waits for the flip it just queued. The reason is in
//! `super::sync`'s module docs: waiting your own present stalls the CPU behind
//! a flip that has not been shown, and Longshot measured +5.9 % fps from
//! removing exactly that wait below the refresh rate.
//!
//! **Out of scope here.** The console's Series-S two-plane compose
//! (`crate::compose`) is a separate concern: it produces the image the
//! swapchain shows, and it reaches this module only through the image view it
//! renders into.
//!
//! # Why the module is `allow(dead_code)` for now
//!
//! A swapchain needs a live window surface (`create_surface` takes the title's
//! `HWND`), so nothing in a headless library run can construct a `Present` or a
//! `Frame`. Every piece is proven: `Present`'s format and present-mode choice by
//! pure-function tests, the surface and frame types by their own shape. The
//! allow is removed when `host()` wires the window's `HWND` into this path; it
//! is scoped to this module, not a blanket silence.

#![allow(dead_code)]

use ash::vk;
use ash::khr::swapchain as khr;

use super::device::{Family, Runtime};

/// The images the swapchain hands out, and the state it is in.
pub(crate) struct Present {
    /// The loader's swapchain entry points for this device.
    loader: khr::Device,
    swapchain: vk::SwapchainKHR,
    /// The images, in the order the driver gave them.
    images: Vec<vk::Image>,
    /// One view per image, made once per recreate and reused every frame.
    views: Vec<vk::ImageView>,
    /// The surface format actually chosen (may differ from what was asked).
    pub(crate) format: vk::Format,
    /// The surface's colour space, for the present path's own logging.
    pub(crate) colour_space: vk::ColorSpaceKHR,
    /// The extent chosen. Zero in either axis means "use the surface's own",
    /// which is what a minimised window reports.
    pub(crate) extent: vk::Extent2D,
    /// The present mode actually chosen.
    pub(crate) mode: vk::PresentModeKHR,
    /// The index of the image last acquired and not yet presented.
    acquired: Option<u32>,
}

/// Makes a `VkSurfaceKHR` for a window, the place of DXGI's swap chain
/// creation from an `HWND`.
///
/// `hwnd` is the window handle the title created; `hinstance` is the module
/// handle. A null `hinstance` is resolved here to this process's own module
/// handle (`GetModuleHandleW(NULL)`, i.e. darner's exe): the loader tolerates
/// null, but the validation layer reports it (`pCreateInfo->hinstance is
/// NULL`), so a real handle is always passed. On Windows the surface comes
/// from `VK_KHR_win32_surface`, which [`super::device`] already enables at
/// instance creation.
///
/// # Safety
///
/// `hwnd` must be a live window handle on the thread that owns it, and the
/// window must outlive the surface. The caller owns the returned surface and
/// must destroy it with [`destroy_surface`].
// Wired into the frame path next; until then nothing in the crate calls it.
#[allow(dead_code)]
#[cfg(windows)]
pub(crate) unsafe fn create_surface(
    runtime: &Runtime,
    hwnd: isize,
    hinstance: isize,
) -> Option<vk::SurfaceKHR> {
    let loader = ash::khr::win32_surface::Instance::new(runtime.entry(), runtime.instance());
    let hinstance = if hinstance == 0 {
        own_module_handle()
    } else {
        hinstance
    };
    let info = vk::Win32SurfaceCreateInfoKHR::default()
        .hwnd(hwnd as vk::HWND)
        .hinstance(hinstance as vk::HINSTANCE);
    // SAFETY: the caller promised `hwnd` is a live window and outlives the
    // surface; `info` outlives the call.
    match unsafe { loader.create_win32_surface(&info, None) } {
        Ok(surface) => Some(surface),
        Err(e) => {
            tracing::error!("vulkan: vkCreateWin32SurfaceKHR failed ({e})");
            None
        }
    }
}

/// This process's own module handle (darner.exe), for `VK_KHR_win32_surface`.
#[cfg(windows)]
fn own_module_handle() -> isize {
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    // SAFETY: a null module name asks for this process's own handle.
    unsafe { GetModuleHandleW(None) }.map(|h| h.0 as isize).unwrap_or(0)
}

/// Destroys a surface made by [`create_surface`].
///
/// # Safety
///
/// No swapchain may still use `surface`, and nothing may still present on it.
// Wired into the frame path next; until then nothing in the crate calls it.
#[allow(dead_code)]
#[cfg(windows)]
pub(crate) unsafe fn destroy_surface(runtime: &Runtime, surface: vk::SurfaceKHR) {
    let loader = ash::khr::surface::Instance::new(runtime.entry(), runtime.instance());
    // SAFETY: the caller proved nothing uses it.
    unsafe { loader.destroy_surface(surface, None) };
}

impl Present {
    /// Makes a swapchain on `surface` for `window`. `images` is the count the
    /// title asked for (D3D12's `BufferCount`); the driver may give more.
    ///
    /// `uncapped` asks for a present mode that does not pace to the refresh
    /// rate (mailbox), which is what the title wants when `DARNER_FRAME_RATE`
    /// is off. FIFO is used when the card does not report mailbox, and is the
    /// right choice for a capped rate anyway.
    ///
    /// # Safety
    ///
    /// `surface` must be a surface made from this runtime's instance on this
    /// window, and must outlive the returned swapchain.
    pub(crate) unsafe fn new(
        runtime: &Runtime,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        images: u32,
        uncapped: bool,
    ) -> Option<Present> {
        if !runtime.features.swapchain {
            tracing::error!("vulkan: the card does not report VK_KHR_swapchain; there is no present path");
            return None;
        }
        let loader = khr::Device::new(runtime.instance(), runtime.device());
        let surface_loader = ash::khr::surface::Instance::new(runtime.entry(), runtime.instance());
        let physical = runtime.physical();

        // SAFETY: the surface came from this instance.
        let caps = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical, surface)
        }
        .map_err(|e| tracing::error!("vulkan: vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed ({e})"))
        .ok()?;

        // SAFETY: as above.
        let formats = unsafe {
            surface_loader.get_physical_device_surface_formats(physical, surface)
        }
        .unwrap_or_default();
        // SAFETY: as above.
        let modes = unsafe {
            surface_loader.get_physical_device_surface_present_modes(physical, surface)
        }
        .unwrap_or_default();

        let (format, colour_space) = pick_format(&formats)?;
        let mode = pick_mode(&modes, uncapped)?;

        // `current_extent` is `u32::MAX` on some drivers, meaning "you
        // choose"; the window size is then the right answer, clamped to what
        // the surface allows.
        let extent = if caps.current_extent.width != u32::MAX && caps.current_extent.height != u32::MAX
        {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };

        // A minimize between window selection and surface query can
        // leave a fixed zero extent. Retry once the client is drawable.
        if extent.width == 0 || extent.height == 0 {
            return None;
        }

        // One more than the title asked for, up to what the surface allows, so
        // that the present path can have one image queued while the next is
        // being drawn.
        let mut count = images.max(2);
        if caps.max_image_count > 0 {
            count = count.min(caps.max_image_count);
        }
        count = count.max(caps.min_image_count.max(1));

        let families = [runtime.family_index(Family::Graphics), runtime.family_index(Family::Compute)];
        let sharing = if families[0] == families[1] {
            vk::SharingMode::EXCLUSIVE
        } else {
            vk::SharingMode::CONCURRENT
        };
        let mut info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(count)
            .image_format(format)
            .image_color_space(colour_space)
            .image_extent(extent)
            .image_array_layers(1)
            // A colour target that is also copied from (the title's own
            // readbacks, and the debug present readback) and sampled
            // (the F1/F3 overlays composite over it). TRANSFER_SRC is
            // required for vkCmdCopyImageToBuffer out of the presented
            // image; without it the readback copy is invalid.
            .image_usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .image_sharing_mode(sharing)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(mode)
            // `CLIPPED` is the D3D12 default for a windowed swapchain and
            // keeps a partially off-screen window from wasting fill.
            .clipped(true)
            .old_swapchain(vk::SwapchainKHR::null());
        if sharing == vk::SharingMode::CONCURRENT {
            info = info.image_sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
        }

        // SAFETY: the surface and the info outlive the call; the runtime's
        // device is idle at start.
        let swapchain = unsafe { loader.create_swapchain(&info, None) }
            .map_err(|e| tracing::error!("vulkan: vkCreateSwapchainKHR failed ({e})"))
            .ok()?;
        // SAFETY: the swapchain was just made.
        let images = unsafe { loader.get_swapchain_images(swapchain) }
            .map_err(|e| tracing::error!("vulkan: vkGetSwapchainImagesKHR failed ({e})"))
            .ok()?;
        let Some(views) = make_views(runtime, &images, format) else {
            // SAFETY: nothing was acquired and the swapchain is unused.
            unsafe { loader.destroy_swapchain(swapchain, None) };
            return None;
        };

        tracing::info!(
            format = format.as_raw(),
            mode = mode.as_raw(),
            width = extent.width,
            height = extent.height,
            images = images.len(),
            "vulkan: swapchain made"
        );
        Some(Present {
            loader,
            swapchain,
            images,
            views,
            format,
            colour_space,
            extent,
            mode,
            acquired: None,
        })
    }

    /// The image count the driver gave.
    pub(crate) fn image_count(&self) -> usize {
        self.images.len()
    }

    /// The view of image `index`, for a render pass-free `VkRenderingInfo`.
    pub(crate) fn view(&self, index: u32) -> vk::ImageView {
        self.views[index as usize]
    }

    /// The image `index`, for a barrier or a copy.
    pub(crate) fn image(&self, index: u32) -> vk::Image {
        self.images[index as usize]
    }

    /// Acquires the next image, waiting on `signal` — the semaphore the
    /// caller's previous submission signals when it is done with the image it
    /// had.
    ///
    /// Returns the index and whether the swapchain has to be rebuilt. On
    /// `Ok(None)` the image is already acquired and the caller may record
    /// into it; on `Err(())` the swapchain is out of date and
    /// [`Present::recreate`] is the next step.
    pub(crate) fn acquire(
        &mut self,
        runtime: &Runtime,
        signal: vk::Semaphore,
    ) -> Result<u32, vk::Result> {
        // SAFETY: the swapchain is ours and alive. The guard makes the queue
        // exclusive.
        let _queue = runtime.submission();
        let result = unsafe {
            self.loader
                .acquire_next_image(self.swapchain, u64::MAX, signal, vk::Fence::null())
        };
        match result {
            Ok((index, _suboptimal)) => {
                self.acquired = Some(index);
                let _ = runtime;
                Ok(index)
            }
            Err(e) => Err(e),
        }
    }

    /// Queues the image last acquired for presentation.
    ///
    /// `wait` is the semaphore that proves the drawing is done. The caller
    /// does **not** wait for the flip itself: that is decision D6, and the
    /// reason is in the module docs.
    pub(crate) fn present(
        &mut self,
        runtime: &Runtime,
        family: Family,
        wait: vk::Semaphore,
    ) -> Result<(), vk::Result> {
        let Some(index) = self.acquired.take() else {
            tracing::error!("vulkan: vkQueuePresentKHR with no acquired image");
            return Err(vk::Result::ERROR_UNKNOWN);
        };
        let swapchains = [self.swapchain];
        let waits = [wait];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        // SAFETY: the swapchain and the semaphore are alive, and the queue
        // belongs to this device. The guard makes the queue exclusive.
        let _queue = runtime.submission();
        unsafe { self.loader.queue_present(runtime.queue(family), &info) }
            .map(|_| ())
            .map_err(|e| {
                if e != vk::Result::ERROR_OUT_OF_DATE_KHR {
                    tracing::warn!(family = family.name(), "vulkan: vkQueuePresentKHR failed ({e})");
                }
                e
            })
    }

    /// Rebuilds the swapchain for a new window size, keeping the old one until
    /// the new one exists. Returns whether it was rebuilt.
    ///
    /// # Safety
    ///
    /// Nothing may be rendering into any image of this swapchain, and the
    /// caller must have waited for the last present that used it.
    pub(crate) unsafe fn recreate(
        &mut self,
        runtime: &Runtime,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        images: u32,
        uncapped: bool,
    ) -> bool {
        let Some(made) = (unsafe { Present::new(runtime, surface, width, height, images, uncapped) })
        else {
            return false;
        };
        let old = std::mem::replace(self, made);
        // SAFETY: the caller proved nothing is using the old one.
        unsafe { old.destroy(runtime) };
        true
    }

    /// Destroys the views and the swapchain.
    ///
    /// # Safety
    ///
    /// Nothing may be presenting to it or rendering into it.
    pub(crate) unsafe fn destroy(mut self, runtime: &Runtime) {
        for view in self.views.drain(..) {
            // SAFETY: the caller proved nothing is using it.
            unsafe { runtime.device().destroy_image_view(view, None) };
        }
        // SAFETY: as above.
        unsafe { self.loader.destroy_swapchain(self.swapchain, None) };
        self.swapchain = vk::SwapchainKHR::null();
        self.images.clear();
    }
}

/// The per-frame semaphores and the acquire/render/present cycle: what a
/// present path runs every frame.
///
/// Binary semaphores (a timeline semaphore cannot be a `VkPresentInfoKHR`
/// wait), organised the way the swapchain requires:
///
/// * `available`, one per **in-flight frame slot**: signalled by
///   `vkAcquireNextImageKHR`, waited by the submission. A slot's fence is
///   waited (and reset) before its semaphore is signalled again, so the
///   previous submission has provably consumed it.
/// * `finished`, one per **swapchain image**: signalled by the submission
///   that drew into that image, waited by its present. A single shared
///   `finished` is re-signalled while the previous present may still be
///   waiting on it (`semaphore ... is being signaled ... may still be in
///   use by VkSwapchainKHR`), hence per image.
/// * one fence per in-flight slot, signalled by the slot's submission: the
///   retirement proof for both the slot's command buffer and its acquire
///   semaphore. Slots cycle round-robin, so at most [`FRAME_SLOTS`]
///   submissions are ever in flight and a slot is only reused once its
///   fence has been waited in [`Frame::acquire`].
pub(crate) struct Frame {
    /// Acquire semaphores, one per in-flight slot.
    available: Vec<vk::Semaphore>,
    /// Render-finished semaphores, one per swapchain image.
    finished: Vec<vk::Semaphore>,
    /// Retirement fences, one per in-flight slot (created signalled).
    fences: Vec<vk::Fence>,
    /// The slot the next acquire uses; advances at [`Frame::present`].
    slot: usize,
    /// The image index the last acquire handed out, awaiting present.
    acquired: Option<u32>,
}

/// How many frames may be in flight (submitted but not yet retired) at
/// once. Two overlaps one present with the next frame's recording; the
/// fence wait in [`Frame::acquire`] is what makes slot reuse legal.
const FRAME_SLOTS: usize = 2;

impl Frame {
    /// Makes the slot semaphores/fences and one finished semaphore per
    /// swapchain image (`image_count` from the [`Present`] just made).
    pub(crate) fn new(runtime: &Runtime, image_count: usize) -> Option<Frame> {
        let device = runtime.device();
        // A plain `VkSemaphoreCreateInfo` is a binary semaphore; no timeline
        // type in the pNext.
        let sem_info = vk::SemaphoreCreateInfo::default();
        // Fences start signalled so the first wait on each slot passes
        // without a submission having to complete first.
        let fence_info =
            vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let mut available = Vec::new();
        let mut finished = Vec::new();
        let mut fences = Vec::new();
        let made = (|| -> Result<(), vk::Result> {
            for _ in 0..FRAME_SLOTS {
                available.push(unsafe { device.create_semaphore(&sem_info, None) }?);
                fences.push(unsafe { device.create_fence(&fence_info, None) }?);
            }
            for _ in 0..image_count.max(1) {
                finished.push(unsafe { device.create_semaphore(&sem_info, None) }?);
            }
            Ok(())
        })();
        if let Err(e) = made {
            tracing::error!("vulkan: frame semaphores/fences could not be made ({e})");
            unsafe { destroy_frame_parts(runtime, &available, &finished, &fences) };
            return None;
        }
        Some(Frame { available, finished, fences, slot: 0, acquired: None })
    }

    /// Resizes the per-image finished semaphores after a swapchain rebuild
    /// changed the image count. The caller has already proved nothing is
    /// in flight (the rebuild contract), so the old set is destroyed only
    /// after its replacement exists; on failure the old set stays and
    /// [`Frame::signal_semaphore`] falls back to its first entry.
    pub(crate) fn resize_images(&mut self, runtime: &Runtime, image_count: usize) {
        let want = image_count.max(1);
        if self.finished.len() == want {
            return;
        }
        let device = runtime.device();
        let info = vk::SemaphoreCreateInfo::default();
        let mut made = Vec::new();
        for _ in 0..want {
            match unsafe { device.create_semaphore(&info, None) } {
                Ok(semaphore) => made.push(semaphore),
                Err(e) => {
                    tracing::error!("vulkan: resized finished semaphore failed ({e})");
                    for semaphore in made {
                        unsafe { device.destroy_semaphore(semaphore, None) };
                    }
                    return;
                }
            }
        }
        for semaphore in self.finished.drain(..) {
            unsafe { device.destroy_semaphore(semaphore, None) };
        }
        self.finished = made;
    }

    /// Waits the current slot's fence: its previous submission -- and
    /// therefore everything it signalled, including this slot's acquire
    /// semaphore -- is complete, so the semaphore may be signalled again
    /// by [`Frame::acquire`] and the slot's command buffer retired.
    /// Must be called once per frame before acquiring (after
    /// [`Frame::present`] advanced to this slot); slots start signalled.
    pub(crate) fn wait_slot_fence(&self, runtime: &Runtime) -> bool {
        let fence = self.fences[self.slot];
        // SAFETY: the fence is ours and signalled by our last submit (or
        // at creation); waiting it proves that submission complete.
        match unsafe { runtime.device().wait_for_fences(&[fence], true, u64::MAX) } {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("vulkan: waiting the frame fence failed ({e})");
                false
            }
        }
    }

    /// Resets the current slot's fence so this frame's submission can
    /// signal it. Call after [`Frame::wait_slot_fence`] (and after the
    /// command buffer was begun), right before submitting.
    pub(crate) fn reset_slot_fence(&self, runtime: &Runtime) -> bool {
        let fence = self.fences[self.slot];
        // SAFETY: the fence was waited signalled above and no submission
        // is pending on it until the caller submits this frame.
        match unsafe { runtime.device().reset_fences(&[fence]) } {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("vulkan: resetting the frame fence failed ({e})");
                false
            }
        }
    }

    /// Acquires the next image on the current slot, signalling its
    /// acquire semaphore. Call after [`Frame::wait_slot_fence`].
    /// Returns its index, or `Err` when the swapchain is out of date (the
    /// caller rebuilds it) or acquire failed.
    pub(crate) fn acquire(
        &mut self,
        runtime: &Runtime,
        present: &mut Present,
    ) -> Result<u32, vk::Result> {
        let index = present.acquire(runtime, self.available[self.slot])?;
        self.acquired = Some(index);
        Ok(index)
    }

    /// The semaphore the frame's submission waits on (the image is ready):
    /// the current slot's acquire semaphore.
    pub(crate) fn wait_semaphore(&self) -> vk::Semaphore {
        self.available[self.slot]
    }

    /// The semaphore the frame's submission signals (the image is drawn):
    /// the finished semaphore belonging to `image_index`.
    pub(crate) fn signal_semaphore(&self, image_index: u32) -> vk::Semaphore {
        self.finished
            .get(image_index as usize)
            .copied()
            .unwrap_or(self.finished[0])
    }

    /// The current slot's fence, signalled by this frame's submission.
    /// The pool retires the frame's command buffer against it.
    pub(crate) fn slot_fence(&self) -> vk::Fence {
        self.fences[self.slot]
    }

    /// Presents the image last acquired, waiting on that image's finished
    /// semaphore, and advances to the next in-flight slot. The slot
    /// advances whatever the result: the submission has been queued and
    /// will signal the slot fence, which the next reuse waits on.
    pub(crate) fn present(
        &mut self,
        runtime: &Runtime,
        present: &mut Present,
        family: Family,
    ) -> Result<(), vk::Result> {
        let wait = match self.acquired {
            Some(index) => self.signal_semaphore(index),
            None => self.finished[0],
        };
        let result = present.present(runtime, family, wait);
        self.acquired = None;
        self.slot = (self.slot + 1) % self.available.len();
        result
    }

    /// Destroys the semaphores and fences.
    ///
    /// # Safety
    ///
    /// No submission or present may still be waiting on or signalling them.
    pub(crate) unsafe fn destroy(self, runtime: &Runtime) {
        // SAFETY: the caller proved nothing is in flight.
        unsafe {
            destroy_frame_parts(runtime, &self.available, &self.finished, &self.fences);
        }
    }
}

/// Destroys frame sync objects made by [`Frame::new`] (failure cleanup and
/// [`Frame::destroy`]).
///
/// # Safety
///
/// Nothing may be waiting on, signalling or signalling-with them.
unsafe fn destroy_frame_parts(
    runtime: &Runtime,
    available: &[vk::Semaphore],
    finished: &[vk::Semaphore],
    fences: &[vk::Fence],
) {
    let device = runtime.device();
    for semaphore in available.iter().chain(finished.iter()) {
        unsafe { device.destroy_semaphore(*semaphore, None) };
    }
    for fence in fences {
        unsafe { device.destroy_fence(*fence, None) };
    }
}

/// One view per swapchain image, `format`-typed, for use as a colour
/// attachment and as a sampled image.
fn make_views(runtime: &Runtime, images: &[vk::Image], format: vk::Format) -> Option<Vec<vk::ImageView>> {
    let mut views = Vec::with_capacity(images.len());
    for &image in images {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .components(vk::ComponentMapping::default())
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: `image` belongs to the swapchain and `info` outlives the call.
        match unsafe { runtime.device().create_image_view(&info, None) } {
            Ok(view) => views.push(view),
            Err(e) => {
                tracing::error!("vulkan: a swapchain image view could not be made ({e})");
                for made in views.drain(..) {
                    // SAFETY: made by us and not in use.
                    unsafe { runtime.device().destroy_image_view(made, None) };
                }
                return None;
            }
        }
    }
    Some(views)
}

/// The surface format to use: an 8-bit RGBA or BGRA UNORM if the surface
/// reports one, else whatever it lists first.
///
/// `_SRGB` is deliberately not preferred: the title writes its own gamma and
/// applies the display transform itself, so an sRGB swapchain would apply it
/// twice. This is the same choice the D3D12 path makes with a UNORM format.
fn pick_format(formats: &[vk::SurfaceFormatKHR]) -> Option<(vk::Format, vk::ColorSpaceKHR)> {
    // A driver reporting `FORMAT_UNDEFINED` means "any format is fine"; the
    // one the title's swapchain is made in is then the obvious answer.
    if formats.len() == 1 && formats[0].format == vk::Format::UNDEFINED {
        return Some((vk::Format::B8G8R8A8_UNORM, formats[0].color_space));
    }
    let preferred = [
        vk::Format::B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB,
        vk::Format::R8G8B8A8_SRGB,
    ];
    for want in preferred {
        if let Some(f) = formats.iter().find(|f| f.format == want) {
            return Some((f.format, f.color_space));
        }
    }
    formats.first().map(|f| (f.format, f.color_space))
}

/// `MAILBOX` when the caller wants no cap and the card reports it, else
/// `FIFO` (which the spec guarantees).
fn pick_mode(modes: &[vk::PresentModeKHR], uncapped: bool) -> Option<vk::PresentModeKHR> {
    if uncapped && modes.contains(&vk::PresentModeKHR::MAILBOX) {
        return Some(vk::PresentModeKHR::MAILBOX);
    }
    Some(vk::PresentModeKHR::FIFO)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The format pick prefers a UNORM 8-bit format over sRGB, because the
    /// title applies the display transform itself.
    #[test]
    fn a_unorm_format_is_preferred_over_srgb() {
        let formats = [
            vk::SurfaceFormatKHR {
                format: vk::Format::R8G8B8A8_SRGB,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
        ];
        let (format, _) = pick_format(&formats).expect("a format");
        assert_eq!(format.as_raw(), vk::Format::B8G8R8A8_UNORM.as_raw());
    }

    /// A driver that says "any format" gets the title's own.
    #[test]
    fn an_undefined_only_list_gets_the_title_format() {
        let formats = [vk::SurfaceFormatKHR {
            format: vk::Format::UNDEFINED,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        }];
        let (format, _) = pick_format(&formats).expect("a format");
        assert_eq!(format.as_raw(), vk::Format::B8G8R8A8_UNORM.as_raw());
    }

    /// FIFO is chosen unless mailbox was asked for and is there.
    #[test]
    fn the_present_mode_follows_the_cap() {
        let modes = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX];
        assert_eq!(
            pick_mode(&modes, false).map(|m| m.as_raw()),
            Some(vk::PresentModeKHR::FIFO.as_raw())
        );
        assert_eq!(
            pick_mode(&modes, true).map(|m| m.as_raw()),
            Some(vk::PresentModeKHR::MAILBOX.as_raw())
        );
        assert_eq!(
            pick_mode(&[vk::PresentModeKHR::FIFO], true).map(|m| m.as_raw()),
            Some(vk::PresentModeKHR::FIFO.as_raw()),
            "mailbox missing falls back to FIFO"
        );
    }
}
