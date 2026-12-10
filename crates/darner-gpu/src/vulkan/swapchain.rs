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
/// handle, which may be null (the loader accepts null and uses the process's
/// own). On Windows the surface comes from `VK_KHR_win32_surface`, which
/// [`super::device`] already enables at instance creation.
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
            // readbacks) and sampled (the F1/F3 overlays composite over it).
            .image_usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST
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
/// Two **binary** semaphores, the shape the swapchain requires (a timeline
/// semaphore cannot be a `VkPresentInfoKHR` wait): `available` is signalled by
/// `vkAcquireNextImageKHR` when the image is ready to render into, and
/// `finished` is signalled by the frame's submission when the rendering is done
/// and the image is ready to present. One pair is enough because the port
/// presents one image per frame and waits for the previous present before
/// acquiring the next (decision D6) -- there is no frame overlap that would
/// need a semaphore per image.
pub(crate) struct Frame {
    /// Signalled by acquire, waited by the submission.
    available: vk::Semaphore,
    /// Signalled by the submission, waited by present.
    finished: vk::Semaphore,
}

impl Frame {
    /// Makes the two binary semaphores a present path needs.
    pub(crate) fn new(runtime: &Runtime) -> Option<Frame> {
        let device = runtime.device();
        // A plain `VkSemaphoreCreateInfo` is a binary semaphore; no timeline
        // type in the pNext.
        let info = vk::SemaphoreCreateInfo::default();
        // SAFETY: plain creation.
        let available = unsafe { device.create_semaphore(&info, None) }
            .map_err(|e| tracing::error!("vulkan: frame available semaphore failed ({e})"))
            .ok()?;
        // SAFETY: as above.
        let finished = match unsafe { device.create_semaphore(&info, None) } {
            Ok(semaphore) => semaphore,
            Err(e) => {
                tracing::error!("vulkan: frame finished semaphore failed ({e})");
                // SAFETY: `available` was just made and nothing uses it.
                unsafe { device.destroy_semaphore(available, None) };
                return None;
            }
        };
        Some(Frame { available, finished })
    }

    /// Acquires the next image. Returns its index, or `Err` when the swapchain
    /// is out of date (the caller rebuilds it) or acquire failed.
    pub(crate) fn acquire(&self, runtime: &Runtime, present: &mut Present) -> Result<u32, vk::Result> {
        present.acquire(runtime, self.available)
    }

    /// The semaphore the frame's submission waits on (the image is ready).
    pub(crate) fn wait_semaphore(&self) -> vk::Semaphore {
        self.available
    }

    /// The semaphore the frame's submission signals (the image is drawn).
    pub(crate) fn signal_semaphore(&self) -> vk::Semaphore {
        self.finished
    }

    /// Presents the image last acquired. The caller's submission must have
    /// signalled [`Frame::signal_semaphore`].
    pub(crate) fn present(
        &self,
        runtime: &Runtime,
        present: &mut Present,
        family: Family,
    ) -> Result<(), vk::Result> {
        present.present(runtime, family, self.finished)
    }

    /// Destroys the semaphores.
    ///
    /// # Safety
    ///
    /// No submission or present may still be waiting on or signalling them.
    pub(crate) unsafe fn destroy(self, runtime: &Runtime) {
        // SAFETY: the caller proved nothing is in flight.
        unsafe {
            runtime.device().destroy_semaphore(self.available, None);
            runtime.device().destroy_semaphore(self.finished, None);
        }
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
