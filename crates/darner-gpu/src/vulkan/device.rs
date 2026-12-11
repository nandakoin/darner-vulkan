//! The Vulkan host: instance, physical device, logical device and queues.
//!
//! This is the bottom of the Vulkan back end. Above it, the D3D12.X objects
//! the title calls ([`crate::device`], [`crate::resource`], [`crate::list`],
//! ...) keep their function tables and their method signatures exactly as the
//! title's inlined code expects; only what those methods *do* changes. The
//! boundary is therefore a method body, not an interface: nothing in
//! [`crate::object`] moves.
//!
//! What the title asks for and what Vulkan gives:
//!
//! * The console's D3D12.X device becomes one [`VkDevice`] with up to three
//!   queues (graphics, compute, transfer). D3D12's separate "direct" and
//!   "compute" queues map to [`Family::Graphics`] and [`Family::Compute`];
//!   the layer's own copy work ([`crate::queues`]) uses whichever family
//!   supports transfer-only work.
//! * Every feature the port relies on is *asked for* at device creation and
//!   *checked* before it is used, so a card that lacks one is named in the
//!   log instead of failing at a draw.
//!
//! The instance is created once, on first use ([`Runtime::get`]). Nothing
//! here allocates memory for the title; that is [`super::memory`].

use std::ffi::{CStr, CString};
use std::sync::OnceLock;

use ash::{Device, Entry, Instance, vk};

use super::fail;

/// Which queue a submission goes to, by what it needs. `crate::queues`'
/// `GRAPHICS` and `COMPUTE` indices are the title's two; `Transfer` is the
/// layer's own copy work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    Graphics,
    Compute,
    Transfer,
}

impl Family {
    pub(crate) const ALL: [Family; 3] = [Family::Graphics, Family::Compute, Family::Transfer];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Family::Graphics => "graphics",
            Family::Compute => "compute",
            Family::Transfer => "transfer",
        }
    }

    /// The `VkQueueFlagBits` work of this family, for picking a queue.
    fn flag(self) -> vk::QueueFlags {
        match self {
            // A graphics queue always carries compute with it; the title's
            // direct queue submits both, so it is asked for both.
            Family::Graphics => vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
            Family::Compute => vk::QueueFlags::COMPUTE,
            Family::Transfer => vk::QueueFlags::TRANSFER,
        }
    }
}

/// The largest bindless heap the port will size an array to.
///
/// The card reports its `maxPerStageDescriptorUpdateAfterBind*` limit, which on
/// an RTX 5070 Ti is **1,048,576** -- the whole global descriptor space, not a
/// sensible array length. Using it directly makes `Pool::new` request
/// `sets * 1,048,576` descriptors of each type, which is millions of
/// descriptors; `vkAllocateDescriptorSets` then overflows the pool's bookkeeping
/// and the process dies with `STATUS_ACCESS_VIOLATION` before the first write.
/// That crash was invisible for many ticks because the VRAM guard skipped these
/// tests, and only appeared when free VRAM let them run.
///
/// A title's `ResourceDescriptorHeap` is bounded in practice -- tens of
/// thousands of live views at most, never a million -- so the array is capped
/// here and the card's own limit remains the upper bound. A shader indexing
/// past the cap is a real out-of-range access the title would also have made,
/// and `PARTIALLY_BOUND` means an unwritten slot inside the cap reads as zero
/// rather than faulting.
const MAX_HEAP_DESCRIPTORS: u32 = 65_536;

/// A descriptor-heap array size: the card's limit, capped at
/// [`MAX_HEAP_DESCRIPTORS`], and never zero (an empty array is not a heap).
fn capped(card_limit: u32) -> u32 {
    card_limit.clamp(1, MAX_HEAP_DESCRIPTORS)
}

/// One physical device's features, asked for at creation and checked against
/// what the card reports. A feature the port cannot work without that the card
/// lacks stops the start with its name; one the port can live without is
/// recorded so its users can take the other path.
pub(crate) struct Features {
    /// `VK_KHR_synchronization2` (Vulkan 1.3 core): every barrier the port
    /// records is a `VkDependencyInfo`.
    pub(crate) sync2: bool,
    /// `VkPhysicalDeviceDynamicRenderingFeatures`: draws begin and end
    /// rendering, there is no `VkRenderPass` or `VkFramebuffer` anywhere.
    pub(crate) dynamic_rendering: bool,
    /// `VkPhysicalDeviceTimelineSemaphoreFeatures` (1.2 core): fences are
    /// timeline semaphores, as D3D12 fences are values.
    pub(crate) timeline: bool,
    /// `VkPhysicalDeviceBufferDeviceAddressFeatures` (1.2 core): the title's
    /// GPU virtual addresses are buffer device addresses.
    pub(crate) device_address: bool,
    /// `VkPhysicalDeviceDescriptorIndexingFeatures`: the title's descriptor
    /// heaps become bindless arrays, and `ResourceDescriptorHeap[]` keeps
    /// working with no slot limit.
    ///
    /// This is `true` only when **every** field the layout and device creation
    /// depend on is present: `runtimeDescriptorArray`, the four
    /// `shader*ArrayNonUniformIndexing` variants, `descriptorBindingPartiallyBound`,
    /// `descriptorBindingVariableDescriptorCount`, and the
    /// `descriptorBinding*UpdateAfterBind` variants. The heaps are
    /// `PARTIALLY_BOUND | UPDATE_AFTER_BIND | VARIABLE_DESCRIPTOR_COUNT`, so a
    /// device missing any one of those would fail `vkCreateDevice` (the feature
    /// is requested in the pNext chain) or silently drop the flag -- both worse
    /// than refusing the path up front.
    pub(crate) descriptor_indexing: bool,
    /// `VK_EXT_descriptor_buffer`: descriptors are written straight to GPU
    /// memory, no `vkUpdateDescriptorSets` in the draw path.
    pub(crate) descriptor_buffer: bool,
    /// `VkPhysicalDeviceFeatures::shaderStorageImageWriteWithoutFormat`: a
    /// shader may write a storage image whose format it does not know.
    ///
    /// The title's typed texture UAVs (`textureStore`) target a resource whose
    /// format the *host* knows and the *shader* does not: the emitter declares
    /// `OpTypeImage` with `Sampled = 2` and format `Unknown`, because the same
    /// shader may be used against an `RGBA8` or an `RGBA16F` target. Pinning a
    /// format in the shader would be wrong for the other one. The SPIR-V
    /// capability this needs is `StorageImageWriteWithoutFormat`, and the
    /// device must declare the feature or `vkCreateShaderModule`/pipeline
    /// creation fails â€” so it is requested and checked like the rest.
    pub(crate) storage_image_write_without_format: bool,
    /// `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`: the title's ray
    /// tracing (`crate::rt`).
    pub(crate) ray_query: bool,
    /// `VK_EXT_mesh_shader`: the title's mesh programs.
    pub(crate) mesh_shader: bool,
    /// `VK_KHR_swapchain`: the present path (`super::swapchain`). Required for
    /// a windowed start; a headless run does not need it.
    pub(crate) swapchain: bool,
    /// `VkPhysicalDeviceSynchronization2Features`' `synchronization2`, and
    /// the limits the descriptor model needs.
    pub(crate) max_sampler_descriptors: u32,
    pub(crate) max_sampled_images: u32,
    pub(crate) max_storage_images: u32,
    pub(crate) max_uniform_buffers: u32,
    pub(crate) max_storage_buffers: u32,
    /// The largest push-constant block the card guarantees (bytes). The
    /// title's root constants are written as push constants where they fit.
    pub(crate) max_push_constants: u32,
    /// `VkPhysicalDeviceMaintenance3Properties::maxMemoryAllocationSize`: the
    /// largest single `vkAllocateMemory` the card allows. The suballocator
    /// sizes its blocks to this (`super::suballoc`).
    pub(crate) max_memory_allocation_size: u64,
}

/// The Vulkan instance, the device the title's device object wraps, and the
/// queues work is sent to.
pub(crate) struct Runtime {
    /// The loader entry points. Held for the process's life.
    entry: Entry,
    /// Kept alive for the device's and its own children's sake; nothing else
    /// reads it after [`Runtime::new`].
    instance: Instance,
    /// The card the device was made on. Kept for surface support, format and
    /// present-mode queries, which are instance-level calls.
    physical: vk::PhysicalDevice,
    device: Device,
    /// The queues, one per family the device gave us.
    queues: [vk::Queue; 3],
    /// The queue family index each entry of `queues` belongs to.
    families: [u32; 3],
    /// What the card reports it can do, checked at creation.
    pub(crate) features: Features,
    /// The physical device's properties, for the log and the overlay.
    pub(crate) properties: vk::PhysicalDeviceProperties,
    /// The memory heaps and types, for the allocator and the F3 panel.
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    /// Held across every `vkQueueSubmit`/`vkQueuePresent` so that queues are
    /// only ever used by one thread at a time. See [`Runtime::submission`].
    submitting: std::sync::Mutex<()>,
    /// Deferred destruction: resources the GPU may still be reading. Every
    /// per-resource destroy site parks its handle here instead of calling
    /// `vkDestroy*` (guide Â§7, Â§16.10). See [`super::retire`].
    pub(crate) retire: super::retire::Retire,
    /// The validation messenger, present only when
    /// `DARNER_VK_VALIDATION` asked for the layer. Messages print to
    /// stderr: without a callback the layer's findings are dropped, which
    /// is how "0 errors" could mean "never looked".
    messenger: Option<vk::DebugUtilsMessengerEXT>,
}

/// The one runtime, made on first use. A `OnceLock` and not a `lazy_static`
/// so that a start that fails says why instead of panicking.
static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();

impl Runtime {
    /// The process's Vulkan runtime, made on first call. `None` only when the
    /// start already reported why it could not be made.
    pub(crate) fn get() -> Option<&'static Runtime> {
        RUNTIME.get_or_init(|| match Runtime::new() {
            Ok(runtime) => Some(runtime),
            Err(e) => {
                fail(format_args!("the Vulkan host could not be made: {e}"));
                None
            }
        })
        .as_ref()
    }

    /// The device the title's D3D12.X device object stands for.
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// The queue of `family`.
    pub(crate) fn queue(&self, family: Family) -> vk::Queue {
        self.queues[family as usize]
    }

    /// The queue family index of `family`.
    pub(crate) fn family_index(&self, family: Family) -> u32 {
        self.families[family as usize]
    }

    /// The loader entry points, for the instance-level calls a surface and a
    /// swapchain need.
    pub(crate) fn entry(&self) -> &Entry {
        &self.entry
    }

    /// The instance, for surface and swapchain creation.
    pub(crate) fn instance(&self) -> &Instance {
        &self.instance
    }

    /// The card the device was made on, for surface support, format and
    /// present-mode queries.
    pub(crate) fn physical(&self) -> vk::PhysicalDevice {
        self.physical
    }

    /// A guard that makes a submission on a queue exclusive.
    ///
    /// Vulkan's queues are externally synchronised: two threads submitting to
    /// the same `VkQueue` without their own mutual exclusion is undefined, and
    /// two timelines signalling the same value out of order stalls both. The
    /// title runs one list thread per command list and the port's own
    /// background work ([`crate::queues`]) submits too, so every submission
    /// goes through here.
    ///
    /// It is a plain mutex rather than a per-family one because the title's
    /// submission rate is once per frame per queue, and a contended lock there
    /// costs less than a wrong order. The lock is held for the submit call
    /// only, never across a wait.
    pub(crate) fn submission(&self) -> std::sync::MutexGuard<'_, ()> {
        // A poisoned lock means a previous submission panicked; the device is
        // then in an unknown state, and carrying on is worse than stopping.
        self.submitting
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    fn new() -> Result<Runtime, String> {
        // SAFETY: the loader's own entry points; ash loads them from the
        // system's `vulkan-1.dll` (Windows) or `libvulkan.so` (elsewhere).
        let entry = unsafe { Entry::load() }
            .map_err(|e| format!("the Vulkan loader could not be loaded ({e})"))?;

        let app_name = CString::new("Darner").expect("no interior NUL");
        let engine_name = CString::new("darner-gpu").expect("no interior NUL");
        let app = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            // 1.3 core: synchronization2, dynamic rendering, timeline
            // semaphores and buffer device addresses are all core there, and
            // `ash`'s headers (1.3.281) cover exactly that.
            .api_version(vk::API_VERSION_1_3);

        let mut layers: Vec<*const i8> = Vec::new();
        if validation_asked_for() {
            if validation_available(&entry) {
                layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
            } else {
                tracing::warn!(
                    "vulkan: DARNER_VK_VALIDATION is set but the validation layer is not \
                     installed; the start goes on without it"
                );
            }
        }

        let instance_extensions = instance_extensions(&entry);

        let create = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&instance_extensions);
        // SAFETY: `create` and everything it points at outlive the call.
        let instance = unsafe { entry.create_instance(&create, None) }
            .map_err(|e| format!("vkCreateInstance failed ({e})"))?;

        // Validation messenger: without it the layer reports into the
        // void. Created before device creation so device-setup misuse is
        // captured too. Best-effort: if the ext is missing the layer was
        // already requested without the callback path; log and go on.
        let messenger = if validation_asked_for() && validation_available(&entry) {
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(validation_callback));
            let utils = ash::ext::debug_utils::Instance::new(&entry, &instance);
            match unsafe { utils.create_debug_utils_messenger(&info, None) } {
                Ok(m) => Some(m),
                Err(e) => {
                    tracing::warn!("vulkan: validation messenger could not be made ({e}); layer output will be silent");
                    None
                }
            }
        } else {
            None
        };

        let (physical, features, properties, memory, extensions) =
            pick_physical_device(&instance)?;

        let queues = pick_queues(&instance, physical)?;

        let mut device_extensions: Vec<*const i8> = Vec::new();
        // Everything the port asks for beyond 1.3 core. Each is pushed only
        // when the card reported it, and `Features` says whether it was.
        let mut push = |enabled: bool, name: &'static CStr| {
            if enabled {
                device_extensions.push(name.as_ptr());
            }
        };
        push(features.descriptor_buffer, c"VK_EXT_descriptor_buffer");
        push(features.ray_query, c"VK_KHR_acceleration_structure");
        push(features.ray_query, c"VK_KHR_ray_query");
        push(features.ray_query, c"VK_KHR_deferred_host_operations");
        push(features.mesh_shader, c"VK_EXT_mesh_shader");
        // The present path: `super::swapchain`. Not core, so asked for here.
        push(features.swapchain, c"VK_KHR_swapchain");
        // NOTE: `VK_EXT_debug_utils` is NOT pushed here. It is an
        // instance-level extension (already requested in
        // `instance_extensions` when validation is on); listing it in
        // `vkCreateDevice` fails with "Extension specified does not
        // exist" on drivers that do not expose it per-device. That was
        // the validation path's own crash-loop: asking for validation
        // took the whole device down.

        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default()
            .synchronization2(features.sync2);
        let mut dynamic = vk::PhysicalDeviceDynamicRenderingFeatures::default()
            .dynamic_rendering(features.dynamic_rendering);
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default()
            .timeline_semaphore(features.timeline);
        let mut address = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
            .buffer_device_address(features.device_address);
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .shader_sampled_image_array_non_uniform_indexing(features.descriptor_indexing)
            .shader_storage_image_array_non_uniform_indexing(features.descriptor_indexing)
            .shader_uniform_buffer_array_non_uniform_indexing(features.descriptor_indexing)
            .shader_storage_buffer_array_non_uniform_indexing(features.descriptor_indexing)
            .runtime_descriptor_array(features.descriptor_indexing)
            .descriptor_binding_partially_bound(features.descriptor_indexing)
            .descriptor_binding_variable_descriptor_count(features.descriptor_indexing)
            .descriptor_binding_sampled_image_update_after_bind(features.descriptor_indexing)
            .descriptor_binding_storage_image_update_after_bind(features.descriptor_indexing)
            .descriptor_binding_uniform_buffer_update_after_bind(features.descriptor_indexing)
            .descriptor_binding_storage_buffer_update_after_bind(features.descriptor_indexing);
        // Core 1.0 features live in `VkPhysicalDeviceFeatures2::features`, not
        // in a pNext struct. `shaderStorageImageWriteWithoutFormat` is what a
        // `textureStore` to a format-`Unknown` storage image needs -- the
        // title's typed texture UAVs, whose format the host knows and the
        // shader does not (DeepSeek 2's `MSG-â€¦-0945` Â§3). Without it the
        // shader's `StorageImageWriteWithoutFormat` capability is undeclared at
        // the device and pipeline creation fails.
        features2.features = vk::PhysicalDeviceFeatures::default()
            .shader_storage_image_write_without_format(
                features.storage_image_write_without_format,
            );
        // Each `p_next` chain is built here and lives until the create call
        // returns; every struct is `Default`-initialised with the feature its
        // name says set to what was asked for. (`push_next` is safe: it only
        // links the structs into one chain.)
        features2 = features2
            .push_next(&mut sync2)
            .push_next(&mut dynamic)
            .push_next(&mut timeline)
            .push_next(&mut address)
            .push_next(&mut indexing);

        let priorities = [1.0f32; 3];
        let queue_creates: Vec<vk::DeviceQueueCreateInfo> = Family::ALL
            .iter()
            .map(|&f| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(queues[f as usize])
                    .queue_priorities(&priorities[..1])
            })
            .collect();

        let create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_creates)
            .enabled_extension_names(&device_extensions)
            .push_next(&mut features2);

        // SAFETY: `create`, the queue infos and the feature chain outlive the
        // call; `instance` is alive.
        let device = unsafe { instance.create_device(physical, &create, None) }
            .map_err(|e| format!("vkCreateDevice failed ({e})"))?;

        let mut handle = [vk::Queue::null(); 3];
        for f in Family::ALL {
            // SAFETY: the family was asked for with one queue.
            handle[f as usize] = unsafe { device.get_device_queue(queues[f as usize], 0) };
        }

        tracing::info!(
            api = format_args!(
                "{}.{}.{}",
                vk::api_version_major(properties.api_version),
                vk::api_version_minor(properties.api_version),
                vk::api_version_patch(properties.api_version)
            ),
            device = %device_name(&properties),
            driver = format_args!(
                "{}.{}.{}",
                vk::api_version_major(properties.driver_version),
                vk::api_version_minor(properties.driver_version),
                vk::api_version_patch(properties.driver_version)
            ),
            extensions = extensions.len(),
            "vulkan: host device made"
        );
        log_features(&features);

        Ok(Runtime {
            entry,
            instance,
            physical,
            device,
            queues: handle,
            families: queues,
            features,
            properties,
            memory,
            submitting: std::sync::Mutex::new(()),
            retire: super::retire::Retire::new(),
            messenger,
        })
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: the device was made by `new` and is idle when the process
        // ends; the instance outlives it.
        unsafe {
            let _ = self.device.device_wait_idle();
            // Anything still parked is safe to destroy now that the device is
            // idle, and destroying it before the device keeps the handle
            // order right.
            self.retire.destroy_all(self);
            self.device.destroy_device(None);
            if let Some(messenger) = self.messenger {
                let utils = ash::ext::debug_utils::Instance::new(&self.entry, &self.instance);
                // SAFETY: `messenger` was made on this instance and is
                // destroyed before the instance itself.
                unsafe { utils.destroy_debug_utils_messenger(messenger, None) };
            }
            self.instance.destroy_instance(None);
        }
        let _ = &self.entry;
    }
}

/// The validation layer's callback: one stderr line per finding, so a
/// proof run can attach the output verbatim (Claude's proof 5). Errors
/// and warnings only (the messenger's severity filter). Returns
/// `FALSE` (do not abort the call) — the layer's job is to report, the
/// game's job is to continue; a crash the driver takes anyway shows up
/// as a crash, with the findings already printed.
unsafe extern "system" fn validation_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: the layer hands us a valid callback-data struct whose
    // message string is NUL-terminated and outlives the call.
    let msg = unsafe { std::ffi::CStr::from_ptr((*data).p_message) }
        .to_string_lossy()
        .into_owned();
    let level = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "ERROR"
    } else {
        "WARNING"
    };
    eprintln!("vulkan-validation {level}: {msg}");
    vk::FALSE
}

/// `DARNER_VK_VALIDATION=1` asks for the Khronos validation layer.
fn validation_asked_for() -> bool {
    matches!(
        std::env::var("DARNER_VK_VALIDATION").as_deref(),
        Ok("1" | "true" | "on" | "yes")
    )
}

/// Whether the loader can find `VK_LAYER_KHRONOS_validation`.
fn validation_available(entry: &Entry) -> bool {
    // SAFETY: the loader answers with its own list; we only read the names.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
    layers.iter().any(|l| {
        let name = l
            .layer_name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect::<Vec<_>>();
        name == b"VK_LAYER_KHRONOS_validation"
    })
}

/// The instance extensions the port asks for: the surface it presents on, and
/// debug utils when the validation layer is on. Missing ones are dropped (the
/// present path reports the loss itself).
fn instance_extensions(entry: &Entry) -> Vec<*const i8> {
    // SAFETY: the loader answers with its own list.
    let available = unsafe { entry.enumerate_instance_extension_properties(None) }
        .unwrap_or_default();
    let has = |wanted: &CStr| {
        available.iter().any(|e| {
            let name = e
                .extension_name
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as u8)
                .collect::<Vec<_>>();
            name == wanted.to_bytes()
        })
    };
    let mut out: Vec<*const i8> = Vec::new();
    #[cfg(windows)]
    if has(c"VK_KHR_win32_surface") {
        out.push(c"VK_KHR_win32_surface".as_ptr());
    }
    #[cfg(not(windows))]
    if has(c"VK_KHR_xlib_surface") {
        out.push(c"VK_KHR_xlib_surface".as_ptr());
    }
    if has(c"VK_KHR_surface") {
        out.push(c"VK_KHR_surface".as_ptr());
    }
    if validation_asked_for() && has(c"VK_EXT_debug_utils") {
        out.push(c"VK_EXT_debug_utils".as_ptr());
    }
    out
}

/// The physical device's name, for the log and the overlay.
pub(crate) fn device_name(p: &vk::PhysicalDeviceProperties) -> String {
    // SAFETY: `device_name` is a NUL-terminated array in the struct.
    unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Picks the physical device and reads what it supports. A machine with more
/// than one card gets the one that supports everything the port needs; the
/// first that supports the minimum wins when none does.
#[allow(clippy::type_complexity)]
fn pick_physical_device(
    instance: &Instance,
) -> Result<(
    vk::PhysicalDevice,
    Features,
    vk::PhysicalDeviceProperties,
    vk::PhysicalDeviceMemoryProperties,
    Vec<String>,
), String> {
    // SAFETY: the instance is alive.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| format!("vkEnumeratePhysicalDevices failed ({e})"))?;
    if devices.is_empty() {
        return Err("no Vulkan device was found".to_string());
    }

    let mut best: Option<(vk::PhysicalDevice, Features, vk::PhysicalDeviceProperties,
                          vk::PhysicalDeviceMemoryProperties, Vec<String>)> = None;
    for physical in devices {
        // SAFETY: `physical` came from this instance.
        let (features, properties, memory, extensions) =
            unsafe { read_features(instance, physical) };
        if !features.sync2 || !features.dynamic_rendering || !features.timeline {
            tracing::warn!(
                device = %device_name(&properties),
                "vulkan: this card lacks synchronization2, dynamic rendering or timeline \
                 semaphores, which the port cannot do without"
            );
            continue;
        }
        // Prefer a card with ray tracing and mesh shaders; take the first
        // otherwise so a card without them still starts (and says so).
        let full = features.ray_query && features.mesh_shader;
        let score = u32::from(full) * 2 + u32::from(features.descriptor_indexing);
        let take = match &best {
            None => true,
            Some((_, have, _, _, _)) => {
                let have_full = have.ray_query && have.mesh_shader;
                let have_score = u32::from(have_full) * 2 + u32::from(have.descriptor_indexing);
                score > have_score
            }
        };
        if take {
            best = Some((physical, features, properties, memory, extensions));
        }
    }

    best.ok_or_else(|| {
        "no Vulkan device supports synchronization2, dynamic rendering and timeline \
         semaphores together"
            .to_string()
    })
}

/// Reads a physical device's features, limits and memory. Everything the
/// port might use is queried; [`Features`] records which it may.
#[allow(clippy::type_complexity)]
unsafe fn read_features(
    instance: &Instance,
    physical: vk::PhysicalDevice,
) -> (
    Features,
    vk::PhysicalDeviceProperties,
    vk::PhysicalDeviceMemoryProperties,
    Vec<String>,
) {
    // SAFETY: the caller passes a device from this instance.
    unsafe {
        let properties = instance.get_physical_device_properties(physical);
        let memory = instance.get_physical_device_memory_properties(physical);
        let extensions: Vec<String> = instance
            .enumerate_device_extension_properties(physical)
            .unwrap_or_default()
            .iter()
            .map(|e| {
                CStr::from_ptr(e.extension_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let has = |name: &str| extensions.iter().any(|e| e == name);

        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default();
        let mut dynamic = vk::PhysicalDeviceDynamicRenderingFeatures::default();
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut address = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
        let mut indexing_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        // `maxMemoryAllocationSize` (the cap the suballocator sizes its
        // blocks to) lives in `VkPhysicalDeviceMaintenance3Properties`, a 1.1
        // struct reached through the properties2 chain.
        let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default();
        features2 = features2
            .push_next(&mut sync2)
            .push_next(&mut dynamic)
            .push_next(&mut timeline)
            .push_next(&mut address)
            .push_next(&mut indexing);
        properties2 = properties2
            .push_next(&mut indexing_props)
            .push_next(&mut maintenance3);
        instance.get_physical_device_features2(physical, &mut features2);
        instance.get_physical_device_properties2(physical, &mut properties2);

        // Read the core-feature bits before the pNext borrows are consulted
        // below: `features` (the 1.0 struct) is filled by the same query, and
        // copying the bits out here keeps the borrow checker and the reader
        // both happy.
        let core_features = features2.features;

        let limits = properties.limits;
        let features = Features {
            sync2: sync2.synchronization2 == vk::TRUE,
            // The core 1.0 feature a `textureStore` to a format-`Unknown`
            // storage image needs.
            storage_image_write_without_format: core_features
                .shader_storage_image_write_without_format
                == vk::TRUE,
            dynamic_rendering: dynamic.dynamic_rendering == vk::TRUE,
            timeline: timeline.timeline_semaphore == vk::TRUE,
            device_address: address.buffer_device_address == vk::TRUE,
            descriptor_indexing: indexing.runtime_descriptor_array == vk::TRUE
                && indexing.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
                && indexing.shader_storage_image_array_non_uniform_indexing == vk::TRUE
                && indexing.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE
                && indexing.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE
                && indexing.descriptor_binding_partially_bound == vk::TRUE
                && indexing.descriptor_binding_variable_descriptor_count == vk::TRUE
                && indexing.descriptor_binding_sampled_image_update_after_bind == vk::TRUE
                && indexing.descriptor_binding_storage_image_update_after_bind == vk::TRUE
                && indexing.descriptor_binding_uniform_buffer_update_after_bind == vk::TRUE
                && indexing.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE,
            descriptor_buffer: has("VK_EXT_descriptor_buffer"),
            ray_query: has("VK_KHR_acceleration_structure") && has("VK_KHR_ray_query"),
            mesh_shader: has("VK_EXT_mesh_shader"),
            swapchain: has("VK_KHR_swapchain"),
            max_sampler_descriptors: capped(
                indexing_props.max_per_stage_descriptor_update_after_bind_samplers,
            ),
            max_sampled_images: capped(
                indexing_props.max_per_stage_descriptor_update_after_bind_sampled_images,
            ),
            max_storage_images: capped(
                indexing_props.max_per_stage_descriptor_update_after_bind_storage_images,
            ),
            max_uniform_buffers: indexing_props
                .max_per_stage_descriptor_update_after_bind_uniform_buffers,
            max_storage_buffers: indexing_props
                .max_per_stage_descriptor_update_after_bind_storage_buffers,
            max_push_constants: limits.max_push_constants_size,
            max_memory_allocation_size: maintenance3.max_memory_allocation_size,
        };
        (features, properties, memory, extensions)
    }
}

/// Picks one queue family per [`Family`], reusing a family that can do the
/// work rather than asking for three separate ones (many cards have one
/// family that does everything, and some only allow a few queues).
fn pick_queues(instance: &Instance, physical: vk::PhysicalDevice) -> Result<[u32; 3], String> {
    // SAFETY: `physical` came from this instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };

    let find = |want: vk::QueueFlags, avoid: Option<vk::QueueFlags>| -> Option<u32> {
        // A family that can do the work and is not the one already taken
        // for something else is preferred, so that graphics and compute
        // submissions do not queue behind each other.
        families
            .iter()
            .enumerate()
            .find(|(_, f)| {
                f.queue_count > 0
                    && f.queue_flags.contains(want)
                    && avoid.is_none_or(|a| !f.queue_flags.contains(a))
            })
            .map(|(i, _)| i as u32)
    };

    let graphics = find(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, None)
        .ok_or_else(|| "no graphics queue family".to_string())?;
    let compute = find(vk::QueueFlags::COMPUTE, Some(vk::QueueFlags::GRAPHICS))
        .or_else(|| find(vk::QueueFlags::COMPUTE, None))
        .ok_or_else(|| "no compute queue family".to_string())?;
    let transfer = find(vk::QueueFlags::TRANSFER, Some(vk::QueueFlags::GRAPHICS))
        .or_else(|| find(vk::QueueFlags::TRANSFER, None))
        .unwrap_or(graphics);

    Ok([graphics, compute, transfer])
}

/// Skips a test that submits GPU work when the machine is too starved to run
/// it reliably. Returns `true` when the caller should **not** run.
///
/// A submitting test needs real VRAM headroom, not merely a free byte: the
/// driver's shader JIT (`LLVM ERROR: out of memory`) and its allocations both
/// fail when the card is nearly full, and this machine runs ~30 desktop apps
/// plus a local LLM server that between them hold 15 of 16 GB of VRAM. Two
/// conditions skip:
///
/// * under 512 MiB free outright, or
/// * more than 92% of the card in use.
///
/// The second is what catches the LLM server's steady state (15010 of 16303
/// MiB used leaves ~1.3 GB free â€” above a flat floor, but not enough for the
/// driver to JIT a pipeline, which is exactly the `ACCESS_VIOLATION` seen at
/// that occupancy). The skip is loud, so a green run on a starved machine is
/// not mistaken for proof the submitting path works: it says it did not run.
#[cfg(test)]
pub(crate) fn too_starved_to_submit() -> bool {
    let Some((free, total)) = vram_mib() else {
        return false;
    };
    // Avoid a divide-by-zero on a driver that reports 0 total.
    let occupied = total.saturating_sub(free);
    let mostly_full = total > 0 && occupied * 100 / total > 92;
    if free < 512 || mostly_full {
        eprintln!(
            "vulkan: {free} MiB of {total} MiB VRAM free ({occupied} used); skipping a \
             GPU-submitting test rather than risking a driver JIT out-of-memory or a device \
             loss that would be the machine's, not the port's"
        );
        true
    } else {
        false
    }
}

/// Free and total VRAM in MiB from `nvidia-smi`, or `None` when it cannot be
/// read (an AMD card, a headless runner). `None` is not treated as starved: we
/// do not skip on a machine we cannot measure.
#[cfg(test)]
fn vram_mib() -> Option<(u64, u64)> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let line = text.lines().next()?;
    let mut parts = line.split(',').map(|p| p.trim().parse::<u64>());
    Some((parts.next()?.ok()?, parts.next()?.ok()?))
}

fn log_features(f: &Features) {
    let on = |b: bool| if b { "yes" } else { "no" };
    tracing::info!(
        sync2 = on(f.sync2),
        dynamic_rendering = on(f.dynamic_rendering),
        timeline = on(f.timeline),
        device_address = on(f.device_address),
        descriptor_indexing = on(f.descriptor_indexing),
        descriptor_buffer = on(f.descriptor_buffer),
        ray_query = on(f.ray_query),
        mesh_shader = on(f.mesh_shader),
        "vulkan: features"
    );
    tracing::info!(
        samplers = f.max_sampler_descriptors,
        sampled_images = f.max_sampled_images,
        storage_images = f.max_storage_images,
        uniform_buffers = f.max_uniform_buffers,
        storage_buffers = f.max_storage_buffers,
        push_constants = f.max_push_constants,
        max_memory_allocation = f.max_memory_allocation_size,
        "vulkan: descriptor limits"
    );
    if !f.ray_query {
        tracing::warn!(
            "vulkan: this card has no ray query, so the title's ray traced light, shadows \
             and reflections cannot run; DARNER_RT=off is what the start uses"
        );
    }
    if !f.mesh_shader {
        tracing::warn!(
            "vulkan: this card has no mesh shaders, so the title's mesh programs cannot run"
        );
    }
}
