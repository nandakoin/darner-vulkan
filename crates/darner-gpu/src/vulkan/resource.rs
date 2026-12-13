//! `ID3D12Resource` → `VkBuffer` / `VkImage`.
//!
//! # What a D3D12 resource is
//!
//! `D3D12_RESOURCE_DESC` (mirrored by `crate::resource::ResourceDesc`) is one
//! struct covering both buffers and textures, told apart by `dimension`:
//!
//! | `D3D12_RESOURCE_DIMENSION_*` | Vulkan |
//! |---|---|
//! | `BUFFER` (1) | `VkBuffer`, `size = width` |
//! | `TEXTURE1D` (2) | `VkImage`, `VK_IMAGE_TYPE_1D` |
//! | `TEXTURE2D` (3) | `VkImage`, `VK_IMAGE_TYPE_2D` |
//! | `TEXTURE3D` (4) | `VkImage`, `VK_IMAGE_TYPE_3D` |
//!
//! A D3D12 buffer has a **GPU virtual address** (`GetGPUVirtualAddress`) that
//! the title passes to shaders and to `WriteBufferImmediate`; on Vulkan that is
//! `vkGetBufferDeviceAddress`, so a buffer whose address the title uses is
//! created with `SHADER_DEVICE_ADDRESS` and its memory with
//! `DEVICE_ADDRESS` (the suballocator's `addressable` flag).
//!
//! # The layout the title uses
//!
//! D3D12 keeps buffers and textures in a single "linear" space the title
//! addresses with offsets; Vulkan keeps an image in an implementation-defined
//! layout the title must not assume. So:
//!
//! * **Buffers** map one-to-one: a `VkBuffer` with the same size, and the
//!   title's offsets become `VkBuffer` offsets (a `VkDescriptorBufferInfo`
//!   `offset`, or a `vkCmdCopyBuffer` region).
//! * **Textures** are *not* addressable by the title: it goes through views
//!   and copy regions, both of which the port translates. There is no linear
//!   address to preserve, so an image is a plain `VkImage` and the port owns
//!   its layout transitions (`super::barriers`).
//!
//! # Usage flags
//!
//! `D3D12_RESOURCE_FLAGS` are coarse (`ALLOW_RENDER_TARGET`,
//! `ALLOW_DEPTH_STENCIL`, `ALLOW_UNORDERED_ACCESS`). Vulkan wants to know
//! *how* an image is used, so the port over-declares: an image the title might
//! use any way gets `SAMPLED | STORAGE | COLOR_ATTACHMENT | TRANSFER_SRC |
//! TRANSFER_DST`, because the title's flag is the only hint and guessing
//! narrower would fail at the first use the port did not foresee. The cost is
//! driver memory the tile-based case would save; on a desktop card it is
//! nothing, and it is recorded here so the trade is deliberate.
//!
//! # What this module does not do
//!
//! It creates the handle and the memory, and nothing else. Descriptor views
//! (`CreateShaderResourceView` etc.) are `super::descriptor`; barriers are
//! `super::barriers`; the actual contents come from copies the port records.

use ash::vk;
use ash::vk::Handle;

use super::device::Runtime;
use super::format;
use super::memory::Kind;
use super::suballoc::{Allocator, Slot};

/// `D3D12_RESOURCE_DIMENSION_*`, the values `ResourceDesc::dimension` takes.
pub(crate) const DIMENSION_BUFFER: u32 = 1;
pub(crate) const DIMENSION_TEXTURE1D: u32 = 2;
pub(crate) const DIMENSION_TEXTURE2D: u32 = 3;
pub(crate) const DIMENSION_TEXTURE3D: u32 = 4;

/// `D3D12_RESOURCE_FLAG_*` bits the port reads.
pub(crate) const FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub(crate) const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
pub(crate) const FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
pub(crate) const FLAG_DENY_SHADER_RESOURCE: u32 = 0x8;

/// A D3D12 resource description, the fields this module reads.
///
/// This is a **narrowed copy** of `crate::resource::ResourceDesc`, not a
/// borrow of it: the Vulkan path is compiled without `darner-gpu`'s D3D12
/// types in scope, so it takes the words it needs. The caller fills it from
/// the title's `D3D12_RESOURCE_DESC` (or `ResourceDesc1`, whose first fields
/// are identical).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Desc {
    /// `D3D12_RESOURCE_DIMENSION_*`.
    pub(crate) dimension: u32,
    /// `D3D12_RESOURCE_DESC::Alignment`, 0 when unconstrained.
    pub(crate) alignment: u64,
    /// Buffer: the byte size. Texture: width in texels.
    pub(crate) width: u64,
    /// Texture height (1 for buffers).
    pub(crate) height: u32,
    /// Texture depth or array size (1 for buffers and non-arrays).
    pub(crate) depth_or_array_size: u16,
    /// Mip levels (1 for buffers).
    pub(crate) mip_levels: u16,
    /// The DXGI format number.
    pub(crate) format: u32,
    /// MSAA sample count (1 for none).
    pub(crate) sample_count: u32,
    /// `D3D12_RESOURCE_FLAG_*`.
    pub(crate) flags: u32,
}

impl Desc {
    /// Whether this describes a buffer.
    pub(crate) fn is_buffer(&self) -> bool {
        self.dimension == DIMENSION_BUFFER
    }
}

/// What [`create`] made: a buffer or an image, plus the memory behind it.
///
/// The handle is a plain value, not an owning wrapper: destruction goes
/// through [`super::retire`] when the GPU may still be reading it, so there is
/// no `Drop` here (guide §7, §16.10).
///
/// No `Debug`/`Eq`: `vk::Format` implements neither (ash's `debug` feature is
/// off), so a derived one would not compile.
#[derive(Clone, Copy)]
pub(crate) enum Resource {
    /// A `VkBuffer`. `address` is its device address when it has one (0
    /// otherwise), which is what the title's GPU virtual address becomes.
    Buffer { buffer: vk::Buffer, address: u64 },
    /// A `VkImage`, and the layout it starts in (always
    /// `UNDEFINED`; the first barrier transitions it).
    Image { image: vk::Image, format: vk::Format },
}

/// Creates the `VkBuffer`/`VkImage` for `desc`, with memory from `allocator`.
///
/// `kind` is the D3D12 heap type the resource lives in, which decides the
/// memory type. `addressable` asks for a device address (a buffer whose
/// address the title will use); it is ignored for images, which have none.
///
/// Returns the resource and its [`Slot`], so the caller can release the
/// memory with [`destroy`]. `None` when the format has no Vulkan equivalent,
/// when the card will not take the allocation, or when the driver refuses the
/// handle — each logged with the reason.
pub(crate) fn create(
    runtime: &Runtime,
    allocator: &Allocator,
    desc: &Desc,
    kind: Kind,
    addressable: bool,
) -> Option<(Resource, Slot)> {
    if desc.is_buffer() {
        create_buffer(runtime, allocator, desc, kind, addressable)
    } else {
        create_image(runtime, allocator, desc, kind)
    }
}

/// A `VkBuffer` with `desc.width` bytes.
fn create_buffer(
    runtime: &Runtime,
    allocator: &Allocator,
    desc: &Desc,
    kind: Kind,
    addressable: bool,
) -> Option<(Resource, Slot)> {
    let device = runtime.device();
    let size = desc.width.max(1);
    // A D3D12 buffer's `alignment` is usually 0 (unconstrained); a buffer
    // wants at least the device's `minStorageBufferOffsetAlignment` for
    // descriptor offsets, but the allocation alignment the suballocator
    // honours comes from `vkGetBufferMemoryRequirements`, so 1 is enough to
    // ask with and the driver's answer is what is used.
    let wanted_alignment = desc.alignment.max(1);
    let address = addressable && runtime.features.device_address;

    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            // The title does not tell us the usage; a buffer is read, written,
            // and copied, so declare all three plus the address use.
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                // `SHADER_DEVICE_ADDRESS` is a *usage* bit, not a create flag:
                // a buffer whose address the title uses declares it here.
                | if address {
                    vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                } else {
                    vk::BufferUsageFlags::empty()
                },
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `info` outlives the call.
    let buffer = match unsafe { device.create_buffer(&info, None) } {
        Ok(buffer) => buffer,
        Err(e) => {
            tracing::error!(size, "vulkan: a buffer could not be created ({e})");
            return None;
        }
    };

    // SAFETY: the buffer was just created and is not bound.
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let alignment = requirements.alignment.max(wanted_alignment);
    let Some(slot) = allocator.reserve(
        runtime,
        requirements.size,
        alignment,
        requirements.memory_type_bits,
        kind,
        address,
    ) else {
        tracing::error!(size, "vulkan: no memory for a buffer");
        // SAFETY: nothing references it.
        unsafe { device.destroy_buffer(buffer, None) };
        return None;
    };
    let memory = allocator.memory_of(slot);
    // SAFETY: `slot` is memory of the right type and size for this buffer, and
    // nothing else is bound in it.
    if let Err(e) = unsafe { device.bind_buffer_memory(buffer, memory, slot.offset()) } {
        tracing::error!("vulkan: a buffer could not be bound ({e})");
        // SAFETY: the bind failed, so nothing references the buffer or the
        // slot.
        unsafe {
            device.destroy_buffer(buffer, None);
            allocator.release(runtime, slot);
        }
        return None;
    }

    let address = if address {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: the buffer was created with `SHADER_DEVICE_ADDRESS`.
        unsafe { device.get_buffer_device_address(&info) }
    } else {
        0
    };

    // An upload buffer the CPU will write: hand back a mapped pointer in the
    // slot, so the caller does not have to ask again. The allocator maps the
    // whole block, so this is just the slot's address.
    if matches!(kind, Kind::Upload | Kind::Readback) {
        if let Some(pointer) = allocator.mapped(slot) {
            tracing::trace!(
                size,
                mapped = !pointer.is_null(),
                "vulkan: upload buffer made"
            );
        }
    }
    Some((Resource::Buffer { buffer, address }, slot))
}

/// A `VkImage` for `desc`, in the layout its format and flags imply.
fn create_image(
    runtime: &Runtime,
    allocator: &Allocator,
    desc: &Desc,
    kind: Kind,
) -> Option<(Resource, Slot)> {
    let device = runtime.device();
    let dxgi = desc.format as i32;
    // The image is made with the *exact* format (sRGB kept), because that is
    // the encoding the hardware decodes. A view may reinterpret it later.
    let format = format::vk_format_exact(dxgi);
    if format == vk::Format::UNDEFINED {
        tracing::error!(
            dxgi,
            "vulkan: this DXGI format has no VkFormat equivalent; the resource cannot exist on \
             this back end"
        );
        return None;
    }

    let image_type = match desc.dimension {
        DIMENSION_TEXTURE1D => vk::ImageType::TYPE_1D,
        DIMENSION_TEXTURE3D => vk::ImageType::TYPE_3D,
        // TEXTURE2D and anything unexpected: 2D, the common case.
        _ => vk::ImageType::TYPE_2D,
    };
    // A 1D texture has no height and no array layers; a 3D texture's
    // `depth_or_array_size` is the depth, not an array count.
    let depth = u32::from(desc.depth_or_array_size).max(1);
    let array_layers = if image_type == vk::ImageType::TYPE_3D {
        1
    } else {
        depth
    };
    let height = desc.height.max(1);
    let mip_levels = u32::from(desc.mip_levels).max(1);
    let samples = desc.sample_count.max(1);
    let is_depth = format::is_depth(dxgi);
    let is_typeless = format::is_typeless(dxgi);

    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if matches!(crate::resource::element(desc.format), Some((_, 4))) {
        // BC formats are sampleable, but cannot serve as storage images
        // or colour attachments. The usual over-declaration is invalid.
        if !runtime.features.texture_compression_bc
            || desc.flags & (FLAG_ALLOW_RENDER_TARGET | FLAG_ALLOW_DEPTH_STENCIL | FLAG_ALLOW_UNORDERED_ACCESS) != 0
        {
            tracing::warn!(dxgi, "vulkan: unsupported block-compressed image request");
            return None;
        }
        usage |= vk::ImageUsageFlags::SAMPLED;
    } else if is_depth {
        // A depth image is never sampled as colour; it is an attachment or a
        // sampled depth texture.
        usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::SAMPLED;
        if desc.flags & FLAG_ALLOW_UNORDERED_ACCESS != 0 {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
    } else {
        // Over-declare: the title's flags are the only hint, and a narrower
        // guess fails at the first unforeseen use. See the module docs.
        usage |= vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if desc.flags & FLAG_ALLOW_DEPTH_STENCIL != 0 {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        }
    }
    // Format-feature gate: the over-declared usage combo is not supported
    // for every format in OPTIMAL tiling (e.g. E5B9G9R9_UFLOAT_PACK32
    // lacks STORAGE/COLOR_ATTACHMENT), and creating anyway only buys
    // FORMAT_NOT_SUPPORTED plus validation cascades in callers. Refuse
    // here, named, before any handle exists.
    {
        let props = unsafe {
            runtime
                .instance()
                .get_physical_device_format_properties(runtime.physical(), format)
        };
        let mut want = vk::FormatFeatureFlags::empty();
        if usage.contains(vk::ImageUsageFlags::SAMPLED) {
            want |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
        }
        if usage.contains(vk::ImageUsageFlags::STORAGE) {
            want |= vk::FormatFeatureFlags::STORAGE_IMAGE;
        }
        if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
            want |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        }
        if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
            want |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
        }
        if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
            want |= vk::FormatFeatureFlags::TRANSFER_SRC;
        }
        if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            want |= vk::FormatFeatureFlags::TRANSFER_DST;
        }
        if props.optimal_tiling_features & want != want {
            tracing::warn!(
                dxgi,
                "vulkan: image format lacks optimal-tiling usage features; skipped"
            );
            return None;
        }
    }

    let _ = FLAG_ALLOW_RENDER_TARGET;
    let _ = FLAG_DENY_SHADER_RESOURCE;

    let mut flags = vk::ImageCreateFlags::empty();
    if is_typeless {
        // The resource's format is a placeholder; a view chooses the real one.
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
    }
    if image_type == vk::ImageType::TYPE_2D && array_layers >= 6 {
        // A cube is six array layers; the title may view it as a cube.
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if samples > 1 && image_type == vk::ImageType::TYPE_2D && array_layers == 1 {
        // MSAA without a resolve: the port resolves through copies.
        flags |= vk::ImageCreateFlags::empty();
    }

    let extent = vk::Extent3D {
        width: desc.width.max(1) as u32,
        height,
        depth: if image_type == vk::ImageType::TYPE_3D {
            depth
        } else {
            1
        },
    };
    let info = vk::ImageCreateInfo::default()
        .image_type(image_type)
        .format(format)
        .extent(extent)
        .mip_levels(mip_levels)
        .array_layers(array_layers)
        .samples(if samples == 1 {
            vk::SampleCountFlags::TYPE_1
        } else if samples <= 2 {
            vk::SampleCountFlags::TYPE_2
        } else if samples <= 4 {
            vk::SampleCountFlags::TYPE_4
        } else if samples <= 8 {
            vk::SampleCountFlags::TYPE_8
        } else {
            vk::SampleCountFlags::TYPE_16
        })
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        // The first barrier transitions from UNDEFINED, which is what the
        // title's "COMMON before first use" means.
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .flags(flags);
    // SAFETY: `info` outlives the call.
    let image = match unsafe { device.create_image(&info, None) } {
        Ok(image) => image,
        Err(e) => {
            tracing::error!(
                width = extent.width,
                height = extent.height,
                "vulkan: an image could not be created ({e})"
            );
            return None;
        }
    };

    // SAFETY: the image was just created and is not bound.
    let requirements = unsafe { device.get_image_memory_requirements(image) };
    let alignment = requirements.alignment.max(desc.alignment.max(1));
    let Some(slot) = allocator.reserve(
        runtime,
        requirements.size,
        alignment,
        requirements.memory_type_bits,
        kind,
        // Images never carry a device address.
        false,
    ) else {
        tracing::error!("vulkan: no memory for an image");
        // SAFETY: nothing references it.
        unsafe { device.destroy_image(image, None) };
        return None;
    };
    let memory = allocator.memory_of(slot);
    // SAFETY: `slot` is memory of the right type and size for this image, and
    // nothing else is bound in it.
    if let Err(e) = unsafe { device.bind_image_memory(image, memory, slot.offset()) } {
        tracing::error!("vulkan: an image could not be bound ({e})");
        // SAFETY: the bind failed, so nothing references the image or the slot.
        unsafe {
            device.destroy_image(image, None);
            allocator.release(runtime, slot);
        }
        return None;
    }
    Some((Resource::Image { image, format }, slot))
}

/// Destroys a resource made by [`create`] and releases its memory.
///
/// # Safety
///
/// The GPU must be done with the resource. The caller either knows that (a
/// resource that was never submitted) or has parked the handle through
/// [`super::retire`] and is calling this from the retirement pass.
pub(crate) unsafe fn destroy(
    runtime: &Runtime,
    allocator: &Allocator,
    resource: Resource,
    slot: Slot,
) {
    // SAFETY: the caller proved the GPU is done with it.
    unsafe {
        match resource {
            Resource::Buffer { buffer, .. } => runtime.device().destroy_buffer(buffer, None),
            Resource::Image { image, .. } => runtime.device().destroy_image(image, None),
        }
        allocator.release(runtime, slot);
    }
}

/// The `VkBuffer` handle of a [`Resource::Buffer`], or `None` for an image.
pub(crate) fn as_buffer(resource: Resource) -> Option<vk::Buffer> {
    match resource {
        Resource::Buffer { buffer, .. } => Some(buffer),
        Resource::Image { .. } => None,
    }
}

/// The device address of a [`Resource::Buffer`], or `None` if it has none or
/// is an image. This is what `ID3D12Resource::GetGPUVirtualAddress` returns.
pub(crate) fn address_of(resource: Resource) -> Option<u64> {
    match resource {
        Resource::Buffer { address, .. } if address != 0 => Some(address),
        _ => None,
    }
}

/// The guest address range a created buffer occupies, ready for
/// [`Addresses::add`](super::addresses::Addresses::add).
///
/// This is the **one place** that decides what "the buffer's guest address" is,
/// so the address a title is handed and the address the interval map resolves
/// cannot disagree. A title asking for `GetGPUVirtualAddress` gets
/// [`address_of`]; the map records the same number, and the size the buffer was
/// made with.
///
/// `None` for an image (no address), for a buffer made without one, and for a
/// zero-sized buffer — a zero-sized range cannot be resolved to anything and
/// would be a hole in the map rather than an entry in it.
pub(crate) fn guest_range(resource: Resource, desc: &Desc) -> Option<super::addresses::Entry> {
    let host = address_of(resource)?;
    let size = desc.width;
    if size == 0 {
        return None;
    }
    Some(super::addresses::Entry {
        // The title's address and the map's key are the same number by
        // construction: the host does not invent a guest address, it records
        // the one it handed out.
        guest: host,
        host,
        size,
        buffer: match resource {
            Resource::Buffer { buffer, .. } => buffer.as_raw(),
            Resource::Image { .. } => return None,
        },
    })
}

/// Uploads `bytes` into `image`, transitioning it from `UNDEFINED` to
/// `SHADER_READ_ONLY_OPTIMAL` on the way.
///
/// This is the first half of the resource bridge: a title texture arrives as
/// bytes (or is filled by a shader), and the Vulkan side needs them *in a
/// `VkImage`* before anything can sample or present it. It is a real function,
/// not test scaffolding — the host path will call it to seed every title
/// texture it samples — and the test below proves the round trip on hardware.
///
/// `width`/`height` are texels and `texel_bytes` is the format's size (4 for
/// `R8G8B8A8_UNORM`). `bytes.len()` must be at least `width * height *
/// texel_bytes`; anything shorter is a caller bug and returns `false` rather
/// than uploading a partial image.
///
/// Returns whether the copy ran. Every step is logged on failure.
///
/// # Safety
///
/// `image` must be a live `VkImage` made with `TRANSFER_DST` and
/// `SAMPLED` usage, and no other submission may be using it.
pub(crate) unsafe fn upload_image(
    runtime: &Runtime,
    allocator: &Allocator,
    image: vk::Image,
    width: u32,
    height: u32,
    texel_bytes: u64,
    bytes: &[u8],
) -> bool {
    let need = u64::from(width) * u64::from(height) * texel_bytes;
    if (bytes.len() as u64) < need || need == 0 {
        tracing::error!(
            "vulkan: upload_image has {} bytes for a {width}x{height} image needing {need}",
            bytes.len()
        );
        return false;
    }
    // SAFETY: the caller checked `bytes` covers the tight texel size.
    unsafe { upload_image_inner(runtime, allocator, image, width, height, bytes) }
}

/// Uploads tightly packed `bytes` (exactly the image's block-texel
/// size — block-compressed formats, where `width * height *
/// texel_bytes` is not the packed size) into mip 0 slice 0 of
/// `image`, transitioning it from `UNDEFINED` to
/// `SHADER_READ_ONLY_OPTIMAL`. Same contract as [`upload_image`]
/// except the caller vouches `bytes` is the exact packed mip.
///
/// # Safety
///
/// Same as [`upload_image`].
pub(crate) unsafe fn upload_image_packed(
    runtime: &Runtime,
    allocator: &Allocator,
    image: vk::Image,
    width: u32,
    height: u32,
    bytes: &[u8],
) -> bool {
    if bytes.is_empty() {
        tracing::error!("vulkan: upload_image_packed called with no bytes");
        return false;
    }
    // SAFETY: the caller vouches for the packed size.
    unsafe { upload_image_inner(runtime, allocator, image, width, height, bytes) }
}

/// The shared upload body: staging buffer of exactly `bytes.len()`
/// (the caller checked coverage), one copy, transitions to
/// `SHADER_READ_ONLY_OPTIMAL` for mip 0 slice 0.
///
/// # Safety
///
/// `image` must be live with `TRANSFER_DST` usage and idle; `bytes`
/// must hold the full tightly packed mip 0 of `width`×`height`.
unsafe fn upload_image_inner(
    runtime: &Runtime,
    allocator: &Allocator,
    image: vk::Image,
    width: u32,
    height: u32,
    bytes: &[u8],
) -> bool {
    let device = runtime.device();
    let need = bytes.len() as u64;

    // A staging buffer the CPU writes and the card reads.
    let staging_desc = Desc {
        dimension: DIMENSION_BUFFER,
        alignment: 0,
        width: need,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        flags: 0,
    };
    let Some((staging, staging_slot)) =
        create_buffer(runtime, allocator, &staging_desc, Kind::Upload, false)
    else {
        tracing::error!("vulkan: upload_image could not make a staging buffer");
        return false;
    };
    let Some(buffer) = as_buffer(staging) else {
        tracing::error!("vulkan: the staging resource is not a buffer");
        return false;
    };
    let Some(pointer) = allocator.mapped(staging_slot) else {
        tracing::error!("vulkan: the staging buffer is not mapped");
        return false;
    };
    // SAFETY: the mapping covers `need` bytes (it was made for exactly that).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), pointer, need as usize);
    }

    // Record the copy on a one-shot command buffer.
    let Some(mut pool) = super::cmd::Pool::new(runtime, super::device::Family::Graphics) else {
        tracing::error!("vulkan: upload_image could not make a command pool");
        return false;
    };
    let Some(cmd) = pool.begin(runtime) else {
        tracing::error!("vulkan: upload_image could not begin a command buffer");
        return false;
    };

    let to_copy = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let to_copy = [to_copy];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&to_copy);
    // SAFETY: `cmd` is recording and `image`/`buffer` are live.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dependency);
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
                width,
                height,
                depth: 1,
            });
        device.cmd_copy_buffer_to_image(
            cmd,
            buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }

    // And transition to the layout a sampler reads.
    let to_sample = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let to_sample = [to_sample];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&to_sample);
    // SAFETY: `cmd` is recording.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dependency);
        if !pool.end(runtime, cmd) {
            tracing::error!("vulkan: upload_image could not end the command buffer");
            return false;
        }
    }

    let mut timeline = match super::sync::Timeline::new(runtime, "upload_image") {
        Some(timeline) => timeline,
        None => {
            tracing::error!("vulkan: upload_image could not make a timeline");
            return false;
        }
    };
    let batch = super::sync::Batch {
        buffer: cmd,
        waits: &[],
    };
    let submitted = super::sync::submit(
        runtime,
        super::device::Family::Graphics,
        &[batch],
        Some((&mut timeline, 1)),
    );
    let done = submitted && timeline.wait_for(runtime, 1, 10_000_000_000);

    // The staging buffer is only safe to free once the copy has run.
    // SAFETY: the caller owns `image`; the staging buffer is done with.
    unsafe {
        destroy(runtime, allocator, staging, staging_slot);
        timeline.destroy(runtime);
        pool.destroy(runtime);
    }
    if !done {
        tracing::error!("vulkan: upload_image's copy did not complete");
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer_desc(size: u64) -> Desc {
        Desc {
            dimension: DIMENSION_BUFFER,
            alignment: 0,
            width: size,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            flags: 0,
        }
    }

    fn texture_desc(width: u64, height: u32, format: u32, flags: u32) -> Desc {
        Desc {
            dimension: DIMENSION_TEXTURE2D,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            flags,
        }
    }

    /// A buffer comes up, is bound, and has a device address — which is the
    /// whole point of a D3D12 buffer (its GPU virtual address).
    #[test]
    fn a_buffer_comes_up_with_an_address() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        let (resource, slot) = create(runtime, &allocator, &buffer_desc(4096), Kind::Default, true)
            .expect("a buffer");
        let Some(buffer) = as_buffer(resource) else {
            panic!("a buffer desc must make a buffer");
        };
        assert_ne!(buffer, vk::Buffer::null());
        assert!(
            address_of(resource).is_some(),
            "a D3D12 buffer's GPU virtual address must be a device address"
        );
        // SAFETY: nothing was submitted.
        unsafe {
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    /// An upload buffer is host-visible: the allocator maps it, and the slot
    /// gives a pointer the CPU can write.
    #[test]
    fn an_upload_buffer_is_mapped() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        let (resource, slot) = create(runtime, &allocator, &buffer_desc(4096), Kind::Upload, false)
            .expect("an upload buffer");
        let pointer = allocator.mapped(slot).expect("upload memory is mapped");
        // SAFETY: the slot maps at least 4096 bytes.
        unsafe { std::ptr::write_bytes(pointer, 0x5a, 4096) };
        // SAFETY: nothing was submitted.
        unsafe {
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    /// A colour texture comes up as an image, with the sRGB encoding kept, and
    /// no device address (images do not have one).
    #[test]
    /// Pixels uploaded into a `VkImage` arrive intact.
    ///
    /// This is the **resource bridge's** first proof on hardware: a texture
    /// described by the same [`Desc`] the D3D12 path uses is made as a
    /// `VkImage`, the bytes are staged in, and a copy back returns them
    /// unchanged. Nothing samples it here — `shader_tests` already proves a
    /// sampler reads a `VkImage` — so the two together mean a title texture can
    /// reach the Vulkan side and be read.
    ///
    /// It writes a pattern rather than a flat colour so a copy that lands at
    /// the wrong stride or offset cannot pass: every texel differs from its
    /// neighbours.
    #[test]
    fn pixels_uploaded_into_an_image_come_back_unchanged() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let allocator = Allocator::new(runtime);
        let (width, height, texel) = (8u32, 8u32, 4u64);

        // 28 = R8G8B8A8_UNORM.
        let (resource, slot) = create(
            runtime,
            &allocator,
            &texture_desc(u64::from(width), height, 28, FLAG_ALLOW_RENDER_TARGET),
            Kind::Default,
            false,
        )
        .expect("a texture");
        let image = match resource {
            Resource::Image { image, .. } => image,
            Resource::Buffer { .. } => panic!("a texture desc must make an image"),
        };

        // A pattern: each texel's four channels are distinct and vary with x/y.
        let mut source = Vec::with_capacity((width * height) as usize * texel as usize);
        for y in 0..height {
            for x in 0..width {
                source.push((x * 16) as u8);
                source.push((y * 16) as u8);
                source.push(0x40);
                source.push(0xff);
            }
        }

        // SAFETY: `image` was made for TRANSFER_DST and SAMPLED and nothing
        // else is using it.
        let uploaded = unsafe {
            upload_image(runtime, &allocator, image, width, height, texel, &source)
        };
        assert!(uploaded, "the upload should have run to completion");

        // Copy it back into a readback buffer and compare.
        let need = u64::from(width) * u64::from(height) * texel;
        let readback_desc = Desc {
            dimension: DIMENSION_BUFFER,
            alignment: 0,
            width: need,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            flags: 0,
        };
        let (readback, readback_slot) =
            create_buffer(runtime, &allocator, &readback_desc, Kind::Readback, false)
                .expect("a readback buffer");
        let readback_buffer = as_buffer(readback).expect("a buffer");

        let Some(mut pool) = super::super::cmd::Pool::new(runtime, super::super::device::Family::Graphics) else {
            panic!("a command pool");
        };
        let cmd = pool.begin(runtime).expect("a command buffer");
        let to_copy = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let to_copy = [to_copy];
        let dependency = vk::DependencyInfo::default().image_memory_barriers(&to_copy);
        // SAFETY: `cmd` is recording; `image` and `readback_buffer` are live.
        unsafe {
            runtime
                .device()
                .cmd_pipeline_barrier2(cmd, &dependency);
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
                    width,
                    height,
                    depth: 1,
                });
            runtime.device().cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback_buffer,
                &[region],
            );
        }
        // SAFETY: `cmd` is recording.
        unsafe {
            assert!(pool.end(runtime, cmd), "the command buffer should end");
        }
        let mut timeline = super::super::sync::Timeline::new(runtime, "upload test").expect("a timeline");
        let batch = super::super::sync::Batch {
            buffer: cmd,
            waits: &[],
        };
        let submitted = super::super::sync::submit(
            runtime,
            super::super::device::Family::Graphics,
            &[batch],
            Some((&mut timeline, 1)),
        );
        assert!(submitted, "the copy back should submit");
        assert!(
            timeline.wait_for(runtime, 1, 10_000_000_000),
            "the copy back should finish"
        );

        let pointer = allocator.mapped(readback_slot).expect("readback is mapped");
        // SAFETY: the mapping covers `need` bytes and the GPU is done writing.
        let got = unsafe { std::slice::from_raw_parts(pointer, need as usize) };
        assert_eq!(got, &source[..], "the pixels must survive the round trip");

        // SAFETY: the GPU is idle for these resources.
        unsafe {
            timeline.destroy(runtime);
            pool.destroy(runtime);
            destroy(runtime, &allocator, readback, readback_slot);
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    #[test]
    fn a_texture_comes_up_as_an_image() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        // 28 = R8G8B8A8_UNORM.
        let (resource, slot) = create(
            runtime,
            &allocator,
            &texture_desc(64, 64, 28, FLAG_ALLOW_RENDER_TARGET),
            Kind::Default,
            false,
        )
        .expect("a texture");
        match resource {
            Resource::Image { format, .. } => {
                assert_eq!(format.as_raw(), vk::Format::R8G8B8A8_UNORM.as_raw());
            }
            Resource::Buffer { .. } => panic!("a texture desc must make an image"),
        }
        assert!(
            address_of(resource).is_none(),
            "an image has no device address"
        );
        // SAFETY: nothing was submitted.
        unsafe {
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    #[test]
    fn a_bc3_texture_supports_packed_upload() {
        let Some(runtime) = Runtime::get() else { return };
        if !runtime.features.texture_compression_bc {
            return;
        }
        let allocator = Allocator::new(runtime);
        let (resource, slot) = create(
            runtime, &allocator, &texture_desc(64, 64, 77, 0), Kind::Default, false,
        ).expect("a BC3 image");
        let Resource::Image { image, format } = resource else { panic!("expected an image") };
        assert_eq!(format.as_raw(), vk::Format::BC3_UNORM_BLOCK.as_raw());
        // SAFETY: the new image has 16 by 16 BC3 blocks of 16 bytes.
        unsafe {
            assert!(upload_image_packed(runtime, &allocator, image, 64, 64, &[0x55; 4096]));
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    /// A depth texture is made as a depth format with the depth aspect, not a
    /// colour format — a depth image with a colour format is a validation
    /// error, so this is the one that would bite.
    #[test]
    fn a_depth_texture_is_a_depth_image() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        // 45 = D24_UNORM_S8_UINT.
        let (resource, slot) = create(
            runtime,
            &allocator,
            &texture_desc(64, 64, 45, FLAG_ALLOW_DEPTH_STENCIL),
            Kind::Default,
            false,
        )
        .expect("a depth texture");
        match resource {
            Resource::Image { format, .. } => assert_eq!(
                format.as_raw(),
                vk::Format::D24_UNORM_S8_UINT.as_raw(),
                "a depth texture must be a depth format"
            ),
            Resource::Buffer { .. } => panic!("a texture desc must make an image"),
        }
        // SAFETY: nothing was submitted.
        unsafe {
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    /// A format Vulkan has no equivalent for is refused, not guessed.
    #[test]
    fn an_unrepresentable_format_is_refused() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        // 65 = A8_UNORM: no VkFormat.
        let made = create(
            runtime,
            &allocator,
            &texture_desc(64, 64, 65, 0),
            Kind::Default,
            false,
        );
        assert!(
            made.is_none(),
            "a format with no VkFormat must not become a guess"
        );
        // SAFETY: nothing was made.
        unsafe { allocator.destroy(runtime) };
    }

    /// A typeless texture gets the mutable-format flag, because a view will
    /// choose the real format.
    #[test]
    fn a_typeless_texture_is_mutable() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        // 27 = R8G8B8A8_TYPELESS.
        let (resource, slot) = create(
            runtime,
            &allocator,
            &texture_desc(64, 64, 27, 0),
            Kind::Default,
            false,
        )
        .expect("a typeless texture");
        // The flag is not readable back from the handle, but the creation
        // succeeding with MUTABLE_FORMAT is what the driver checks; the
        // property we can assert is that it is an image at all.
        assert!(matches!(resource, Resource::Image { .. }));
        // SAFETY: nothing was submitted.
        unsafe {
            destroy(runtime, &allocator, resource, slot);
            allocator.destroy(runtime);
        }
    }

    /// A created buffer's guest range goes into the interval map and resolves
    /// back to the same address — the round trip root descriptors depend on.
    ///
    /// No device: a `Resource` is a pair of numbers, so the mapping can be
    /// proved without a card, which is the whole reason the map was built
    /// separately from the resource path.
    #[test]
    fn a_buffers_guest_range_resolves_back_to_its_address() {
        use super::super::addresses::Addresses;

        let resource = Resource::Buffer {
            buffer: vk::Buffer::from_raw(0x1234),
            address: 0x7fff_0000_1000,
        };
        let desc = Desc {
            dimension: super::super::resource::DIMENSION_BUFFER,
            alignment: 0,
            width: 4_096,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            flags: 0,
        };
        let entry = guest_range(resource, &desc).expect("a buffer with an address has a range");
        // The title's address and the map's key are the same number.
        assert_eq!(entry.guest, 0x7fff_0000_1000);
        assert_eq!(entry.host, 0x7fff_0000_1000);
        assert_eq!(entry.size, 4_096);
        assert_eq!(entry.buffer, 0x1234);

        let mut addresses = Addresses::new();
        assert!(addresses.add(entry), "the range must go in");

        // Every byte inside resolves, the first byte past the end does not.
        assert_eq!(addresses.resolve(0x7fff_0000_1000), Ok(0x7fff_0000_1000));
        assert_eq!(addresses.resolve(0x7fff_0000_1fff), Ok(0x7fff_0000_1fff));
        assert!(
            addresses.resolve(0x7fff_0000_2000).is_err(),
            "one byte past the end is not in the buffer"
        );
        // A span that fits resolves; one that runs off the end is refused with
        // a reason naming the address, rather than reading past the buffer.
        assert!(addresses.resolve_span(0x7fff_0000_1fff, 1).is_ok());
        let over = addresses
            .resolve_span(0x7fff_0000_1fff, 2)
            .expect_err("two bytes from the last one runs off the end");
        assert!(over.reason().contains("0x7fff00001fff"), "{}", over.reason());
    }

    /// An image, a buffer with no address, and a zero-sized buffer all have no
    /// guest range. Recording any of them would put a hole in the map that
    /// resolves to nothing, which is worse than not recording it.
    #[test]
    fn what_has_no_guest_address_has_no_range() {
        let image = Resource::Image {
            image: vk::Image::from_raw(0x9),
            format: vk::Format::R8G8B8A8_UNORM,
        };
        let buffer_without_address = Resource::Buffer {
            buffer: vk::Buffer::from_raw(0x10),
            address: 0,
        };
        let addressed = Resource::Buffer {
            buffer: vk::Buffer::from_raw(0x11),
            address: 0x5000,
        };
        let sized = Desc {
            dimension: super::super::resource::DIMENSION_BUFFER,
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            flags: 0,
        };
        let zero = Desc { width: 0, ..sized };

        assert!(guest_range(image, &sized).is_none(), "an image has no address");
        assert!(
            guest_range(buffer_without_address, &sized).is_none(),
            "a buffer made without an address has none to record"
        );
        assert!(
            guest_range(addressed, &zero).is_none(),
            "a zero-sized range is a hole, not an entry"
        );
        // And the one that should work does.
        assert_eq!(
            guest_range(addressed, &sized).map(|e| (e.guest, e.size)),
            Some((0x5000, 256))
        );
    }
}
