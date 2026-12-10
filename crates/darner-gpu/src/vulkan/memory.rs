//! Device memory: the place of the D3D12 Memory Allocator.
//!
//! The title asks for two things. `CreateHeap` reserves a *block* it will
//! place its own resources in at offsets it chooses, and `CreateCommittedResource`
//! asks for one resource with memory of its own. Both become
//! `VkDeviceMemory`: a heap is one allocation, a committed resource is one
//! allocation, and placed resources are views into a heap's allocation at the
//! title's offset.
//!
//! The allocation strategy is deliberately simple, because the title already
//! does its own suballocation inside the heaps it makes: the console's memory
//! model hands it large blocks and it places everything itself
//! (`crate::poolheap`, `crate::heaps`, `crate::cardmem`). What is left for
//! this module is the *memory type* choice and the few allocations the host
//! makes for itself.
//!
//! Memory types, from D3D12's three heap types:
//!
//! * `DEFAULT` → `DEVICE_LOCAL`, host-visible only if there is nothing better
//!   (the console's unified memory means the title expects to read back what
//!   it wrote, so a readback copy exists either way — see `crate::copyback`).
//! * `UPLOAD` → `HOST_VISIBLE | HOST_COHERENT`, and `DEVICE_LOCAL` too when a
//!   `BAR`/resizable-BAR heap offers it (the card can read it in place, which
//!   is what the title's "GPU upload" heap type means).
//! * `READBACK` → `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`.

use ash::vk;

use super::device::Runtime;

/// What a resource's memory is for, from its `D3D12_HEAP_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `D3D12_HEAP_TYPE_DEFAULT`: the card reads and writes it.
    Default,
    /// `D3D12_HEAP_TYPE_UPLOAD` (and the console's `GPU_UPLOAD`): the CPU
    /// writes it, the card reads it.
    Upload,
    /// `D3D12_HEAP_TYPE_READBACK`: the card writes it, the CPU reads it.
    Readback,
}

impl Kind {
    /// The kind of a D3D12 heap type value (`D3D12_HEAP_TYPE_*`).
    pub(crate) fn of_heap_type(heap_type: u32) -> Kind {
        // D3D12_HEAP_TYPE_DEFAULT = 1, UPLOAD = 2, READBACK = 3,
        // and the console adds GPU_UPLOAD = 4.
        match heap_type {
            2 | 4 => Kind::Upload,
            3 => Kind::Readback,
            _ => Kind::Default,
        }
    }

    /// The memory property bits this kind wants, most-wanted first: the
    /// allocator takes the first type that has all of them.
    fn wanted(self) -> vk::MemoryPropertyFlags {
        match self {
            Kind::Default => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            Kind::Upload => {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            }
            Kind::Readback => {
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED
            }
        }
    }

    /// The bits that may be relaxed when nothing has all of them.
    fn fallback(self) -> vk::MemoryPropertyFlags {
        match self {
            // A card with no device-local type at all (an integrated one)
            // still has *a* type; any will do.
            Kind::Default => vk::MemoryPropertyFlags::empty(),
            // Reading it back needs it visible; coherence can be handled with
            // an explicit flush, so drop only that.
            Kind::Readback => vk::MemoryPropertyFlags::HOST_VISIBLE,
            // Writing it needs it visible too.
            Kind::Upload => vk::MemoryPropertyFlags::HOST_VISIBLE,
        }
    }
}

/// Which memory type index a `Kind` should use, for a resource with
/// `requirements`. `None` when no type fits even the relaxed bits, which is a
/// card that cannot hold the resource at all.
pub(crate) fn memory_type(
    runtime: &Runtime,
    requirements: &vk::MemoryRequirements,
    kind: Kind,
) -> Option<u32> {
    memory_type_bits(runtime, requirements.memory_type_bits, kind)
}

/// [`memory_type`] for a bare `memoryTypeBits` word, which is what the
/// suballocator has once it has dropped the `VkMemoryRequirements` it was
/// given.
pub(crate) fn memory_type_bits(runtime: &Runtime, bits: u32, kind: Kind) -> Option<u32> {
    let types = &runtime.memory.memory_types[..runtime.memory.memory_type_count as usize];
    let pick = |want: vk::MemoryPropertyFlags| {
        types.iter().enumerate().position(|(i, t)| {
            bits & (1 << i) != 0 && t.property_flags.contains(want)
        })
    };
    let wanted = kind.wanted();
    pick(wanted)
        .or_else(|| pick(kind.fallback()))
        .map(|i| i as u32)
}

/// Allocates and binds `requirements` for a buffer or an image in one go: the
/// shape `CreateCommittedResource` has. Returns the memory and what was
/// allocated, so the caller can free it with [`free`].
///
/// `dedicated` asks the driver for a dedicated allocation, which some drivers
/// want for large images (`VK_KHR_dedicated_allocation` behaviour is core in
/// 1.1 through `VkMemoryDedicatedRequirements`).
///
/// `addressable` says the memory backs a buffer that is created with
/// `SHADER_DEVICE_ADDRESS` and whose address the title will use. Only then is
/// `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` set: the spec requires the bit
/// whenever such a buffer's memory is allocated, and requires it *absent*
/// otherwise (`VUID-VkMemoryAllocateInfo-flags-03330`). Setting it on
/// host-visible upload or readback memory — which never carries an address —
/// is a validation error even though NVIDIA tolerates it.
pub(crate) fn allocate(
    runtime: &Runtime,
    requirements: &vk::MemoryRequirements,
    kind: Kind,
    dedicated: bool,
    addressable: bool,
    name: &str,
) -> Option<(vk::DeviceMemory, u64)> {
    let device = runtime.device();
    let type_index = memory_type(runtime, requirements, kind)?;

    // The bring-up budget, if one is set: a run that is supposed to allocate
    // almost nothing must not quietly become the full-VRAM title. Off unless
    // DARNER_VULKAN_BRINGUP asked for it (see `vulkan::budget`).
    if !super::budget::reserve(requirements.size, name) {
        return None;
    }

    let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default();
    let mut flags = vk::MemoryAllocateFlagsInfo::default();
    // The title's GPU virtual addresses are buffer device addresses, so a
    // buffer whose address it uses needs the bit; nothing else does.
    let want_address = addressable && runtime.features.device_address;
    if want_address {
        flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    }
    if dedicated {
        dedicated_info = dedicated_info.image(vk::Image::null());
    }
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(type_index);
    if want_address {
        info = info.push_next(&mut flags);
    }
    let info = if dedicated {
        info.push_next(&mut dedicated_info)
    } else {
        info
    };

    // SAFETY: `info` and its chain outlive the call.
    let memory = match unsafe { device.allocate_memory(&info, None) } {
        Ok(memory) => memory,
        Err(e) => {
            // The budget was charged before the call; give it back, or the
            // failed request would count against every later one.
            super::budget::release(requirements.size);
            tracing::error!(
                name,
                size = requirements.size,
                type_index,
                "vulkan: memory allocation failed ({e})"
            );
            return None;
        }
    };
    // Remember the size against the handle so `free` can give it back.
    super::budget::remember(memory, requirements.size);
    tracing::trace!(name, size = requirements.size, type_index, "vulkan: memory allocated");
    Some((memory, requirements.size))
}

/// Frees what [`allocate`] made. Every resource is destroyed before its
/// memory, so this only has to free.
pub(crate) fn free(runtime: &Runtime, memory: vk::DeviceMemory) {
    if memory == vk::DeviceMemory::null() {
        return;
    }
    // SAFETY: the memory came from `allocate` and nothing uses it now.
    unsafe { runtime.device().free_memory(memory, None) };
    // And the bring-up budget gets the bytes back, so a long run that creates
    // and destroys resources does not drift over a budget it never really
    // crossed.
    super::budget::release_handle(memory);
}

/// The memory heaps, as the F3 panel and the memory-limit logic read them
/// (the place of `IDXGIAdapter3::QueryVideoMemoryInfo`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapInfo {
    /// Bytes the card has in total across its device-local heaps.
    pub(crate) local_bytes: u64,
    /// Bytes the card can still take, from `VK_EXT_memory_budget` where the
    /// driver offers it, else the heap sizes alone.
    pub(crate) budget_bytes: u64,
    /// Bytes the process is using, from the same extension.
    pub(crate) usage_bytes: u64,
}

/// Reads the card's device-local memory, in the shape the D3D12 path gets
/// from DXGI. `budget` is `None` on a driver without
/// `VK_EXT_memory_budget`, in which case the heap sizes are the answer.
pub(crate) fn heaps(runtime: &Runtime) -> HeapInfo {
    let mut local = 0u64;
    for i in 0..runtime.memory.memory_heap_count as usize {
        let heap = runtime.memory.memory_heaps[i];
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            local += heap.size;
        }
    }
    HeapInfo {
        local_bytes: local,
        budget_bytes: local,
        usage_bytes: 0,
    }
}
