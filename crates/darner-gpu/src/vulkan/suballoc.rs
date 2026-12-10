//! Suballocation: many resources out of few `VkDeviceMemory` blocks.
//!
//! # Why this is not optional
//!
//! The title makes a D3D12 **heap per buffer** in several places — the
//! `GPU_UPLOAD` path (`Host::card_mapped_buffer_in_heap`) is one heap and one
//! resource per buffer, and the pool heaps are another. D3D12 lets a program
//! make tens of thousands of heaps; Vulkan does not:
//! `VkPhysicalDeviceLimits::maxMemoryAllocationCount` is a hard cap on live
//! `vkAllocateMemory` calls, and it is commonly **4096** on desktop drivers.
//!
//! So a port that gave every heap its own `vkAllocateMemory` would fail a
//! long way into a session, with an out-of-memory error that has nothing to do
//! with memory: it would have run out of *allocations*. The D3D12 path already
//! solves the same problem on its side (`crate::poolheap`, `crate::heaps`,
//! `crate::cardmem` all suballocate), so this is the Vulkan half of a design
//! the port already has.
//!
//! # The strategy, and why it is this simple
//!
//! A **bump allocator per (memory type, kind) block**. Each block is one
//! `vkAllocateMemory` of at least [`MIN_BLOCK`] bytes, doubling as it fills up
//! to a ceiling; an allocation is a bump of the block's cursor, aligned to the
//! resource's `alignment`. Freed space is **not** reused: a block is only
//! retired when every resource in it is gone, which is checked with a live
//! count.
//!
//! That sounds wasteful, and for a general-purpose renderer it would be. It
//! fits *this* title for a reason worth stating:
//!
//! * The title does its own suballocation inside the big heaps it asks for
//!   (`crate::poolheap` etc.), so the host sees a small number of **large**
//!   allocations and a large number of **small, short-lived** ones (the
//!   `GPU_UPLOAD` per-buffer heaps). Bump-per-block suits both: the large ones
//!   get a block of their own by size, the small ones pack into a shared
//!   block.
//! * Resources are made in runs (a load, a streaming ring) and released in
//!   runs, so blocks retire in practice rather than fragmenting for ever.
//!
//! If profiling later shows a block that never retires while its neighbours
//! churn, the fix is a free list in the block — a local change to [`Block`],
//! not a redesign. Round 1 deliberately does not build it, because a free list
//! is the part that needs real allocation traces to get right, and the bump
//! path is provably correct.
//!
//! # What is *not* suballocated
//!
//! * Memory with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` when the block would
//!   be shared: the address of a shared block's range is `base + offset`,
//!   which is fine, but a *dedicated* allocation is what the driver
//!   recommends for large images (`VkMemoryDedicatedRequirements`). Those go
//!   through [`super::memory::allocate`] directly.
//! * Anything the driver reports `prefersDedicatedAllocation` for.
//!
//! # Threading
//!
//! One mutex per allocator. The title makes resources from several threads
//! (the loader's workers, the streaming thread), and a bump needs only the
//! cursor under the lock, never the driver.

use ash::vk;
use std::collections::HashMap;
use std::sync::Mutex;

use super::device::Runtime;
use super::memory::Kind;

/// The smallest block, so that the many small allocations pack rather than
/// each getting a 256-byte block. 64 MiB matches the granularity the title's
/// own heaps use (`Host::card_mapped_buffer_in_heap` sizes are multiples of
/// 64 KiB; the pool heaps are much larger).
const MIN_BLOCK: u64 = 64 << 20;
/// The largest block a bump will make before giving an allocation a dedicated
/// block of its own. Past this the request is almost certainly an image the
/// driver wants dedicated anyway.
const MAX_BLOCK: u64 = 512 << 20;

/// One range of a block: what a resource's memory is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    /// Which block, by index into [`Allocator::blocks`].
    block: u32,
    /// Byte offset in the block's `VkDeviceMemory`.
    offset: u64,
    /// The allocation size the caller asked for.
    size: u64,
}

impl Slot {
    /// The offset to pass to `vkBindBufferMemory`/`vkBindImageMemory`.
    pub(crate) fn offset(self) -> u64 {
        self.offset
    }
}

/// One `VkDeviceMemory` and its bump cursor.
struct Block {
    memory: vk::DeviceMemory,
    type_index: u32,
    size: u64,
    /// The next free byte.
    cursor: u64,
    /// How many live allocations point into this block.
    live: u32,
    /// `DEVICE_ADDRESS` was set when it was allocated, so an addressable
    /// buffer may be bound in it.
    addressable: bool,
    /// `vkMapMemory` result, if the block is mapped. Upload and readback
    /// blocks are mapped once and stay mapped; device-local ones never are.
    mapped: Option<*mut u8>,
}

impl Block {
    /// A range of `size` bytes aligned to `alignment`, or `None` if it does
    /// not fit.
    fn carve(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let alignment = alignment.max(1);
        // `vkGetBufferMemoryRequirements` returns a power-of-two alignment;
        // round the cursor up to it.
        let offset = self.cursor.next_multiple_of(alignment);
        let end = offset.checked_add(size)?;
        if end > self.size {
            return None;
        }
        self.cursor = end;
        self.live += 1;
        Some(offset)
    }

    /// The CPU pointer for `offset`, for a mapped block.
    fn pointer(&self, offset: u64) -> Option<*mut u8> {
        // SAFETY: the block is mapped whole (`0..size`), and `offset` is
        // inside it.
        self.mapped.map(|p| unsafe { p.add(offset as usize) })
    }
}

/// The suballocator. One per process, beside the runtime.
pub(crate) struct Allocator {
    blocks: Mutex<Vec<Block>>,
    /// The largest block this card will take, from
    /// `maxMemoryAllocationSize`, so a block is never larger than the driver
    /// allows.
    max_allocation: u64,
    /// Live bytes per memory type, for the F3 panel and the log.
    live: Mutex<HashMap<u32, u64>>,
}

impl Allocator {
    /// Makes an allocator for `runtime`'s card.
    pub(crate) fn new(runtime: &Runtime) -> Allocator {
        // `maxMemoryAllocationSize` is a `VkPhysicalDeviceMaintenance3Properties`
        // member (1.1), read at device creation; a driver that reports 0 (an
        // old one) gets the conservative default.
        let max_allocation = runtime.features.max_memory_allocation_size.max(MIN_BLOCK);
        Allocator {
            blocks: Mutex::new(Vec::new()),
            max_allocation,
            live: Mutex::new(HashMap::new()),
        }
    }

    /// Reserves `size` bytes of `kind` memory, aligned to `alignment`, that a
    /// resource with `type_bits` may be bound in.
    ///
    /// Returns the slot; the caller binds with [`Slot::offset`] and must call
    /// [`Allocator::release`] when the resource is destroyed.
    pub(crate) fn reserve(
        &self,
        runtime: &Runtime,
        size: u64,
        alignment: u64,
        type_bits: u32,
        kind: Kind,
        addressable: bool,
    ) -> Option<Slot> {
        if size == 0 {
            return None;
        }
        let type_index = super::memory::memory_type_bits(runtime, type_bits, kind)?;
        let want_mapped = matches!(kind, Kind::Upload | Kind::Readback);
        let mut blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());

        // First fit in an existing block of the same type that is big enough
        // and has the right mapping and address capability.
        for (index, block) in blocks.iter_mut().enumerate() {
            if block.type_index != type_index
                || block.addressable != addressable
                || block.mapped.is_some() != want_mapped
            {
                continue;
            }
            // A block is never re-mapped, so its mapping state is fixed.
            if let Some(offset) = block.carve(size, alignment) {
                self.note_live(type_index, size, 1);
                return Some(Slot {
                    block: index as u32,
                    offset,
                    size,
                });
            }
        }

        // Nothing fits: a new block. It is at least `MIN_BLOCK`, at least
        // what was asked for, and no larger than the driver allows.
        let grow = (MIN_BLOCK).max(size);
        let block_size = grow.min(self.max_allocation).min(MAX_BLOCK.max(grow));
        let (memory, mapped) =
            self.make_block(runtime, type_index, block_size, want_mapped, addressable)?;
        let mut block = Block {
            memory,
            type_index,
            size: block_size,
            cursor: 0,
            live: 0,
            addressable,
            mapped,
        };
        let offset = block.carve(size, alignment)?;
        blocks.push(block);
        self.note_live(type_index, size, 1);
        Some(Slot {
            block: (blocks.len() - 1) as u32,
            offset,
            size,
        })
    }

    /// The `VkDeviceMemory` a slot lives in, for `vkBindBufferMemory`.
    pub(crate) fn memory_of(&self, slot: Slot) -> vk::DeviceMemory {
        let blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        blocks[slot.block as usize].memory
    }

    /// The CPU pointer a slot maps to, for an upload or readback block.
    /// `None` for a device-local block, which is never mapped.
    pub(crate) fn mapped(&self, slot: Slot) -> Option<*mut u8> {
        let blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        blocks[slot.block as usize].pointer(slot.offset)
    }

    /// Releases a slot. A block whose last allocation goes is destroyed, so
    /// the block count does not grow without bound.
    ///
    /// # Safety
    ///
    /// The resource bound at `slot` must already be destroyed and the GPU must
    /// be done with it.
    pub(crate) unsafe fn release(&self, runtime: &Runtime, slot: Slot) {
        let mut blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        let Some(block) = blocks.get_mut(slot.block as usize) else {
            return;
        };
        block.live = block.live.saturating_sub(1);
        let type_index = block.type_index;
        if block.live > 0 {
            self.note_live(type_index, slot.size, -1);
            return;
        }
        // Last one out: unmap and free. The slot index stays, as a tombstone,
        // so other slots' block indices remain valid; the memory is null so a
        // stale `memory_of` cannot hand out a freed handle.
        if block.mapped.is_some() {
            // SAFETY: the block was mapped by `make_block` and is idle.
            unsafe { runtime.device().unmap_memory(block.memory) };
        }
        // SAFETY: nothing references it; the caller destroyed the resource.
        unsafe { runtime.device().free_memory(block.memory, None) };
        // Give the block's bytes back to the bring-up budget.
        super::budget::release_handle(block.memory);
        block.memory = vk::DeviceMemory::null();
        block.mapped = None;
        block.size = 0;
        block.cursor = 0;
        self.note_live(type_index, slot.size, -1);
    }

    /// The live bytes in each memory type, for the F3 panel.
    pub(crate) fn live_bytes(&self) -> HashMap<u32, u64> {
        self.live.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// How many blocks are alive, for the log: the number that
    /// `maxMemoryAllocationCount` is spent on.
    pub(crate) fn block_count(&self) -> usize {
        let blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        blocks
            .iter()
            .filter(|b| b.memory != vk::DeviceMemory::null())
            .count()
    }

    fn note_live(&self, type_index: u32, size: u64, sign: i64) {
        let mut live = self.live.lock().unwrap_or_else(|p| p.into_inner());
        let entry = live.entry(type_index).or_insert(0);
        if sign >= 0 {
            *entry = entry.saturating_add(size);
        } else {
            *entry = entry.saturating_sub(size);
        }
    }

    /// Allocates one `VkDeviceMemory`, and maps it when it is host-visible.
    fn make_block(
        &self,
        runtime: &Runtime,
        type_index: u32,
        size: u64,
        mapped: bool,
        addressable: bool,
    ) -> Option<(vk::DeviceMemory, Option<*mut u8>)> {
        let mut flags = vk::MemoryAllocateFlagsInfo::default();
        let want_address = addressable && runtime.features.device_address;
        if want_address {
            flags = flags.flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        }
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(type_index);
        if want_address {
            info = info.push_next(&mut flags);
        }
        // SAFETY: `info` and its chain outlive the call.
        let memory = match unsafe { runtime.device().allocate_memory(&info, None) } {
            Ok(memory) => memory,
            Err(e) => {
                tracing::error!(size, type_index, "vulkan: a memory block could not be made ({e})");
                return None;
            }
        };
        // Count the block against the bring-up budget, so a run that is meant
        // to allocate nothing cannot quietly allocate everything. The block is
        // the unit the suballocator hands out of, so this is where the real
        // number comes from.
        if !super::budget::reserve(size, "suballoc block") {
            // SAFETY: nothing uses it yet.
            unsafe { runtime.device().free_memory(memory, None) };
            return None;
        }
        super::budget::remember(memory, size);
        let pointer = if mapped {
            // SAFETY: the memory was just made and nothing uses it yet.
            match unsafe {
                runtime
                    .device()
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => Some(p.cast::<u8>()),
                Err(e) => {
                    tracing::error!("vulkan: a memory block could not be mapped ({e})");
                    // SAFETY: nothing uses it.
                    unsafe { runtime.device().free_memory(memory, None) };
                    // The block was counted before the map was tried.
                    super::budget::release_handle(memory);
                    return None;
                }
            }
        } else {
            None
        };
        tracing::debug!(size, type_index, mapped, "vulkan: memory block made");
        Some((memory, pointer))
    }

    /// Destroys every block. Only for shutdown, after the device is idle.
    ///
    /// # Safety
    ///
    /// Every resource from this allocator must be destroyed and the device
    /// idle.
    pub(crate) unsafe fn destroy(&self, runtime: &Runtime) {
        let mut blocks = self.blocks.lock().unwrap_or_else(|p| p.into_inner());
        for block in blocks.drain(..) {
            if block.memory == vk::DeviceMemory::null() {
                continue;
            }
            if block.mapped.is_some() {
                // SAFETY: the caller proved the device is idle.
                unsafe { runtime.device().unmap_memory(block.memory) };
            }
            // SAFETY: as above.
            unsafe { runtime.device().free_memory(block.memory, None) };
            super::budget::release_handle(block.memory);
        }
        self.live.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::device::Runtime;

    /// Many small reservations share one block, so the allocation count stays
    /// far below the resource count. This is the property that matters:
    /// `maxMemoryAllocationCount` is commonly 4096.
    #[test]
    fn many_small_reservations_share_a_block() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        let bits = (1u32 << runtime.memory.memory_type_count) - 1;

        let mut slots = Vec::new();
        for _ in 0..200 {
            let slot = allocator
                .reserve(runtime, 4096, 256, bits, Kind::Default, false)
                .expect("a 4 KiB reservation");
            slots.push(slot);
        }
        assert!(
            allocator.block_count() <= 2,
            "200 small reservations should share one block, got {}",
            allocator.block_count()
        );

        // Distinct, aligned, non-overlapping ranges.
        for pair in slots.windows(2) {
            assert_ne!(pair[0].offset, pair[1].offset);
            assert_eq!(pair[1].offset % 256, 0, "alignment honoured");
        }

        // SAFETY: nothing was bound, so releasing in any order is fine.
        unsafe {
            for slot in slots {
                allocator.release(runtime, slot);
            }
            allocator.destroy(runtime);
        }
    }

    /// A block is freed when its last allocation goes, so the count does not
    /// grow across make/free cycles.
    #[test]
    fn a_block_is_freed_with_its_last_allocation() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        let bits = (1u32 << runtime.memory.memory_type_count) - 1;

        for _ in 0..3 {
            let slot = allocator
                .reserve(runtime, 1 << 20, 256, bits, Kind::Default, false)
                .expect("a 1 MiB reservation");
            assert_eq!(allocator.block_count(), 1, "one block while it is live");
            // SAFETY: nothing is bound.
            unsafe { allocator.release(runtime, slot) };
            assert_eq!(allocator.block_count(), 0, "the block goes with it");
        }
        // SAFETY: nothing is live.
        unsafe { allocator.destroy(runtime) };
    }

    /// An upload block is mapped, and its slots give a usable pointer;
    /// a device-local block is not mapped at all.
    #[test]
    fn upload_blocks_are_mapped_and_device_local_ones_are_not() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let allocator = Allocator::new(runtime);
        let bits = (1u32 << runtime.memory.memory_type_count) - 1;

        let up = allocator
            .reserve(runtime, 4096, 16, bits, Kind::Upload, false)
            .expect("an upload reservation");
        let ptr = allocator.mapped(up).expect("upload memory is mapped");
        // SAFETY: the slot maps 4096 bytes.
        unsafe { std::ptr::write_bytes(ptr, 0xab, 4096) };
        // SAFETY: nothing is bound.
        unsafe { allocator.release(runtime, up) };

        let local = allocator
            .reserve(runtime, 4096, 16, bits, Kind::Default, false)
            .expect("a device-local reservation");
        assert!(
            allocator.mapped(local).is_none(),
            "device-local memory must not be mapped"
        );
        // SAFETY: nothing is bound.
        unsafe {
            allocator.release(runtime, local);
            allocator.destroy(runtime);
        }
    }
}
