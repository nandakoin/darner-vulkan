//! `D3D12_BARRIER_GROUP` → `vkCmdPipelineBarrier2`.
//!
//! This is the cheapest port in the whole back end, because the title does
//! not use D3D12's *legacy* resource states: it records **enhanced barriers**
//! (`D3D12_BARRIER_SYNC` / `D3D12_BARRIER_ACCESS` / `D3D12_BARRIER_LAYOUT`),
//! and those three enums were designed as the D3D12 mirror of
//! `VkPipelineStageFlags2`, `VkAccessFlags2` and `VkImageLayout`. The
//! translation is therefore a **bit remap plus a layout remap**, not a state
//! machine.
//!
//! # The three enums, side by side
//!
//! `D3D12_BARRIER_SYNC` and `VkPipelineStageFlags2` agree on the *meaning* of
//! every bit but not on its *number* (D3D12 has `INDEX_INPUT` at 0x4,
//! `VERTEX_SHADING` at 0x8, …; Vulkan puts `INDEX_INPUT` in
//! `INDEX_INPUT` at 0x2, and has no `VERTEX_SHADING` bit at all because
//! vertex shading is a stage, not a sync). [`sync`] does the remap.
//!
//! `D3D12_BARRIER_ACCESS` and `VkAccessFlags2` are *closer* — both number
//! shader read/write, render target, depth write, copy, resolve, indirect —
//! but not identically (D3D12's `COMMON` is 0 and Vulkan has no such bit;
//! D3D12's `UNORDERED_ACCESS` is one bit where Vulkan splits shader read and
//! write). [`access`] does the remap.
//!
//! `D3D12_BARRIER_LAYOUT` → `VkImageLayout` is a plain table ([`layout`]),
//! and the *direct-queue* layouts (19–23) are the same as their
//! non-direct twins except that the direct ones mean "only the direct queue
//! touches this", which on one queue family is the same thing.
//!
//! # What a barrier becomes
//!
//! * A **global** barrier (no resource: an execution-only ordering) becomes a
//!   `VkMemoryBarrier2` in a `VkDependencyInfo`. That is the shape the D3D12
//!   path already records for the layer's own waits ([`crate::barriers`]
//!   `Wait`), and it is what the title's `UAV` barriers mostly are.
//! * A **texture** barrier becomes a `VkImageMemoryBarrier2` naming the
//!   image, its subresource range, the two layouts, and the two
//!   sync/access pairs. `oldLayout` must be the layout the image is *in*,
//!   which the title guarantees it has stated
//!   ([`crate::barriers`]' module notes make the same argument for D3D12).
//! * A **buffer** barrier has no host resource on the D3D12 path either
//!   ([`crate::barriers`]: "a title buffer's bytes are served by whichever
//!   host buffer holds their address"), so it stays a global barrier.
//!
//! # What is dropped
//!
//! An entry whose two sides order nothing (`SyncBefore` and `SyncAfter` both
//! `NONE`, or `ACCESS_NO_ACCESS` on both) is dropped, exactly as the D3D12
//! path drops it. The title records plenty of these (it states a layout
//! without ordering anything).

use ash::vk;

use super::device::Runtime;

// ---- D3D12_BARRIER_SYNC bits (the numbers the title uses) -----------------
// These are `crate::barriers`' constants; repeated here so the translator can
// be read without jumping. They are the D3D12 header's values.

const SYNC_NONE: u32 = 0;
const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_RAYTRACING: u32 = 0x100;
const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = 0x400;
const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_VIDEO_DECODE: u32 = 0x2000;
const SYNC_VIDEO_PROCESS: u32 = 0x4000;
const SYNC_VIDEO_ENCODE: u32 = 0x8000;
const SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x1_0000;
const SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x2_0000;
const SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO: u32 = 0x4_0000;

// ---- D3D12_BARRIER_ACCESS bits --------------------------------------------

const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
const ACCESS_SHADER_RESOURCE: u32 = 0x80;
const ACCESS_STREAM_OUTPUT: u32 = 0x100;
const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
const ACCESS_COPY_DEST: u32 = 0x400;
const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ: u32 = 0x4000;
const ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE: u32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// `D3D12_BARRIER_SYNC` → `VkPipelineStageFlags2`.
///
/// A bit that has no Vulkan stage (the video ones, which the title never
/// records) contributes `ALL_COMMANDS`: over-synchronising is always correct
/// and only costs a little scheduling, whereas dropping it would be a race.
pub(crate) fn sync(bits: u32) -> vk::PipelineStageFlags2 {
    let mut out = vk::PipelineStageFlags2::empty();
    // ALL (and ALL_SHADING) name every stage.
    if bits & (SYNC_ALL | SYNC_ALL_SHADING) != 0 {
        return vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    if bits & SYNC_DRAW != 0 {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT
            | vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if bits & SYNC_INDEX_INPUT != 0 {
        out |= vk::PipelineStageFlags2::INDEX_INPUT;
    }
    if bits & SYNC_VERTEX_SHADING != 0 {
        // Vulkan has no single "vertex shading" bit: it is the vertex stage
        // and what feeds it.
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::INDEX_INPUT
            | vk::PipelineStageFlags2::DRAW_INDIRECT;
    }
    if bits & SYNC_PIXEL_SHADING != 0 {
        out |= vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    }
    if bits & SYNC_DEPTH_STENCIL != 0 {
        out |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    }
    if bits & SYNC_RENDER_TARGET != 0 {
        out |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if bits & SYNC_COMPUTE_SHADING != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if bits & SYNC_RAYTRACING != 0 {
        out |= vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR;
    }
    if bits & SYNC_COPY != 0 {
        out |= vk::PipelineStageFlags2::COPY;
    }
    if bits & SYNC_RESOLVE != 0 {
        // A resolve is a copy on Vulkan.
        out |= vk::PipelineStageFlags2::COPY
            | vk::PipelineStageFlags2::RESOLVE;
    }
    if bits & SYNC_EXECUTE_INDIRECT != 0 {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT;
    }
    if bits & SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE != 0 {
        out |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
    if bits & SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE != 0 {
        out |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR;
    }
    // The video bits and the acceleration-structure postbuild info: the title
    // records none of them; over-synchronise rather than drop.
    let known = SYNC_NONE
        | SYNC_ALL
        | SYNC_DRAW
        | SYNC_INDEX_INPUT
        | SYNC_VERTEX_SHADING
        | SYNC_PIXEL_SHADING
        | SYNC_DEPTH_STENCIL
        | SYNC_RENDER_TARGET
        | SYNC_COMPUTE_SHADING
        | SYNC_RAYTRACING
        | SYNC_COPY
        | SYNC_RESOLVE
        | SYNC_EXECUTE_INDIRECT
        | SYNC_ALL_SHADING
        | SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
        | SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE;
    if bits & !known != 0 {
        return vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    out
}

/// `D3D12_BARRIER_ACCESS` → `VkAccessFlags2`.
///
/// `ACCESS_NO_ACCESS` (the title's "this side touches nothing") becomes
/// empty, which is what makes the entry a pure layout transition.
pub(crate) fn access(bits: u32) -> vk::AccessFlags2 {
    let mut out = vk::AccessFlags2::empty();
    if bits & ACCESS_VERTEX_BUFFER != 0 {
        out |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
    }
    if bits & ACCESS_CONSTANT_BUFFER != 0 {
        out |= vk::AccessFlags2::UNIFORM_READ;
    }
    if bits & ACCESS_INDEX_BUFFER != 0 {
        out |= vk::AccessFlags2::INDEX_READ;
    }
    if bits & ACCESS_RENDER_TARGET != 0 {
        out |= vk::AccessFlags2::COLOR_ATTACHMENT_READ
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if bits & ACCESS_UNORDERED_ACCESS != 0 {
        // D3D12's one UAV bit is Vulkan's read and write both: the title does
        // not say which, and the barrier must cover both.
        out |= vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE;
    }
    if bits & ACCESS_DEPTH_STENCIL_WRITE != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if bits & ACCESS_DEPTH_STENCIL_READ != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if bits & ACCESS_SHADER_RESOURCE != 0 {
        out |= vk::AccessFlags2::SHADER_READ;
    }
    if bits & ACCESS_STREAM_OUTPUT != 0 {
        out |= vk::AccessFlags2::TRANSFORM_FEEDBACK_WRITE_EXT;
    }
    if bits & ACCESS_INDIRECT_ARGUMENT != 0 {
        out |= vk::AccessFlags2::INDIRECT_COMMAND_READ;
    }
    if bits & ACCESS_COPY_DEST != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if bits & ACCESS_COPY_SOURCE != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if bits & ACCESS_RESOLVE_DEST != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if bits & ACCESS_RESOLVE_SOURCE != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if bits & ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if bits & ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    if bits & ACCESS_SHADING_RATE_SOURCE != 0 {
        out |= vk::AccessFlags2::SHADING_RATE_IMAGE_READ_NV;
    }
    // COMMON (0) and NO_ACCESS (the high bit alone) both mean "nothing".
    out
}

/// `D3D12_BARRIER_LAYOUT` → `VkImageLayout`.
///
/// The direct-queue layouts (19–23) are their non-direct twins: on a single
/// queue family "only the direct queue" is no restriction.
pub(crate) fn layout(value: u32) -> vk::ImageLayout {
    match value {
        // D3D12_BARRIER_LAYOUT_UNDEFINED is u32::MAX; the title also uses it
        // as "no layout stated".
        0xFFFF_FFFF => vk::ImageLayout::UNDEFINED,
        0 => vk::ImageLayout::GENERAL, // COMMON: Vulkan's general holds every use
        1 => vk::ImageLayout::GENERAL, // GENERIC_READ
        2 => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, // RENDER_TARGET
        3 => vk::ImageLayout::GENERAL, // UNORDERED_ACCESS
        4 => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, // DEPTH_STENCIL_WRITE
        5 => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, // DEPTH_STENCIL_READ
        6 => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, // SHADER_RESOURCE
        7 => vk::ImageLayout::TRANSFER_SRC_OPTIMAL, // COPY_SOURCE
        8 => vk::ImageLayout::TRANSFER_DST_OPTIMAL, // COPY_DEST
        9 => vk::ImageLayout::TRANSFER_SRC_OPTIMAL, // RESOLVE_SOURCE
        10 => vk::ImageLayout::TRANSFER_DST_OPTIMAL, // RESOLVE_DEST
        11 => vk::ImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
        12 => vk::ImageLayout::VIDEO_DECODE_DST_KHR,
        13 => vk::ImageLayout::VIDEO_DECODE_SRC_KHR,
        14 => vk::ImageLayout::VIDEO_DECODE_DPB_KHR,
        // 15-18 (the video process and encode layouts): `ash` names them
        // only with the video extensions, and the title records none of them.
        15..=18 => vk::ImageLayout::GENERAL,
        // The direct-queue twins.
        19 => vk::ImageLayout::GENERAL, // DIRECT_GENERIC_READ
        20 => vk::ImageLayout::GENERAL, // DIRECT_UNORDERED_ACCESS
        21 => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, // DIRECT_SHADER_RESOURCE
        22 => vk::ImageLayout::TRANSFER_SRC_OPTIMAL, // DIRECT_COPY_SOURCE
        23 => vk::ImageLayout::TRANSFER_DST_OPTIMAL, // DIRECT_COPY_DEST
        // 24-26: acceleration structure read/write (no image), 27-29: shading
        // rate. The console's 31 is the back buffer handed to the display: the
        // layer reads it, so `GENERAL` with a present barrier.
        31 => vk::ImageLayout::PRESENT_SRC_KHR,
        _ => vk::ImageLayout::GENERAL,
    }
}

/// Whether an entry's two sides order anything. The D3D12 path drops an
/// entry where neither side synchronises or accesses; so does this one.
pub(crate) fn orders_nothing(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> bool {
    let no_sync = sync_before & !SYNC_NONE == 0 && sync_after & !SYNC_NONE == 0;
    let no_access = (access_before == ACCESS_COMMON || access_before == ACCESS_NO_ACCESS)
        && (access_after == ACCESS_COMMON || access_after == ACCESS_NO_ACCESS);
    no_sync && no_access
}

/// One texture barrier, ready to record: the image, its range, and the two
/// sides translated.
pub(crate) struct TextureBarrier {
    pub(crate) image: vk::Image,
    /// `[base mip, mip count, base layer, layer count]`; `ALL_SUBRESOURCES`
    /// (`u32::MAX`) in the first slot means every subresource.
    pub(crate) sub: [u32; 4],
    pub(crate) src_stage: vk::PipelineStageFlags2,
    pub(crate) src_access: vk::AccessFlags2,
    pub(crate) dst_stage: vk::PipelineStageFlags2,
    pub(crate) dst_access: vk::AccessFlags2,
    pub(crate) old_layout: vk::ImageLayout,
    pub(crate) new_layout: vk::ImageLayout,
    /// The queue family ownership transfer, when a resource moves between
    /// families. The port keeps one family for the title's work, so this is
    /// `QUEUE_FAMILY_IGNORED` on both sides unless a resource is shared.
    pub(crate) src_family: u32,
    pub(crate) dst_family: u32,
}

/// A whole barrier call: what `Barrier` hands the host.
pub(crate) struct Batch {
    pub(crate) globals: Vec<vk::MemoryBarrier2<'static>>,
    pub(crate) textures: Vec<TextureBarrier>,
}

impl Batch {
    pub(crate) fn new() -> Batch {
        Batch {
            globals: Vec::new(),
            textures: Vec::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.textures.is_empty()
    }

    /// Adds a global (execution-only) barrier from a D3D12 global barrier's
    /// four values. Dropped when it orders nothing.
    pub(crate) fn global(&mut self, sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) {
        if orders_nothing(sync_before, sync_after, access_before, access_after) {
            return;
        }
        self.globals.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(sync(sync_before))
                .src_access_mask(access(access_before))
                .dst_stage_mask(sync(sync_after))
                .dst_access_mask(access(access_after)),
        );
    }

    /// Records the batch into a command buffer as one `vkCmdPipelineBarrier2`.
    /// One call and not one per entry, because D3D12's `Barrier` is one call
    /// and the dependency is between the whole set.
    pub(crate) fn record(&self, device: &ash::Device, cmd: vk::CommandBuffer) {
        if self.is_empty() {
            return;
        }
        let images: Vec<vk::ImageMemoryBarrier2> = self
            .textures
            .iter()
            .map(|t| {
                let range = if t.sub[0] == u32::MAX {
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects_for(t.old_layout, t.new_layout))
                        .base_mip_level(0)
                        .level_count(vk::REMAINING_MIP_LEVELS)
                        .base_array_layer(0)
                        .layer_count(vk::REMAINING_ARRAY_LAYERS)
                } else {
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects_for(t.old_layout, t.new_layout))
                        .base_mip_level(t.sub[0])
                        .level_count(t.sub[1])
                        .base_array_layer(t.sub[2])
                        .layer_count(t.sub[3])
                };
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(t.src_stage)
                    .src_access_mask(t.src_access)
                    .dst_stage_mask(t.dst_stage)
                    .dst_access_mask(t.dst_access)
                    .old_layout(t.old_layout)
                    .new_layout(t.new_layout)
                    .src_queue_family_index(t.src_family)
                    .dst_queue_family_index(t.dst_family)
                    .image(t.image)
                    .subresource_range(range)
            })
            .collect();

        let mut dependency = vk::DependencyInfo::default();
        if !self.globals.is_empty() {
            dependency = dependency.memory_barriers(&self.globals);
        }
        if !images.is_empty() {
            dependency = dependency.image_memory_barriers(&images);
        }
        // SAFETY: `cmd` is recording and every barrier names a live image.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
    }
}

/// Which image aspects a barrier covers. A depth layout names depth; anything
/// else names colour. A transition *between* the two families (depth →
/// colour, as a depth texture read as a colour view) names both.
pub(crate) fn aspects_for(old: vk::ImageLayout, new: vk::ImageLayout) -> vk::ImageAspectFlags {
    let depth_of = |l: vk::ImageLayout| {
        matches!(
            l,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                | vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                | vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
                | vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL
                | vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
                | vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL
                | vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL
                | vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL
        )
    };
    if depth_of(old) || depth_of(new) {
        // The title's depth textures carry depth only; stencil is not used by
        // the console's formats it asks for.
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// Waits for the layer's own work: a barrier from `src` to `dst` with no
/// resource. The place of `crate::barriers`' `Wait` for the Vulkan path.
pub(crate) fn wait(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access);
    let dependency = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
    // SAFETY: `cmd` is recording.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

/// Makes a batch from a title global barrier group and records it. The shape
/// `crate::barriers`' `title_groups` calls for one global entry.
pub(crate) fn record_global(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) {
    let mut batch = Batch::new();
    batch.global(sync_before, sync_after, access_before, access_after);
    batch.record(runtime.device(), cmd);
}
