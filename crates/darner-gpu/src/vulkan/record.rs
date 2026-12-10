//! Recording the calls a draw or dispatch makes before it draws.
//!
//! `cmd.rs` makes a command buffer and begins/ends it. This module is the
//! handful of calls that go *inside* the recording, the ones the title issues
//! on every draw through `ID3D12GraphicsCommandList`:
//!
//! | D3D12 | Vulkan |
//! |---|---|
//! | `SetGraphicsRootSignature` / `SetComputeRootSignature` | `vkCmdBindPipeline` (the layout comes with it) |
//! | `SetGraphicsRootDescriptorTable` / `Set*RootConstant` | `vkCmdBindDescriptorSets` + `vkCmdPushConstants` |
//! | `SetGraphicsRoot32BitConstants` | `vkCmdPushConstants` (the root constants block) |
//! | `IASetVertexBuffers` / `IASetIndexBuffer` | `vkCmdBindVertexBuffers` / `vkCmdBindIndexBuffer` |
//! | `OMSetRenderTargets` / `ClearRenderTargetView` | `vkCmdBeginRendering` (dynamic rendering) |
//! | `Dispatch` | `vkCmdDispatch` |
//!
//! The port does **not** keep a shadow of the D3D12 pipeline state here. The
//! title sets state through the layer's own `list.rs`, and the Vulkan back end
//! is the layer's other side; this module is the small, total set of calls the
//! Vulkan side needs, and each is a straight wrapper so the mapping is
//! auditable against the D3D12 call it replaces.
//!
//! # Why descriptor sets are bound once, not per draw
//!
//! The title is an SM 6.6 consumer: it indexes `ResourceDescriptorHeap[]`
//! directly, so the bindless set (set 2) is bound **once per command buffer**
//! and never re-bound. Only set 1 (the root CBVs/SRVs/UAVs, which do change per
//! draw) and the push constants are re-issued. [`bind_roots`] exists for the
//! per-draw case; [`bind_heaps`] for the once-per-buffer case.

use ash::vk;

use super::device::Runtime;

/// Binds the three sets a pipeline layout declares, in one call.
///
/// `sets` is `[set0, set1, set2]` from [`super::descriptor::Pool::allocate`].
/// The offsets are all zero: the port never uses dynamic offsets, because the
/// title's offsets live in the descriptor (a `VkDescriptorBufferInfo::offset`)
/// rather than in the draw.
pub(crate) fn bind_sets(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    pipeline_layout: vk::PipelineLayout,
    sets: &[vk::DescriptorSet],
) {
    if sets.is_empty() {
        return;
    }
    let offsets = vec![0u32; sets.len()];
    // SAFETY: `cmd` is recording, `pipeline_layout` and every set are alive,
    // and the layout was made with this many sets.
    unsafe {
        runtime.device().cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout,
            0,
            sets,
            &offsets,
        );
    }
}

/// Binds only the root set (set 1), for a draw that keeps the bindless heaps
/// and the immutable samplers bound and changes only its root descriptors.
pub(crate) fn bind_roots(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline_layout: vk::PipelineLayout,
    roots: vk::DescriptorSet,
) {
    let sets = [roots];
    let offsets = [0u32];
    // SAFETY: `cmd` is recording and the set and layout are alive.
    unsafe {
        runtime.device().cmd_bind_descriptor_sets(
            cmd,
            bind_point,
            pipeline_layout,
            super::descriptor::SET_ROOTS,
            &sets,
            &offsets,
        );
    }
}

/// Pushes the root constants (`b0 space0`), the D3D12 root constants block.
///
/// `bytes` is the user data, little-endian as the title wrote it. The layout
/// declared a push-constant range of exactly this size (or larger), so this
/// must not exceed it — the caller checks the layout's [`super::descriptor::
/// Constants`] and only calls this on the `Push` variant.
pub(crate) fn push_constants(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    pipeline_layout: vk::PipelineLayout,
    bytes: &[u8],
) {
    if bytes.is_empty() {
        return;
    }
    // SAFETY: `cmd` is recording, the layout is alive, and the range this
    // writes was declared at creation.
    unsafe {
        runtime.device().cmd_push_constants(
            cmd,
            pipeline_layout,
            stage_flags(),
            0,
            bytes,
        );
    }
}

/// Binds a vertex buffer (`IASetVertexBuffers`).
pub(crate) fn bind_vertex_buffer(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    binding: u32,
    buffer: vk::Buffer,
    offset: u64,
) {
    let buffers = [buffer];
    let offsets = [offset];
    // SAFETY: `cmd` is recording and the buffer is alive.
    unsafe {
        runtime
            .device()
            .cmd_bind_vertex_buffers(cmd, binding, &buffers, &offsets);
    }
}

/// Binds an index buffer (`IASetIndexBuffer`).
pub(crate) fn bind_index_buffer(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    index_type: vk::IndexType,
) {
    // SAFETY: `cmd` is recording and the buffer is alive.
    unsafe {
        runtime
            .device()
            .cmd_bind_index_buffer(cmd, buffer, offset, index_type);
    }
}

/// Every stage a push constant or descriptor range may name: the title has
/// vertex, pixel, compute and mesh, and one mask for all avoids a layout per
/// stage combination (the same reasoning as `descriptor::stage_flags`).
fn stage_flags() -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE
        | vk::ShaderStageFlags::TASK_EXT
        | vk::ShaderStageFlags::MESH_EXT
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::cmd::Pool;
    use super::super::device::Family;
    use super::super::descriptor::{Constants, Layout, Pool as DescriptorPool};

    /// The recording calls go into a real command buffer on the real device
    /// without the driver rejecting them: bind sets, push the root constants,
    /// bind vertex and index buffers, end. This is the first time a set is
    /// *bound* (before, it was only allocated and written).
    #[test]
    fn a_command_buffer_accepts_binds_and_a_push() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let (Some(mut layout), Some(mut sets)) = (
            Layout::new(runtime, &[], &[1], &[], 0, 64),
            DescriptorPool::new(runtime, 2),
        ) else {
            panic!("a layout and a pool should be made");
        };
        let allocated = sets.allocate(runtime, &layout).expect("three sets");
        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            return;
        };
        let cmd = pool.begin(runtime).expect("a command buffer");

        // A vertex and an index buffer, so both bind calls have something.
        let vertex_info = vk::BufferCreateInfo::default()
            .size(256)
            .usage(vk::BufferUsageFlags::VERTEX_BUFFER);
        let index_info = vk::BufferCreateInfo::default()
            .size(256)
            .usage(vk::BufferUsageFlags::INDEX_BUFFER);
        // SAFETY: plain creation.
        let (vertex, index) = unsafe {
            (
                runtime.device().create_buffer(&vertex_info, None).expect("vb"),
                runtime.device().create_buffer(&index_info, None).expect("ib"),
            )
        };

        bind_sets(runtime, cmd, layout.pipeline_layout(), &allocated);
        bind_roots(runtime, cmd, vk::PipelineBindPoint::GRAPHICS, layout.pipeline_layout(), allocated[1]);
        // The layout chose push constants (64 bytes ≤ the card's limit).
        assert!(matches!(layout.constants, Constants::Push(64)));
        push_constants(runtime, cmd, layout.pipeline_layout(), &[0u8; 64]);
        bind_vertex_buffer(runtime, cmd, 0, vertex, 0);
        bind_index_buffer(runtime, cmd, index, 0, vk::IndexType::UINT16);

        assert!(pool.end(runtime, cmd), "the recording must close cleanly");
        let _ = pool.give_back(cmd);

        // SAFETY: nothing was submitted.
        unsafe {
            runtime.device().destroy_buffer(vertex, None);
            runtime.device().destroy_buffer(index, None);
            sets.free(runtime, &allocated);
            pool.destroy(runtime);
            sets.destroy(runtime);
            layout.destroy(runtime);
        }
    }
}
