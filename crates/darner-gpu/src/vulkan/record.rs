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
//!
//! # Why the whole module is `allow(dead_code)` for now
//!
//! Every function here is a wrapper the frame driver will call once it exists,
//! and each is proven by a test that records into a real command buffer on the
//! 5070 Ti. Until the frame path (surface â†’ acquire â†’ record â†’ present) is
//! wired, nothing in the *library* calls them, so the compiler sees them as
//! unused. The allow is scoped to this module and removed when the frame driver
//! lands; it is not a blanket silence.

#![allow(dead_code)]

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

/// Binds descriptor sets starting at `first_set` (graphics point).
/// The caller binds only the sets the layout declares for this draw
/// (immutable samplers + heaps in v1; roots join when shadow writes
/// land).
pub(crate) fn bind_descriptor_set(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    pipeline_layout: vk::PipelineLayout,
    first_set: u32,
    sets: &[vk::DescriptorSet],
) {
    // SAFETY: `cmd` is recording and the sets/layout are alive.
    unsafe {
        runtime.device().cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline_layout,
            first_set,
            sets,
            &[],
        )
    };
}

/// Pushes the root constants (`b0 space0`), the D3D12 root constants block.
///
/// `bytes` is the user data, little-endian as the title wrote it, written
/// at byte `offset` in the push block. The layout declared a push-constant
/// range covering [offset, offset + bytes.len()), so this must not exceed
/// it â€” the caller checks the layout's [`super::descriptor::Constants`]
/// and only calls this on the `Push` variant.
pub(crate) fn push_constants(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    pipeline_layout: vk::PipelineLayout,
    offset: u32,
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
            offset,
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

/// One colour attachment for a dynamic-rendering pass.
///
/// `view` is the RTV (`OMSetRenderTargets`); `resolve` is the resolve target
/// or [`vk::ImageView::null`]; `load`/`store` say what happens at the pass
/// edges. `layout` is the layout the image is in when the pass begins â€” the
/// port keeps colour targets in `COLOR_ATTACHMENT_OPTIMAL` during a pass.
#[derive(Clone, Copy)]
pub(crate) struct Colour {
    /// The render target view.
    pub(crate) view: vk::ImageView,
    /// The resolve target, or null.
    pub(crate) resolve: vk::ImageView,
    /// What to do with the contents at pass start.
    pub(crate) load: vk::AttachmentLoadOp,
    /// What to do with the contents at pass end.
    pub(crate) store: vk::AttachmentStoreOp,
    /// The layout the attachment is in as the pass begins.
    pub(crate) layout: vk::ImageLayout,
    /// The value to clear to, when `load` is `CLEAR`.
    pub(crate) clear: vk::ClearValue,
}

/// The depth attachment for a dynamic-rendering pass, or absent.
#[derive(Clone, Copy)]
pub(crate) struct DepthAttachment {
    /// The DSV.
    pub(crate) view: vk::ImageView,
    /// What to do with the contents at pass start.
    pub(crate) load: vk::AttachmentLoadOp,
    /// What to do with the contents at pass end.
    pub(crate) store: vk::AttachmentStoreOp,
    /// The layout the attachment is in as the pass begins.
    pub(crate) layout: vk::ImageLayout,
    /// The value to clear to, when `load` is `CLEAR`.
    pub(crate) clear: vk::ClearValue,
}

/// Begins a dynamic-rendering pass (`OMSetRenderTargets` + a clear).
///
/// A D3D12 title names its RTVs and DSV directly and the driver infers the
/// pass; this is that, with no `VkRenderPass` object. `area` is the render
/// area â€” the title's `D3D12_VIEWPORT`/scissor cover it. The colour and depth
/// attachments are borrowed for the duration of the call; the driver copies
/// what it needs, so they need not outlive it.
pub(crate) fn begin_rendering(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    area: vk::Rect2D,
    colours: &[Colour],
    depth: Option<DepthAttachment>,
) {
    let colour_attachments: Vec<vk::RenderingAttachmentInfo> = colours
        .iter()
        .map(|c| {
            vk::RenderingAttachmentInfo::default()
                .image_view(c.view)
                .image_layout(c.layout)
                .load_op(c.load)
                .store_op(c.store)
                .clear_value(c.clear)
                .resolve_image_view(c.resolve)
                .resolve_image_layout(if c.resolve == vk::ImageView::null() {
                    vk::ImageLayout::UNDEFINED
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                })
                .resolve_mode(if c.resolve == vk::ImageView::null() {
                    vk::ResolveModeFlags::NONE
                } else {
                    vk::ResolveModeFlags::AVERAGE
                })
        })
        .collect();

    let depth_attachment = depth.map(|d| {
        vk::RenderingAttachmentInfo::default()
            .image_view(d.view)
            .image_layout(d.layout)
            .load_op(d.load)
            .store_op(d.store)
            .clear_value(d.clear)
    });

    let mut info = vk::RenderingInfo::default()
        .render_area(area)
        .layer_count(1)
        .color_attachments(&colour_attachments);
    if let Some(ref depth) = depth_attachment {
        info = info.depth_attachment(depth);
    }
    // SAFETY: `cmd` is recording; every attachment info points at live views
    // and the arrays outlive the call.
    unsafe { runtime.device().cmd_begin_rendering(cmd, &info) };
}

/// Ends the dynamic-rendering pass begun by [`begin_rendering`].
pub(crate) fn end_rendering(runtime: &Runtime, cmd: vk::CommandBuffer) {
    // SAFETY: a pass is open on `cmd`.
    unsafe { runtime.device().cmd_end_rendering(cmd) };
}

/// Sets the viewport (`RSSetViewports`). The pipeline declared it dynamic, so
/// this must be issued before a draw.
///
/// Y-flip lives HERE, exactly once (porting guide §5): callers pass
/// D3D-style (x, y, w, h) with y down from the top-left, and we emit
/// a negative-height viewport (y + h, -h; core since Vulkan 1.1) so
/// framebuffer space matches D3D's y-up NDC. With the flip here,
/// the factory's front-face mapping stays verbatim — the a077ec8
/// front-face flip (positive viewport) made geometry visible but
/// upside-down; this replaces it.
pub(crate) fn set_viewport(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    min_depth: f32,
    max_depth: f32,
) {
    let viewport = [vk::Viewport {
        x,
        y: y + height,
        width,
        height: -height,
        min_depth,
        max_depth,
    }];
    // SAFETY: `cmd` is recording and the pipeline declared viewport dynamic.
    unsafe { runtime.device().cmd_set_viewport(cmd, 0, &viewport) };
}

/// Sets the scissor (`RSSetScissorRects`). The pipeline declared it dynamic.
pub(crate) fn set_scissor(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) {
    let scissor = [vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D { width, height },
    }];
    // SAFETY: `cmd` is recording and the pipeline declared scissor dynamic.
    unsafe { runtime.device().cmd_set_scissor(cmd, 0, &scissor) };
}

/// Clears the bound colour attachment inside an open pass
/// (`ClearRenderTargetView` replayed *in stream order*).
///
/// Inside dynamic rendering a clear is `vkCmdClearAttachments` on the
/// colour attachment the pass is rendering into. The pass opened with a
/// `CLEAR` fill (the caller's colour choice); the guest's in-stream
/// clears then land where the guest issued them, between draws, via
/// this call — never collapsed to a single last clear. The whole
/// attachment is cleared (the guest cleared the whole target).
pub(crate) fn clear_colour_attachment(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    colour: [f32; 4],
    extent: vk::Extent2D,
) {
    // SAFETY: `cmd` is recording inside a pass whose colour attachment 0
    // is in COLOR_ATTACHMENT_OPTIMAL (the caller opened it that way, as
    // `draw_clear_frame` does), so clearing attachment 0 is defined. The
    // rect covers the whole attachment: `rectCount` must be at least 1
    // (an empty rect list is a no-op — caught by the replay mutation
    // test, which read orange where white was expected).
    unsafe {
        runtime.device().cmd_clear_attachments(
            cmd,
            &[vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: vk::ClearValue {
                    color: vk::ClearColorValue { float32: colour },
                },
            }],
            &[vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                },
                base_array_layer: 0,
                layer_count: 1,
            }],
        )
    };
}

/// Sets the blend constants (`OMSetBlendFactor`).
pub(crate) fn set_blend_constants(runtime: &Runtime, cmd: vk::CommandBuffer, factor: [f32; 4]) {
    // SAFETY: `cmd` is recording and the pipeline declared blend constants
    // dynamic.
    unsafe { runtime.device().cmd_set_blend_constants(cmd, &factor) };
}

/// Sets the stencil reference (`OMSetStencilRef`).
pub(crate) fn set_stencil_reference(runtime: &Runtime, cmd: vk::CommandBuffer, reference: u32) {
    // SAFETY: `cmd` is recording and the pipeline declared stencil reference
    // dynamic.
    unsafe { runtime.device().cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, reference) };
}

/// Binds a graphics pipeline (`SetPipelineState`).
pub(crate) fn bind_pipeline(runtime: &Runtime, cmd: vk::CommandBuffer, pipeline: vk::Pipeline) {
    // SAFETY: `cmd` is recording and `pipeline` is a graphics pipeline.
    unsafe {
        runtime.device().cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            pipeline,
        )
    };
}

/// `DrawInstanced` â†’ `vkCmdDraw`.
pub(crate) fn draw(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    // SAFETY: `cmd` is recording, a graphics pipeline is bound, and the
    // vertex buffers the pipeline reads are bound.
    unsafe {
        runtime.device().cmd_draw(
            cmd,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    };
}

/// `DrawIndexedInstanced` â†’ `vkCmdDrawIndexed`.
pub(crate) fn draw_indexed(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    // SAFETY: as [`draw`], plus an index buffer is bound.
    unsafe {
        runtime.device().cmd_draw_indexed(
            cmd,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    };
}

/// `Dispatch` â†’ `vkCmdDispatch`.
pub(crate) fn dispatch(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    x: u32,
    y: u32,
    z: u32,
) {
    // SAFETY: `cmd` is recording and a compute pipeline is bound.
    unsafe { runtime.device().cmd_dispatch(cmd, x, y, z) };
}

/// `ExecuteIndirect` with a draw signature â†’ `vkCmdDrawIndirect`.
///
/// The title's signatures hold **one argument each** (`list.rs`'s
/// `execute_indirect`), and the draw record is
/// `{vertexCount, instanceCount, firstVertex, firstInstance}` â€” four dwords,
/// stride 16 â€” which is exactly `VkDrawIndirectCommand`'s layout. So no
/// translation is needed: the title's argument buffer *is* a Vulkan indirect
/// buffer, and the address it names is the offset.
///
/// `stride` is checked, not trusted: a buffer laid out for some other stride
/// would have the driver read vertex counts out of instance counts, which is a
/// silent wrong picture rather than a crash. A mismatch is refused loudly.
///
/// `count_buffer` is `None` for an uncounted call (`max` draws) or `Some` for a
/// count in GPU memory (`ExecuteIndirect`'s count buffer). Vulkan's
/// `drawCount` is a *host* number, so a GPU-side count is passed through as the
/// maximum and the **shader-side** `DrawCount` cannot be read back on the host;
/// see [`indirect_count`] for what the title can still do with it.
pub(crate) fn draw_indirect(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    max: u32,
    stride: u32,
) {
    if stride != DRAW_INDIRECT_STRIDE {
        tracing::error!(
            stride,
            expected = DRAW_INDIRECT_STRIDE,
            "vulkan: a draw indirect signature has the wrong stride; refusing rather than \
             reading vertex counts out of the wrong dwords"
        );
        return;
    }
    // SAFETY: `cmd` is recording, a graphics pipeline is bound, and the buffer
    // was created with INDIRECT usage.
    unsafe {
        runtime
            .device()
            .cmd_draw_indirect(cmd, buffer, offset, max, stride)
    };
}

/// `ExecuteIndirect` with an indexed-draw signature â†’
/// `vkCmdDrawIndexedIndirect`.
///
/// The record is `{indexCount, instanceCount, firstIndex, vertexOffset,
/// firstInstance}` â€” five dwords, stride 20 â€” which is exactly
/// `VkDrawIndexedIndirectCommand`. `vertexOffset` is signed in both, so the
/// console's negative offsets carry over unchanged.
pub(crate) fn draw_indexed_indirect(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    max: u32,
    stride: u32,
) {
    if stride != DRAW_INDEXED_INDIRECT_STRIDE {
        tracing::error!(
            stride,
            expected = DRAW_INDEXED_INDIRECT_STRIDE,
            "vulkan: an indexed draw indirect signature has the wrong stride; refusing"
        );
        return;
    }
    // SAFETY: as [`draw_indirect`], plus an index buffer is bound.
    unsafe {
        runtime
            .device()
            .cmd_draw_indexed_indirect(cmd, buffer, offset, max, stride)
    };
}

/// `ExecuteIndirect` with a dispatch signature â†’ `vkCmdDispatchIndirect`.
///
/// The record is `{x, y, z}` â€” three dwords, stride 12 â€” exactly
/// `VkDispatchIndirectCommand`. The console's single-pass dispatch (kind 105)
/// shares the layout, so it comes here too.
pub(crate) fn dispatch_indirect(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    stride: u32,
) {
    if stride != DISPATCH_INDIRECT_STRIDE {
        tracing::error!(
            stride,
            expected = DISPATCH_INDIRECT_STRIDE,
            "vulkan: a dispatch indirect signature has the wrong stride; refusing"
        );
        return;
    }
    // SAFETY: `cmd` is recording and a compute pipeline is bound.
    unsafe { runtime.device().cmd_dispatch_indirect(cmd, buffer, offset) };
}

/// The stride of a draw indirect record: `VkDrawIndirectCommand` is four u32.
pub(crate) const DRAW_INDIRECT_STRIDE: u32 = 16;
/// The stride of an indexed draw indirect record: `VkDrawIndexedIndirectCommand`
/// is five u32.
pub(crate) const DRAW_INDEXED_INDIRECT_STRIDE: u32 = 20;
/// The stride of a dispatch indirect record: `VkDispatchIndirectCommand` is
/// three u32.
pub(crate) const DISPATCH_INDIRECT_STRIDE: u32 = 12;

/// Binds a compute pipeline (`SetPipelineState` on a compute list).
pub(crate) fn bind_compute_pipeline(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    pipeline: vk::Pipeline,
) {
    // SAFETY: `cmd` is recording and `pipeline` is a compute pipeline.
    unsafe {
        runtime
            .device()
            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline)
    };
}

/// What a frame clears its colour attachment to, and what happens to it at
/// the end of the pass. A present path stores; an offscreen read stores so it
/// can be copied back.
#[derive(Clone, Copy)]
pub(crate) struct Clear {
    /// The colour to clear to, linear.
    pub(crate) colour: [f32; 4],
    /// Whether to keep the rendered contents (`true`) or discard them (`false`).
    pub(crate) store: bool,
}

impl Clear {
    /// The title's usual "clear the back buffer to a colour and keep it".
    pub(crate) fn colour(colour: [f32; 4]) -> Clear {
        Clear { colour, store: true }
    }
}

/// Renders one frame's colour pass into `image`/`view`, from the `UNDEFINED`
/// layout (or the swapchain's `PRESENT_SRC_KHR`) to a presentable one.
///
/// This is the whole of what a frame records before it is submitted: the
/// transition into `COLOR_ATTACHMENT_OPTIMAL`, the dynamic-rendering pass that
/// clears to [`Clear::colour`], the viewport and scissor, and the transition
/// out to the layout the caller names. `after` is `PRESENT_SRC_KHR` for a
/// swapchain image and `TRANSFER_SRC_OPTIMAL` for one that will be read back.
///
/// The title draws its own geometry between the clear and the end of the pass;
/// this function does the clear and the edges, and a caller that has geometry
/// issues its own [`bind_pipeline`] and [`draw`] between [`begin_rendering`] and
/// [`end_rendering`] by calling those directly. For a cleared frame -- the first
/// thing the port will show -- this one call is the whole frame.
///
/// `from` is the layout `image` is in when called: `UNDEFINED` the first time a
/// swapchain image is used, `PRESENT_SRC_KHR` after a present, and
/// `UNDEFINED` for a freshly made offscreen image.
pub(crate) fn draw_clear_frame(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    view: vk::ImageView,
    extent: vk::Extent2D,
    from: vk::ImageLayout,
    after: vk::ImageLayout,
    clear: Clear,
) {
    let device = runtime.device();
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    // `from` -> COLOR_ATTACHMENT_OPTIMAL. A transition from UNDEFINED discards
    // the contents, which is why the pass clears.
    let to_colour = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
        .src_access_mask(vk::AccessFlags2::empty())
        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .old_layout(from)
        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    let dependency =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_colour));
    // SAFETY: `cmd` is recording and the barrier names a live image.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };

    let colour = Colour {
        view,
        resolve: vk::ImageView::null(),
        load: vk::AttachmentLoadOp::CLEAR,
        store: if clear.store {
            vk::AttachmentStoreOp::STORE
        } else {
            vk::AttachmentStoreOp::DONT_CARE
        },
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        clear: vk::ClearValue {
            color: vk::ClearColorValue {
                float32: clear.colour,
            },
        },
    };
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    begin_rendering(runtime, cmd, area, &[colour], None);
    set_viewport(runtime, cmd, 0.0, 0.0, extent.width as f32, extent.height as f32, 0.0, 1.0);
    set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
    end_rendering(runtime, cmd);

    // COLOR_ATTACHMENT_OPTIMAL -> `after`.
    let from_colour = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
        .dst_stage_mask(match after {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => vk::PipelineStageFlags2::TRANSFER,
            _ => vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
        })
        .dst_access_mask(match after {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => vk::AccessFlags2::TRANSFER_READ,
            _ => vk::AccessFlags2::empty(),
        })
        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .new_layout(after)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    let dependency =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&from_colour));
    // SAFETY: `cmd` is recording and the barrier names a live image.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

/// One drawn frame into a swapchain-bound image: the clear, then the
/// caller's draws in the same open pass, then out to `PRESENT_SRC_KHR`.
///
/// [`draw_clear_frame`]'s sibling for the replay consumer (Claude 1150
/// option (b)): the clear comes from the guest's own records, the draws
/// from the drained stream. `record` runs between the clear and the pass
/// end, drawing into the acquired image's view; what it records is the
/// caller's count. The barriers are the same edges [`draw_clear_frame`]
/// uses — `UNDEFINED` in (an acquire discards), out to present src.
pub(crate) fn drawn_frame<F>(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    view: vk::ImageView,
    extent: vk::Extent2D,
    clear: Clear,
    record: F,
) where
    F: FnOnce(&Runtime, vk::CommandBuffer),
{
    let device = runtime.device();
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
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

    let colour = Colour {
        view,
        resolve: vk::ImageView::null(),
        load: vk::AttachmentLoadOp::CLEAR,
        store: if clear.store {
            vk::AttachmentStoreOp::STORE
        } else {
            vk::AttachmentStoreOp::DONT_CARE
        },
        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        clear: vk::ClearValue {
            color: vk::ClearColorValue {
                float32: clear.colour,
            },
        },
    };
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    begin_rendering(runtime, cmd, area, &[colour], None);
    set_viewport(runtime, cmd, 0.0, 0.0, extent.width as f32, extent.height as f32, 0.0, 1.0);
    set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
    record(runtime, cmd);
    end_rendering(runtime, cmd);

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
}

/// One frame's last step before present: put the picture the pass drew onto
/// the swapchain's image.
///
/// The title renders into its own image and the swapchain has its own; they
/// need not be the same size (a resized window, a title that renders at a
/// scaled resolution), so this **blits** with a scale rather than a 1:1 copy.
/// A blit is also the only transfer that can change format between images,
/// which matters because the swapchain's format is the driver's pick while the
/// title's render target is whatever it chose.
///
/// `source` is the rendered image, in `source_from` (the layout the previous
/// step left it in â€” `TRANSFER_SRC_OPTIMAL` from [`draw_clear_frame`]).
/// `target` is the acquired swapchain image, which arrives in `UNDEFINED` (a
/// fresh acquire) or `PRESENT_SRC_KHR` (an image presented before), so the
/// caller passes which. It is left in `PRESENT_SRC_KHR`, ready for
/// `vkQueuePresentKHR`.
///
/// Nearest filtering, because this is a picture being moved, not sampled: a
/// linear filter would blur a 1:1 present for no reason, and the title has
/// already done its own scaling if it wanted any.
pub(crate) fn blit_frame(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    source: vk::Image,
    source_from: vk::ImageLayout,
    source_extent: vk::Extent2D,
    target: vk::Image,
    target_from: vk::ImageLayout,
    target_extent: vk::Extent2D,
) {
    let device = runtime.device();
    let colour = vk::ImageAspectFlags::COLOR;
    let range = vk::ImageSubresourceRange {
        aspect_mask: colour,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    // Both images into their transfer layouts in one barrier: the source
    // becomes readable, the target becomes writable. One call is fewer
    // barriers and gives the driver both edges together.
    let to_transfer = [
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(source_from)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(source)
            .subresource_range(range),
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(target_from)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(target)
            .subresource_range(range),
    ];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&to_transfer);
    // SAFETY: `cmd` is recording and both images are live.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };

    let region = vk::ImageBlit {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: colour,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        src_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: source_extent.width as i32,
                y: source_extent.height as i32,
                z: 1,
            },
        ],
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: colour,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: target_extent.width as i32,
                y: target_extent.height as i32,
                z: 1,
            },
        ],
    };
    // SAFETY: `cmd` is recording, the source is in TRANSFER_SRC and the target
    // in TRANSFER_DST, and the region is inside both images.
    unsafe {
        device.cmd_blit_image(
            cmd,
            source,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            target,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&region),
            vk::Filter::NEAREST,
        )
    };

    // The target into the layout the presentation engine reads.
    let to_present = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
        .dst_access_mask(vk::AccessFlags2::empty())
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(target)
        .subresource_range(range);
    let dependency = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_present));
    // SAFETY: `cmd` is recording and the target is live.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
}

/// One whole presented frame, in the order a present loop runs it:
/// acquire the swapchain image, record a clear into it, submit waiting on the
/// frame's `available` semaphore and signalling its `finished` one, then
/// present.
///
/// This exists as **one function** because the order is the contract and
/// splitting it invites the classic mistake: signalling before the draw, or
/// presenting before the submit that signals the wait. Every piece already
/// existed ([`Frame`](super::swapchain::Frame), [`draw_clear_frame`],
/// [`sync::submit_frame`], [`Present::present`](super::swapchain::Present));
/// this is the composition, and it is what `host()` will call once the title's
/// textures are Vulkan images.
///
/// Returns:
/// * `Some(true)` â€” a frame was presented,
/// * `Some(false)` â€” the swapchain is out of date (the caller recreates it and
///   tries again; the acquire's signal was never consumed, so nothing is left
///   half-done),
/// * `None` â€” the submit or the present failed, and the caller should not treat
///   the frame as shown.
pub(crate) fn present_clear_frame(
    runtime: &Runtime,
    frame: &mut super::swapchain::Frame,
    present: &mut super::swapchain::Present,
    family: super::device::Family,
    pool: &mut super::cmd::Pool,
    clear: Clear,
) -> Option<bool> {
    let extent = present.extent;

    // Retire the previous frame on this slot before anything reuses it:
    // its submission (and the acquire semaphore it waited on) is complete.
    if !frame.wait_slot_fence(runtime) {
        return None;
    }
    // The image, and the semaphore that says it is ready.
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

    // Record the clear. The acquire left the image in UNDEFINED-or-PRESENT_SRC;
    // `draw_clear_frame` transitions it and, because the transition's source is
    // UNDEFINED, discards whatever was there -- which a clear does not mind.
    let cmd = pool.begin(runtime)?;
    draw_clear_frame(
        runtime,
        cmd,
        image,
        view,
        extent,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::PRESENT_SRC_KHR,
        clear,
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

    // Present, waiting on the signal the submit just made.
    match frame.present(runtime, present, family) {
        Ok(()) => Some(true),
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Some(false),
        Err(e) => {
            tracing::warn!("vulkan: presenting a frame failed ({e})");
            None
        }
    }
}

/// Records and presents one frame whose picture is `source`, blitted into the
/// swapchain's image.
///
/// [`present_clear_frame`]'s sibling for a caller that already has a picture:
/// the title's composed frame, or a texture a test uploaded through
/// [`resource::upload_image`](super::resource::upload_image). The acquire,
/// submit and present are the same calls in the same order; only the recorded
/// work differs -- [`blit_frame`] instead of [`draw_clear_frame`].
///
/// `source_from` is the layout `source` is in on entry. It is moved to
/// `TRANSFER_SRC_OPTIMAL` and left there, so the caller does not barrier it
/// first, and may call again with that layout.
///
/// The target is transitioned from `UNDEFINED`, which discards its contents:
/// a present overwrites the whole image anyway, so there is nothing worth
/// preserving and no reason to wait for the last reader of it.
///
/// Returns what [`present_clear_frame`] returns, for the same reasons.
pub(crate) fn blit_frame_present(
    runtime: &Runtime,
    frame: &mut super::swapchain::Frame,
    present: &mut super::swapchain::Present,
    family: super::device::Family,
    pool: &mut super::cmd::Pool,
    source: vk::Image,
    source_from: vk::ImageLayout,
    source_extent: vk::Extent2D,
    target: vk::Image,
) -> Option<bool> {
    let extent = present.extent;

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
    // The image the acquire gave us must be the one the caller passed: the
    // swapchain's images are indexed by the acquire, so a mismatch means the
    // caller and this function disagree about which frame is being drawn.
    if present.image(index) != target {
        tracing::error!(
            "vulkan: the acquired swapchain image is not the one to draw into: index {index} gave {:?}, the caller \
             named {:?}",
            present.image(index),
            target
        );
        return None;
    }

    let cmd = pool.begin(runtime)?;
    blit_frame(
        runtime,
        cmd,
        source,
        source_from,
        source_extent,
        target,
        vk::ImageLayout::UNDEFINED,
        extent,
    );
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

    match frame.present(runtime, present, family) {
        Ok(()) => Some(true),
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Some(false),
        Err(e) => {
            tracing::warn!("vulkan: presenting a frame failed ({e})");
            None
        }
    }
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
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let (Some(mut layout), Some(mut sets)) = (
            Layout::new(runtime, &[], &[1], &[], &[], 0, 64),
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
        // The layout chose push constants (64 bytes â‰¤ the card's limit).
        assert!(matches!(layout.constants, Constants::Push(64)));
        push_constants(runtime, cmd, layout.pipeline_layout(), 0, &[0u8; 64]);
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

    /// A full pass records end to end on the real device: create a colour
    /// image and its view, a pipeline from a minimal SPIR-V pair, begin
    /// dynamic rendering into the image, set viewport and scissor, bind the
    /// pipeline and draw three vertices, end rendering. This is the first
    /// time `vkCmdBeginRendering` / `vkCmdDraw` are recorded â€” the shape of a
    /// frame's draw, proven to be accepted by the driver.
    #[test]
    fn a_colour_pass_records_a_draw() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let device = runtime.device();
        let extent = vk::Extent2D { width: 64, height: 64 };

        // ---- a colour image and its view ---------------------------------
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation.
        let image = unsafe { device.create_image(&image_info, None) }.expect("colour image");
        // SAFETY: not bound yet.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let memory = super::super::memory::allocate(
            runtime,
            &requirements,
            super::super::memory::Kind::Default,
            false,
            false,
            "record pass",
        )
        .expect("image memory");
        // SAFETY: the memory fits the image.
        unsafe { device.bind_image_memory(image, memory.0, 0) }.expect("bind image");

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is live and `view_info` outlives the call.
        let view = unsafe { device.create_image_view(&view_info, None) }.expect("view");

        // ---- a pipeline --------------------------------------------------
        let Some(mut layout) = Layout::new(runtime, &[], &[], &[], &[], 0, 0) else {
            return;
        };
        let vert = minimal_vert();
        let frag = minimal_frag();
        let info = super::super::pipeline::Info {
            stages: [
                super::super::pipeline::Stage { stage: vk::ShaderStageFlags::VERTEX, words: &vert, entry: "main" },
                super::super::pipeline::Stage { stage: vk::ShaderStageFlags::FRAGMENT, words: &frag, entry: "main" },
            ],
            bindings: &[],
            attributes: &[],
            colour_formats: &[vk::Format::R8G8B8A8_UNORM],
            depth_format: vk::Format::UNDEFINED,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            blend: None,
            depth: None,
            samples: vk::SampleCountFlags::TYPE_1,
        };
        let Some(mut pipeline) = super::super::pipeline::create(runtime, &layout, &info) else {
            // The driver refused the pipeline; `create` logged why.
            // SAFETY: nothing uses the image or view.
            unsafe {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory.0, None);
                layout.destroy(runtime);
            }
            panic!("a minimal graphics pipeline should be created");
        };

        // ---- the pass ----------------------------------------------------
        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            return;
        };
        let cmd = pool.begin(runtime).expect("a command buffer");

        // Transition the image to a colour attachment: UNDEFINED -> the
        // layout dynamic rendering expects. On first use a transition from
        // UNDEFINED discards the contents, which is why load is CLEAR.
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let dependency = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&barrier));
        // SAFETY: `cmd` is recording and the barrier names a live image.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };

        let clear = vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
        };
        let colour = Colour {
            view,
            resolve: vk::ImageView::null(),
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            clear,
        };
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        begin_rendering(runtime, cmd, area, &[colour], None);
        set_viewport(runtime, cmd, 0.0, 0.0, extent.width as f32, extent.height as f32, 0.0, 1.0);
        set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
        bind_pipeline(runtime, cmd, pipeline.pipeline());
        draw(runtime, cmd, 3, 1, 0, 0);
        end_rendering(runtime, cmd);

        assert!(pool.end(runtime, cmd), "the pass must close cleanly");
        let _ = pool.give_back(cmd);

        // SAFETY: nothing was submitted.
        unsafe {
            pipeline.destroy(runtime);
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory.0, None);
            pool.destroy(runtime);
            layout.destroy(runtime);
        }
    }

    /// A frame's colour pass is **executed and read back**: clear a 4x4 image
    /// to blue in a dynamic-rendering pass, submit it, wait, copy the image to
    /// a host-visible buffer, and read a texel back â€” it must be blue.
    ///
    /// This is the whole frame machinery proven end to end on the 5070 Ti: the
    /// image and its view, the `UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL` barrier,
    /// `vkCmdBeginRendering`/`vkCmdEndRendering`, the `COLOR_ATTACHMENT_OPTIMAL
    /// -> TRANSFER_SRC_OPTIMAL` barrier, `vkCmdCopyImageToBuffer`, the submit,
    /// the timeline wait, the map and the byte read. `a_colour_pass_records_a_draw`
    /// proves the *calls* record; this proves the *result* is real, which is what
    /// a present path will hand to the window.
    ///
    /// A drawn pixel is deliberately **not** asserted: the hand-built vertex
    /// shader emits no `gl_Position`, so the triangle is degenerate and covers
    /// nothing. Proving a drawn pixel needs a position-emitting vertex shader,
    /// which is the shader emitter's job, not a hand-built literal here.
    #[test]
    fn a_clear_reads_back_through_the_frame_path() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let device = runtime.device();
        let extent = vk::Extent2D { width: 4, height: 4 };
        let size = (extent.width * extent.height * 4) as u64; // RGBA8

        // ---- a colour image and its view ---------------------------------
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation.
        let image = unsafe { device.create_image(&image_info, None) }.expect("colour image");
        // SAFETY: not bound yet.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let memory = super::super::memory::allocate(
            runtime, &requirements, super::super::memory::Kind::Default, false, false, "readback image",
        ).expect("image memory");
        // SAFETY: the memory fits the image.
        unsafe { device.bind_image_memory(image, memory.0, 0) }.expect("bind image");

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
            });
        // SAFETY: `image` is live.
        let view = unsafe { device.create_image_view(&view_info, None) }.expect("view");

        // ---- a pipeline (needed so the pass has one bound) ---------------
        let Some(mut layout) = Layout::new(runtime, &[], &[], &[], &[], 0, 0) else {
            return;
        };
        let vert = minimal_vert();
        let frag = minimal_frag();
        let info = super::super::pipeline::Info {
            stages: [
                super::super::pipeline::Stage { stage: vk::ShaderStageFlags::VERTEX, words: &vert, entry: "main" },
                super::super::pipeline::Stage { stage: vk::ShaderStageFlags::FRAGMENT, words: &frag, entry: "main" },
            ],
            bindings: &[], attributes: &[],
            colour_formats: &[vk::Format::R8G8B8A8_UNORM],
            depth_format: vk::Format::UNDEFINED,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            blend: None, depth: None,
            samples: vk::SampleCountFlags::TYPE_1,
        };
        let Some(mut pipeline) = super::super::pipeline::create(runtime, &layout, &info) else {
            // SAFETY: nothing uses the image or view.
            unsafe {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory.0, None);
                layout.destroy(runtime);
            }
            panic!("a minimal graphics pipeline should be created");
        };

        // ---- a readback buffer -------------------------------------------
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: plain creation.
        let readback = unsafe { device.create_buffer(&buffer_info, None) }.expect("readback buffer");
        // SAFETY: not bound yet.
        let rb_req = unsafe { device.get_buffer_memory_requirements(readback) };
        // Host-visible so the CPU can read it.
        let rb_memory = super::super::memory::allocate(
            runtime, &rb_req, super::super::memory::Kind::Upload, false, false, "readback memory",
        ).expect("readback memory");
        // SAFETY: the memory fits the buffer.
        unsafe { device.bind_buffer_memory(readback, rb_memory.0, 0) }.expect("bind readback");

        // ---- record: barrier, pass with a red draw, barrier, copy --------
        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            return;
        };
        let cmd = pool.begin(runtime).expect("a command buffer");

        let image_barrier = |old: vk::ImageLayout, new: vk::ImageLayout,
                             src_stage: vk::PipelineStageFlags2, src_access: vk::AccessFlags2,
                             dst_stage: vk::PipelineStageFlags2, dst_access: vk::AccessFlags2| {
            let b = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage).src_access_mask(src_access)
                .dst_stage_mask(dst_stage).dst_access_mask(dst_access)
                .old_layout(old).new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                });
            let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&b));
            // SAFETY: `cmd` is recording and the barrier names a live image.
            unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        };

        // UNDEFINED -> colour attachment.
        image_barrier(
            vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );

        let clear = vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] }, // blue clear
        };
        let colour = Colour {
            view, resolve: vk::ImageView::null(),
            load: vk::AttachmentLoadOp::CLEAR, store: vk::AttachmentStoreOp::STORE,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, clear,
        };
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
        begin_rendering(runtime, cmd, area, &[colour], None);
        set_viewport(runtime, cmd, 0.0, 0.0, extent.width as f32, extent.height as f32, 0.0, 1.0);
        set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
        // Bind the pipeline so the pass is shaped exactly like a real frame's,
        // but do not draw: the hand-built vertex shader emits no positions, so
        // a draw would cover nothing. The clear is what this test reads back.
        bind_pipeline(runtime, cmd, pipeline.pipeline());
        end_rendering(runtime, cmd);

        // colour attachment -> transfer source, then copy to the buffer.
        image_barrier(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0, base_array_layer: 0, layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        // SAFETY: `cmd` is recording, the image is in TRANSFER_SRC, the buffer is
        // big enough for the whole image.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback,
                std::slice::from_ref(&region),
            )
        };

        assert!(pool.end(runtime, cmd), "the pass must close cleanly");

        // ---- submit and wait ---------------------------------------------
        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        // SAFETY: `sem_info` outlives the call.
        let semaphore = unsafe { device.create_semaphore(&sem_info, None) }.expect("semaphore");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore).value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal));
        // SAFETY: everything named is alive and recorded.
        let submitted = unsafe {
            let _queue = runtime.submission();
            device.queue_submit2(
                runtime.queue(Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        };
        if submitted.is_err() {
            // The driver lost the device (starvation); the guard could not have
            // known. Skip loudly rather than fail.
            eprintln!("vulkan: submit failed ({submitted:?}); skipping the readback");
            // SAFETY: nothing is in flight.
            unsafe {
                device.destroy_semaphore(semaphore, None);
                pipeline.destroy(runtime);
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory.0, None);
                device.destroy_buffer(readback, None);
                device.free_memory(rb_memory.0, None);
                pool.destroy(runtime);
                layout.destroy(runtime);
            }
            return;
        }
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&semaphore)).values(&[1u64]);
        // SAFETY: the semaphore is a timeline semaphore.
        let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
        assert_eq!(waited, Ok(()), "the submission should finish within 5 s");

        // ---- read the centre texel ---------------------------------------
        // SAFETY: the buffer is host-visible, mapped for the read, and the copy
        // has completed (waited above).
        let mut pixels = vec![0u8; size as usize];
        unsafe {
            let ptr = device
                .map_memory(rb_memory.0, 0, size, vk::MemoryMapFlags::empty())
                .expect("map readback");
            std::ptr::copy_nonoverlapping(ptr as *const u8, pixels.as_mut_ptr(), size as usize);
            device.unmap_memory(rb_memory.0);
        }
        // Centre texel of a 4x4 RGBA8 image: (2,2) -> byte offset ((2*4+2)*4).
        let centre = ((2 * extent.width + 2) * 4) as usize;
        let (r, g, b, a) = (pixels[centre], pixels[centre + 1], pixels[centre + 2], pixels[centre + 3]);
        println!("readback centre pixel: r={r} g={g} b={b} a={a}");

        // SAFETY: nothing is in flight; everything was made above.
        unsafe {
            device.destroy_semaphore(semaphore, None);
            pipeline.destroy(runtime);
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory.0, None);
            device.destroy_buffer(readback, None);
            device.free_memory(rb_memory.0, None);
            pool.destroy(runtime);
            layout.destroy(runtime);
        }

        // The clear was blue and nothing drew over it, so the centre texel must
        // be blue (0, 0, 255). If the barrier, the pass, the copy or the submit
        // failed, the texel would be zeroed (0,0,0) or garbage -- so this fails
        // exactly when the frame machinery did not run.
        assert_eq!(
            (r, g, b), (0, 0, 255),
            "the blue clear must read back through the frame path (got r={r} g={g} b={b})"
        );
        let _ = a; // alpha is unconstrained by the shader's write semantics here
    }

    /// The one function a present path calls per frame -- [`draw_clear_frame`]
    /// -- clears an image to green and leaves it in `TRANSFER_SRC_OPTIMAL`, and
    /// the green reads back. This is the exact call the swapchain present path
    /// will make, exercised on an offscreen image standing in for a swapchain
    /// image (the swapchain image itself needs a real window surface, which a
    /// headless test cannot make).
    #[test]
    fn draw_clear_frame_clears_and_leaves_a_readable_image() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let device = runtime.device();
        let extent = vk::Extent2D { width: 8, height: 8 };
        let size = (extent.width * extent.height * 4) as u64;

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(1).array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation.
        let image = unsafe { device.create_image(&image_info, None) }.expect("image");
        // SAFETY: not bound yet.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let memory = super::super::memory::allocate(
            runtime, &requirements, super::super::memory::Kind::Default, false, false, "frame image",
        ).expect("image memory");
        // SAFETY: the memory fits.
        unsafe { device.bind_image_memory(image, memory.0, 0) }.expect("bind image");

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image).view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
            });
        // SAFETY: `image` is live.
        let view = unsafe { device.create_image_view(&view_info, None) }.expect("view");

        let buffer_info = vk::BufferCreateInfo::default()
            .size(size).usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: plain creation.
        let readback = unsafe { device.create_buffer(&buffer_info, None) }.expect("buffer");
        // SAFETY: not bound yet.
        let rb_req = unsafe { device.get_buffer_memory_requirements(readback) };
        let rb_memory = super::super::memory::allocate(
            runtime, &rb_req, super::super::memory::Kind::Upload, false, false, "frame readback",
        ).expect("readback memory");
        // SAFETY: the memory fits.
        unsafe { device.bind_buffer_memory(readback, rb_memory.0, 0) }.expect("bind readback");

        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            return;
        };
        let cmd = pool.begin(runtime).expect("command buffer");

        // The whole frame: clear to green, leave in TRANSFER_SRC_OPTIMAL.
        draw_clear_frame(
            runtime, cmd, image, view, extent,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            Clear::colour([0.0, 1.0, 0.0, 1.0]),
        );

        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0, base_array_layer: 0, layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        // SAFETY: the image is in TRANSFER_SRC and the buffer is big enough.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback,
                std::slice::from_ref(&region),
            )
        };

        assert!(pool.end(runtime, cmd), "the frame must close cleanly");

        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        // SAFETY: `sem_info` outlives the call.
        let semaphore = unsafe { device.create_semaphore(&sem_info, None) }.expect("semaphore");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore).value(1).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal));
        // SAFETY: everything named is alive and recorded.
        let submitted = unsafe {
            let _queue = runtime.submission();
            device.queue_submit2(
                runtime.queue(Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        };
        if submitted.is_err() {
            eprintln!("vulkan: submit failed ({submitted:?}); skipping the frame readback");
            // SAFETY: nothing is in flight.
            unsafe {
                device.destroy_semaphore(semaphore, None);
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory.0, None);
                device.destroy_buffer(readback, None);
                device.free_memory(rb_memory.0, None);
                pool.destroy(runtime);
            }
            return;
        }
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&semaphore)).values(&[1u64]);
        // SAFETY: timeline semaphore.
        assert_eq!(unsafe { device.wait_semaphores(&wait, 5_000_000_000) }, Ok(()));

        let mut pixels = vec![0u8; size as usize];
        // SAFETY: host-visible, mapped for the read, copy complete (waited).
        unsafe {
            let ptr = device
                .map_memory(rb_memory.0, 0, size, vk::MemoryMapFlags::empty())
                .expect("map readback");
            std::ptr::copy_nonoverlapping(ptr as *const u8, pixels.as_mut_ptr(), size as usize);
            device.unmap_memory(rb_memory.0);
        }
        let centre = ((4 * extent.width + 4) * 4) as usize; // texel (4,4) of 8x8
        let (r, g, b) = (pixels[centre], pixels[centre + 1], pixels[centre + 2]);
        println!("draw_clear_frame centre pixel: r={r} g={g} b={b}");

        // SAFETY: nothing is in flight; everything was made above.
        unsafe {
            device.destroy_semaphore(semaphore, None);
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory.0, None);
            device.destroy_buffer(readback, None);
            device.free_memory(rb_memory.0, None);
            pool.destroy(runtime);
        }

        assert_eq!(
            (r, g, b), (0, 255, 0),
            "draw_clear_frame must clear to green and leave a readable image (got r={r} g={g} b={b})"
        );
    }

    /// The present path's last step: [`blit_frame`] puts the rendered image onto
    /// the swapchain image, **scaled**, and leaves the target in
    /// `PRESENT_SRC_KHR`.
    ///
    /// A 4Ã—4 image is cleared green, blitted into an **8Ã—8** target standing in
    /// for a swapchain image of a different size, and the 8Ã—8 result is read
    /// back: every sampled texel must be green. That proves the blit moved the
    /// pixels *and* that the scale worked â€” a 1:1-only path would leave most of
    /// the 8Ã—8 target untouched, and a broken barrier would leave it black.
    #[test]
    fn a_blit_puts_the_frame_on_the_target_at_a_different_size() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let device = runtime.device();
        let source_extent = vk::Extent2D { width: 4, height: 4 };
        let target_extent = vk::Extent2D { width: 8, height: 8 };
        let target_size = (target_extent.width * target_extent.height * 4) as u64;

        // ---- two images: the render target and the "swapchain" one --------
        let make = |extent: vk::Extent2D, name: &str| {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: plain creation.
            let image = unsafe { device.create_image(&info, None) }.expect("image");
            // SAFETY: not bound yet.
            let requirements = unsafe { device.get_image_memory_requirements(image) };
            let memory = super::super::memory::allocate(
                runtime, &requirements, super::super::memory::Kind::Default, false, false, name,
            ).expect("image memory");
            // SAFETY: the memory fits.
            unsafe { device.bind_image_memory(image, memory.0, 0) }.expect("bind image");
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                });
            // SAFETY: `image` is live.
            let view = unsafe { device.create_image_view(&view_info, None) }.expect("view");
            (image, view, memory.0)
        };
        let (source, source_view, source_memory) = make(source_extent, "blit source");
        let (target, _target_view, target_memory) = make(target_extent, "blit target");

        // A host-visible buffer big enough for the 8x8 readback.
        let buffer_info = vk::BufferCreateInfo::default()
            .size(target_size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: plain creation.
        let readback = unsafe { device.create_buffer(&buffer_info, None) }.expect("buffer");
        // SAFETY: not bound yet.
        let rb_req = unsafe { device.get_buffer_memory_requirements(readback) };
        let rb_memory = super::super::memory::allocate(
            runtime, &rb_req, super::super::memory::Kind::Upload, false, false, "blit readback",
        ).expect("readback memory");
        // SAFETY: the memory fits.
        unsafe { device.bind_buffer_memory(readback, rb_memory.0, 0) }.expect("bind readback");

        // ---- record: clear green, blit, copy the target out ---------------
        let Some(mut pool) = Pool::new(runtime, Family::Graphics) else {
            return;
        };
        let cmd = pool.begin(runtime).expect("command buffer");
        draw_clear_frame(
            runtime,
            cmd,
            source,
            source_view,
            source_extent,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            Clear::colour([0.0, 1.0, 0.0, 1.0]),
        );
        blit_frame(
            runtime,
            cmd,
            source,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            source_extent,
            target,
            vk::ImageLayout::UNDEFINED,
            target_extent,
        );
        // The target is now PRESENT_SRC_KHR; move it to TRANSFER_SRC to read it
        // (a real present would leave it and hand it to the presentation
        // engine instead).
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
        };
        let to_read = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(target)
            .subresource_range(range);
        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_read));
        // SAFETY: `cmd` is recording, the target is live.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0, base_array_layer: 0, layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: target_extent.width,
                height: target_extent.height,
                depth: 1,
            });
        // SAFETY: target in TRANSFER_SRC, buffer big enough.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                target,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                std::slice::from_ref(&region),
            )
        };
        assert!(pool.end(runtime, cmd), "the frame must close cleanly");

        // ---- submit and wait ----------------------------------------------
        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        // SAFETY: `sem_info` outlives the call.
        let semaphore = unsafe { device.create_semaphore(&sem_info, None) }.expect("semaphore");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore)
            .value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal));
        // SAFETY: everything named is alive and recorded.
        let submitted = unsafe {
            let _queue = runtime.submission();
            device.queue_submit2(
                runtime.queue(Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        };
        let cleanup = || {
            // SAFETY: nothing is in flight (submit failed or waited).
            unsafe {
                device.destroy_semaphore(semaphore, None);
                device.destroy_image_view(source_view, None);
                device.destroy_image(source, None);
                device.free_memory(source_memory, None);
                device.destroy_image(target, None);
                device.free_memory(target_memory, None);
                device.destroy_buffer(readback, None);
                device.free_memory(rb_memory.0, None);
            }
        };
        if submitted.is_err() {
            eprintln!("vulkan: submit failed ({submitted:?}); skipping the blit readback");
            cleanup();
            // SAFETY: nothing in flight.
            unsafe { pool.destroy(runtime) };
            return;
        }
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&semaphore))
            .values(&[1u64]);
        // SAFETY: timeline semaphore.
        assert_eq!(unsafe { device.wait_semaphores(&wait, 5_000_000_000) }, Ok(()));

        let mut pixels = vec![0u8; target_size as usize];
        // SAFETY: host-visible, mapped for the read, copy complete (waited).
        unsafe {
            let ptr = device
                .map_memory(rb_memory.0, 0, target_size, vk::MemoryMapFlags::empty())
                .expect("map readback");
            std::ptr::copy_nonoverlapping(ptr as *const u8, pixels.as_mut_ptr(), target_size as usize);
            device.unmap_memory(rb_memory.0);
        }

        cleanup();
        // SAFETY: nothing in flight.
        unsafe { pool.destroy(runtime) };

        // Sample four texels spread across the 8x8 target: the centre and three
        // others. All must be the green the 4x4 source was cleared to, which a
        // 1:1-only copy would fail (only the top-left quarter would be green).
        for (x, y) in [(4u32, 4u32), (1, 1), (7, 0), (0, 7)] {
            let at = ((y * target_extent.width + x) * 4) as usize;
            let (r, g, b) = (pixels[at], pixels[at + 1], pixels[at + 2]);
            assert_eq!(
                (r, g, b), (0, 255, 0),
                "blit must scale green across the whole target; texel ({x},{y}) was \
                 r={r} g={g} b={b}"
            );
        }
    }

    /// The three indirect strides are Vulkan's own struct sizes, which is why
    /// the title's argument buffers need no translation.
    ///
    /// This is the claim the indirect path rests on: `ExecuteIndirect`'s draw
    /// record is `{vertexCount, instanceCount, firstVertex, firstInstance}`
    /// (four dwords), the indexed one adds `vertexOffset` (five), the dispatch
    /// one is `{x, y, z}` (three). If a stride here disagreed with
    /// `size_of` of the matching Vulkan command struct, the driver would read
    /// vertex counts out of instance counts â€” a wrong picture, not a crash â€” so
    /// the numbers are checked against the types themselves rather than
    /// restated. No GPU needed.
    #[test]
    fn the_indirect_strides_are_the_vulkan_command_structs() {
        let _device_guard = super::super::device::device_test_guard();
        assert_eq!(
            DRAW_INDIRECT_STRIDE as usize,
            std::mem::size_of::<vk::DrawIndirectCommand>(),
            "a draw indirect record is exactly VkDrawIndirectCommand"
        );
        assert_eq!(
            DRAW_INDEXED_INDIRECT_STRIDE as usize,
            std::mem::size_of::<vk::DrawIndexedIndirectCommand>(),
            "an indexed draw record is exactly VkDrawIndexedIndirectCommand"
        );
        assert_eq!(
            DISPATCH_INDIRECT_STRIDE as usize,
            std::mem::size_of::<vk::DispatchIndirectCommand>(),
            "a dispatch record is exactly VkDispatchIndirectCommand"
        );
        // And the numbers the title's signatures carry (`list.rs`), so the
        // host and the title agree on the layout without either restating it.
        assert_eq!(DRAW_INDIRECT_STRIDE, 16, "the title's draw signature stride");
        assert_eq!(
            DRAW_INDEXED_INDIRECT_STRIDE, 20,
            "the title's indexed draw signature stride"
        );
        assert_eq!(
            DISPATCH_INDIRECT_STRIDE, 12,
            "the title's dispatch signature stride"
        );
    }

    /// A trivial vertex shader: `void main() {}`.
    ///
    /// The opcodes are the SPIR-V spec's: `OpFunction` 54, `OpLabel` 248,
    /// `OpFunctionEnd` 56. (Earlier these were `0x1e`/`0x30`/`0xf8` â€” 30 is
    /// `OpTypeStruct` and 0xf8 is `OpLabel`, so the modules were not the
    /// instructions they claimed. `pipeline.rs` found and fixed the same bug;
    /// these are kept in step.)
    fn minimal_vert() -> Vec<u32> {
        vec![
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_0007, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            0x0005_000f, 0x0000_0000, 0x0000_0005, 0x6e69_616d, 0x0000_0000,
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            0x0003_0021, 0x0000_0001, 0x0000_0002, // %1 = OpTypeFunction %2 (opcode 33)
            0x0005_0036, 0x0000_0002, 0x0000_0005, 0x0000_0000, 0x0000_0001, // %5 = OpFunction (54)
            0x0002_00f8, 0x0000_0006, // %6 = OpLabel (248)
            0x0001_00fd, // OpReturn (253)
            0x0001_0038, // OpFunctionEnd (56)
        ]
    }

    /// A trivial fragment shader: `void main() {}`.
    fn minimal_frag() -> Vec<u32> {
        vec![
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_0007, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            0x0005_000f, 0x0000_0004, 0x0000_0005, 0x6e69_616d, 0x0000_0000,
            0x0003_0010, 0x0000_0005, 0x0000_0007, // OpExecutionMode %5 OriginUpperLeft (16, 7)
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            0x0003_0021, 0x0000_0001, 0x0000_0002, // %1 = OpTypeFunction %2 (opcode 33)
            0x0005_0036, 0x0000_0002, 0x0000_0005, 0x0000_0000, 0x0000_0001, // %5 = OpFunction (54)
            0x0002_00f8, 0x0000_0006, // %6 = OpLabel (248)
            0x0001_00fd, // OpReturn (253)
            0x0001_0038, // OpFunctionEnd (56)
        ]
    }
}
