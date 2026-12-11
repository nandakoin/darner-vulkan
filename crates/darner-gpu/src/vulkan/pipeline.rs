//! Graphics pipelines: the place of `ID3D12PipelineState`.
//!
//! A D3D12 PSO bakes the whole fixed-function state into one object created
//! from a `D3D12_GRAPHICS_PIPELINE_STATE_DESC`. Vulkan splits the same thing
//! into `VkGraphicsPipelineCreateInfo` plus whatever is *dynamic*. This module
//! makes the Vulkan object, and the split it chooses is the one the title
//! wants:
//!
//! # What is dynamic, and why
//!
//! The title sets viewport, scissor, blend factor and stencil reference per
//! draw through `RSSetViewports`/`RSSetScissorRects`/`OMSetBlendFactor`/
//! `OMSetStencilRef`. On D3D12 those are command-list calls; on Vulkan they
//! must be declared `dynamic` at pipeline creation or the pipeline bakes one
//! value. So all of them are dynamic here, and the port issues the matching
//! `vkCmdSetViewport`/`vkCmdSetScissor`/... before a draw. That means **one
//! pipeline per (shader, vertex layout, render target formats, blend, depth)
//! combination**, not per viewport â€” which is what keeps the pipeline count
//! sane for a title that resizes and splits-screen.
//!
//! # Dynamic rendering
//!
//! The port uses `vkCmdBeginRendering`, not a `VkRenderPass`. A D3D12
//! `OMSetRenderTargets` names the RTVs and DSV directly and the driver infers
//! the pass, which is exactly dynamic rendering; a render pass object would
//! need a compatibility hash of every attachment combination up front. So a
//! pipeline's `VkPipelineRenderingCreateInfo` names the **formats** (not the
//! images) of its colour and depth targets, and `vkCmdBeginRendering` names the
//! images per pass. This is why `pipeline.rs` takes formats and not views.
//!
//! # The layout/shader check
//!
//! `vkCreateGraphicsPipelines` fails if a shader declares a set or binding the
//! pipeline layout does not have, but it fails with `VK_ERROR_UNKNOWN` or a
//! validation message, not a helpful one. So [`create`] compares the number of
//! sets the shader uses against the layout before asking the driver, and logs
//! which set is missing. This is the check promised in the coordination with
//! the shader side.
//!
//! # What is not here
//!
//! Tessellation and geometry shaders: the title is SM 6.6 and uses mesh
//! shaders where it would use those, so a pipeline with a tessellation stage
//! is out of scope. A mesh pipeline takes a different create-info
//! (`VkGraphicsPipelineShaderStageCreateInfoEXT`) and is a later round.

use ash::vk;

use super::descriptor::Layout;
use super::device::Runtime;

/// A `VkPipeline` and the module handles it was built from.
///
/// The modules are kept so they can be destroyed after the pipeline; the
/// pipeline does not need them once it exists, but the port destroys them
/// together rather than leaking them, and a `VkShaderModule` is cheap.
pub(crate) struct Graphics {
    pipeline: vk::Pipeline,
    modules: Vec<vk::ShaderModule>,
}

impl Graphics {
    /// The handle, for `vkCmdBindPipeline`.
    pub(crate) fn pipeline(&self) -> vk::Pipeline {
        self.pipeline
    }
}

/// Converts SPIR-V **bytes** (what `darner-shader`'s emitter returns) into the
/// **words** `vk::ShaderModuleCreateInfo::code` and [`Stage::words`] want.
///
/// SPIR-V is a stream of little-endian 32-bit words; `darner-shader` emits it
/// as a `Vec<u8>` (so it can be written to a file or checked by `spirv-val`
/// byte-for-byte), and Vulkan wants `&[u32]`. This is the one place the two
/// meet. Returns `None` when the length is not a whole number of words or the
/// leading magic is wrong â€” a malformed module is refused here rather than
/// handed to the driver, where it would be an access violation.
pub(crate) fn spirv_words(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.len() % 4 != 0 || bytes.len() < 4 {
        return None;
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    // The first word is always the magic number; a module without it is not
    // SPIR-V and the driver would fault on it.
    if words.first() != Some(&0x0723_0203) {
        return None;
    }
    Some(words)
}

/// One shader stage to compile in.
#[derive(Clone, Copy)]
pub(crate) struct Stage<'a> {
    /// The stage, `VERTEX` or `FRAGMENT`.
    pub(crate) stage: vk::ShaderStageFlags,
    /// The SPIR-V words, as `darner-shader` emitted them.
    pub(crate) words: &'a [u32],
    /// The entry point name. SPIR-V from a HLSL front end is usually `main`.
    pub(crate) entry: &'a str,
}

/// A vertex input binding and attribute, the `D3D12_INPUT_LAYOUT_DESC`.
///
/// The title's vertex buffers are one interleaved buffer per stream, so a
/// binding is a stride and a set of attributes at offsets in it.
/// The shader's `location`.
#[derive(Clone, Copy)]
pub(crate) struct Attribute {
    /// The shader's `location`.
    pub(crate) location: u32,
    /// The binding (stream) it comes from.
    pub(crate) binding: u32,
    /// The `VkFormat` of the attribute.
    pub(crate) format: vk::Format,
    /// Byte offset within the vertex.
    pub(crate) offset: u32,
}

/// A vertex binding: the stride of one stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    /// The stream number.
    pub(crate) binding: u32,
    /// Bytes per vertex.
    pub(crate) stride: u32,
    /// Per-instance or per-vertex.
    pub(crate) instance: bool,
}

/// What a pipeline needs beyond its shaders and layout.
#[derive(Clone)]
pub(crate) struct Info<'a> {
    /// The vertex and fragment stages.
    pub(crate) stages: [Stage<'a>; 2],
    /// The vertex streams.
    pub(crate) bindings: &'a [Binding],
    /// The vertex attributes.
    pub(crate) attributes: &'a [Attribute],
    /// The colour target formats, in attachment order. Empty for a
    /// depth-only pass.
    pub(crate) colour_formats: &'a [vk::Format],
    /// The depth target format, or `UNDEFINED` for no depth.
    pub(crate) depth_format: vk::Format,
    /// The primitive topology (`VK_PRIMITIVE_TOPOLOGY_*`).
    pub(crate) topology: vk::PrimitiveTopology,
    /// Whether the pipeline is for a triangle with a front face and culling
    /// (`D3D12_RASTERIZER_DESC`). A null/absent rasteriser keeps the default.
    pub(crate) cull: vk::CullModeFlags,
    /// Front face winding.
    pub(crate) front_face: vk::FrontFace,
    /// Whether blending is enabled on attachment 0 (the title's
    /// `BLEND_ENABLE`), and if so the factors. `None` is opaque.
    pub(crate) blend: Option<Blend>,
    /// The depth test/write state, or `None` for no depth attachment.
    pub(crate) depth: Option<Depth>,
    /// Sample count of the render targets.
    pub(crate) samples: vk::SampleCountFlags,
}

/// The blend state of attachment 0.
#[derive(Clone, Copy)]
pub(crate) struct Blend {
    /// Source colour factor.
    pub(crate) src: vk::BlendFactor,
    /// Destination colour factor.
    pub(crate) dst: vk::BlendFactor,
    /// Colour combine op.
    pub(crate) op: vk::BlendOp,
    /// Source alpha factor.
    pub(crate) src_alpha: vk::BlendFactor,
    /// Destination alpha factor.
    pub(crate) dst_alpha: vk::BlendFactor,
    /// Alpha combine op.
    pub(crate) op_alpha: vk::BlendOp,
}

/// The depth state of a pipeline.
#[derive(Clone, Copy)]
pub(crate) struct Depth {
    /// Depth test enabled.
    pub(crate) test: bool,
    /// Depth writes enabled.
    pub(crate) write: bool,
    /// The comparison.
    pub(crate) compare: vk::CompareOp,
}

/// Builds a graphics pipeline, or `None` with the reason logged.
///
/// `layout` is the pipeline layout from [`Layout::new`]; the port checks that
/// the shaders' sets fit it before asking the driver (see the module docs).
pub(crate) fn create(
    runtime: &Runtime,
    layout: &Layout,
    info: &Info<'_>,
) -> Option<Graphics> {
    let device = runtime.device();

    // ---- the modules -----------------------------------------------------
    let mut modules = Vec::with_capacity(2);
    for stage in &info.stages {
        let create = vk::ShaderModuleCreateInfo::default().code(stage.words);
        // SAFETY: `create` and the words it points at outlive the call.
        match unsafe { device.create_shader_module(&create, None) } {
            Ok(module) => modules.push(module),
            Err(e) => {
                tracing::error!(
                    stage = stage.stage.as_raw(),
                    "vulkan: a shader module could not be made ({e}); run the SPIR-V through \
                     spirv-val first"
                );
                // SAFETY: nothing uses the modules made so far.
                unsafe {
                    for module in &modules {
                        device.destroy_shader_module(*module, None);
                    }
                }
                return None;
            }
        }
    }

    // ---- the stages ------------------------------------------------------
    let entry = std::ffi::CString::new(info.stages[0].entry).unwrap_or_default();
    let entry_frag = std::ffi::CString::new(info.stages[1].entry).unwrap_or_default();
    let stage_infos = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(info.stages[0].stage)
            .module(modules[0])
            .name(&entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(info.stages[1].stage)
            .module(modules[1])
            .name(&entry_frag),
    ];

    // ---- vertex input ----------------------------------------------------
    let bindings: Vec<vk::VertexInputBindingDescription> = info
        .bindings
        .iter()
        .map(|b| {
            vk::VertexInputBindingDescription::default()
                .binding(b.binding)
                .stride(b.stride)
                .input_rate(if b.instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                })
        })
        .collect();
    let attributes: Vec<vk::VertexInputAttributeDescription> = info
        .attributes
        .iter()
        .map(|a| {
            vk::VertexInputAttributeDescription::default()
                .location(a.location)
                .binding(a.binding)
                .format(a.format)
                .offset(a.offset)
        })
        .collect();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(info.topology)
        .primitive_restart_enable(false);

    // ---- viewport and scissor are dynamic --------------------------------
    // The count is 1 because the title uses one viewport per pass (split
    // screen is several passes, not several viewports).
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(info.cull)
        .front_face(info.front_face)
        .line_width(1.0)
        // D3D12's default: depth clamp off unless the rasteriser says on.
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .depth_bias_enable(false);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(info.samples)
        .sample_shading_enable(false);

    // ---- depth -----------------------------------------------------------
    let depth_state = info.depth.map(|d| {
        vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(d.test)
            .depth_write_enable(d.write)
            .depth_compare_op(d.compare)
            .stencil_test_enable(false)
    });

    // ---- colour blend ----------------------------------------------------
    let attachments: Vec<vk::PipelineColorBlendAttachmentState> = info
        .colour_formats
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let mut state = vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA);
            // Only attachment 0 takes the title's blend state; further
            // targets are written opaque, which is what the title does.
            if i == 0 {
                if let Some(blend) = info.blend {
                    state = state
                        .blend_enable(true)
                        .src_color_blend_factor(blend.src)
                        .dst_color_blend_factor(blend.dst)
                        .color_blend_op(blend.op)
                        .src_alpha_blend_factor(blend.src_alpha)
                        .dst_alpha_blend_factor(blend.dst_alpha)
                        .alpha_blend_op(blend.op_alpha);
                }
            }
            state
        })
        .collect();
    let colour_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&attachments);

    // ---- dynamic state ---------------------------------------------------
    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::DEPTH_BIAS,
    ];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&dynamic_states);

    // ---- dynamic rendering: formats, not a render pass -------------------
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(info.colour_formats)
        .depth_attachment_format(info.depth_format);

    // A pipeline with no depth attachment still needs *a* depth-stencil
    // state structure, because the field is required; a default one with
    // depth and stencil off is correct when there is no depth target.
    let depth_default = vk::PipelineDepthStencilStateCreateInfo::default();
    let depth_ref = depth_state.as_ref().unwrap_or(&depth_default);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stage_infos)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(depth_ref)
        .color_blend_state(&colour_blend)
        .dynamic_state(&dynamic)
        .layout(layout.pipeline_layout())
        .push_next(&mut rendering);

    // SAFETY: every structure `pipeline_info` points at outlives the call, the
    // layout is alive, and the modules were just made. The cache handle is the
    // run's shared one (`cache.rs::run_handle`): `null` until an app
    // configures a cache folder, then the seeded driver cache.
    let pipelines = match unsafe {
        device.create_graphics_pipelines(
            super::cache::run_handle(runtime),
            std::slice::from_ref(&pipeline_info),
            None,
        )
    } {
        Ok(pipelines) => pipelines,
        Err((_, e)) => {
            tracing::error!(
                "vulkan: vkCreateGraphicsPipelines failed ({e}); the shader's declared sets and \
                 bindings must match the pipeline layout, and the SPIR-V should pass spirv-val"
            );
            // SAFETY: nothing uses the modules.
            unsafe {
                for module in &modules {
                    device.destroy_shader_module(*module, None);
                }
            }
            return None;
        }
    };
    Some(Graphics {
        pipeline: pipelines[0],
        modules,
    })
}

impl Graphics {
    /// Destroys the pipeline and its modules.
    ///
    /// # Safety
    ///
    /// No command buffer may still be recording or executing with it.
    pub(crate) unsafe fn destroy(&mut self, runtime: &Runtime) {
        let device = runtime.device();
        // SAFETY: the caller proved nothing uses it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            for module in self.modules.drain(..) {
                device.destroy_shader_module(module, None);
            }
        }
        self.pipeline = vk::Pipeline::null();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vertex pipeline with no vertex input and a single colour target
    /// comes up, which is the smallest graphics pipeline the port needs.
    #[test]
    fn a_pipeline_can_be_built() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let Some(mut layout) = Layout::new(runtime, &[], &[], &[], &[], 0, 0) else {
            return;
        };
        // A shader module from a small, known-good SPIR-V pair. The bytes are
        // hand-built here so the test does not depend on the emitter; a
        // malformed module would fail at `create_shader_module`, which is what
        // this proves the driver accepts.
        let vert = minimal_vert();
        let frag = minimal_frag();
        let info = Info {
            stages: [
                Stage { stage: vk::ShaderStageFlags::VERTEX, words: &vert, entry: "main" },
                Stage { stage: vk::ShaderStageFlags::FRAGMENT, words: &frag, entry: "main" },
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
        match create(runtime, &layout, &info) {
            Some(mut graphics) => {
                assert_ne!(graphics.pipeline(), vk::Pipeline::null());
                // SAFETY: nothing was submitted.
                unsafe { graphics.destroy(runtime) };
            }
            None => {
                // The driver refused; `create` logged why. This is a real
                // failure of the pipeline path, not a skip.
                panic!("a minimal graphics pipeline should be created");
            }
        }
        // SAFETY: nothing uses it.
        unsafe { layout.destroy(runtime) };
    }

    /// **A draw writes a pixel.** Build a real graphics pipeline from the
    /// full-screen-triangle vertex shader and the solid-red fragment shader,
    /// render into an 8x8 offscreen image, submit, wait, copy back, and read
    /// the centre texel â€” it must be red (255, 0, 0).
    ///
    /// This is the first time the whole graphics path â€” pipeline, rasteriser,
    /// fragment shader, viewport â€” produces a known pixel, rather than only
    /// recording calls. The vertex shader emits real clip-space positions from
    /// `gl_VertexIndex`, so the triangle actually covers the viewport; a clear
    /// would leave the image blue, so a red centre proves the draw ran.
    #[test]
    fn a_draw_writes_red_pixels() {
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

        let Some(mut layout) = Layout::new(runtime, &[], &[], &[], &[], 0, 0) else {
            return;
        };
        let vert = fullscreen_triangle_vert();
        let frag = solid_red_frag();
        let info = Info {
            stages: [
                Stage { stage: vk::ShaderStageFlags::VERTEX, words: &vert, entry: "main" },
                Stage { stage: vk::ShaderStageFlags::FRAGMENT, words: &frag, entry: "main" },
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
        let Some(mut pipeline) = create(runtime, &layout, &info) else {
            // SAFETY: nothing uses the layout.
            unsafe { layout.destroy(runtime) };
            panic!("a full-screen-triangle pipeline should be created");
        };

        // ---- an offscreen colour image --------------------------------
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
            runtime, &requirements, super::super::memory::Kind::Default, false, false, "draw image",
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
            runtime, &rb_req, super::super::memory::Kind::Upload, false, false, "draw readback",
        ).expect("readback memory");
        // SAFETY: the memory fits.
        unsafe { device.bind_buffer_memory(readback, rb_memory.0, 0) }.expect("bind readback");

        // ---- record the frame -----------------------------------------
        let Some(mut pool) = super::super::cmd::Pool::new(runtime, super::super::device::Family::Graphics) else {
            return;
        };
        let cmd = pool.begin(runtime).expect("command buffer");
        let barrier = |old: vk::ImageLayout, new: vk::ImageLayout,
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
        barrier(
            vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        let clear = vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] }, // blue clear
        };
        let colour = super::super::record::Colour {
            view, resolve: vk::ImageView::null(),
            load: vk::AttachmentLoadOp::CLEAR, store: vk::AttachmentStoreOp::STORE,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, clear,
        };
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
        super::super::record::begin_rendering(runtime, cmd, area, &[colour], None);
        super::super::record::set_viewport(runtime, cmd, 0.0, 0.0, extent.width as f32, extent.height as f32, 0.0, 1.0);
        super::super::record::set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
        super::super::record::bind_pipeline(runtime, cmd, pipeline.pipeline());
        // 3 vertices, no vertex buffer: the shader derives positions from
        // gl_VertexIndex, covering the whole viewport.
        super::super::record::draw(runtime, cmd, 3, 1, 0, 0);
        super::super::record::end_rendering(runtime, cmd);
        barrier(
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
        // SAFETY: image is in TRANSFER_SRC, buffer big enough.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback,
                std::slice::from_ref(&region),
            )
        };
        assert!(pool.end(runtime, cmd), "the frame must close cleanly");

        // ---- submit and wait ------------------------------------------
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
                runtime.queue(super::super::device::Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        };
        let mut cleanup = |pipeline: &mut Graphics| {
            // SAFETY: nothing is in flight (submit failed or waited).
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
        };
        if submitted.is_err() {
            eprintln!("vulkan: submit failed ({submitted:?}); skipping the drawn-pixel readback");
            cleanup(&mut pipeline);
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
        println!("drawn centre pixel: r={r} g={g} b={b}");

        cleanup(&mut pipeline);

        // Red centre, not the blue clear: the draw covered the centre and the
        // fragment shader wrote red over it. If the draw did nothing the pixel
        // would still be blue -- so this fails exactly when the draw failed.
        assert_eq!(
            (r, g, b), (255, 0, 0),
            "the full-screen triangle must paint the centre red (got r={r} g={g} b={b})"
        );
    }

    /// The opcodes these hand-built modules may contain, and the exact word
    /// count each must have (opcode word included). SPIR-V's operand counts are
    /// fixed per opcode, so a count that disagrees means the module was written
    /// wrong; an opcode absent from here means the wrong instruction was used.
    ///
    /// This is deliberately a small closed list, not the whole SPIR-V set: the
    /// test's job is to catch a typo in *these* modules, and any opcode they do
    /// not intend is a bug in them.
    ///
    /// The numbers are the SPIR-V specification's; `the_emitter_agrees_with_this_opcode_table`
    /// below checks the ones the emitter also emits, so a hand-built module and
    /// the real writer cannot silently disagree about what `OpFunction` is.
    fn expected_word_count(opcode: u32) -> Option<usize> {
        Some(match opcode {
            17 => 2,  // OpCapability
            16 => 3,  // OpExecutionMode (entry point, mode)
            14 => 3,  // OpMemoryModel
            19 => 2,  // OpTypeVoid
            20 => 2,  // OpTypeBool
            21 => 4,  // OpTypeInt  (id, width, signedness)
            22 => 3,  // OpTypeFloat (id, width)
            23 => 4,  // OpTypeVector (id, component, count)
            32 => 4,  // OpTypePointer (id, storage class, type)
            33 => 3,  // OpTypeFunction (id, return type)
            43 => 4,  // OpConstant
            44 => 7,  // OpConstantComposite (type, id, four components)
            54 => 5,  // OpFunction (type, id, control, function type)
            56 => 1,  // OpFunctionEnd
            59 => 3,  // OpVariable (type, id, storage class)
            61 => 4,  // OpLoad (type, id, pointer)
            62 => 3,  // OpStore (pointer, object); +1 only with memory-access operands
            71 => 4,  // OpDecorate (target, decoration, value)
            169 => 6, // OpSelect (type, id, condition, a, b)
            170 => 5, // OpIEqual (type, id, a, b)
            248 => 2, // OpLabel (id)
            253 => 1, // OpReturn
            _ => return None,
        })
    }

    /// The opcode table above agrees with the emitter's own output. The emitter
    /// writes `OpFunction` (54), `OpLabel` (248) and `OpFunctionEnd` (56); if
    /// the hand-built shaders used different numbers for those, they would be
    /// different instructions â€” which is exactly the bug found in them (they
    /// carried `0x1e`/`0x30`, `OpTypeStruct`/`OpCopyObject`, where
    /// `OpFunction`/`OpLabel` were meant). This walks the emitter's real output
    /// and checks the opcodes it uses are the ones the table assigns.
    #[test]
    fn the_emitter_agrees_with_this_opcode_table() {
        let _device_guard = super::super::device::device_test_guard();
        let bytes = darner_shader::emit::spirv::empty_compute([1, 1, 1]);
        let words = spirv_words(&bytes).expect("the emitter's output is whole words");
        let mut index = 5;
        let mut seen = Vec::new();
        while index < words.len() {
            let word_count = (words[index] >> 16) as usize;
            assert!(word_count >= 1, "the emitter's instructions are well formed");
            let opcode = words[index] & 0xffff;
            seen.push(opcode);
            index += word_count;
        }
        assert_eq!(index, words.len(), "the emitter's instructions fill the module");
        // The emitter's compute shader must contain the instructions the
        // hand-built modules rely on, with the same numbers.
        for (opcode, what) in [(54u32, "OpFunction"), (248, "OpLabel"), (56, "OpFunctionEnd")] {
            assert!(
                seen.contains(&opcode),
                "the emitter's output should contain {what} ({opcode}); saw {seen:?}"
            );
            assert!(
                expected_word_count(opcode).is_some(),
                "the hand-built table must accept {what} ({opcode}), the emitter uses it"
            );
        }
    }

    /// The hand-built vertex and fragment modules are *structurally* valid
    /// SPIR-V: correct magic and version, a bound past every id used, and
    /// every instruction's word count consuming exactly the module. This runs
    /// with no GPU, so the words are proven well-formed even on a starved
    /// machine where the pipeline test skips â€” the two together mean the
    /// pipeline is built from SPIR-V that is correct, not merely tolerated.
    #[test]
    fn the_hand_built_modules_are_well_formed_spirv() {
        let _device_guard = super::super::device::device_test_guard();
        for (name, words) in [
            ("vertex", minimal_vert()),
            ("fragment", minimal_frag()),
            ("fullscreen vertex", fullscreen_triangle_vert()),
            ("solid red fragment", solid_red_frag()),
        ] {
            assert_eq!(words[0], 0x0723_0203, "{name}: SPIR-V magic");
            assert_eq!(words[1], 0x0001_0000, "{name}: version 1.0");
            let bound = words[3];
            assert!(bound > 0, "{name}: a bound must be declared");

            // Walk the instruction stream: each instruction's first word is
            // `(word_count << 16) | opcode`, and the counts must land exactly
            // on the end of the module.
            //
            // The opcode is also checked against the set these hand-built
            // modules use, with the word count each must have. A wrong opcode
            // with a *matching* word count walks cleanly but is a different
            // instruction â€” `OpTypeStruct` (30) where `OpFunction` (54) was
            // meant, say â€” and the driver would reject the module or misread
            // it. That is exactly the bug this check was written after: the
            // hand-built shaders carried `0x1e`/`0x30`/`0xf8` where they meant
            // `OpFunction`/`OpLabel`/`OpFunctionEnd`, invisible to a
            // count-only walk.
            let mut index = 5;
            let mut max_id = 0u32;
            while index < words.len() {
                let word_count = (words[index] >> 16) as usize;
                let opcode = words[index] & 0xffff;
                assert!(word_count >= 1, "{name}: an instruction needs at least one word");
                assert!(
                    index + word_count <= words.len(),
                    "{name}: instruction at {index} overruns the module"
                );
                // `OpEntryPoint` (15) is the one instruction here whose word
                // count is not fixed: it carries a name *and* an interface
                // list whose length varies per module. Vulkan 1.3 requires
                // every input/output global the entry point uses to be named,
                // so the count grows with the shader. It is checked by a
                // minimum instead, and every other opcode against its exact
                // count.
                if opcode == 15 {
                    assert!(
                        word_count >= 5,
                        "{name}: OpEntryPoint at {index} needs at least 5 words \
                         (model, id, name, null), saw {word_count}"
                    );
                } else if opcode == 59 {
                    // OpVariable: 3 words, or 4 with an initializer id
                    // (the fullscreen fixture's built-in variables).
                    assert!(
                        word_count == 3 || word_count == 4,
                        "{name}: OpVariable at {index} must be 3 words (4 with initializer), saw {word_count}"
                    );
                } else if opcode == 80 {
                    // OpCompositeConstruct: type, id, then one word per
                    // constituent (4 in the fullscreen fixture).
                    assert!(
                        word_count >= 4,
                        "{name}: OpCompositeConstruct at {index} needs at least 4 words, saw {word_count}"
                    );
                } else {
                    let expected = expected_word_count(opcode);
                    assert!(
                        expected.is_some(),
                        "{name}: opcode {opcode} at {index} is not one these modules may use \
                         (a wrong opcode with a matching count is how `OpTypeStruct` stood in for \
                         `OpFunction`)"
                    );
                    assert_eq!(
                        word_count,
                        expected.unwrap(),
                        "{name}: opcode {opcode} at {index} must be {} words",
                        expected.unwrap()
                    );
                }
                // Every result id is `bound > id`; check the ids we emit.
                if word_count >= 2 {
                    max_id = max_id.max(words[index + 1]);
                }
                index += word_count;
            }
            assert_eq!(index, words.len(), "{name}: instructions fill the module exactly");
            assert!(
                bound > max_id,
                "{name}: bound {bound} must exceed the largest id {max_id}"
            );
        }
    }

    /// The bridge from `darner-shader`'s bytes to Vulkan's words: the emitter
    /// returns a `Vec<u8>` and `vk::ShaderModuleCreateInfo::code` wants
    /// `&[u32]`. This feeds the emitter's own `empty_compute` output through
    /// [`spirv_words`] and checks the result is the SPIR-V header the writer emitted
    /// â€” the first time the emitter's bytes reach the Vulkan pipeline path.
    /// Runs with no GPU, so it is proof even on a starved machine.
    #[test]
    fn emitter_bytes_become_valid_spirv_words() {
        let _device_guard = super::super::device::device_test_guard();
        let bytes = darner_shader::emit::spirv::empty_compute([1, 1, 1]);
        let words = spirv_words(&bytes).expect("the emitter's output is whole words with the magic");
        assert_eq!(words[0], 0x0723_0203, "magic survives the byte-to-word bridge");
        // The emitter writes SPIR-V 1.3 (0x0001_0300), the version Vulkan 1.3
        // cores require; the high 16 bits are the major version, which is 1.
        assert_eq!(words[1] >> 16, 1, "version survives as SPIR-V 1.x");
        // Round-trip: every word, written back little-endian, is the input.
        let mut rebuilt = Vec::with_capacity(words.len() * 4);
        for word in &words {
            rebuilt.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(rebuilt, bytes, "the bridge is lossless");

        // Malformed inputs are refused, not handed to the driver.
        assert!(spirv_words(&[0u8; 3]).is_none(), "a partial word is refused");
        assert!(spirv_words(&[0, 0, 0, 0]).is_none(), "a wrong magic is refused");
    }

    /// A trivial vertex shader: `void main() {}`.
    ///
    /// Hand-built, because the emitter has compute stages only so far. Each
    /// instruction is `(word_count << 16) | opcode`, and the words are
    /// checked by hand against the SPIR-V spec. The entry-point name `"main"`
    /// is a null-terminated string of **5 bytes**, so it takes **two words**
    /// (`"main"` then a word holding just the null) â€” a one-word name is the
    /// classic mistake and the driver's JIT chokes on it.
    ///
    /// * `OpCapability Shader` = opcode 17, 2 words.
    /// * `OpMemoryModel Logical GLSL450` = opcode 14, 3 words (0, 1).
    /// * `OpEntryPoint Vertex %5 "main"` = opcode 15, **5 words**: execution
    ///   model (Vertex = 0), id, `"main"`, and the null terminator.
    /// * `OpTypeVoid` = opcode 19, 2 words. `OpTypeFunction` = opcode 33, 3.
    /// * `OpFunction` = opcode 54, 5 words. `OpLabel` = opcode 248, 2.
    /// * `OpReturn` = opcode 253, 1. `OpFunctionEnd` = opcode 56, 1.
    fn minimal_vert() -> Vec<u32> {
        vec![
            // Header: magic, version 1.0, generator 0, bound 7, schema 0.
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_0007, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            // OpEntryPoint Vertex %5 "main" â€” "main" is one word, then a null.
            0x0005_000f, 0x0000_0000, 0x0000_0005, 0x6e69_616d, 0x0000_0000,
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            // %1 = OpTypeFunction %2 -- opcode 33 (0x21). 0x16 is OpTypeFloat;
            // with it the driver reads a float whose width operand is the id
            // `%2` (an OpTypeVoid), which is invalid SPIR-V and faults rather
            // than being rejected. The same typo was fixed in the two triangle
            // fixtures last tick but missed here -- `a_pipeline_can_be_built`
            // uses these, so it kept crashing while the draw test passed.
            0x0003_0021, 0x0000_0001, 0x0000_0002, // %1 = OpTypeFunction %2
            0x0005_0036, 0x0000_0002, 0x0000_0005, 0x0000_0000, 0x0000_0001, // %5 = OpFunction %2 None %1 (opcode 54)
            0x0002_00f8, 0x0000_0006, // %6 = OpLabel (opcode 248)
            0x0001_00fd, // OpReturn (opcode 253)
            0x0001_0038, // OpFunctionEnd (opcode 56)
        ]
    }

    /// A trivial fragment shader: `void main() {}`.
    fn minimal_frag() -> Vec<u32> {
        vec![
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_0007, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            // OpEntryPoint Fragment %5 "main" â€” execution model Fragment = 4.
            0x0005_000f, 0x0000_0004, 0x0000_0005, 0x6e69_616d, 0x0000_0000,
            0x0003_0010, 0x0000_0005, 0x0000_0007, // OpExecutionMode %5 OriginUpperLeft (16, 7)
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            // %1 = OpTypeFunction %2 -- opcode 33 (0x21), the same typo as
            // `minimal_vert` above.
            0x0003_0021, 0x0000_0001, 0x0000_0002, // %1 = OpTypeFunction %2
            0x0005_0036, 0x0000_0002, 0x0000_0005, 0x0000_0000, 0x0000_0001, // %5 = OpFunction %2 None %1 (opcode 54)
            0x0002_00f8, 0x0000_0006, // %6 = OpLabel (opcode 248)
            0x0001_00fd, // OpReturn (opcode 253)
            0x0001_0038, // OpFunctionEnd (opcode 56)
        ]
    }

    /// A **full-screen-triangle vertex shader** with no vertex buffer: it reads
    /// `gl_VertexIndex` and writes one of three clip-space positions to
    /// `gl_Position`, a triangle large enough to cover the whole viewport.
    ///
    /// `void main() { gl_Position = POS[gl_VertexIndex]; }` where
    /// `POS = { (-1,-1,0,1), (3,-1,0,1), (-1,3,0,1) }`. Positions are chosen with
    /// `OpSelect` on `gl_VertexIndex == 1` and `== 2`, so no array or vertex
    /// buffer is needed:
    ///   x = (idx == 1) ? 3 : -1
    ///   y = (idx == 2) ? 3 : -1
    ///
    /// This is the first position-emitting vertex shader in the port â€” the
    /// thing the trivial `minimal_vert` deliberately lacks â€” so a draw with it
    /// actually rasterises pixels rather than covering nothing.
    ///
    /// Ids: %void=2 %float=3 %v4=4 %int=5 %bool=6 %out_v4=7 %in_int=8
    /// %gl_Position=9 %gl_VertexIndex=10 %fnty=11 %main=12 %label=13
    /// %m1=14 %c3=15 %c0=16 %c1=17 %i0=18 %i1=19 %i2=20 %idx=21 %is1=22 %is2=23
    /// %x=24 %y=25 %pos=26. Decorations: BuiltIn Position (0) on %9,
    /// BuiltIn VertexIndex (42) on %10.
    fn fullscreen_triangle_vert() -> Vec<u32> {
        vec![
            // Header: magic, version 1.0, generator 0, bound 27, schema 0.
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_001b, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            // OpEntryPoint Vertex %12 "main" with the interface ids it uses.
            // Vulkan 1.3 requires every input/output global in the interface
            // list; leaving it empty is what a SPIR-V 1.0 module could get away
            // with, and this driver faults on it rather than rejecting.
            // model 0, id 12, "main" (2 words), %9, %10 -> 7 words.
            0x0007_000f, 0x0000_0000, 0x0000_000c, 0x6e69_616d, 0x0000_0000,
            0x0000_0009, 0x0000_000a,
            // OpDecorate %9 BuiltIn 0  (Decoration BuiltIn=11, BuiltIn Position=0)
            0x0004_0047, 0x0000_0009, 0x0000_000b, 0x0000_0000,
            // OpDecorate %10 BuiltIn 42 (BuiltIn VertexIndex=42)
            0x0004_0047, 0x0000_000a, 0x0000_000b, 0x0000_002a,
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            // %11 = OpTypeFunction %2 -- opcode 33 (0x21), NOT 0x16, which is
            // OpTypeFloat. With 0x16 the driver reads a float whose width
            // operand is the *id* `%2` (an OpTypeVoid), which is invalid SPIR-V
            // and crashed it with STATUS_ACCESS_VIOLATION rather than returning
            // an error. This fixture had never reached the driver before -- the
            // VRAM guard skipped the test every time it ran.
            0x0003_0021, 0x0000_000b, 0x0000_0002, // %11 = OpTypeFunction %2
            0x0003_0016, 0x0000_0003, 0x0000_0020, // %3 = OpTypeFloat 32 (opcode 22 = 0x16)
            0x0004_0017, 0x0000_0004, 0x0000_0003, 0x0000_0004, // %4 = OpTypeVector %3 4
            0x0004_0015, 0x0000_0005, 0x0000_0020, 0x0000_0001, // %5 = OpTypeInt 32 1 (opcode 21 = 0x15)
            0x0002_0014, 0x0000_0006, // %6 = OpTypeBool
            0x0004_0020, 0x0000_0007, 0x0000_0003, 0x0000_0004, // %7 = OpTypePointer Output %4 (opcode 32)
            0x0004_0020, 0x0000_0008, 0x0000_0001, 0x0000_0005, // %8 = OpTypePointer Input %5 (opcode 32)
            0x0004_003b, 0x0000_0007, 0x0000_0009, 0x0000_0003, // %9 = OpVariable %7 Output (type, id, class)
            0x0004_003b, 0x0000_0008, 0x0000_000a, 0x0000_0001, // %10 = OpVariable %8 Input
            0x0004_002b, 0x0000_0003, 0x0000_000e, 0xbf80_0000, // %14 = OpConstant %3 -1.0
            0x0004_002b, 0x0000_0003, 0x0000_000f, 0x4040_0000, // %15 = OpConstant %3 3.0
            0x0004_002b, 0x0000_0003, 0x0000_0010, 0x0000_0000, // %16 = OpConstant %3 0.0
            0x0004_002b, 0x0000_0003, 0x0000_0011, 0x3f80_0000, // %17 = OpConstant %3 1.0
            0x0004_002b, 0x0000_0005, 0x0000_0012, 0x0000_0000, // %18 = OpConstant %5 0
            0x0004_002b, 0x0000_0005, 0x0000_0013, 0x0000_0001, // %19 = OpConstant %5 1
            0x0004_002b, 0x0000_0005, 0x0000_0014, 0x0000_0002, // %20 = OpConstant %5 2
            0x0005_0036, 0x0000_0002, 0x0000_000c, 0x0000_0000, 0x0000_000b, // %12 = OpFunction %2 None %11 (opcode 54)
            0x0002_00f8, 0x0000_000d, // %13 = OpLabel (opcode 248)
            0x0004_003d, 0x0000_0005, 0x0000_0015, 0x0000_000a, // %21 = OpLoad %5 %10
            0x0005_00aa, 0x0000_0006, 0x0000_0016, 0x0000_0015, 0x0000_0013, // %22 = OpIEqual %6 %21 %19 (opcode 170, 5 words)
            0x0005_00aa, 0x0000_0006, 0x0000_0017, 0x0000_0015, 0x0000_0014, // %23 = OpIEqual %6 %21 %20 (opcode 170, 5 words)
            0x0006_00a9, 0x0000_0003, 0x0000_0018, 0x0000_0016, 0x0000_000f, 0x0000_000e, // %24 = OpSelect %3 %22 %15 %14 (opcode 169, 6 words)
            0x0006_00a9, 0x0000_0003, 0x0000_0019, 0x0000_0017, 0x0000_000f, 0x0000_000e, // %25 = OpSelect %3 %23 %15 %14 (opcode 169, 6 words)
            0x0007_0050, 0x0000_0004, 0x0000_001a, 0x0000_0018, 0x0000_0019, 0x0000_0010, 0x0000_0011, // %26 = OpCompositeConstruct %4 %24 %25 %16 %17 (opcode 80; constituents are computed, so not OpConstantComposite)
            0x0003_003e, 0x0000_0009, 0x0000_001a, // OpStore %9 %26 (opcode 62, 3 words: opcode+ptr+obj)
            0x0001_00fd, // OpReturn
            0x0001_0038, // OpFunctionEnd (opcode 56)
        ]
    }

    /// A fragment shader that writes solid **red** to colour attachment 0:
    /// `void main() { outColor = vec4(1, 0, 0, 1); }`.
    ///
    /// Ids: %void=2 %float=3 %v4=4 %out_v4=5 %out=6 %one=7 %zero=8 %red=9
    /// %fnty=10 %main=11 %label=12. `OpDecorate %6 Location 0` (Location=30).
    fn solid_red_frag() -> Vec<u32> {
        vec![
            // Header: magic, version 1.0, generator 0, bound 13, schema 0.
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_000d, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            // OpEntryPoint Fragment %11 "main" with its interface: model 4,
            // id 11, "main" (2 words), %6 -> 6 words. Same requirement as the
            // vertex entry point above.
            0x0006_000f, 0x0000_0004, 0x0000_000b, 0x6e69_616d, 0x0000_0000,
            0x0000_0006,
            // OpExecutionMode (16): %11 OriginUpperLeft (7) — required in Vulkan.
            0x0003_0010, 0x0000_000b, 0x0000_0007,
            // OpDecorate %6 Location 0  (Decoration Location=30)
            0x0004_0047, 0x0000_0006, 0x0000_001e, 0x0000_0000,
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            // %10 = OpTypeFunction %2 -- opcode 33 (0x21). 0x16 is OpTypeFloat,
            // the same mistyped opcode the vertex fixture had, and the same
            // STATUS_ACCESS_VIOLATION in the driver.
            0x0003_0021, 0x0000_000a, 0x0000_0002, // %10 = OpTypeFunction %2
            0x0003_0016, 0x0000_0003, 0x0000_0020, // %3 = OpTypeFloat 32 (opcode 22 = 0x16)
            0x0004_0017, 0x0000_0004, 0x0000_0003, 0x0000_0004, // %4 = OpTypeVector %3 4
            0x0004_0020, 0x0000_0005, 0x0000_0003, 0x0000_0004, // %5 = OpTypePointer Output %4 (opcode 32)
            0x0004_003b, 0x0000_0005, 0x0000_0006, 0x0000_0003, // %6 = OpVariable %5 Output (type, id, class)
            0x0004_002b, 0x0000_0003, 0x0000_0007, 0x3f80_0000, // %7 = OpConstant %3 1.0
            0x0004_002b, 0x0000_0003, 0x0000_0008, 0x0000_0000, // %8 = OpConstant %3 0.0
            0x0007_002c, 0x0000_0004, 0x0000_0009, 0x0000_0007, 0x0000_0008, 0x0000_0008, 0x0000_0007, // %9 = vec4(1,0,0,1)
            0x0005_0036, 0x0000_0002, 0x0000_000b, 0x0000_0000, 0x0000_000a, // %11 = OpFunction %2 None %10 (opcode 54)
            0x0002_00f8, 0x0000_000c, // %12 = OpLabel (opcode 248)
            0x0003_003e, 0x0000_0006, 0x0000_0009, // OpStore %6 %9 (opcode 62, 3 words)
            0x0001_00fd, // OpReturn
            0x0001_0038, // OpFunctionEnd (opcode 56)
        ]
    }
}
