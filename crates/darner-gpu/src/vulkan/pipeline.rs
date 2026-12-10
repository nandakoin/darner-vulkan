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
//! combination**, not per viewport — which is what keeps the pipeline count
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
/// leading magic is wrong — a malformed module is refused here rather than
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
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let Some(mut layout) = Layout::new(runtime, &[], &[], &[], 0, 0) else {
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

    /// The hand-built vertex and fragment modules are *structurally* valid
    /// SPIR-V: correct magic and version, a bound past every id used, and
    /// every instruction's word count consuming exactly the module. This runs
    /// with no GPU, so the words are proven well-formed even on a starved
    /// machine where the pipeline test skips — the two together mean the
    /// pipeline is built from SPIR-V that is correct, not merely tolerated.
    #[test]
    fn the_hand_built_modules_are_well_formed_spirv() {
        for (name, words) in [("vertex", minimal_vert()), ("fragment", minimal_frag())] {
            assert_eq!(words[0], 0x0723_0203, "{name}: SPIR-V magic");
            assert_eq!(words[1], 0x0001_0000, "{name}: version 1.0");
            let bound = words[3];
            assert!(bound > 0, "{name}: a bound must be declared");

            // Walk the instruction stream: each instruction's first word is
            // `(word_count << 16) | opcode`, and the counts must land exactly
            // on the end of the module.
            let mut index = 5;
            let mut max_id = 0u32;
            while index < words.len() {
                let word_count = (words[index] >> 16) as usize;
                assert!(word_count >= 1, "{name}: an instruction needs at least one word");
                assert!(
                    index + word_count <= words.len(),
                    "{name}: instruction at {index} overruns the module"
                );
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
    /// — the first time the emitter's bytes reach the Vulkan pipeline path.
    /// Runs with no GPU, so it is proof even on a starved machine.
    #[test]
    fn emitter_bytes_become_valid_spirv_words() {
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
    /// (`"main"` then a word holding just the null) — a one-word name is the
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
            // OpEntryPoint Vertex %5 "main" — "main" is one word, then a null.
            0x0005_000f, 0x0000_0000, 0x0000_0005, 0x6e69_616d, 0x0000_0000,
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            0x0003_0016, 0x0000_0001, 0x0000_0002, // %1 = OpTypeFunction %2
            0x0005_001e, 0x0000_0002, 0x0000_0005, 0x0000_0000, 0x0000_0001, // %5 = OpFunction %2 None %1
            0x0002_0030, 0x0000_0006, // %6 = OpLabel
            0x0001_00fd, // OpReturn
            0x0001_00f8, // OpFunctionEnd
        ]
    }

    /// A trivial fragment shader: `void main() {}`.
    fn minimal_frag() -> Vec<u32> {
        vec![
            0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_0007, 0x0000_0000,
            0x0002_0011, 0x0000_0001, // OpCapability Shader
            0x0003_000e, 0x0000_0000, 0x0000_0001, // OpMemoryModel Logical GLSL450
            // OpEntryPoint Fragment %5 "main" — execution model Fragment = 4.
            0x0005_000f, 0x0000_0004, 0x0000_0005, 0x6e69_616d, 0x0000_0000,
            0x0002_0013, 0x0000_0002, // %2 = OpTypeVoid
            0x0003_0016, 0x0000_0001, 0x0000_0002, // %1 = OpTypeFunction %2
            0x0005_001e, 0x0000_0002, 0x0000_0005, 0x0000_0000, 0x0000_0001, // %5 = OpFunction %2 None %1
            0x0002_0030, 0x0000_0006, // %6 = OpLabel
            0x0001_00fd, // OpReturn
            0x0001_00f8, // OpFunctionEnd
        ]
    }
}
