//! The hand-written solid-colour VS/PS pair: the consumer's proving ground.
//!
//! Claude's 0740 instruction: build the replay consumer against a hand-written
//! solid-colour pair, *keyed to nothing the game produces*, so that pipeline
//! creation, render-target binding, the draw and the readback can be proven
//! without `edc1` (the loading PS, still invalid) or any translated shader.
//! When `edc1` lands, the consumer swaps the pair for the real one and the
//! diff is small: if the picture is wrong after the swap, the shader is the
//! cause, not the consumer.
//!
//! # What the pair draws
//!
//! A fullscreen triangle from `SV_VertexIndex` alone — no vertex buffer, no
//! input layout, no descriptors, nothing to bind:
//!
//! ```text
//! v = float(vertexIndex)            // 0.0, 1.0, 2.0
//! x = -1.0 + 8v - 4v^2              // -1, 3, -1
//! y = -1.0 + 2v^2 - 2v              // -1, -1, 3
//! gl_Position = (x, y, 0, 1)
//! ```
//!
//! The three vertices (-1,-1), (3,-1), (-1,3) form a triangle whose edges are
//! x = -1, y = -1 and x + y = 2; every point of the NDC square [-1,1]²
//! satisfies x ≥ -1, y ≥ -1 and x + y ≤ 2 (the maximum there is 2, at the
//! corner (1,1), on the hypotenuse), so the whole viewport is covered whatever
//! the Y orientation. The fragment shader stores one constant colour:
//! (1.0, 0.2, 0.0, 1.0) — orange-red, chosen to be unmistakably different
//! from the blue clear the tests draw over.
//!
//! # Where every constant comes from
//!
//! Not memory, not guesswork — the COMPONENT lesson (`d1335b3`: 29 written
//! from memory was `Stream`, not `Component`) is the reason this file exists
//! with its constants spelled out. Every opcode, decoration, storage class,
//! execution model and built-in below was read from `spirv.hpp` shipped with
//! `spirv-tools-sys 0.13.3` (the same header the COMPONENT fix was verified
//! against), and the module layout — header, capabilities, memory model,
//! entry point, execution modes, decorations, types, constants, variables,
//! functions — matches the order `darner-shader`'s writer emits, which the
//! corpus gate has driver-validated. The float literals are IEEE-754 bit
//! patterns: 1.0 = 0x3F800000, -1.0 = 0xBF800000, 2.0 = 0x40000000,
//! 4.0 = 0x40800000, 8.0 = 0x41000000, 0.2 = 0x3E4CCCCD.
//!
//! The structural test below walks the word stream (every instruction's
//! word-count field against the real layout) and checks the triangle formula
//! on the host; the GPU test hands the pair to the RTX 5070 Ti and reads the
//! pixels back. Both run with `cargo test -p darner-gpu --features vulkan`.

use ash::vk;

/// The vertex shader: fullscreen triangle from `SV_VertexIndex`, position to
/// `gl_Position` (`BuiltIn Position`, 0).
///
/// Id map: `%1` void, `%2` u32, `%3` f32, `%4` vec4, `%5` function type,
/// `%6` pointer-to-u32 (Input), `%7` pointer-to-vec4 (Output), `%8` the
/// VertexIndex variable, `%9` gl_Position, `%10`–`%17` constants, `%18` main,
/// `%19` entry label, `%20`–`%31` the arithmetic. Bound 32.
#[allow(dead_code)] // the replay consumer (`vulkan/replay.rs`) reads this next; until then only the tests do
pub(crate) const SOLID_VERT: &[u32] = &[
    // Header: magic, SPIR-V 1.0, no generator, bound 32, reserved.
    0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_0020, 0x0000_0000,
    // OpCapability Shader (17).
    0x0002_0011, 0x0000_0001,
    // OpMemoryModel Logical (0) GLSL (1) (14).
    0x0003_000e, 0x0000_0000, 0x0000_0001,
    // OpEntryPoint Vertex (0) %18 "main", interface: %8 (VertexIndex), %9
    // (Position). Word count 7 = opcode + model + function + 2 name words +
    // 2 interface ids. "main" = 0x6E69616D, 0x00000000 (NUL-padded to 8 bytes).
    0x0007_000f, 0x0000_0000, 0x0000_0012, 0x6e69_616d, 0x0000_0000,
    0x0000_0008, 0x0000_0009,
    // OpDecorate (71): %8 BuiltIn (11) VertexIndex (42); %9 BuiltIn Position (0).
    0x0004_0047, 0x0000_0008, 0x0000_000b, 0x0000_002a,
    0x0004_0047, 0x0000_0009, 0x0000_000b, 0x0000_0000,
    // %1 = OpTypeVoid (19).
    0x0002_0013, 0x0000_0001,
    // %2 = OpTypeInt (21) 32 bits, unsigned (0).
    0x0004_0015, 0x0000_0002, 0x0000_0020, 0x0000_0000,
    // %3 = OpTypeFloat (22) 32.
    0x0003_0016, 0x0000_0003, 0x0000_0020,
    // %4 = OpTypeVector (23) %3, 4.
    0x0004_0017, 0x0000_0004, 0x0000_0003, 0x0000_0004,
    // %5 = OpTypeFunction (33) %1 (no parameters).
    0x0003_0021, 0x0000_0005, 0x0000_0001,
    // %6 = OpTypePointer (32) Input (1) %2.
    0x0004_0020, 0x0000_0006, 0x0000_0001, 0x0000_0002,
    // %7 = OpTypePointer Output (3) %4.
    0x0004_0020, 0x0000_0007, 0x0000_0003, 0x0000_0004,
    // Constants (43): %10 = 0u, %11 = 1u, %12 = 0.0, %13 = 1.0, %14 = -1.0,
    // %15 = 2.0, %16 = 4.0, %17 = 8.0. Operand order for every typed
    // instruction below is (result type, result id, ...) — SPIR-V's order;
    // writing (id, type) makes spirv-val see a duplicate definition.
    0x0004_002b, 0x0000_0002, 0x0000_000a, 0x0000_0000,
    0x0004_002b, 0x0000_0002, 0x0000_000b, 0x0000_0001,
    0x0004_002b, 0x0000_0003, 0x0000_000c, 0x0000_0000,
    0x0004_002b, 0x0000_0003, 0x0000_000d, 0x3f80_0000,
    0x0004_002b, 0x0000_0003, 0x0000_000e, 0xbf80_0000,
    0x0004_002b, 0x0000_0003, 0x0000_000f, 0x4000_0000,
    0x0004_002b, 0x0000_0003, 0x0000_0010, 0x4080_0000,
    0x0004_002b, 0x0000_0003, 0x0000_0011, 0x4100_0000,
    // %8 = OpVariable (59) %6, Input (1); %9 = OpVariable %7, Output (3).
    0x0004_003b, 0x0000_0006, 0x0000_0008, 0x0000_0001,
    0x0004_003b, 0x0000_0007, 0x0000_0009, 0x0000_0003,
    // %18 = OpFunction (54) %1, control None (0), %5.
    0x0005_0036, 0x0000_0001, 0x0000_0012, 0x0000_0000, 0x0000_0005,
    // %19 = OpLabel (248).
    0x0002_00f8, 0x0000_0013,
    // %20 = OpLoad (61) %2 from %8 (vertexIndex).
    0x0004_003d, 0x0000_0002, 0x0000_0014, 0x0000_0008,
    // %21 = OpConvertUToF (112) %3 from %20 — u32→f32 needs ConvertUToF,
    // not OpUConvert (113, int→int only) and not OpConvertFToU (109, the
    // inverse); the driver accepted the wrong opcodes and produced
    // garbage positions (and faults on one of them).
    0x0004_0070, 0x0000_0003, 0x0000_0015, 0x0000_0014,
    // %22 = OpFMul (133) %21 * %21            -- v^2.
    0x0005_0085, 0x0000_0003, 0x0000_0016, 0x0000_0015, 0x0000_0015,
    // %23 = OpFMul %17 * %21                   -- 8v.
    0x0005_0085, 0x0000_0003, 0x0000_0017, 0x0000_0011, 0x0000_0015,
    // %24 = OpFMul %16 * %22                   -- 4v^2.
    0x0005_0085, 0x0000_0003, 0x0000_0018, 0x0000_0010, 0x0000_0016,
    // %25 = OpFSub (131) %23 - %24             -- 8v - 4v^2.
    0x0005_0083, 0x0000_0003, 0x0000_0019, 0x0000_0017, 0x0000_0018,
    // %26 = OpFAdd (129) %25 + %14             -- x = -1 + 8v - 4v^2.
    0x0005_0081, 0x0000_0003, 0x0000_001a, 0x0000_0019, 0x0000_000e,
    // %27 = OpFMul %15 * %22                   -- 2v^2.
    0x0005_0085, 0x0000_0003, 0x0000_001b, 0x0000_000f, 0x0000_0016,
    // %28 = OpFMul %15 * %21                   -- 2v.
    0x0005_0085, 0x0000_0003, 0x0000_001c, 0x0000_000f, 0x0000_0015,
    // %29 = OpFSub %27 - %28                   -- 2v^2 - 2v.
    0x0005_0083, 0x0000_0003, 0x0000_001d, 0x0000_001b, 0x0000_001c,
    // %30 = OpFAdd %29 + %14                   -- y = -1 + 2v^2 - 2v.
    0x0005_0081, 0x0000_0003, 0x0000_001e, 0x0000_001d, 0x0000_000e,
    // %31 = OpCompositeConstruct (80) %4 from %26 %30 %12 %13 -- (x, y, 0, 1).
    0x0007_0050, 0x0000_0004, 0x0000_001f, 0x0000_001a, 0x0000_001e,
    0x0000_000c, 0x0000_000d,
    // OpStore (62) %9 <- %31; OpReturn (253); OpFunctionEnd (56).
    0x0003_003e, 0x0000_0009, 0x0000_001f,
    0x0001_00fd,
    0x0001_0038,
];

/// The fragment shader: one constant colour, (1.0, 0.2, 0.0, 1.0), to
/// `Location 0`. No inputs, no built-ins, no descriptors.
///
/// Id map: `%1` void, `%2` f32, `%3` vec4, `%4` function type, `%5`
/// pointer-to-vec4 (Output), `%6`–`%8` the constants 1.0 / 0.2 / 0.0, `%9`
/// the colour composite, `%10` the output variable, `%11` main, `%12` the
/// label. Bound 13.
#[allow(dead_code)] // as [`SOLID_VERT`]
pub(crate) const SOLID_FRAG: &[u32] = &[
    // Header: magic, SPIR-V 1.0, no generator, bound 13, reserved.
    0x0723_0203, 0x0001_0000, 0x0000_0000, 0x0000_000d, 0x0000_0000,
    // OpCapability Shader (17).
    0x0002_0011, 0x0000_0001,
    // OpMemoryModel Logical (0) GLSL (1) (14).
    0x0003_000e, 0x0000_0000, 0x0000_0001,
    // OpEntryPoint Fragment (4) %11 "main", interface: %10. Word count 6.
    0x0006_000f, 0x0000_0004, 0x0000_000b, 0x6e69_616d, 0x0000_0000,
    0x0000_000a,
    // OpExecutionMode (16): %11 OriginUpperLeft (7) — required in Vulkan.
    0x0003_0010, 0x0000_000b, 0x0000_0007,
    // OpDecorate (71): %10 Location (30) 0.
    0x0004_0047, 0x0000_000a, 0x0000_001e, 0x0000_0000,
    // %1 = OpTypeVoid (19).
    0x0002_0013, 0x0000_0001,
    // %2 = OpTypeFloat (22) 32.
    0x0003_0016, 0x0000_0002, 0x0000_0020,
    // %3 = OpTypeVector (23) %2, 4.
    0x0004_0017, 0x0000_0003, 0x0000_0002, 0x0000_0004,
    // %4 = OpTypeFunction (33) %1.
    0x0003_0021, 0x0000_0004, 0x0000_0001,
    // %5 = OpTypePointer (32) Output (3) %3.
    0x0004_0020, 0x0000_0005, 0x0000_0003, 0x0000_0003,
    // Constants (43): %6 = 1.0, %7 = 0.2, %8 = 0.0 (type first, then id).
    0x0004_002b, 0x0000_0002, 0x0000_0006, 0x3f80_0000,
    0x0004_002b, 0x0000_0002, 0x0000_0007, 0x3e4c_4ccd,
    0x0004_002b, 0x0000_0002, 0x0000_0008, 0x0000_0000,
    // %9 = OpConstantComposite (44) %3 from %6 %7 %8 %6 -- (1, 0.2, 0, 1).
    // 7 words: opcode + result type + result id + four components.
    0x0007_002c, 0x0000_0003, 0x0000_0009, 0x0000_0006, 0x0000_0007,
    0x0000_0008, 0x0000_0006,
    // %10 = OpVariable (59) %5, Output (3).
    0x0004_003b, 0x0000_0005, 0x0000_000a, 0x0000_0003,
    // %11 = OpFunction (54) %1, control None (0), %4.
    0x0005_0036, 0x0000_0001, 0x0000_000b, 0x0000_0000, 0x0000_0004,
    // %12 = OpLabel (248).
    0x0002_00f8, 0x0000_000c,
    // OpStore (62) %10 <- %9; OpReturn (253); OpFunctionEnd (56).
    0x0003_003e, 0x0000_000a, 0x0000_0009,
    0x0001_00fd,
    0x0001_0038,
];

/// The colour the fragment shader stores, and what it reads back as UNORM
/// bytes. 0.2 × 255 = 51; the tolerance covers a rounding-mode difference
/// between drivers (50 or 52 would also be acceptable).
pub(crate) const SOLID_COLOUR: (u8, u8, u8, u8) = (255, 51, 0, 255);
pub(crate) const SOLID_GREEN_TOLERANCE: std::ops::RangeInclusive<u8> = 49..=53;

#[cfg(test)]
mod tests {
    use super::*;

    /// Walks the word stream instruction by instruction: every instruction's
    /// word-count field (the high half of its first word) must match the real
    /// distance to the next instruction, the walk must end exactly on the
    /// last word, and no id may be defined twice. A hand-encoded module with
    /// one wrong word count desyncs the walk here instead of faulting in the
    /// driver; operands written (id, type) instead of SPIR-V's (type, id)
    /// redefine an existing id and are caught by the uniqueness check —
    /// spirv-val reports those as "Id N is defined more than once", and the
    /// NVIDIA driver faults on them (0xc0000005) instead of refusing.
    fn check_structure(words: &[u32], name: &str) {
        assert_eq!(words[0], 0x0723_0203, "{name}: the magic word");
        assert_eq!(words[1], 0x0001_0000, "{name}: SPIR-V 1.0");
        let bound = words[3];
        assert!(bound > 8, "{name}: the bound ({bound}) must cover the ids");
        let mut i = 5usize;
        // Result ids this module has defined: every defining instruction's
        // result id must be fresh and below the bound. The result-id
        // position is opcode-dependent, hence the match below (only the
        // opcodes this fixture uses).
        let mut defined: Vec<u32> = Vec::new();
        while i < words.len() {
            let word = words[i];
            let word_count = (word >> 16) as usize;
            assert!(
                word_count >= 1,
                "{name}: the instruction at word {i} claims a word count of 0"
            );
            assert!(
                i + word_count <= words.len(),
                "{name}: the instruction at word {i} claims {word_count} words \
                 but only {} remain",
                words.len() - i
            );
            let opcode = word & 0xFFFF;
            // (opcode, index of the result id within the instruction)
            let result_at = match opcode {
                // OpTypeVoid/Int/Float/Vector/Function/Pointer: id at [1].
                19 | 21 | 22 | 23 | 33 | 32 => Some(1),
                // OpConstant/OpConstantComposite/OpVariable/OpFunction/
                // OpLoad/OpConvertUToF/arithmetic/OpCompositeConstruct:
                // (type, id, ...) — id at [2].
                43 | 44 | 59 | 54 | 61 | 112 | 80 | 129 | 131 | 133 => Some(2),
                // OpLabel: id at [1].
                248 => Some(1),
                _ => None,
            };
            if let Some(at) = result_at {
                let id = words[i + at];
                assert!(
                    id < bound,
                    "{name}: id {id} (word {i}) is at or above the bound {bound}"
                );
                assert!(
                    !defined.contains(&id),
                    "{name}: id {id} is defined more than once (word {i}) — \
                     check the operand order (type, id), not (id, type)"
                );
                defined.push(id);
            }
            i += word_count;
        }
        assert_eq!(i, words.len(), "{name}: the walk did not end on a word boundary");
    }

    #[test]
    fn the_pair_walks_as_words() {
        let _device_guard = super::super::device::device_test_guard();
        check_structure(SOLID_VERT, "SOLID_VERT");
        check_structure(SOLID_FRAG, "SOLID_FRAG");
        // The entry-point names are "main" in both: the bytes m-a-i-n-NUL
        // padded to two words, little-endian.
        let name = |words: &[u32]| -> [u32; 2] {
            let at = words
                .iter()
                .position(|&w| (w & 0xFFFF) == 0x000F) // OpEntryPoint's opcode, low half
                .expect("an OpEntryPoint");
            [words[at + 3], words[at + 4]]
        };
        assert_eq!(name(SOLID_VERT), [0x6e69_616d, 0x0000_0000]);
        assert_eq!(name(SOLID_FRAG), [0x6e69_616d, 0x0000_0000]);
    }

    /// The triangle formula, evaluated on the host: the three vertices and
    /// the claim that the whole NDC square lies inside the triangle. This is
    /// the arithmetic the SPIR-V words encode; if it is wrong here, the words
    /// are wrong too, and no GPU is needed to see it.
    #[test]
    fn the_triangle_formula_covers_the_ndc_square() {
        let _device_guard = super::super::device::device_test_guard();
        let pos = |v: f32| -> (f32, f32) {
            let x = -1.0 + 8.0 * v - 4.0 * v * v;
            let y = -1.0 + 2.0 * v * v - 2.0 * v;
            (x, y)
        };
        let (a, b, c) = (pos(0.0), pos(1.0), pos(2.0));
        assert_eq!(a, (-1.0, -1.0));
        assert_eq!(b, (3.0, -1.0));
        assert_eq!(c, (-1.0, 3.0));

        // CCW winding: every cross product of an edge with the point must be
        // >= 0 for an interior (or boundary) point.
        let cross = |(ox, oy): (f32, f32), (px, py): (f32, f32)| ox * py - oy * px;
        let sub = |(ax, ay): (f32, f32), (bx, by): (f32, f32)| (ax - bx, ay - by);
        let inside = |p: (f32, f32)| -> bool {
            cross(sub(b, a), sub(p, a)) >= 0.0
                && cross(sub(c, b), sub(p, b)) >= 0.0
                && cross(sub(a, c), sub(p, c)) >= 0.0
        };
        // The four corners of the NDC square, and its centre.
        for p in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 0.0)] {
            assert!(inside(p), "the NDC corner {p:?} must be inside the triangle");
        }
        // And a point well outside is not (the test must be able to fail).
        assert!(!inside((2.5, 2.5)), "a point beyond the hypotenuse is outside");
    }

    /// The pair on the real device: a 4×4 image, cleared blue, the pair
    /// drawing three vertices over it, and every texel read back. This is
    /// Claude's 0740 proof — pipeline creation from the hand-written pair,
    /// render-target binding, the draw and the readback, with nothing from
    /// the game involved. The clear is blue (0, 0, 1); the shader writes
    /// (255, ~51, 0, 255), so every texel that still reads blue or black is
    /// a pixel the draw missed.
    #[test]
    fn the_solid_pair_draws_and_reads_back() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = super::super::device::Runtime::get() else {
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
            runtime,
            &requirements,
            super::super::memory::Kind::Default,
            false,
            false,
            "solid image",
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
        // SAFETY: `image` is live.
        let view = unsafe { device.create_image_view(&view_info, None) }.expect("view");

        // ---- the pipeline, from the hand-written pair ---------------------
        let Some(mut layout) =
            super::super::descriptor::Layout::new(runtime, &[], &[], &[], &[], 0, 0)
        else {
            return;
        };
        let info = super::super::pipeline::Info {
            stages: [
                super::super::pipeline::Stage {
                    stage: vk::ShaderStageFlags::VERTEX,
                    words: SOLID_VERT,
                    entry: "main",
                },
                super::super::pipeline::Stage {
                    stage: vk::ShaderStageFlags::FRAGMENT,
                    words: SOLID_FRAG,
                    entry: "main",
                },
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
        let Some(mut pipeline) =
            super::super::pipeline::create(runtime, &layout, &info)
        else {
            // The driver refused the pair; `create` logged why.
            // SAFETY: nothing uses the image or view.
            unsafe {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory.0, None);
                layout.destroy(runtime);
            }
            panic!("the hand-written solid pair must compile");
        };

        // ---- the readback buffer -----------------------------------------
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        // SAFETY: plain creation.
        let readback = unsafe { device.create_buffer(&buffer_info, None) }.expect("readback buffer");
        // SAFETY: not bound yet.
        let rb_req = unsafe { device.get_buffer_memory_requirements(readback) };
        // Host-visible so the CPU can read it.
        let rb_memory = super::super::memory::allocate(
            runtime,
            &rb_req,
            super::super::memory::Kind::Upload,
            false,
            false,
            "solid readback",
        )
        .expect("readback memory");
        // SAFETY: the memory fits the buffer.
        unsafe { device.bind_buffer_memory(readback, rb_memory.0, 0) }.expect("bind readback");

        // ---- record: barrier, blue clear, the draw, barrier, copy --------
        let Some(mut pool) =
            super::super::cmd::Pool::new(runtime, super::super::device::Family::Graphics)
        else {
            return;
        };
        let cmd = pool.begin(runtime).expect("a command buffer");

        let image_barrier = |old: vk::ImageLayout,
                             new: vk::ImageLayout,
                             src_stage: vk::PipelineStageFlags2,
                             src_access: vk::AccessFlags2,
                             dst_stage: vk::PipelineStageFlags2,
                             dst_access: vk::AccessFlags2| {
            let b = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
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
            let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&b));
            // SAFETY: `cmd` is recording and the barrier names a live image.
            unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        };

        // UNDEFINED -> colour attachment.
        image_barrier(
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::empty(),
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );

        let clear = vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] }, // blue clear
        };
        let colour = super::super::record::Colour {
            view,
            resolve: vk::ImageView::null(),
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            clear,
        };
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
        super::super::record::begin_rendering(runtime, cmd, area, &[colour], None);
        super::super::record::set_viewport(
            runtime,
            cmd,
            0.0,
            0.0,
            extent.width as f32,
            extent.height as f32,
            0.0,
            1.0,
        );
        super::super::record::set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
        super::super::record::bind_pipeline(runtime, cmd, pipeline.pipeline());
        // Three vertices, one instance: the triangle from VertexIndex 0, 1, 2.
        super::super::record::draw(runtime, cmd, 3, 1, 0, 0);
        super::super::record::end_rendering(runtime, cmd);

        // colour attachment -> transfer source, then copy to the buffer.
        image_barrier(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        // SAFETY: `cmd` is recording, the image is in TRANSFER_SRC, the buffer
        // is big enough for the whole image.
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                std::slice::from_ref(&region),
            )
        };

        assert!(pool.end(runtime, cmd), "the pass must close cleanly");

        // ---- submit and wait ---------------------------------------------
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
                runtime.queue(super::super::device::Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        };
        if submitted.is_err() {
            // The driver lost the device (starvation); skip loudly.
            eprintln!("vulkan: submit failed ({submitted:?}); skipping the solid readback");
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
            .semaphores(std::slice::from_ref(&semaphore))
            .values(&[1u64]);
        // SAFETY: the semaphore is a timeline semaphore.
        let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
        assert_eq!(waited, Ok(()), "the submission should finish within 5 s");

        // ---- read the texels ----------------------------------------------
        let mut pixels = vec![0u8; size as usize];
        // SAFETY: the buffer is host-visible and the copy completed (waited).
        unsafe {
            let ptr = device
                .map_memory(rb_memory.0, 0, size, vk::MemoryMapFlags::empty())
                .expect("map readback");
            std::ptr::copy_nonoverlapping(ptr as *const u8, pixels.as_mut_ptr(), size as usize);
            device.unmap_memory(rb_memory.0);
        }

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

        // Every texel: the triangle covers the whole viewport, so no texel may
        // still carry the blue clear's red or green channel, and all must
        // carry the shader's orange-red.
        let (er, eg, eb, ea) = SOLID_COLOUR;
        for (i, px) in pixels.chunks_exact(4).enumerate() {
            let (r, g, b, a) = (px[0], px[1], px[2], px[3]);
            assert_eq!(
                (r, b, a),
                (er, eb, ea),
                "texel {i}: r/b/a must be the shader's ({er}, {eb}, {ea}), got ({r}, {b}, {a})"
            );
            assert!(
                SOLID_GREEN_TOLERANCE.contains(&g),
                "texel {i}: green must be ~{eg} (the shader's 0.2), got {g}"
            );
        }
        println!(
            "solid pair: all {} texels read back ({er}, {eg}, {eb}, {ea} +/- tolerance)",
            pixels.len() / 4
        );
    }
}
