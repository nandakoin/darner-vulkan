//! SPIR-V emission: the Vulkan host's shaders.
//!
//! This is the second sink beside [`super::bitcode`], which writes DXIL for the
//! D3D12 host. The front half is shared — a console shader becomes
//! [`crate::ir::Program`], and [`super::lower`] lowers it to the host's
//! instruction set. Only the *encoding* differs, so the port is a new writer,
//! not a new translator.
//!
//! * [`structure`] — the pass that turns Darner's CFG into the nested regions
//!   SPIR-V requires. LLVM accepts a raw CFG; Vulkan does not. This is the one
//!   piece the DXIL sink has no equivalent of, and it is written and tested
//!   first because it is the part that could have been a wall.
//!
//! Not yet here: the module writer and the instruction mapping. See
//! `deepseek-2/reports/2026-12-10-2320-raw-cfg-vs-spirv-structured.md`.
//!
//! # Why the wave-size question does not arise
//!
//! The DXIL sink declares `WaveSize` for a program whose cross-lane semantics
//! need the console's wave width ([`super::mod`]'s notes). SPIR-V cannot: NVIDIA
//! exposes `minSubgroupSize == maxSubgroupSize == 32` and nothing else, so
//! `OpExecutionMode SubgroupSize` with 64 would fail pipeline creation. The
//! fallback ladder that already rewrites such programs for a 32-lane host
//! ([`super::mod`]'s `host_max_wave` path) is host-agnostic and is what the
//! Vulkan sink uses. That is a decision about *which programs are handed to
//! this sink*, not about this module.

pub(crate) mod structure;
pub(crate) mod writer;

/// A minimal SPIR-V compute module, for proving the writer's output on a real
/// device before the resource interface exists.
///
/// This is the SPIR-V a compute shader with no resources is: a `main` in the
/// GLCompute execution model that returns. It exercises the whole encoder —
/// header, capabilities, memory model, entry point, `OpExecutionMode`, the
/// function declaration and its one block — and nothing else, so if the driver
/// rejects it the fault is in the encoder and not in a resource binding.
///
/// The GPU test in `darner-gpu` (`vulkan::shader_tests`) loads this into a real
/// `VkShaderModule` and creates a compute pipeline from it, which is the check
/// `spirv-val` would make, run by the driver that will actually compile it.
///
/// `threads` is the workgroup size the shader declares. Returned as raw SPIR-V
/// words' bytes, ready for `vkCreateShaderModule`.
pub fn empty_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::Module;
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut m = Module::default();
    let void = m.void();
    let main_ty = m.func_ty(void, Vec::new());
    m.function("main", main_ty, None, true);
    let entry = m.new_block();
    m.terminate(entry, crate::emit::bitcode::Term::Ret);

    let program = Program {
        wave64: false,
        vgprs: 4,
        blocks: vec![Block {
            offset: 0,
            preds: Vec::new(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::End,
        }],
        inputs: Vec::new(),
    };
    let flow = structure::structure(&program);
    write(&m.view(), &flow, Stage::Compute { threads })
        .expect("an empty compute shader always writes")
}
