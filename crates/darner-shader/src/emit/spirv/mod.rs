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

pub(crate) mod bindings;
pub(crate) mod intrinsics;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an empty compute shader always writes")
}

/// Translates a **real** lowered shader to SPIR-V: the module the DXIL sink was
/// given (`lower::Lowered::module`), structured by the same program's CFG.
///
/// This is the `vulkan` sink's entry. It is best-effort by design: a module the
/// writer cannot yet express (an intrinsic with no arm, a CFG the structurer
/// refuses) returns `Err`, and the caller leaves `HostShader::spirv` empty
/// rather than failing the shader — the D3D12 path must never depend on this.
///
/// `program` is the IR program the module was lowered from (the same one the
/// lowering structured); `stage` says how the entry point runs.
///
/// # Panic safety
///
/// The writer's helpers have a few internal `expect`/`unwrap`s (a block's
/// terminator, the structurer's work stack). On a real game program an
/// invariant break there must not unwind through the shared `emit()` and take
/// the DXIL path down with it — D3D12 is the path holding the game today. So the
/// whole translation runs under [`std::panic::catch_unwind`], and a panic
/// becomes [`writer::Unwritable::Internal`]: the caller leaves the SPIR-V empty
/// and the shader still gets its DXIL.
pub(crate) fn translate_module(
    module: &crate::emit::bitcode::Module,
    program: &crate::ir::Program,
    stage: writer::Stage,
    inputs: &[crate::emit::container::SigElement],
    outputs: &[crate::emit::container::SigElement],
    static_samplers: u32,
) -> Result<Vec<u8>, writer::Unwritable> {
    let run = std::panic::AssertUnwindSafe(|| {
        let flow = structure::structure(program);
        writer::write(&module.view(), &flow, stage, inputs, outputs, static_samplers)
    });
    match std::panic::catch_unwind(run) {
        Ok(result) => result,
        Err(_) => Err(writer::Unwritable::Internal("the SPIR-V writer panicked")),
    }
}

/// One statically-used vertex-input scalar: an `Input` variable carrying a
/// `Location` decoration, reached by a `loadInput` (the writer declares a
/// variable only for a (element, rowindex, col) a load names — there are no
/// dead `Location` inputs in our modules, so this list *is* the used set;
/// see `vertex_input_count`'s note). One entry per scalar variable:
/// components of one recorded D3D12 element appear as one entry each at the
/// same location with increasing `component` (0 when the `Component`
/// decoration is absent).
///
/// The host's zero-fill follow-up (synthetic attributes for used locations
/// the recorded layout lacks, over a dummy binding) needs exactly this: the
/// used location set plus each scalar's kind, not a raw count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct VertexInput {
    pub location: u32,
    pub component: u32,
    pub kind: ScalarKind,
}

/// The scalar type of an I/O variable's pointee, read off the emitted
/// words: `OpTypeFloat` width, `OpTypeInt` (width, signedness), or
/// `OpTypeBool`. The factory maps it to a `VkFormat` for the synthetic
/// zero-fill attributes. (Our writer currently emits only f32, i32-as-
/// unsigned, and bool pointees for I/O variables — `io_scalar_ty` — but the
/// scan reports whatever the words say, so a future f16/int16 input flows
/// through without a meta change.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScalarKind {
    Float(u32),
    Int(u32, bool),
    Bool,
    #[default]
    Unknown,
}

/// What the host's pipeline factory needs to know about a module that the
/// DXIL-side lists on [`super::HostShader`] do not carry: the typed texture
/// UAV slots (for `root_uav_images`), how many vertex inputs the VS declares
/// and how many colour outputs the PS declares (for the recorded-layout
/// count checks). Derived from the emitted SPIR-V words themselves — the
/// module the factory must match — so it is consistent by construction and
/// survives the shader cache unchanged (words are what the cache stores).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShaderMeta {
    /// `u<i>` slots whose resource is a texture: set-1 `STORAGE_IMAGE`
    /// variables at bindings `3072+i` (`ROOT_UAV_IMAGE_BASE`, `bindings.rs`).
    pub texture_uav_slots: Vec<u32>,
    /// `Input` variables carrying a `Location` decoration (built-in inputs
    /// such as `VertexIndex` carry `BuiltIn` instead and are not counted).
    ///
    /// Semantics (DS1 `MSG-1905` ask): this is the **statically-used** set,
    /// not "everything decorated incl. dead". The writer declares an input
    /// variable only for an (element, rowidx, col) triple a `loadInput`
    /// actually names (`writer.rs` I/O pre-scan), so there are no dead
    /// location inputs to inflate the count. The purple VS (`d166…`) counts
    /// 12 against a 3-element recorded layout because the 12 are scalar
    /// components the guest reads (`loadInput` names 12 (row, col) triples);
    /// the recorded elements cover several of them at once. For the set of
    /// used locations + kinds, use [`ShaderMeta::vertex_inputs`].
    pub vertex_input_count: u32,
    /// The used vertex-input scalars (location, component, kind), sorted.
    /// Empty for non-VS stages and for VS stages with only built-in inputs.
    pub vertex_inputs: Vec<VertexInput>,
    /// `Output` variables carrying a `Location` decoration. `FragDepth`
    /// carries `BuiltIn` and is not counted.
    pub colour_outputs: u32,
}

/// The [`ShaderMeta`] of a translated shader, read off its SPIR-V words.
/// Empty words (a refused or never-translated shader) give all-zero meta.
pub fn shader_meta(spirv: &[u8]) -> ShaderMeta {
    // SPIR-V numbers (spirv.hpp), mirrored from writer.rs `op`/`dec`.
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_POINTER: u32 = 23;
    const DEC_LOCATION: u32 = 30;
    const DEC_COMPONENT: u32 = 29;
    const DEC_BINDING: u32 = 33;
    const DEC_DESCRIPTOR_SET: u32 = 34;
    const SC_UNIFORM_CONSTANT: u32 = 0;
    const SC_INPUT: u32 = 1;
    const SC_OUTPUT: u32 = 3;
    const SET_ROOTS: u32 = 1;
    const ROOT_UAV_IMAGE_BASE: u32 = 3072;
    let mut meta = ShaderMeta::default();
    if spirv.len() < 20 || spirv.len() % 4 != 0 {
        return meta;
    }
    let words: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // Variable id -> storage class; decorated id -> (location, binding, set).
    let mut class_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut location_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut component_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut binding_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut set_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    // Type id -> pointee scalar kind (for pointer types: the pointee kind;
    // for a var's result type that is the pointee). Walking both directions
    // so section order (types before decorations before variables) is free.
    let mut pointee_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut kind_of: std::collections::HashMap<u32, ScalarKind> =
        std::collections::HashMap::new();
    // Variable id -> its result type id (the OpTypePointer).
    let mut var_ty_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut i = 5usize; // skip the header
    while i < words.len() {
        let word0 = words[i];
        let opcode = word0 & 0xffff;
        let count = (word0 >> 16) as usize;
        if count == 0 {
            break;
        }
        let ops = &words[i + 1..(i + count).min(words.len())];
        match opcode {
            OP_VARIABLE if ops.len() >= 3 => {
                // [result type, result id, storage class, ...]
                var_ty_of.insert(ops[1], ops[0]);
                class_of.insert(ops[1], ops[2]);
            }
            OP_DECORATE if ops.len() >= 3 => match ops[1] {
                DEC_LOCATION => {
                    location_of.insert(ops[0], ops[2]);
                }
                DEC_COMPONENT => {
                    component_of.insert(ops[0], ops[2]);
                }
                DEC_BINDING => {
                    binding_of.insert(ops[0], ops[2]);
                }
                DEC_DESCRIPTOR_SET => {
                    set_of.insert(ops[0], ops[2]);
                }
                _ => {}
            },
            OP_TYPE_POINTER if ops.len() >= 3 => {
                // [result id, storage class, pointee type id, ...]
                pointee_of.insert(ops[0], ops[2]);
            }
            OP_TYPE_FLOAT if ops.len() >= 2 => {
                kind_of.insert(ops[0], ScalarKind::Float(ops[1]));
            }
            OP_TYPE_INT if ops.len() >= 3 => {
                kind_of.insert(ops[0], ScalarKind::Int(ops[1], ops[2] != 0));
            }
            OP_TYPE_BOOL if ops.len() >= 1 => {
                kind_of.insert(ops[0], ScalarKind::Bool);
            }
            _ => {}
        }
        i += count;
    }
    for (id, class) in &class_of {
        match *class {
            SC_INPUT if location_of.contains_key(id) => {
                meta.vertex_input_count += 1;
                let kind = var_ty_of
                    .get(id)
                    .and_then(|ptr| pointee_of.get(ptr))
                    .and_then(|pointee| kind_of.get(pointee))
                    .copied()
                    .unwrap_or_default();
                meta.vertex_inputs.push(VertexInput {
                    location: *location_of.get(id).unwrap_or(&0),
                    component: component_of.get(id).copied().unwrap_or(0),
                    kind,
                });
            }
            SC_OUTPUT if location_of.contains_key(id) => meta.colour_outputs += 1,
            SC_UNIFORM_CONSTANT => {
                if set_of.get(id) == Some(&SET_ROOTS) {
                    if let Some(&b) = binding_of.get(id) {
                        if (ROOT_UAV_IMAGE_BASE..ROOT_UAV_IMAGE_BASE + 1024).contains(&b) {
                            meta.texture_uav_slots.push(b - ROOT_UAV_IMAGE_BASE);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    meta.texture_uav_slots.sort_unstable();
    meta.texture_uav_slots.dedup();
    meta.vertex_inputs.sort_unstable();
    meta
}

/// Builds a **multi-block** module and the matching `ir::Program`, then runs
/// `translate_module` on them — the one shape the fixtures never exercised: a
/// real branch, a join, and a phi, the structurer's actual work.
///
/// A diamond: entry branches on `threadIdx.x < 1` to two arms, each storing a
/// different constant to `u0[0]`, both joining at a block that returns. This is
/// the "real lowered CFG" `MSG-...-1550` names as the untested residue, minus
/// the lowering itself (which needs a container). The module is built through
/// the same `shader::Shader` front end a real shader uses.
#[cfg(test)]
pub(crate) fn diamond_control_flow_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::Stage;
    use crate::ir::{Block, Exit, Phi, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let entry = s.entry;
    // Allocate the blocks and constants first (each borrows the module mutably).
    let a = s.m.new_block();
    let b = s.m.new_block();
    let join = s.m.new_block();
    let zero_c = s.m.i32(0);
    let one = s.m.i32(1);
    // entry: cond = threadIdx.x < 1; cond-branch to arm A or arm B.
    let lane = s.op(entry, "threadIdInGroup.i32", Attr::ReadNone, s.t.i32, 95, &[zero_c]);
    let cond = s.m.cmp(entry, crate::emit::bitcode::pred::SLT, lane, one);
    s.m.terminate(entry, Term::CondBr(cond, a, b));
    // Both arms store a constant to u0[0] and branch to the join.
    let uav = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    let va = s.m.i32(10);
    let vb = s.m.i32(20);
    for (blk, val) in [(a, va), (b, vb)] {
        s.op(
            blk,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, zero, undef, val, val, val, val, all, align],
        );
        s.m.terminate(blk, Term::Br(join));
    }
    s.m.terminate(join, Term::Ret);

    // The matching IR program: same diamond, predecessors linked from the exits.
    let mk = |exit: Exit| Block {
        offset: 0,
        preds: Vec::new(),
        phis: Vec::<Phi>::new(),
        insts: Vec::new(),
        exit,
    };
    let mut blocks = vec![
        mk(Exit::Branch { taken: 1, not_taken: 2 }),
        mk(Exit::Jump(3)),
        mk(Exit::Jump(3)),
        mk(Exit::End),
    ];
    for i in 0..blocks.len() {
        let succs = blocks[i].exit.successors();
        for succ in succs {
            blocks[succ].preds.push(i);
        }
    }
    let program = Program {
        wave64: false,
        vgprs: 4,
        blocks,
        inputs: Vec::new(),
    };

    let m: Module = s.m;
    translate_module(&m, &program, Stage::Compute { threads }, &[], &[], 0)
        .expect("a diamond control-flow compute shader always translates")
}


/// A compute module that only *declares* a root UAV (`u0 space1`) and returns.
///
/// This bisects the resource interface: if the pipeline compiler accepts it, the
/// interface types and decorations are valid and the fault is in the body (the
/// access chain or the store); if it crashes, the interface itself is wrong.
pub fn uav_declare_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let _h = s.root_uav_handle(0);
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a UAV-declaring compute shader always writes")
}

/// A compute module that writes a root UAV (`u0 space1`) through the real
/// emitter, for proving the resource interface on a real device.
///
/// The shader is the smallest one that touches a buffer: `u0[0] = 0x2A`. It is
/// built with `shader::Shader` — the same front end a real shader uses — so the
/// `createHandleFromBinding` handle, the `annotateHandle`, and the
/// `rawBufferStore` are exactly what the title's shaders emit, not a
/// hand-written imitation. What this proves is the whole path: the handle
/// decodes to a root UAV, the writer declares a `StorageBuffer` variable at set
/// 1 binding `ROOT_UAV_BASE`, and the store becomes an access chain and an
/// `OpStore`.
pub fn uav_write_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let h = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let value = s.m.i32(0x2A);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[h, zero, undef, value, value, value, value, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a UAV-writing compute shader always writes")
}

/// A compute module that reads a dword from the user-data push-constant block
/// and writes it to a root UAV: `u0[0] = userData[0]`.
///
/// This proves the push-constant path the same way [`uav_write_compute`] proves
/// the storage path: the user-data handle decodes to a `PushConstant` block, the
/// `cbufferLoadLegacy.i32` reads row 0 (four dwords) as an `OpLoad` through an
/// access chain, and the value is stored through the UAV. The host supplies the
/// push-constant bytes; the shader copies them into memory that can be read
/// back.
pub fn user_data_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let ud = s.user_data_handle();
    let uav = s.root_uav_handle(0);
    let row = s.m.i32(0);
    // The 16-byte row as a 4-element struct; element 0 is the first dword.
    let r = s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[ud, row],
    );
    let d0 = s.m.extract(b, r, 0);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef, d0, d0, d0, d0, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a user-data-reading compute shader always writes")
}

/// A compute module that widens a known half to f32 with `legacyF16ToF32` and
/// writes the resulting **bits** to `u0[0]`.
///
/// The half is the constant `0x3C00` (f16 `1.0`). Widened exactly it is the f32
/// `1.0`, bits `0x3F800000`. A host that reads `u0[0]` back and sees
/// `0x3F800000` has proof the bit-manipulation widening is right for a normal
/// value, with no `Float16` capability and no `shaderFloat16` device feature.
/// The f32 is bitcast to i32 only because `rawBufferStore.i32` stores dwords.
pub fn f16_to_f32_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let uav = s.root_uav_handle(0);
    let half = s.m.i32(0x3C00);
    let f = s.op(
        b,
        "legacyF16ToF32",
        Attr::ReadNone,
        s.t.f32,
        131,
        &[half],
    );
    let bits = s.m.cast(b, crate::emit::bitcode::Cast::Bitcast, f, s.t.i32);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an f16-widening compute shader always writes")
}

/// A compute module that exercises the **cast** opcodes the module's types can
/// express — `UiToFp`, `FpToUi`, `Bitcast`, and a zero-extending `UConvert`
/// (i8 -> i32) — and writes their results to `u0`.
///
/// This is the guard for a real miscompile: `CONVERT_F_TO_U`, `CONVERT_S_TO_F`
/// and friends had been recalled wrong (off by one or more), so every
/// float<->int cast emitted the wrong SPIR-V opcode. A `spirv-val` pass on a
/// module that actually casts is the only thing that would have caught it; the
/// existing tests only compared integers, where the opcodes happened to be
/// right. The host proves the **values**; here it proves the **opcodes**.
pub fn casts_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let uav = s.root_uav_handle(0);
    let one8 = s.m.i8(1);
    // i8 -> i32 (zero extend, `UConvert`)
    let wide = s.m.cast(b, Cast::ZExt, one8, s.t.i32);
    // i32 -> f32 (`UiToFp` = `OpConvertUToF`)
    let as_f = s.m.cast(b, Cast::UiToFp, wide, s.t.f32);
    // f32 -> i32 (`FpToUi` = `OpConvertFToU`)
    let back = s.m.cast(b, Cast::FpToUi, as_f, s.t.i32);
    // f32 -> i32 bits (`Bitcast`)
    let bits = s.m.cast(b, Cast::Bitcast, as_f, s.t.i32);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef, back, bits, back, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a casting compute shader always writes")
}

/// A compute module that reads a dword from a root SRV (`t0 space1`) and writes
/// it to a root UAV: `u0[0] = s0[0]`.
///
/// This proves the read path the same way the others prove theirs: the root-SRV
/// handle decodes to a `StorageBuffer`, the `rawBufferLoad.f32` reads the first
/// dword through an access chain, and the value is stored through the UAV. The
/// host fills the SRV with a known value; the shader copies it.
pub fn root_srv_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let srv = s.root_srv_handle(0);
    let uav = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    // Read the first f32 of the SRV; element 0 of the 5-word result.
    let r = s.op(
        b,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        139,
        &[srv, zero, undef, mask, align],
    );
    let f = s.m.extract(b, r, 0);
    // Bitcast to i32 so the UAV store writes the raw bits.
    let bits = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a root-SRV-reading compute shader always writes")
}

/// A compute module that reads a dword from a root CBV (`b1 space1`) and writes
/// it to a root UAV: `u0[0] = cb0[0]`.
///
/// The root CBV is a `Uniform` block of `i32`; the load is the same
/// `cbufferLoadLegacy.i32` lowering as the user-data block, but through a
/// descriptor binding instead of push constants.
pub fn root_cbv_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let cbv = s.root_cbv_handle(0);
    let uav = s.root_uav_handle(0);
    let row = s.m.i32(0);
    let r = s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[cbv, row],
    );
    let d0 = s.m.extract(b, r, 0);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef, d0, d0, d0, d0, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a root-CBV-reading compute shader always writes")
}

/// A compute module that atomically adds a constant to `u0[0]`: `u0[0] += 7`.
///
/// This proves the atomic path: the `atomicBinOp.i32` lowers to an
/// `OpAccessChain` and an `OpAtomicIAdd` with the `Device` scope and `Relaxed`
/// semantics. The host seeds the UAV with a known value and dispatches one
/// thread, so the readback is the seed plus the constant — no race.
pub fn atomic_add_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let uav = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let code = s.m.i32(0); // DXIL atomic op 0 = add.
    let seven = s.m.i32(7);
    let undef = s.m.undef(s.t.i32);
    // `atomicBinOp.i32(handle, code, byte, undef, undef, value)`; the result is
    // the value before the add, which this shader discards.
    let _old = s.op(
        b,
        "atomicBinOp.i32",
        Attr::NoUnwind,
        s.t.i32,
        78,
        &[uav, code, zero, undef, undef, seven],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an atomic compute shader always writes")
}

/// A compute module that compare-exchanges `u0[0]`: if it is `100`, set it to
/// `200`, else leave it. `u0[0] = (u0[0] == 100) ? 200 : u0[0]`.
///
/// This proves `OpAtomicCompareExchange`: the host seeds the UAV with a known
/// value, dispatches one thread, and the readback shows whether the exchange
/// happened. The compare is against the same constant the test seeds, so the
/// readback is deterministic.
pub fn atomic_compare_exchange_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let uav = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let compare = s.m.i32(100);
    let value = s.m.i32(200);
    let undef = s.m.undef(s.t.i32);
    // `atomicCompareExchange.i32(handle, byte, u, u, compare, value)`.
    let _old = s.op(
        b,
        "atomicCompareExchange.i32",
        Attr::NoUnwind,
        s.t.i32,
        79,
        &[uav, zero, undef, undef, compare, value],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an atomic compare-exchange compute shader always writes")
}

/// A compute module that atomically adds a constant to the group-shared
/// dword 0: `lds[0] += 7`.
///
/// This proves the LDS-atomic path: the lowering's `ds_add_u32` lowers to
/// `OpAtomicIAdd` at `Scope::Workgroup` with `Relaxed` semantics, on a
/// `Workgroup`-class pointer. No capability is declared: `AtomicStorage`
/// (21) is an OpenCL-legacy capability the Vulkan environments reject, and
/// spirv-tools intentionally does not require it for a Workgroup/StorageBuffer
/// atomic (glslang#1618) — the buffer-atomic path declares none either. One
/// thread dispatches, so the readback is the seed plus the constant — no
/// race.
pub fn lds_atomic_add_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Module, Rmw, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    s.lds_dwords = 4;
    let lds = s.lds();
    let b = s.entry;
    let zero = s.m.i32(0);
    let ptr = s.m.element(b, lds, zero);
    let seven = s.m.i32(7);
    let _old = s.m.atomic(b, Rmw::Add, ptr, seven);
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an LDS-atomic compute shader always writes")
}

/// A compute module that asks a 2D texture for its dimensions and writes the
/// width to a root UAV: `u0[0] = GetDimensions(heap[0], 0).x`.
///
/// `getDimensions.f32` (DXIL 72) returns a four-i32 struct (width, height,
/// depth, levels). For a sampled image the writer lowers it to
/// `OpImageQuerySizeLod` + `OpImageQueryLevels` and builds the struct back. This
/// proves that path; real shaders in the corpus call `GetDimensions` 17 times.
pub fn get_dimensions_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // The 2D texture at heap slot 0: resource kind 2, not a UAV.
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let uav = s.root_uav_handle(0);
    let dims = s.m.named_struct("dx.types.Dimensions", vec![s.t.i32; 4]);
    let d = s.op(b, "getDimensions.f32", Attr::ReadOnly, dims, 72, &[image, zero]);
    let width = s.m.extract(b, d, 0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef, width, width, width, width, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a getDimensions compute shader always writes")
}

/// A compute module that samples a 2D texture through the descriptor heap and
/// writes the red channel to a root UAV: `u0[0] = sample(heap[0], s0, 0, 0).x`.
///
/// The texture is reached with `createHandleFromHeap(0, false, false)`
/// annotated with resource kind 2 (`Texture2D`), so the writer resolves the
/// handle to an access chain into the sampled-image heap (set 2, binding 2, a
/// `COMBINED_IMAGE_SAMPLER` array) and lowers `sample.f32` to
/// `OpImageSampleImplicitLod`. The sampler operand is a heap sampler (ignored by
/// the lowering: a combined descriptor carries its sampler). The result proves
/// the texel actually reaches the UAV.
pub fn sample_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    sample_variant_compute(threads, "sample.f32")
}

/// A compute module that samples a 2D texture at an explicit level and writes
/// the red channel to a root UAV: `u0[0] = sampleLevel(heap[0], s0, 0, 0, 1).x`.
///
/// This proves `sampleLevel.f32` lowers to `OpImageSampleExplicitLod` with a
/// `Lod` operand (level 1) rather than the fixed Lod 0 of `sample`.
pub fn sample_level_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    sample_variant_compute(threads, "sampleLevel.f32")
}

/// A compute module that samples a 2D texture with explicit gradients and
/// writes the red channel to a root UAV:
/// `u0[0] = sampleGrad(heap[0], s0, 0, 0, 0, 0, 0, 0).x`.
///
/// This proves `sampleGrad.f32` lowers to `OpImageSampleExplicitLod` with a
/// `Grad` operand (two gradient vectors).
pub fn sample_grad_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    sample_variant_compute(threads, "sampleGrad.f32")
}

/// A compute module that gathers four texels of a 2D texture and writes one
/// component to a root UAV: `u0[0] = textureGather(heap[0], s0, 0, 0, 0).x`.
///
/// This proves `textureGather.f32` lowers to `OpImageGather` with a `Lod 0`
/// operand (a compute stage needs an explicit level).
pub fn gather_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let uav = s.root_uav_handle(0);
    let u = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    // textureGather(h, sh, cs×4, os×2, component): the lowering's padded
    // layout (component at ops[8]); component 0 (the red channel).
    let gathered = s.op(
        b,
        "textureGather.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        73,
        &[image, sampler, u, u, fu, fu, zero, zero, zero],
    );
    let red = s.m.extract(b, gathered, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a gathering compute shader always writes")
}

/// A compute module that reads one texel of a 2D texture at an integer
/// coordinate and writes it to a root UAV:
/// `u0[0] = textureLoad(heap[0], 0, 0, 0).x`.
///
/// This proves `textureLoad.f32` lowers to `OpImage` + `OpImageFetch` with an
/// integer coordinate vector and a `Lod` operand.
pub fn texture_load_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let uav = s.root_uav_handle(0);
    let u = s.m.undef(s.t.i32);
    // textureLoad.f32(h, mip, x, y, z, u, u, u): mip 0, texel (0, 0).
    let loaded = s.op(
        b,
        "textureLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        66,
        &[image, zero, zero, zero, zero, u, u, u],
    );
    let red = s.m.extract(b, loaded, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a texel-fetching compute shader always writes")
}

/// A compute module that depth-compares a 2D texture and writes the result to a
/// root UAV: `u0[0] = sampleCmp(heap[0], s0, 0, 0, 0.5, 0).x`.
///
/// This proves `sampleCmp.f32` lowers to `OpImageSampleDrefExplicitLod` at Lod 0,
/// which needs the heap image declared as a depth image (`depth = 1`).
pub fn sample_cmp_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let uav = s.root_uav_handle(0);
    let u = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    let iu = s.m.undef(s.t.i32);
    let reference = s.m.f32(0.5f32.to_bits());
    // sampleCmp.f32(h, sh, cs×4, os×3, reference, clamp): the lowering's
    // padded layout (reference at ops[9]); reference 0.5.
    let compared = s.op(
        b,
        "sampleCmp.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        64,
        &[image, sampler, u, u, fu, fu, zero, zero, iu, reference, u],
    );
    let result = s.m.extract(b, compared, 0);
    let bits = s.m.cast(b, Cast::Bitcast, result, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a compare-sampling compute shader always writes")
}

/// A compute module that samples with explicit gradients in the **lowering's
/// padded operand layout**: `make_coords` always returns 4 coordinate slots
/// and the offset words always 3, so the call is
/// `sampleGrad(h, sh, x, y, fu, fu, iu, iu, iu, dx0, dx1, fu, fu, dy0, dy1,
/// clamp)` — dx at `ops[9..]`, dy at `ops[12..]`. The writer must read the
/// gradients there, not right after the 2 used coordinates: reading `dy` from
/// the offset slots puts i32 constants in the gradient construct (corpus:
/// 59 INVALID, "Expected Constituents to be scalars or vectors of the same
/// type"). The unpadded `sample_grad_to_uav_compute` above cannot see this.
pub fn sample_grad_padded_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let uav = s.root_uav_handle(0);
    let f0 = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    let iu = s.m.undef(s.t.i32);
    let dx0 = s.m.f32(1.0f32.to_bits());
    let dx1 = s.m.f32(2.0f32.to_bits());
    let dy0 = s.m.f32(3.0f32.to_bits());
    let dy1 = s.m.f32(4.0f32.to_bits());
    // h, sh, cs[0..4] (2 used coords + 2 undef pads), os[0..3] (i32 offsets),
    // g = [dx0, dx1, fu, fu, dy0, dy1], clamp.
    let sampled = s.op(
        b,
        "sampleGrad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        63,
        &[image, sampler, f0, f0, fu, fu, iu, iu, iu, dx0, dx1, fu, fu, dy0, dy1, f0],
    );
    let red = s.m.extract(b, sampled, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a padded sampleGrad compute shader always writes")
}

/// A gather in the lowering's padded layout:
/// `textureGather(h, sh, x, y, fu, fu, iu, iu, component)` — the component
/// is at `ops[8]`, after the 4 coordinate slots and the 2 offset words the
/// lowering appends (`args.extend(&os[..2])`). Reading it from `ops[4]`
/// takes the f32-undef pad as the component, which `OpImageGather` rejects.
pub fn gather_padded_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let uav = s.root_uav_handle(0);
    let f0 = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    // h, sh, cs[0..4], os[0..2], component (red = 0).
    let gathered = s.op(
        b,
        "textureGather.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        73,
        &[image, sampler, f0, f0, fu, fu, zero, zero, zero],
    );
    let red = s.m.extract(b, gathered, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a padded gather compute shader always writes")
}

/// A compute module that loads a space-0 module global (the shape of the
/// lowering's constant `code` table) and stores it to a root UAV.
///
/// A space-0 global is a module-scope variable: in SPIR-V that is `Private`
/// (6). Declaring it `UniformConstant` (0) is INVALID for any non-opaque type
/// (corpus: 1 INVALID, VUID-StandaloneSpirv-UniformConstant-04655).
pub fn space_zero_global_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let g = s.m.global("x", s.t.i32, 0);
    let v = s.m.load(b, g);
    let uav = s.root_uav_handle(0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, v, v, v, v, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a space-zero-global compute shader always writes")
}

/// A compute module that reads one element of a workgroup (LDS) array global
/// and stores it to a root UAV.
///
/// `Module::element` builds the LLVM GEP `[0, index]` over a pointer to an
/// array. SPIR-V's `OpAccessChain` has no pointer-step index — its first
/// index steps *into* the pointee — so the leading 0 must be dropped for an
/// array pointee, or the second index lands in a scalar ("reached
/// non-composite type", corpus: 10 INVALID on Output-array globals).
pub fn workgroup_array_element_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let arr = s.m.array(4, s.t.i32);
    let g = s.m.global("lds", arr, 3);
    let two = s.m.i32(2);
    let at = s.m.element(b, g, two);
    let v = s.m.load(b, at);
    let uav = s.root_uav_handle(0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, v, v, v, v, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a workgroup-array compute shader always writes")
}

/// A compute module that samples a 3D texture and writes the red channel to a
/// root UAV: `u0[0] = sample(heap[0], s0, 0, 0, 0, 0).x`.
///
/// This proves the sample arm builds a 3-component coordinate for a 3D image
/// (`Dim = 3D`), not only the 2-component 2D coordinate.
pub fn sample3d_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // A 3D texture: resource kind 4.
    let image = s.heap_handle(b, zero, false, false, (4, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let uav = s.root_uav_handle(0);
    let u = s.m.f32(0.0f32.to_bits());
    // sample.f32(h, s, x, y, z, clamp).
    let sampled = s.op(
        b,
        "sample.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        60,
        &[image, sampler, u, u, u, u],
    );
    let red = s.m.extract(b, sampled, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a 3D-sampling compute shader always writes")
}

/// A compute module that fetches one texel of a 3D texture and writes it to a
/// root UAV: `u0[0] = textureLoad(heap[0], 0, 0, 0, 0).x`.
///
/// This proves `textureLoad.f32` builds a 3-component integer coordinate for a
/// 3D image (`OpImageFetch` with an i32 vec3).
pub fn texture_load3d_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (4, 0));
    let uav = s.root_uav_handle(0);
    let u = s.m.undef(s.t.i32);
    // textureLoad.f32(h, mip, x, y, z, u, u, u): mip 0, texel (0, 0, 0).
    let loaded = s.op(
        b,
        "textureLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        66,
        &[image, zero, zero, zero, zero, u, u, u],
    );
    let red = s.m.extract(b, loaded, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a 3D texel-fetching compute shader always writes")
}

/// A compute module that votes across the wave and writes the result to a root
/// UAV: `u0[0] = waveAnyTrue(true)`.
///
/// This proves `waveAnyTrue` lowers to `OpGroupNonUniformAny` at `Subgroup`
/// scope with the `GroupNonUniformVote` capability.
pub fn wave_vote_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    // A true predicate, voted across the wave.
    let yes = s.m.bool(true);
    let any = s.op(b, "waveAnyTrue", Attr::NoUnwind, s.t.i1, 113, &[yes]);
    // Turn the vote into a dword: 1 when true, 0 otherwise, so the result flows
    // into the UAV rather than being dead code.
    let one = s.m.i32(1);
    let word = s.m.select(b, any, one, zero);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, word, word, word, word, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a voting compute shader always writes")
}

/// A compute module that broadcasts the first lane's value and writes it to a
/// root UAV: `u0[0] = waveReadLaneFirst(7)`.
///
/// This proves `waveReadLaneFirst` lowers to `OpGroupNonUniformBroadcastFirst`
/// with the `GroupNonUniformBallot` capability.
pub fn wave_read_first_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let seven = s.m.i32(7);
    let first = s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[seven]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, first, first, first, first, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a broadcasting compute shader always writes")
}

/// A compute module that reads this lane's own value from the wave and writes
/// it to a root UAV: `u0[0] = waveReadLaneAt.i32(7, waveGetLaneIndex())`.
///
/// This proves the runtime-lane path: the broadcast's lane id comes from the
/// `SubgroupLocalInvocationId` load, not a constant, which SPIR-V 1.5's
/// `OpGroupNonUniformBroadcast` admits (before 1.5 the lane operand had to be
/// a constant instruction).
pub fn wave_read_lane_at_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let seven = s.m.i32(7);
    let lane = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, s.t.i32, 111, &[]);
    let val = s.op(b, "waveReadLaneAt.i32", Attr::NoUnwind, s.t.i32, 117, &[seven, lane]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, val, val, val, val, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a lane-reading compute shader always writes")
}

/// A compute module that sums a value across the wave and writes it to a root
/// UAV: `u0[0] = waveActiveOp.i32(1, 0, 1)` (an integer sum).
///
/// This proves `waveActiveOp` lowers to `OpGroupNonUniformIAdd` with the
/// `Reduce` group operation and the `GroupNonUniformArithmetic` capability.
pub fn wave_active_add_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let one = s.m.i32(1);
    // The op code 0 (add) and the unsigned flag 0, both i8 as the lowering
    // passes them.
    let add = s.m.i8(0);
    let signed = s.m.i8(0);
    let sum = s.op(
        b,
        "waveActiveOp.i32",
        Attr::NoUnwind,
        s.t.i32,
        119,
        &[one, add, signed],
    );
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, sum, sum, sum, sum, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a wave-reducing compute shader always writes")
}

/// A compute module that reduces a 64-bit float across the wave and writes the
/// low word to a root UAV: the `makeDouble` -> `waveActiveOp.f64` ->
/// `splitDouble` shape the lowering emits for `WaveActiveSum` of a double.
///
/// This proves the f64 path: `makeDouble`/`splitDouble` bitcast through a
/// `uvec2`, `waveActiveOp.f64` lowers to `OpGroupNonUniformFAdd` on the 64-bit
/// float, and the module declares `Float64`.
pub fn f64_wave_sum_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let f64t = s.m.double();
    let split_ty = s
        .m
        .named_struct("dx.types.splitdouble", vec![s.t.i32, s.t.i32]);
    // f64 = makeDouble(0, 0).
    let d = s.op(b, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[zero, zero]);
    // sum = waveActiveOp.f64(d, 0, 0) -- code 0 is the sum.
    let add = s.m.i8(0);
    let flag = s.m.i8(0);
    let sum = s.op(b, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[d, add, flag]);
    // split = splitDouble(sum); write the low word to u0[0].
    let split = s.op(b, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[sum]);
    let lo = s.m.extract(b, split, 0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, lo, lo, lo, lo, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an f64 wave-reducing compute shader always writes")
}

/// A compute module that does a 64-bit buffer atomic and writes the old value's
/// low word to a root UAV: `join64` two dwords, `atomicBinOp.i64` add, then
/// store the result.
///
/// This proves the i64 atomic path: `Int64Atomics`, an i64 storage pointer, the
/// element index `at >> 3`, and the i64 result.
pub fn i64_atomic_add_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Bin, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    // The i64 value: zext lo, zext hi << 32, or.
    let i64t = s.m.int(64);
    let lo = s.m.cast(b, Cast::ZExt, zero, i64t);
    let hi = s.m.cast(b, Cast::ZExt, zero, i64t);
    let k32 = s.m.int_const(i64t, 32);
    let hi = s.m.bin(b, Bin::Shl, hi, k32);
    let value = s.m.bin(b, Bin::Or, lo, hi);
    // atomicBinOp.i64(handle, code=0 add, at=0, u, u, value).
    let undef = s.m.undef(s.t.i32);
    let old = s.op(
        b,
        "atomicBinOp.i64",
        Attr::NoUnwind,
        i64t,
        78,
        &[uav, zero, zero, undef, undef, value],
    );
    // Write the old value's low word to u0[0].
    let old_lo = s.m.cast(b, Cast::Trunc, old, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, old_lo, old_lo, old_lo, old_lo, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("an i64-atomic compute shader always writes")
}

/// A compute module that ands a value across the wave and writes it to a root
/// UAV: `u0[0] = waveActiveBit.i32(1, 0)` (a bitwise and).
///
/// This proves `waveActiveBit` lowers to `OpGroupNonUniformBitwiseAnd`.
pub fn wave_active_bit_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let one = s.m.i32(1);
    let and_code = s.m.i8(0);
    let bits = s.op(
        b,
        "waveActiveBit.i32",
        Attr::NoUnwind,
        s.t.i32,
        120,
        &[one, and_code],
    );
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a wave-bitwise compute shader always writes")
}

/// A compute module that takes a prefix sum across the wave and writes it to a
/// root UAV: `u0[0] = wavePrefixOp.i32(1, 0, 1)`.
///
/// This proves `wavePrefixOp` lowers to `OpGroupNonUniformIAdd` with the
/// `ExclusiveScan` group operation.
pub fn wave_prefix_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let one = s.m.i32(1);
    let add = s.m.i8(0);
    let inclusive = s.m.i8(1);
    let prefix = s.op(
        b,
        "wavePrefixOp.i32",
        Attr::NoUnwind,
        s.t.i32,
        121,
        &[one, add, inclusive],
    );
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, prefix, prefix, prefix, prefix, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a wave-prefix compute shader always writes")
}

/// A compute module that ballots the active lanes and writes the low mask to a
/// root UAV: `u0[0] = waveActiveBallot(true).x`.
///
/// This proves `waveActiveBallot` lowers to `OpGroupNonUniformBallot` (a
/// `uvec4`) and that the four unsigned masks are bitcast and rebuilt as the
/// `dx.types.fouri32` struct the lowering reads.
pub fn wave_active_ballot_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    // A true predicate, balloted across the wave.
    let yes = s.m.bool(true);
    let four = s.m.named_struct("dx.types.fouri32", vec![s.t.i32; 4]);
    let ballot = s.op(b, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
    // The low 32 lane bits: the first field of the returned struct.
    let low = s.m.extract(b, ballot, 0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, low, low, low, low, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a balloting compute shader always writes")
}

/// A compute module that reads lane 1 of its quad and writes it to a root UAV:
/// `u0[0] = quadReadLaneAt.i32(7, 1)`.
///
/// This proves `quadReadLaneAt` lowers to `OpGroupNonUniformQuadBroadcast` with
/// the `GroupNonUniformQuad` capability and a `Subgroup` scope.
pub fn quad_read_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let seven = s.m.i32(7);
    let lane = s.m.i32(1);
    let theirs = s.op(b, "quadReadLaneAt.i32", Attr::NoUnwind, s.t.i32, 122, &[seven, lane]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, theirs, theirs, theirs, theirs, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a quad-reading compute shader always writes")
}

/// A compute module that reads its lane index and writes it to a root UAV:
/// `u0[0] = waveGetLaneIndex()`.
///
/// This proves `waveGetLaneIndex` lowers to a load of a `BuiltIn
/// SubgroupLocalInvocationId` input variable, listed in the entry-point
/// interface.
pub fn wave_lane_index_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let lane = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, s.t.i32, 111, &[]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, lane, lane, lane, lane, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a lane-index compute shader always writes")
}

/// A compute module that writes one texel of a typed texture UAV:
/// `textureStore.f32(u0, 0, 0, 0, 1, 2, 3, 4, 0xF)`.
///
/// This proves a `textureStore` target is declared as a `STORAGE_IMAGE`
/// (`OpTypeImage sampled=2`) at `ROOT_UAV_IMAGE_BASE + slot` and lowered to
/// `OpImageWrite`.
pub fn texture_store_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let h = s.root_uav_handle(0);
    let c0 = s.m.i32(0);
    let c1 = s.m.i32(0);
    let c2 = s.m.i32(0);
    let v0 = s.m.f32(1.0f32.to_bits());
    let v1 = s.m.f32(2.0f32.to_bits());
    let v2 = s.m.f32(3.0f32.to_bits());
    let v3 = s.m.f32(4.0f32.to_bits());
    let mask = s.m.i8(0xF);
    s.op(
        b,
        "textureStore.f32",
        Attr::NoUnwind,
        s.t.void,
        67,
        &[h, c0, c1, c2, v0, v1, v2, v3, mask],
    );
    let _ = zero;
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a texture-store compute shader always writes")
}

/// A compute module that computes a fused multiply-add and writes it to a root
/// UAV: `u0[0] = fma(1, 2, 3)`.
///
/// This proves `tertiary.f32(opcode, a, b, c)` lowers to `a*b + c` (SPIR-V has
/// no core `OpFma`).
pub fn tertiary_fma_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let a = s.m.f32(1.0f32.to_bits());
    let bb = s.m.f32(2.0f32.to_bits());
    let c = s.m.f32(3.0f32.to_bits());
    // Exactly how the lowering spells it: the DXIL opcode (46 = Fma) is the
    // opcode operand, and the three floats are the user arguments.
    let _fma = s.op(
        b,
        "tertiary.f32",
        Attr::ReadNone,
        s.t.f32,
        46,
        &[a, bb, c],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a tertiary-fma compute shader always writes")
}

/// A compute module that reads the three thread-id built-ins and writes them to
/// a root UAV: `u0[0] = groupId.x + threadIdInGroup.y + flattenedThreadIdInGroup`.
///
/// This proves `groupId.i32`/`threadIdInGroup.i32`/`flattenedThreadIdInGroup.i32`
/// lower to `BuiltIn WorkgroupId`/`LocalInvocationId` (`uvec3`) input variables.
pub fn thread_ids_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let c0 = s.m.i32(0);
    let c1 = s.m.i32(1);
    let g = s.op(b, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[c0]);
    let t = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, s.t.i32, 95, &[c1]);
    let f = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let gt = s.m.bin(b, crate::emit::bitcode::Bin::Add, g, t);
    let total = s.m.bin(b, crate::emit::bitcode::Bin::Add, gt, f);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, total, total, total, total, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a thread-id compute shader always writes")
}

/// A compute module that exercises the `GLSL.std.450` unary ops:
/// `u0[0] = sqrt(abs(floor(x)))`, plus an integer negate.
///
/// This proves `unary.f32` lowers to `OpExtInst GLSL.std.450` and `unary.i32`
/// to `OpSNegate`.
pub fn unary_glsl_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let x = s.m.f32(2.5f32.to_bits());
    // The DXIL unary opcode is the opcode operand; the one float is the user
    // argument -- exactly how the lowering spells `unary.f32(op, x)`.
    let fl = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 27, &[x]);
    let ab = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[fl]);
    let _sq = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 24, &[ab]);
    // An integer negate (DXIL 30), stored -- so the stored value matches the
    // i32 buffer's element type.
    let n = s.op(b, "unary.i32", Attr::ReadNone, s.t.i32, 30, &[zero]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, n, n, n, n, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a unary-glsl compute shader always writes")
}

/// A compute module exercising DXIL `Saturate` (`unary.f32` opcode 7):
/// `u0[0] = bitcast(saturate(x))`, stored to a root UAV.
///
/// Proves the `Saturate` arm lowers to `GLSL.std.450 FClamp` with predeclared
/// f32 0.0/1.0 bounds and validates. The saturated value is bitcast to i32
/// for the i32 store slot, exactly as `typed_buffer_copy_compute` does.
pub fn saturate_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let x = s.m.f32(2.5f32.to_bits());
    // DXIL 7 = Saturate. The opcode is the opcode operand, like the other
    // `unary.f32` arms.
    let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
    let bits = s.m.cast(b, crate::emit::bitcode::Cast::Bitcast, sat, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a saturate compute shader always writes")
}

/// A compute module that exercises the bit intrinsics: population count
/// (`unaryBits.i32` DXIL 31 -> `OpBitCount`) and first-bit-low (DXIL 32 ->
/// `GLSL.std.450` `FindILsb`), stored to a root UAV.
pub fn unary_bits_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    // DXIL 31 = CountBits, DXIL 32 = FirstbitLo.
    let pc = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 31, &[zero]);
    let lsb = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 32, &[pc]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, lsb, lsb, lsb, lsb, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a unary-bits compute shader always writes")
}

/// A compute module that exercises `quadOp.i32`: a quad exchange across y
/// (`OpGroupNonUniformQuadSwap`, direction 1), stored to a root UAV.
pub fn quad_swap_to_uav_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let uav = s.root_uav_handle(0);
    let seven = s.m.i32(7);
    // dir 1 = across y.
    let dir = s.m.i8(1);
    let y = s.op(b, "quadOp.i32", Attr::NoUnwind, s.t.i32, 123, &[seven, dir]);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, y, y, y, y, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a quad-swap compute shader always writes")
}

/// A compute module that exercises typed buffer access: `bufferLoad.f32` then
/// `bufferStore.f32` on a typed SRV buffer (format `0x409`, RGBA32_FLOAT, a
/// four-dword element), storing the loaded red channel to a root UAV.
///
/// This proves `bufferLoad`/`bufferStore` scale the element index by the
/// handle's format stride and read/write four dwords, not one.
pub fn typed_buffer_copy_compute(threads: [u32; 3]) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // A typed SRV buffer: root SRV slot 0, annotated RGBA32_FLOAT (10, 0x409).
    let raw = s.root_srv_handle(0);
    let srv = s.annotate(b, raw, 10, 0x409);
    let uav = s.root_uav_handle(0);
    // Load element 0 (a ResRet struct); store it back to element 1.
    let ret_ty = s.t.res_ret;
    let loaded = s.op(b, "bufferLoad.f32", Attr::ReadOnly, ret_ty, 68, &[srv, zero, zero]);
    let v0 = s.m.extract(b, loaded, 0);
    let v1 = s.m.extract(b, loaded, 1);
    let v2 = s.m.extract(b, loaded, 2);
    let v3 = s.m.extract(b, loaded, 3);
    let one = s.m.i32(1);
    let mask = s.m.i8(0xF);
    s.op(
        b,
        "bufferStore.f32",
        Attr::NoUnwind,
        s.t.void,
        69,
        &[srv, one, zero, v0, v1, v2, v3, mask],
    );
    // Store the red channel's bits to u0[0] so the loaded value stays live: the
    // raw UAV is dwords, so bitcast the f32 channel first.
    let bits = s.m.cast(b, crate::emit::bitcode::Cast::Bitcast, v0, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a typed-buffer compute shader always writes")
}

/// The shared body of the three sample builders: sample heap slot 0 at (0, 0)
/// with the given intrinsic (its own extra operands are the zero constants the
/// gradient/level forms need), and store the red channel to `u0[0]`.
fn sample_variant_compute(threads: [u32; 3], intrinsic: &'static str) -> Vec<u8> {
    sample_variant_at(threads, intrinsic, 0)
}

/// A sample whose **sampler index differs from the image index**:
/// `u0[0] = sample(heap[0], heap_sampler[1], 0, 0).x`.
///
/// This exists because every other sample fixture passes sampler slot 0, so an
/// emitter that *ignores* the sampler operand produces a byte-identical module
/// and the bug hides. That is not hypothetical: the writer ignored `sh` for
/// weeks and every sample test stayed green, because the fixture could not tell
/// the two apart. With the indices distinct, dropping `sh` changes the module,
/// so the test below can assert the sampler chain does not use the image's
/// index.
pub fn sample_two_heaps_compute(threads: [u32; 3]) -> Vec<u8> {
    sample_variant_at(threads, "sample.f32", 1)
}

/// A compute shader that samples the heap texture with an **immediate
/// sampler** (`s<n>` space0, not the sampler heap): `u0[0] = sample(heap[0],
/// s<sampler_index>, 0, 0).x`.
///
/// The carousel-phase pixels `3bfe730f…`/`f9bf13c6…` refused on this handle
/// kind (DS1 `MSG-1835`); the host side (set 0 binding 0 immutable sampler
/// array, `descriptor.rs`) already exists, so the gap is only the emitter's
/// declaration + access chain. `static_samplers` is the count the host will
/// declare for the stage (`HostShader.samplers.len()` at the pso factory) —
/// the test passes it explicitly so a count mismatch is a named refusal,
/// not a silent array-size lie. Returns the refusal so the out-of-range
/// case is assertable.
pub fn sample_static_sampler_compute(
    threads: [u32; 3],
    sampler_index: u32,
    static_samplers: u32,
) -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.sampler_handle(b, sampler_index);
    let uav = s.root_uav_handle(0);
    let u = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    let iu = s.m.undef(s.t.i32);
    // sample(h, sh, csx4, osx3, clamp) in the lowering's padded layout.
    let args = [image, sampler, u, u, fu, fu, zero, zero, iu, u];
    let sampled = s.op(b, "sample.f32", Attr::ReadOnly, s.t.res_ret, 60, &args);
    let red = s.m.extract(b, sampled, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, bits, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], static_samplers)
}

/// A fragment shader that only reads `isHelperLane.i1` and stores it to `u0`
/// (0/1 as i32): the carousel pixel `a1f23b17…` refused `Unknown` on this
/// intrinsic (DS1 `MSG-1835`). The lowering synthesizes it for pixel shaders
/// as a helper-lane predicate; SPIR-V's `BuiltIn HelperInvocation` (23,
/// grammar-verified) is the fragment input it maps to.
pub fn helper_lane_fragment() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(true);
    let b = s.entry;
    let uav = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let helper = s.op(b, "isHelperLane.i1", Attr::ReadOnly, s.t.i1, 221, &[]);
    let as_i32 = s.m.cast(b, Cast::ZExt, helper, s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, as_i32, as_i32, as_i32, as_i32, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Fragment, &[], &[], 0)
}

/// A fragment shader that reads channels 1 and 2 of a rowless
/// `SV_Barycentrics` element (the lowering's `barycentric()` shape:
/// `loadInput.f32` per channel) and stores them to a root UAV. Proves the
/// kind-28 rowless element declares as one `vec3<f32>` `BaryCoordKHR` input
/// (corpus: 1,184 Ps refused `an input element with no row`).
pub(crate) fn barycentric_fragment() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::container::SigElement;
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(true);
    let b = s.entry;
    s.inputs.push(SigElement {
        name: "SV_Barycentrics".into(),
        index: 0,
        kind: 28,
        comp: 9,
        interp: 2,
        row: None,
        col: 0,
        cols: 3,
        usage: 0,
        half: false,
    });
    let uav = s.root_uav_handle(0);
    let zero = s.m.i32(0);
    let undef = s.m.undef(s.t.i32);
    let mut vals = Vec::new();
    for col in [1u8, 2u8] {
        let colv = s.m.i8(col);
        let v = s.op(
            b,
            "loadInput.f32",
            Attr::ReadNone,
            s.t.f32,
            50,
            &[zero, zero, colv, undef],
        );
        vals.push(v);
    }
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    for (k, v) in vals.iter().enumerate() {
        let off = s.m.i32(k as u32);
        let bits = s.m.cast(b, crate::emit::bitcode::Cast::Bitcast, *v, s.t.i32);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, off, bits, bits, bits, bits, all, align],
        );
    }
    s.m.terminate(b, Term::Ret);

    let inputs = s.inputs.clone();
    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Fragment, &inputs, &[], 0)
}

/// A fragment module that queries the level of detail a hypothetical
/// sample would select and writes the clamped layer to a root UAV:
/// `u0[0] = calculateLOD(heap[0], s0, 0, 0, undef, true)`.
///
/// The lowering's operand shape (`lower.rs` op 81): `[h, sh]` + the four
/// `make_coords` slots (the layer slot undef) + the clamped flag. This
/// proves `calculateLOD.f32` lowers to `OpImageQueryLod` component 0
/// (the clamped mipmap layer) in a fragment stage.
pub(crate) fn calculate_lod_fragment(clamped: bool) -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(true);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let u = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    let flag = s.m.bool(clamped);
    // calculateLOD(h, sh, cs0, cs1, cs2, clamped): three coordinate slots
    // before the flag in the lowering's call (cs[0..3]); the fourth padded
    // slot never reaches the intrinsic, so ops[5] is the flag.
    let lod = s.op(
        b,
        "calculateLOD.f32",
        Attr::ReadOnly,
        s.t.f32,
        81,
        &[image, sampler, u, u, fu, flag],
    );
    let bits = s.m.cast(b, Cast::Bitcast, lod, s.t.i32);
    let uav = s.root_uav_handle(0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Fragment, &[], &[], 0)
}

/// A compute module that compares two floats with the given LLVM compare
/// predicate and writes the result to a root UAV:
/// `u0[0] = fcmp pred 1.0, 2.0 ? 1 : 0` (via a select).
///
/// Proves the writer's compare table covers the float predicates DXIL
/// emits for NaN tests (`ONE`/`ORD`/`UNO`), which previously refused
/// the whole module (`Unsupported("compare predicate")`, 264 corpus
/// modules).
pub(crate) fn compare_predicate_compute(pred: u8) -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let one_f = s.m.f32(1.0f32.to_bits());
    let two_f = s.m.f32(2.0f32.to_bits());
    let hit = s.m.cmp(b, pred, one_f, two_f);
    let as_i32 = s.m.cast(b, Cast::ZExt, hit, s.t.i32);
    let uav = s.root_uav_handle(0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, as_i32, as_i32, as_i32, as_i32, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// A module whose merge block has a phi with one incoming entry but two
/// *reachable* module-space predecessors (the `arm` branch never got a phi
/// incoming). The writer's integrity gate must refuse by name instead of
/// emitting an OpPhi with fewer pairs than predecessors (corpus: 44 Ps
/// modules emitted INVALID SPIR-V this way, masked for months behind the
/// missing `pred::UNE` compare mapping). An *unreachable* pred is not a
/// refusal: `prune()` drops its pair because no reachable block branches to
/// it, and the writer mirrors that reachability (see `reached` in the
/// writer) -- the arm here is therefore made reachable on purpose.
pub(crate) fn phi_missing_pred_compute() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut m = Module::default();
    let entry = m.new_block();
    let arm = m.new_block();
    let merge = m.new_block();
    let zero = m.i32(0);
    let flag = m.bool(true);
    let phi = m.phi(merge, m.type_of(zero));
    // Only `entry` is named; `arm` branches to the merge unaccounted, and is
    // reachable (entry's conditional targets it), so the gate must refuse.
    m.set_phi(phi, vec![(zero, entry)]);
    m.terminate(entry, Term::CondBr(flag, arm, merge));
    m.terminate(arm, Term::Br(merge));
    m.terminate(merge, Term::Ret);

    let program = Program {
        wave64: false,
        vgprs: 4,
        blocks: vec![
            Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            },
            Block {
                offset: 4,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            },
            Block {
                offset: 8,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            },
        ],
        inputs: Vec::new(),
    };
    let flow = structure::structure(&program);
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// The folded-selection shape: the program is a plain selection whose header
/// claims a merge, but the module header now branches unconditionally
/// (`prune()` folded its conditional). Writing `OpSelectionMerge` before
/// `OpBranch` is INVALID SPIR-V; the writer emits no merge instruction for
/// that header and the unconditional branch carries the fold (corpus
/// exemplars: Ps byte 70000232, Cs byte 1229944).
pub(crate) fn folded_selection_compute() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut m = Module::default();
    let void = m.void();
    let main_ty = m.func_ty(void, Vec::new());
    m.function("main", main_ty, None, true);
    let entry = m.new_block();
    let arm = m.new_block();
    let merge = m.new_block();
    // Program space says "selection": entry branches to arm and merge,
    // both arms join at merge. Module space (post-prune) says entry jumps
    // straight to merge; the arm block still exists and joins too.
    m.terminate(entry, Term::Br(merge));
    m.terminate(arm, Term::Br(merge));
    m.terminate(merge, Term::Ret);

    let program = Program {
        wave64: false,
        vgprs: 4,
        blocks: vec![
            Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Branch { taken: 1, not_taken: 2 },
            },
            Block {
                offset: 4,
                preds: vec![0],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Jump(2),
            },
            Block {
                offset: 8,
                preds: vec![0, 1],
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            },
        ],
        inputs: Vec::new(),
    };
    let flow = structure::structure(&program);
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// The same LOD query in a compute stage: `OpImageQueryLod` is fragment
/// only, so the writer must refuse by name rather than emit INVALID.
pub(crate) fn calculate_lod_compute() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    let sampler = s.heap_handle(b, zero, true, false, (14, 0));
    let u = s.m.f32(0.0f32.to_bits());
    let fu = s.m.undef(s.t.f32);
    let flag = s.m.bool(true);
    let lod = s.op(
        b,
        "calculateLOD.f32",
        Attr::ReadOnly,
        s.t.f32,
        81,
        &[image, sampler, u, u, fu, flag],
    );
    let bits = s.m.cast(b, Cast::Bitcast, lod, s.t.i32);
    let uav = s.root_uav_handle(0);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// The body of the sample builders, with the sampler's heap index as a
/// parameter.
fn sample_variant_at(threads: [u32; 3], intrinsic: &'static str, sampler_index: u32) -> Vec<u8> {
    use crate::emit::bitcode::{Attr, Cast, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // The 2D texture at heap slot 0: resource kind 2, not a UAV.
    let image = s.heap_handle(b, zero, false, false, (2, 0));
    // The sampler, at its own heap index. The lowering passes it as a separate
    // operand (`lower.rs:12983`, `args = vec![h, sh]`), and the writer must
    // honour it: the two heaps are independent.
    let sampler_at = s.m.i32(sampler_index);
    let sampler = s.heap_handle(b, sampler_at, true, false, (14, 0));
    let uav = s.root_uav_handle(0);
    let u = s.m.f32(0.0f32.to_bits());
    let v = s.m.f32(0.0f32.to_bits());
    // The intrinsic's operands: coordinates (0, 0) then its own extras. The
    // gradient and level forms take zero-valued floats for their gradient
    // vectors / level, which is a valid, deterministic sample.
    let opcode = match intrinsic {
        "sample.f32" => 60,
        "sampleLevel.f32" => 62,
        "sampleGrad.f32" => 63,
        _ => unreachable!("only the sample variants"),
    };
    // The lowering's padded layout (`lower.rs`): `args = [h, sh]` + 4
    // coordinate slots (`make_coords` always returns 4) + 3 offset words,
    // then the intrinsic's extras. The earlier unpadded shape here encoded
    // the writer's mistaken assumption and hid the corpus's 59 INVALID
    // gradient constructs; the extras therefore start at ops[9].
    let fu = s.m.undef(s.t.f32);
    let iu = s.m.undef(s.t.i32);
    let mut args = vec![image, sampler, u, v, fu, fu, zero, zero, iu];
    match intrinsic {
        // sample(h, sh, cs×4, os×3, clamp).
        "sample.f32" => args.push(u),
        // sampleLevel(h, sh, cs×4, os×3, level, clamp).
        "sampleLevel.f32" => {
            args.push(u);
            args.push(u);
        }
        // sampleGrad(h, sh, cs×4, os×3, g×6, clamp): dx at g[0..2], dy at
        // g[3..5] (the lowering's 6-slot gradient vector).
        "sampleGrad.f32" => {
            args.extend([u, u, fu, fu, u, u, u]);
        }
        _ => unreachable!(),
    }
    let sampled = s.op(b, intrinsic, Attr::ReadOnly, s.t.res_ret, opcode, &args);
    let red = s.m.extract(b, sampled, 0);
    let bits = s.m.cast(b, Cast::Bitcast, red, s.t.i32);
    let undef2 = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef2, bits, bits, bits, bits, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads }, &[], &[], 0)
        .expect("a sampling compute shader always writes")
}

/// A compute shader that calls an intrinsic the writer has no arm for, and
/// returns the refusal rather than the bytes.
///
/// The point is not the shader: it is that the refusal must *name* the op. A
/// shader the writer cannot express produces an empty SPIR-V blob, and an empty
/// blob is a silently missing draw once the host reads it, so the name is the
/// only thing that turns "nothing rendered" into a to-do item.
#[cfg(test)]
pub(crate) fn unknown_intrinsic_compute(name: &str) -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // The UAV the result is stored through, so the shader is otherwise ordinary.
    let uav = s.heap_handle(b, zero, false, false, (1, 0));
    let x = s.m.i32(1);
    // An intrinsic name the writer does not know, called with plausible
    // operands: the writer must refuse by name, not by shape.
    let r = s.op(b, name, Attr::ReadOnly, s.t.i32, 0, &[x]);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, r, r, r, r, r, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// A compute shader that writes one texel through a heap handle:
/// `textureStore.f32(heap[0], 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0xF)` with the
/// handle annotated kind 7 (`Texture2DArray`).
///
/// The store's target is the heap's **storage** array (set 2 binding 3), not
/// the sampled array the handle points into -- `OpImageWrite` rejects a
/// `sampled = 1` image, which is why this refused `Intrinsic` before the
/// storage heap existed. The coordinate carries three components (x, y,
/// slice), matching the lowering's padded layout.
#[cfg(test)]
pub(crate) fn heap_texture_store_compute() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // The 2D-array texture at heap slot 0: resource kind 7.
    let image = s.heap_handle(b, zero, false, false, (7, 0));
    let u = s.m.f32(0.0f32.to_bits());
    let mask = s.m.i8(0xF);
    s.op(
        b,
        "textureStore.f32",
        Attr::NoUnwind,
        s.t.void,
        67,
        &[image, zero, zero, zero, u, u, u, u, mask],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// A compute shader whose only arithmetic is an unsigned max
/// (`binary.i32` DXIL 39, `u0[0] = max(7, 5)`).
///
/// The shape is the lowering's own use (`lower.rs:8396`): it names the
/// result `most` and subtracts a view shift from it. Before the mapping,
/// 39 refused `Intrinsic` -- every module that measured a shifted raw view
/// had no SPIR-V.
#[cfg(test)]
pub(crate) fn umax_compute() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    let seven = s.m.i32(7);
    let five = s.m.i32(5);
    let most = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[seven, five]);
    let uav = s.root_uav_handle(0);
    let undef = s.m.undef(s.t.i32);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, undef, most, most, most, most, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

/// A compute shader that emits one group barrier, for the writer's test.
///
/// The barrier is a **void** call (`dx.op.barrier`, opcode 80, one operand:
/// the meeting mode `1 | 8`), exactly as the lowering emits it at
/// `lower.rs:5243`. The `unknown_intrinsic_compute` helper cannot be reused
/// here because it calls the intrinsic as a *value* (`Attr::ReadOnly, s.t.i32`)
/// and stores its result; a barrier has no result, so a store that depends on
/// its id would fail for the wrong reason. This module stores a constant
/// instead, so the only thing being tested is the barrier arm.
#[cfg(test)]
pub(crate) fn barrier_compute() -> Result<Vec<u8>, writer::Unwritable> {
    use crate::emit::bitcode::{Attr, Module, Term};
    use crate::emit::spirv::writer::{write, Stage};
    use crate::ir::{Block, Exit, Program};

    let mut s = crate::emit::shader::Shader::new(false);
    let b = s.entry;
    let zero = s.m.i32(0);
    // A root UAV, so the storage-buffer pointer the store needs is set up
    // (the `rawBufferStore` arm reads `res.storage_i32_ptr`).
    let uav = s.root_uav_handle(0);
    // The barrier, exactly as the lowering emits it: opcode 80, one operand,
    // the meeting mode. `MEETING_MODE` is 1 | 8.
    let mode = s.m.i32(1 | 8);
    s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
    // A store of a constant, so the module has a real instruction after the
    // barrier and a valid stage, without depending on the barrier's (void)
    // result.
    let one = s.m.i32(1);
    let all = s.m.i8(3);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[uav, zero, one, one, one, one, one, all, align],
    );
    s.m.terminate(b, Term::Ret);

    let m: Module = s.m;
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
    write(&m.view(), &flow, Stage::Compute { threads: [1, 1, 1] }, &[], &[], 0)
}

#[cfg(test)]
mod meta_tests {
    use super::{shader_meta, ScalarKind, VertexInput};

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Hand-assembled module fragment: header + decorations + variables.
    /// %10 Input loc 0, %11 Input loc 2, %12 Input BuiltIn (no Location),
    /// %13 Output loc 0, %14 Output BuiltIn FragDepth (no Location),
    /// %15 UniformConstant set 1 binding 3075 (texture UAV slot 3),
    /// %16 UniformConstant set 1 binding 2048 (buffer UAV — not counted),
    /// %17 UniformConstant set 2 binding 3075 (wrong set — not counted).
    #[test]
    fn shader_meta_counts_locations_and_texture_uav_slots() {
        const OP_VARIABLE: u32 = 59;
        const OP_DECORATE: u32 = 71;
        const DEC_LOCATION: u32 = 30;
        const DEC_BINDING: u32 = 33;
        const DEC_DESCRIPTOR_SET: u32 = 34;
        const DEC_BUILTIN: u32 = 11;
        let inst = |op: u32, ops: &[u32]| -> Vec<u32> {
            let mut v = vec![op | ((ops.len() as u32 + 1) << 16)];
            v.extend_from_slice(ops);
            v
        };
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 0, 0]; // header
        for (id, class) in [
            (10u32, 1u32),
            (11, 1),
            (12, 1),
            (13, 3),
            (14, 3),
            (15, 0),
            (16, 0),
            (17, 0),
        ] {
            words.extend(inst(OP_VARIABLE, &[2, id, class]));
        }
        words.extend(inst(OP_DECORATE, &[10, DEC_LOCATION, 0]));
        words.extend(inst(OP_DECORATE, &[11, DEC_LOCATION, 2]));
        words.extend(inst(OP_DECORATE, &[12, DEC_BUILTIN, 42])); // VertexIndex
        words.extend(inst(OP_DECORATE, &[13, DEC_LOCATION, 0]));
        words.extend(inst(OP_DECORATE, &[14, DEC_BUILTIN, 22])); // FragDepth
        for id in [15u32, 16, 17] {
            words.extend(inst(OP_DECORATE, &[id, DEC_DESCRIPTOR_SET, 1]));
        }
        words.extend(inst(OP_DECORATE, &[17, DEC_DESCRIPTOR_SET, 2]));
        words.extend(inst(OP_DECORATE, &[15, DEC_BINDING, 3075]));
        words.extend(inst(OP_DECORATE, &[16, DEC_BINDING, 2048]));
        words.extend(inst(OP_DECORATE, &[17, DEC_BINDING, 3075]));
        // The fixture's OP_VARIABLEs all name result type 2, so %2 is the
        // pointer type; make its pointee the f32 type (%20), and give %11 a
        // Component 1 (second scalar of location 2). Type words are appended
        // after the variables on purpose — the scan is order-free.
        const OP_TYPE_FLOAT: u32 = 22;
        const OP_TYPE_POINTER: u32 = 23;
        const DEC_COMPONENT: u32 = 29;
        words.extend(inst(OP_TYPE_FLOAT, &[20, 32])); // %20 = float 32
        words.extend(inst(OP_TYPE_POINTER, &[2, 1, 20])); // %2 = ptr Input %20
        words.extend(inst(OP_DECORATE, &[11, DEC_COMPONENT, 1]));
        let meta = shader_meta(&words_to_bytes(&words));
        assert_eq!(meta.vertex_input_count, 2);
        assert_eq!(meta.colour_outputs, 1);
        assert_eq!(meta.texture_uav_slots, vec![3]);
        assert_eq!(
            meta.vertex_inputs,
            vec![
                VertexInput {
                    location: 0,
                    component: 0,
                    kind: ScalarKind::Float(32),
                },
                VertexInput {
                    location: 2,
                    component: 1,
                    kind: ScalarKind::Float(32),
                },
            ]
        );
        // Empty / malformed input gives zero meta, never a panic.
        assert_eq!(shader_meta(&[]), Default::default());
        assert_eq!(shader_meta(&[1, 2, 3]), Default::default());
    }
}
