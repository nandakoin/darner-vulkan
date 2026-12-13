//! The SPIR-V writer: a built [`Module`] turned into a Vulkan module.
//!
//! # Where this sits
//!
//! [`super::shader`] builds a [`Module`] through one interface — `void`, `int`,
//! `float`, `ptr`, `named_struct`, `function`, `new_block`, `bin`, `cast`,
//! `cmp`, `load`, `store`, `phi`, `terminate` and the rest — and the interface
//! is a small, GPU-neutral instruction set ([`crate::emit::bitcode::Op`]). Two sinks
//! consume it:
//!
//! * [`crate::emit::bitcode::Module::write`] — LLVM 3.7 bitcode for DXIL, the D3D12
//!   host's shaders;
//! * this module — SPIR-V, the Vulkan host's.
//!
//! The front half is shared. Only the encoding differs, which is why the port
//! is a writer and not a second translator.
//!
//! # The one thing the DXIL sink never needed
//!
//! LLVM accepts a raw CFG; SPIR-V does not. Before a single instruction is
//! written, [`super::structure`] derives the nested regions — `OpSelectionMerge`
//! at every two-way branch, `OpLoopMerge` at every loop header — and the order
//! in which blocks are emitted so those regions are contiguous. A program the
//! structurer refuses is refused here too: this writer returns
//! `Err(Refusal)` rather than emitting a module the driver would reject.
//!
//! # What is deliberately not here yet
//!
//! This writes the *instruction* half of a shader: a `main` whose body is the
//! lowered console instructions, with structured control flow and phis. It does
//! **not** yet write the resource interface — bindings, push constants, the
//! bindless descriptor arrays, the entry-point interface. Those depend on the
//! host binding model (the other DeepSeek's descriptor work) and are the next
//! step. A module from here has no descriptors, so it is a *compute kernel with
//! no resources*, which is exactly what is needed to prove the encoder and the
//! structurer end to end on the GPU before the interface is attached.
//!
//! # Layout of a SPIR-V module
//!
//! ```text
//!   header (5 words: magic, version, generator, bound, reserved)
//!   capabilities and extensions
//!   OpMemoryModel
//!   OpEntryPoint, OpExecutionMode
//!   type declarations, then constant declarations
//!   function declarations, then the function definitions
//! ```
//!
//! Ids are allocated in one pass up front, because SPIR-V refers forward as
//! well as back (`OpPhi` names a value in a block not yet written, and a type
//! names a type declared later). The bound in the header is the next free id.

use crate::emit::bitcode::{Bin, Cast, Const, Op, Rmw, Term, Ty, TypeDef, V};
use super::structure::{Flow, Node, Refusal};

// ---- SPIR-V words --------------------------------------------------------

/// `0x07230203`, little-endian: the first word of every SPIR-V module.
const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5, the version the Vulkan 1.3 floor (`device.rs`'s
/// `API_VERSION_1_3`) admits. 1.5 over 1.3 because `OpGroupNonUniformBroadcast`
/// takes a runtime lane id only from 1.5 on ("before SPIR-V 1.5, Id must be a
/// constant instruction" — spirv-val), which is what `waveReadLaneAt` with a
/// `waveGetLaneIndex`-derived lane needs; the subgroup capabilities this
/// already used are clean at 1.5. 1.6 would force a newer driver than the
/// floor allows.
const VERSION: u32 = (1 << 16) | (5 << 8);
/// The generator word: the low 16 bits are a tool id, the high 16 a version.
/// Zero is "unknown", which is honest — this is not a registered tool.
const GENERATOR: u32 = 0;

// Opcodes, from the SPIR-V specification's instruction table.
//
// Every number here was derived by assembling a probe with `spirv_tools` and
// reading the word back, never recalled -- a recalled cast table was wrong by
// 1-4 for weeks (`9537277`). Some entries are therefore present *before* the
// code that uses them, and a few are the correct spelling of a case the
// lowering does not currently emit (`S_MOD`, `IMAGE_QUERY_SIZE` for a storage
// image's `getDimensions`, `NON_UNIFORM`). Keeping them is deliberate: the
// verified value is the expensive part, and deleting it invites the next
// person to guess it again. So the module allows dead code rather than
// shedding the table.
#[allow(dead_code)]
mod op {
    pub const NOP: u32 = 0;
    pub const EXT_INST_IMPORT: u32 = 11;
    /// `OpExtInst`: one `GLSL.std.450` extended instruction.
    pub const EXT_INST: u32 = 12;
    /// `OpExtension`: an extension the module uses.
    pub const EXTENSION: u32 = 10;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    /// `OpControlBarrier`: a workgroup barrier. Three operands, all ids of
    /// 32-bit integer constants: execution scope, memory scope, memory
    /// semantics. This is what DXIL's `dx.op.barrier` (opcode 80) becomes --
    /// our lowering emits that for every LDS meeting and every wave-split
    /// point (`lower.rs:5243/7094/7267`), and until this arm existed the
    /// writer refused the whole module (`Unwritable::Unknown("barrier")`), so
    /// every barrier-bearing compute shader produced no SPIR-V at all.
    pub const CONTROL_BARRIER: u32 = 224;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_ARRAY: u32 = 28;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_IMAGE: u32 = 25;
    pub const TYPE_SAMPLER: u32 = 26;
    pub const TYPE_SAMPLED_IMAGE: u32 = 27;
    /// `OpSampledImage`: combine an image and a sampler into the value a sample
    /// instruction takes. Assembler-derived (wordcount 5: result type, result,
    /// image, sampler). Needed because a title's sampler index is a *runtime*
    /// value (`lower.rs:12983` passes `[h, sh]`), so the sampler cannot be baked
    /// into the descriptor at the image's index.
    pub const SAMPLED_IMAGE: u32 = 86;
    /// `OpTypeVector`.
    pub const TYPE_VECTOR: u32 = 23;
    /// `OpCompositeExtract`.
    pub const COMPOSITE_EXTRACT: u32 = 81;
    /// `OpCompositeInsert` (assembler-derived).
    pub const COMPOSITE_INSERT: u32 = 82;
    /// `OpImage`: the image inside a sampled image.
    pub const IMAGE: u32 = 100;
    /// `OpImageSampleExplicitLod`: a sample at an explicit level. A compute
    /// stage has no derivatives, so it must use this with `Lod 0`.
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
/// `OpImageSampleImplicitLod` (95 is `OpImageFetch`; 98 per the SPIR-V
/// grammar, assembler-derived): a sample at the computed level plus a
/// `Bias` image operand (0x1). Used by `sampleBias` in a fragment stage.
pub const IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 98;
    /// `OpImageSampleDrefExplicitLod`: a depth comparison at an explicit level.
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 90;
    /// `OpImageGather`: four texels gathered around a coordinate.
    pub const IMAGE_GATHER: u32 = 96;
    /// `OpImageFetch`: one texel read at an integer coordinate (a `textureLoad`).
    pub const IMAGE_FETCH: u32 = 95;
    /// `OpImageWrite`: one texel written at an integer coordinate (a
    /// `textureStore`).
    pub const IMAGE_WRITE: u32 = 99;
    /// `OpImageQuerySizeLod`: the size of an image at a given level, as a
    /// `uvec2`/`uvec3` (a `getDimensions` of a sampled image).
    pub const IMAGE_QUERY_SIZE_LOD: u32 = 103;
    /// `OpImageQuerySize`: the size of a storage image (a `getDimensions` of a
    /// UAV).
    pub const IMAGE_QUERY_SIZE: u32 = 104;
    /// `OpImageQueryLevels`: the number of mip levels.
    pub const IMAGE_QUERY_LEVELS: u32 = 106;
    /// `OpImageQueryLod`: the clamped mipmap layer and the implicit level
    /// of detail of a hypothetical sample (`calculateLOD.f32`, fragment
    /// only; spirv.h opcode 105, grammar-verified).
    pub const IMAGE_QUERY_LOD: u32 = 105;
    /// `OpImage`'s `Dim` operand for a 2D image (`Dim::Dim2D` = 1).
    pub const DIM_2D: u32 = 1;
    /// `OpGroupNonUniformAny`: true if any active lane's predicate is true.
    pub const GROUP_NON_UNIFORM_ANY: u32 = 334;
    /// `OpGroupNonUniformAll`: true if every active lane's predicate is true.
    pub const GROUP_NON_UNIFORM_ALL: u32 = 335;
    /// `OpGroupNonUniformBroadcast`: the value one named lane holds.
    pub const GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
    /// `OpGroupNonUniformBroadcastFirst`: the value the first active lane holds.
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;
    /// `OpGroupNonUniformBallot`: the lane-activity mask as a uvec4 (a
    /// `waveActiveBallot`).
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 339;
    /// `OpGroupNonUniformQuadBroadcast`: lane `index` of this lane's quad (a
    /// `quadReadLaneAt`).
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
    /// `OpGroupNonUniformQuadSwap`: a quad exchange across x/y/diagonal.
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
    /// `OpGroupNonUniformIAdd`: a wave-wide integer sum (a `Reduce` group op).
    pub const GROUP_NON_UNIFORM_IADD: u32 = 349;
    /// `OpGroupNonUniformFAdd`: a wave-wide float sum.
    pub const GROUP_NON_UNIFORM_FADD: u32 = 350;
    /// `OpGroupNonUniformSMin`: a wave-wide signed minimum.
    pub const GROUP_NON_UNIFORM_SMIN: u32 = 353;
    /// `OpGroupNonUniformUMin`: a wave-wide unsigned minimum.
    pub const GROUP_NON_UNIFORM_UMIN: u32 = 354;
    /// `OpGroupNonUniformFMin`: a wave-wide float minimum.
    pub const GROUP_NON_UNIFORM_FMIN: u32 = 355;
    /// `OpGroupNonUniformSMax`: a wave-wide signed maximum.
    pub const GROUP_NON_UNIFORM_SMAX: u32 = 356;
    /// `OpGroupNonUniformUMax`: a wave-wide unsigned maximum.
    pub const GROUP_NON_UNIFORM_UMAX: u32 = 357;
    /// `OpGroupNonUniformFMax`: a wave-wide float maximum.
    pub const GROUP_NON_UNIFORM_FMAX: u32 = 358;
    /// `OpGroupNonUniformBitwiseAnd`: a wave-wide bitwise and.
    pub const GROUP_NON_UNIFORM_BITWISE_AND: u32 = 359;
    /// `OpGroupNonUniformBitwiseOr`: a wave-wide bitwise or.
    pub const GROUP_NON_UNIFORM_BITWISE_OR: u32 = 360;
    /// `OpGroupNonUniformBitwiseXor`: a wave-wide bitwise exclusive or.
    pub const GROUP_NON_UNIFORM_BITWISE_XOR: u32 = 361;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const VARIABLE: u32 = 59;
    pub const CONSTANT_TRUE: u32 = 41;
    pub const CONSTANT_FALSE: u32 = 42;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_COMPOSITE: u32 = 44;
    pub const CONSTANT_NULL: u32 = 46;
    pub const UNDEF: u32 = 1;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_PARAMETER: u32 = 55;
    pub const FUNCTION_END: u32 = 56;
    pub const FUNCTION_CALL: u32 = 57;
    pub const LABEL: u32 = 248;
    pub const RETURN: u32 = 253;
    pub const RETURN_VALUE: u32 = 254;
    pub const UNREACHABLE: u32 = 258;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LOOP_MERGE: u32 = 246;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const PHI: u32 = 245;
    pub const I_ADD: u32 = 128;
    pub const I_SUB: u32 = 130;
    pub const I_MUL: u32 = 132;
    pub const U_DIV: u32 = 134;
    pub const S_DIV: u32 = 135;
    pub const U_MOD: u32 = 137;
    pub const S_REM: u32 = 138;
    pub const S_MOD: u32 = 139;
    /// `OpSNegate`: the integer negation of `unary.i32` (DXIL 30).
    pub const S_NEGATE: u32 = 126;
    /// `OpBitCount`: the population count of `unaryBits.i32` (DXIL 31).
    pub const BIT_COUNT: u32 = 205;
    pub const SHIFT_LEFT: u32 = 196;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    pub const BITWISE_AND: u32 = 199;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_XOR: u32 = 198;
    /// `OpLogicalOr`/`OpLogicalAnd` (assembler-derived): the bool forms of
    /// `Bin::Or`/`Bin::And`. There is no `OpLogicalXor` in core SPIR-V --
    /// bool-xor is `OpLogicalNotEqual` (165), spelled out in `bin_opcode`.
    pub const LOGICAL_OR: u32 = 166;
    pub const LOGICAL_AND: u32 = 167;
    pub const LOGICAL_NOT_EQUAL: u32 = 165;
    pub const F_ADD: u32 = 129;
    pub const F_SUB: u32 = 131;
    pub const F_MUL: u32 = 133;
    pub const F_DIV: u32 = 136;
    pub const I_EQUAL: u32 = 170;
    pub const I_NOT_EQUAL: u32 = 171;
    pub const U_GREATER_THAN: u32 = 172;
    pub const S_GREATER_THAN: u32 = 173;
    pub const U_GREATER_THAN_EQUAL: u32 = 174;
    pub const S_GREATER_THAN_EQUAL: u32 = 175;
    pub const U_LESS_THAN: u32 = 176;
    pub const S_LESS_THAN: u32 = 177;
    pub const U_LESS_THAN_EQUAL: u32 = 178;
    pub const S_LESS_THAN_EQUAL: u32 = 179;
    pub const F_ORD_EQUAL: u32 = 180;
    pub const F_UNORD_EQUAL: u32 = 181;
    /// `OpFOrdNotEqual` (spirv.h 182): ordered not-equal (`pred::ONE`).
    pub const F_ORD_NOT_EQUAL: u32 = 182;
    /// `OpFUnordNotEqual` (spirv.h 183): unordered not-equal.
    pub const F_UNORD_NOT_EQUAL: u32 = 183;
    /// `OpIsNan` (spirv.h 156): NaN test, one operand (`pred::ORD`/`UNO`).
    pub const IS_NAN: u32 = 156;
    /// `OpLogicalNot` (spirv.h 168): negation of a bool (`pred::ORD` leg).
    pub const LOGICAL_NOT: u32 = 168;
    pub const F_ORD_LESS_THAN: u32 = 184;
    pub const F_UNORD_LESS_THAN: u32 = 185;
    pub const F_ORD_GREATER_THAN: u32 = 186;
    pub const F_UNORD_GREATER_THAN: u32 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u32 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u32 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u32 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u32 = 191;
    pub const SELECT: u32 = 169;
    // The cast opcodes, all re-derived from the assembler (they had been off by
    // one or more: `ConvertFToU` is 109, not 110, and the whole float<->int
    // family shifted). Getting one wrong miscompiles every cast that uses it.
    pub const S_CONVERT: u32 = 114;
    pub const U_CONVERT: u32 = 113;
    pub const F_CONVERT: u32 = 115;
    pub const BITCAST: u32 = 124;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_F_TO_U: u32 = 109;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ATOMIC_I_INCREMENT: u32 = 234;
    pub const ATOMIC_EXCHANGE: u32 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u32 = 230;
    pub const ATOMIC_I_ADD: u32 = 234;
    /// `OpAtomicISub` (spirv.core.grammar.json `opcode` 235): the signed
    /// subtract form of an `atomicrmw sub`, from `ds_sub_u32`.
    pub const ATOMIC_I_SUB: u32 = 235;
    pub const ATOMIC_S_MIN: u32 = 236;
    pub const ATOMIC_U_MIN: u32 = 237;
    pub const ATOMIC_S_MAX: u32 = 238;
    pub const ATOMIC_U_MAX: u32 = 239;
    pub const ATOMIC_AND: u32 = 240;
    pub const ATOMIC_I_OR: u32 = 241;
    pub const ATOMIC_XOR: u32 = 242;
}

// Execution models and modes.
const MODEL_GL_COMPUTE: u32 = 5;
const MODEL_GL_FRAGMENT: u32 = 4;
const MODEL_GL_VERTEX: u32 = 0;
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
/// The `DepthReplacing` execution mode (spirv.hpp `ExecutionModeDepthReplacing`
/// = 12), required when a fragment shader writes `BuiltIn FragDepth`.
const MODE_DEPTH_REPLACING: u32 = 12;

// Capabilities.
const CAP_SHADER: u32 = 1;
/// `ImageQuery`: `OpImageQuerySizeLod`/`OpImageQuerySize`/`OpImageQueryLevels`,
/// from a `getDimensions` (assembler-derived).
const CAP_IMAGE_QUERY: u32 = 50;
const CAP_INT8: u32 = 39;
const CAP_INT16: u32 = 22;
const CAP_INT64: u32 = 11;
/// `Int64Atomics`: an atomic on a 64-bit integer, from `atomicBinOp.i64` /
/// `atomicCompareExchange.i64`.
const CAP_INT64_ATOMICS: u32 = 12;
const CAP_FLOAT16: u32 = 9;
/// `Float64`: a 64-bit float (`OpTypeFloat 64`), from `makeDouble`/`splitDouble`.
const CAP_FLOAT64: u32 = 10;
/// `VK_EXT_descriptor_indexing`'s runtime array of descriptors, needed by the
/// bindless heaps later. Declared only when a runtime array of resources is
/// actually emitted, since declaring a capability the module does not use is a
/// validation warning.
const CAP_RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
/// `ShaderNonUniform`: required by the `NonUniform` decoration (5300), which
/// every descriptor-heap access chain carries. Same numeric family as the
/// decoration -- both come from `VK_EXT_descriptor_indexing`.
///
/// **This one capability is sufficient; the `*ArrayNonUniformIndexing` family is
/// not required.** That was measured, not assumed: an assembled module with a
/// `NonUniform` access chain into a runtime array of sampled images validates
/// under `ShaderNonUniform` alone, and also validates with the extra capability,
/// and also validates with only the extra one. So `spirv-val` treats them as
/// permissive rather than mandatory, and this module declares the one that
/// `NonUniform` itself needs.
///
/// Two things worth recording, because a recollection of them was wrong:
/// there is **no** `ImageArrayNonUniformIndexing` and **no**
/// `SamplerArrayNonUniformIndexing` -- the assembler rejects both names. The
/// combined case is `SampledImageArrayNonUniformIndexing` (5307), and the others
/// are `StorageImageArray` (5309), `UniformTexelBufferArray` (5311) and
/// `StorageTexelBufferArray` (5312). All four were read out of the assembler,
/// not remembered.
///
/// If a future shader needs one of them -- a `NonUniform` index into a
/// **storage** image array, say -- the capability is the documented way to say
/// so, and adding it is cheap. It is not needed for the sampled path.
const CAP_SHADER_NON_UNIFORM: u32 = 5301;
/// `GroupNonUniform`: the base capability for the `OpGroupNonUniform*` wave
/// intrinsics (a subgroup-wide operation).
const CAP_GROUP_NON_UNIFORM: u32 = 61;
/// `GroupNonUniformVote`: `OpGroupNonUniformAny` / `OpGroupNonUniformAll`.
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
/// `GroupNonUniformBallot`: `OpGroupNonUniformBroadcast` /
/// `OpGroupNonUniformBroadcastFirst` (a lane reading another lane's value).
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
/// `GroupNonUniformArithmetic`: the `OpGroupNonUniform{Add,Min,Max,Bitwise*}`
/// reductions (`waveActiveOp` / `waveActiveBit`).
const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
/// `GroupNonUniformQuad`: the quad operations `OpGroupNonUniformQuadBroadcast` /
/// `QuadSwap` (`quadReadLaneAt`).
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
/// `StorageImageWriteWithoutFormat`: writing a storage image whose format is
/// `Unknown` (a typed texture UAV a `textureStore` writes).
const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
/// `Sampled1D`: required by a `Dim=1D` sampled image (`OpTypeImage`
/// operand 3). Assembler-derived.
const CAP_SAMPLED_1D: u32 = 43;
/// `Image1D`: required by a `Dim=1D` storage image (`OpImageWrite` on a
/// 1D storage image: "Capability Image1D is required to access storage
/// image"). Grammar header `SpvCapabilityImage1D = 44` (spirv-headers
/// unified1 `spirv.h`, spirv-tools-sys 0.13.3).
const CAP_IMAGE_1D: u32 = 44;
/// `SampleRateShading`: required by a `Sample`-decorated fragment input
/// (assembler-derived).
const CAP_SAMPLE_RATE_SHADING: u32 = 35;
/// The `GroupOperation` operand value `Reduce` (0): a wave-wide reduction.
const GROUP_OPERATION_REDUCE: u32 = 0;
/// The `GroupOperation` operand value `ExclusiveScan` (2): a wave-wide prefix
/// that excludes the lane itself (`wavePrefixOp`).
const GROUP_OPERATION_EXCLUSIVE_SCAN: u32 = 2;
/// The `Scope` operand value `Subgroup` (3), the scope every wave intrinsic
/// operates at.
const SCOPE_SUBGROUP: u32 = 3;
/// The `Scope` operand value `Workgroup` (2): the scope a group barrier
/// (`dx.op.barrier`) synchronises. Every thread in the workgroup arrives, and
/// memory at this scope is made visible to all of them.
const SCOPE_WORKGROUP: u32 = 2;
/// The `Memory Semantics` a group barrier carries: `WorkgroupMemory` (0x100)
/// makes the LDS writes visible, and `AcquireRelease` (8) orders them. Per the
/// SPIR-V spec, at most one of `Acquire`/`Release`/`AcquireRelease` may be set,
/// so this is `AcquireRelease` alone — not `Acquire | Release`, which the
/// validator rejects as two bits in the same group.
const SEMANTICS_WORKGROUP_ACQUIRE_RELEASE: u32 = 0x100 | 0x8;

// Decorations, from the SPIR-V specification's decoration table.
//
// As with the opcode table above: a verified number is the expensive part, so
// entries the lowering does not emit yet (`BUILT_IN` for a built-in variable's
// decoration, `NON_UNIFORM` for a non-uniform index) stay rather than inviting
// a guess later.
#[allow(dead_code)]
mod dec {
    pub const BLOCK: u32 = 2;
    pub const BUFFER_BLOCK: u32 = 3;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const NON_UNIFORM: u32 = 5300;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const BINDING: u32 = 33;
    pub const OFFSET: u32 = 35;
    pub const LOCATION: u32 = 30;
    // `Component` is 31. 29 is `Stream` -- a geometry-stream decoration that
    // needs the `GeometryStreams` capability -- so writing 29 here turned every
    // multi-component I/O variable into an invalid module (`OpDecorate %v
    // Stream <col>`). Verified against SPIRV-Headers `spirv.hpp`
    // (`DecorationComponent = 31`, `DecorationStream = 29`).
    pub const COMPONENT: u32 = 31;
    // Interpolation decorations, assembler-derived (`spirv.hpp`):
    // `NoPerspective` 13, `Flat` 14, `Centroid` 16, `Sample` 17.
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const FLAT: u32 = 14;
    pub const CENTROID: u32 = 16;
    pub const SAMPLE: u32 = 17;
}

// Storage classes.
const SC_UNIFORM_CONSTANT: u32 = 0;
/// No variable is emitted in the `Uniform` class any more (the root CBV is a
/// `StorageBuffer`); kept for the null-class legality test.
#[allow(dead_code)]
const SC_UNIFORM: u32 = 2;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PUSH_CONSTANT: u32 = 9;
/// The `Input` storage class, used only by the built-in lane-id variable.
const SC_INPUT: u32 = 1;
/// The `Output` storage class, used by pixel-shader output variables.
const SC_OUTPUT: u32 = 3;
/// The `Workgroup` storage class (spirv.hpp `StorageClassWorkgroup` = 4):
/// group-shared memory (DXIL address space 3).
const SC_WORKGROUP: u32 = 4;
/// The `Private` storage class (6): a module-scope variable that is not a
/// descriptor — the lowering's constant tables (DXIL space 0). `UniformConstant`
/// (0) is for opaque handles only; a struct/array there is INVALID.
const SC_PRIVATE: u32 = 6;

/// The `BuiltIn` decoration and the `SubgroupLocalInvocationId` built-in it
/// names: the lane's index within its subgroup (`waveGetLaneIndex`).
const DEC_BUILTIN: u32 = 11;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
/// The compute thread-id built-ins, both `uvec3`: the workgroup's id
/// (`groupId.i32`) and the invocation's id within it (`threadIdInGroup.i32`).
/// Both numbers taken from the assembler.
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
/// `BuiltIn HelperInvocation` (23, spirv.hpp): whether the fragment
/// invocation is a helper invocation (`isHelperLane.i1`, fragment only).
const BUILTIN_HELPER_INVOCATION: u32 = 23;
/// `BuiltIn BaryCoordKHR` (5286) and `BaryCoordNoPerspKHR` (5287),
/// spirv.hpp-verified: the perspective / no-perspective barycentric
/// coordinates of `SV_Barycentrics` (kind 28) as one `vec3<f32>` input.
const BUILTIN_BARY_COORD: u32 = 5286;
const BUILTIN_BARY_COORD_NO_PERSP: u32 = 5287;
/// `FragmentBarycentricKHR` capability (5284, spirv.hpp), required with the
/// barycentric built-ins above.
const CAP_FRAGMENT_BARYCENTRIC: u32 = 5284;

/// The descriptor set that holds the bindless heaps (`descriptor.rs`'s
/// `SET_HEAPS`), and the bindings inside it: the buffer heap (`HEAP_VIEWS` = 0,
/// `STORAGE_BUFFER`), the sampler heap (`HEAP_SAMPLERS` = 1) and the
/// sampled-image heap (`HEAP_IMAGES` = 2). The storage-image heap is binding 3.
const SET_HEAPS: u32 = 2;
const HEAP_VIEWS: u32 = 0;
const HEAP_IMAGES: u32 = 2;
const HEAP_SAMPLERS: u32 = 1;
/// The heap's storage images (`STORAGE_IMAGE`), the descriptors a heap
/// `textureStore` writes. A separate binding from [`HEAP_IMAGES`] because
/// the descriptor type differs (one binding, one type).
const HEAP_UAV_IMAGES: u32 = 3;

/// The guaranteed push-constant budget in bytes (`maxPushConstantsSize` is at
/// least 128, and 256 on the RTX 5070 Ti). The user-data block is sized to it;
/// anything larger goes through a device-address buffer instead.
const MAX_PUSH: u32 = 256;

// Addressing and memory model.
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL: u32 = 1;

/// A word-level SPIR-V writer. Instructions are a leading word (word count in
/// the high 16 bits, opcode in the low 16) followed by its operands.
#[derive(Default)]
struct Words {
    out: Vec<u32>,
}

impl Words {
    fn word(&mut self, w: u32) {
        self.out.push(w);
    }

    /// Writes one instruction: `opcode` and its `operands`.
    fn inst(&mut self, opcode: u32, operands: &[u32]) {
        let count = (operands.len() + 1) as u32;
        self.out.push((count << 16) | opcode);
        self.out.extend_from_slice(operands);
    }

    /// Writes an instruction with a result type and result id: the layout every
    /// value-producing instruction uses (`OpTypeX`, `OpConstant`, `OpIAdd`, …).
    fn result(&mut self, opcode: u32, ty: u32, id: u32, operands: &[u32]) {
        let count = (operands.len() + 3) as u32;
        self.out.push((count << 16) | opcode);
        self.out.push(ty);
        self.out.push(id);
        self.out.extend_from_slice(operands);
    }
}

/// The id allocated to a value or a type. SPIR-V ids start at 1; 0 means
/// "none" (an optional operand that is absent).
type Id = u32;

/// Allocates ids so that every reference, forward or back, has a target before
/// the body is written.
struct Ids {
    next: u32,
}

impl Ids {
    fn new() -> Ids {
        Ids { next: 1 }
    }
    fn take(&mut self) -> Id {
        let id = self.next;
        self.next += 1;
        id
    }
    fn bound(&self) -> u32 {
        self.next
    }
}

/// Why a module could not be written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Unwritable {
    /// The structurer refused: the CFG has no SPIR-V structured form.
    Unstructured(Refusal),
    /// An instruction this writer does not encode yet. The name says which,
    /// so a refusal is a log line rather than a mystery.
    Unsupported(&'static str),
    /// A `dx.op` call. These are DirectX intrinsics with no SPIR-V equivalent;
    /// each has to be lowered to a Vulkan operation by name, and that mapping
    /// is not written yet.
    ///
    /// This variant is the *generic* refusal: some piece of module state the
    /// lowering needs (a type id, a constant, a scope) was absent. The
    /// catch-all arm names the intrinsic instead, with [`Unwritable::Unknown`],
    /// because "which intrinsic" is the only question worth asking there.
    Intrinsic,
    /// An intrinsic the writer has no arm for at all. The name is the `dx.op`
    /// name the corpus used, so the refusal says *what to implement* rather than
    /// merely that something was not implemented.
    ///
    /// Owned rather than `&'static str`: the name is read out of the module,
    /// which the writer only borrows for the length of the call.
    Unknown(String),
    /// The writer panicked on this module. Caught at the sink boundary
    /// (`spirv::translate_module`) so a bug here can never unwind through the
    /// shared `emit()` and take the DXIL path down with it.
    Internal(&'static str),
}

/// Which shader stage `main` runs as, for the entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    Compute { threads: [u32; 3] },
    Vertex,
    Fragment,
}

/// Writes the built `module` as SPIR-V, structured by `flow`.
///
/// `flow` must come from [`super::structure::structure`] over the same program
/// the module was built from. A `flow` with a refusal is reported, not ignored.
///
/// `inputs`/`outputs` are the stage signature the `loadInput`/`storeOutput`
/// calls index into (the lowering's `Parts`): `loadInput`'s first operand is
/// the **element index**, not a location, so the writer resolves each element
/// to its register row, system-value built-in, and interpolation here.
///
/// `static_samplers` is the number of immediate samplers (`s<n>`) the stage
/// declares (`HostShader.samplers.len()`): the host builds set 0 binding 0 as
/// an immutable sampler array of exactly that length (`descriptor.rs`), so
/// the shader's `OpTypeArray` must match it or the layout and the shader
/// disagree. Zero when the shader uses no immediate sampler.
pub(crate) fn write(
    module: &crate::emit::bitcode::View<'_>,
    flow: &Flow,
    stage: Stage,
    inputs: &[crate::emit::container::SigElement],
    outputs: &[crate::emit::container::SigElement],
    static_samplers: u32,
) -> Result<Vec<u8>, Unwritable> {
    if let Some(refusal) = &flow.refused {
        return Err(Unwritable::Unstructured(refusal.clone()));
    }
    // Program block -> module block. `block_map` is filled by the lowering;
    // a hand-built module (tests) may leave it empty, in which case the two
    // index spaces coincide. Every program-indexed lookup goes through this.
    let pmap = |program: usize| -> usize {
        module.block_map.get(program).copied().unwrap_or(program)
    };

    let mut ids = Ids::new();

    // ---- pass 1: allocate an id per type and per constant -----------------
    //
    // Types and constants are module-scope, so their ids are stable and can be
    // referenced from anywhere. `OpTypeVoid` and friends are emitted in this
    // order at the top of the module.
    let mut type_ids: Vec<Id> = Vec::with_capacity(module.types.len());
    for _ in module.types {
        type_ids.push(ids.take());
    }
    let mut const_ids: Vec<Id> = Vec::with_capacity(module.consts.len());
    for _ in module.consts {
        const_ids.push(ids.take());
    }
    // Global variables (group-shared memory / LDS) take an id each: they are
    // `OpVariable`s with `Workgroup` storage. Without this, a `V::Global`
    // operand in the body resolves to 0, which `spirv-val` rejects ("Id is 0").
    let mut global_ids: Vec<Id> = Vec::with_capacity(module.globals.len());
    for _ in module.globals {
        global_ids.push(ids.take());
    }

    // Function declarations take an id too (they are `OpFunction` with a body
    // that is empty), but the title's shaders call `dx.op` functions, which are
    // refused below, so no call target is emitted yet.

    // ---- pass 2: allocate an id per instruction result --------------------
    //
    // A void instruction has no result, so no id. Everything else gets one, in
    // the block order the structurer chose, so the body reads in id order.
    let mut inst_ids: Vec<Id> = vec![0; module.insts.len()];
    // First pass: structured blocks (in `flow.order`).
    for &b in &flow.order {
        if flow.redirect.iter().any(|r| r.join == b) {
            continue; // a synthetic join has no module block to allocate from
        }
        let mb = pmap(b);
        let block = &module.blocks[mb];
        for &i in block.phis.iter().chain(&block.body) {
            let inst = &module.insts[i as usize];
            if !module.is_void(inst.ty) && !is_handle_call(module, inst) {
                if inst_ids[i as usize] == 0 {
                    inst_ids[i as usize] = ids.take();
                }
            }
        }
    }
    // Second pass: module-only blocks (not in `flow.order`). These are blocks
    // the lowering created (latches, joins, edge blocks) that may be targeted
    // by structured blocks' terminators. Their instructions need ids too,
    // because their results may be referenced by phis or instructions in other
    // blocks. Without this, the referenced id is 0 or undefined.
    //
    // The set is built from *program* order entries only: synthetic join
    // indices (>= the program block count) coincide numerically with
    // module-only block indices when the lowering created extra blocks
    // (`pmap` falls back to identity for them), so including them would
    // wrongly claim those module blocks as structured and leave their
    // labels and instruction ids unwritten -- undefined forward references.
    let in_order: std::collections::HashSet<usize> = flow
        .order
        .iter()
        .filter(|&&b| !flow.redirect.iter().any(|r| r.join == b))
        .map(|&b| pmap(b))
        .collect();
    for b in 0..module.blocks.len() {
        if in_order.contains(&b) {
            continue;
        }
        let block = &module.blocks[b];
        for &i in block.phis.iter().chain(&block.body) {
            let inst = &module.insts[i as usize];
            if !module.is_void(inst.ty) && !is_handle_call(module, inst) && inst_ids[i as usize] == 0 {
                inst_ids[i as usize] = ids.take();
            }
        }
    }

    // A branch condition or any operand that resolves to id 0 is INVALID
    // SPIR-V ("Id is 0", corpus: 28 blocks in byte 16257604). The passes
    // above id every instruction listed in a block, so a 0 here means the
    // value's defining instruction stands in no block (or `value_id` has no
    // id for it: `V::Func`). Handle-call results are exempt — they carry no
    // SPIR-V value by design and their consumers never emit them as ids.
    {
        let check = |v: V| -> Result<(), Unwritable> {
            let bad = match v {
                V::Func(_) => true,
                V::Inst(i) => {
                    inst_ids[i as usize] == 0
                        && !module.is_void(module.insts[i as usize].ty)
                        && !is_handle_call(module, &module.insts[i as usize])
                }
                V::Const(i) => const_ids[i as usize] == 0,
                V::Global(i) => global_ids[i as usize] == 0,
            };
            if bad {
                Err(Unwritable::Unsupported("a value operand with no SPIR-V id"))
            } else {
                Ok(())
            }
        };
        for block in module.blocks.iter() {
            if let Some(Term::CondBr(c, _, _)) = block.term {
                check(c)?;
            }
            for &i in block.phis.iter().chain(&block.body) {
                let inst = &module.insts[i as usize];
                let mut operands: Vec<V> = Vec::new();
                let mut push = |v: V| operands.push(v);
                match &inst.op {
                    Op::Bin(_, a, b) => {
                        push(*a);
                        push(*b);
                    }
                    Op::Cast(_, a) => push(*a),
                    Op::Cmp(_, a, b) => {
                        push(*a);
                        push(*b);
                    }
                    Op::Select(a, b, c) => {
                        push(*a);
                        push(*b);
                        push(*c);
                    }
                    Op::Extract(a, _) => push(*a),
                    Op::Call(_, args) => {
                        for a in args {
                            push(*a);
                        }
                    }
                    Op::Phi(incoming) => {
                        for (v, _) in incoming {
                            push(*v);
                        }
                    }
                    Op::Gep(_, base, idxs) => {
                        push(*base);
                        for i in idxs {
                            push(*i);
                        }
                    }
                    Op::Load(a) => push(*a),
                    Op::Store(a, b) => {
                        push(*a);
                        push(*b);
                    }
                    Op::AtomicRmw(_, a, b) => {
                        push(*a);
                        push(*b);
                    }
                    Op::CmpXchg(a, b, c) => {
                        push(*a);
                        push(*b);
                        push(*c);
                    }
                }
                for v in operands {
                    check(v)?;
                }
            }
        }
    }

    // The resource kind of each descriptor-heap handle, keyed by its result id,
    // so `emit_intrinsic` knows whether a `createHandleFromHeap` reads the image
    // heap or the buffer heap. The kind comes from the `annotateHandle` that
    // wraps the handle (`intrinsics::heap_kinds`).
    let heap_kinds = super::intrinsics::heap_kinds(module);
    // The root-UAV slots a `textureStore` writes are textures, not buffers, so
    // their variable is a storage image at `ROOT_UAV_IMAGE_BASE + slot` rather
    // than a storage buffer at `ROOT_UAV_BASE + slot`.
    let texture_uavs = super::intrinsics::texture_uav_slots(module);
    let mut heap_kind_of: Vec<(Id, u32)> = Vec::new();
    for (&inst, &kind) in &heap_kinds {
        let id = inst_ids[inst as usize];
        if id != 0 {
            heap_kind_of.push((id, kind));
        }
    }
    // The image dims the shader samples through the descriptor heap: the
    // distinct `(Dim, arrayed)` pairs of its `createHandleFromHeap` handles whose
    // annotated kind is a texture (`intrinsics::image_dim`). Computed here, before
    // the capability section, because the heap needs `RuntimeDescriptorArray`.
    let mut image_dims: Vec<(u32, bool)> = Vec::new();
    for &kind in heap_kinds.values() {
        if let Some(dim) = super::intrinsics::image_dim(kind)
            && !image_dims.contains(&dim)
        {
            image_dims.push(dim);
        }
    }
    // The dims a heap `textureStore` writes: these need a **storage** array
    // at set 2 binding `HEAP_UAV_IMAGES`, beside the sampled array at binding
    // `HEAP_IMAGES` above. Keyed by the `createHandleFromHeap` instruction,
    // with its annotated kind (`intrinsics::heap_store_kinds`).
    let heap_store_kinds = super::intrinsics::heap_store_kinds(module);
    let mut store_dims: Vec<(u32, bool)> = Vec::new();
    for &kind in heap_store_kinds.values() {
        if let Some(dim) = super::intrinsics::image_dim(kind)
            && !store_dims.contains(&dim)
        {
            store_dims.push(dim);
        }
    }
    // Whether any heap sample is a depth comparison. If so the heap's image type
    // must be a depth image (`OpImageSampleDref*` accepts only a depth image).
    let depth_heap = super::intrinsics::samples_depth(module);
    // Whether any `createHandleFromHeap` names a **buffer** kind (10 typed /
    // 11 raw). Such a shader needs the buffer heap declared (set 2 binding
    // `HEAP_VIEWS`), the i32 scaffolding, and the descriptor-indexing
    // capabilities -- none of which the image-heap tests cover alone, so a
    // buffer-only shader would otherwise reference an undefined id.
    let has_buffer_heap = heap_kinds.values().any(|&kind| {
        kind == super::intrinsics::KIND_TYPED_BUFFER
            || kind == super::intrinsics::KIND_RAW_BUFFER
            || kind == super::intrinsics::KIND_CBUFFER
    });
    // ---- pass 2b: the resource variables the handles name -----------------
    //
    // A `createHandleFromBinding` result is not a value: it is the memory the
    // following intrinsic reads through. So instead of giving it an id of its
    // own, its id *is* the id of the variable it names — the instruction is
    // rewritten to point at the variable. That is why this pass runs after the
    // instruction ids are allocated: it overwrites the handle instructions'
    // ids with the variable ids, and frees nothing, because a handle
    // instruction never wrote a value.
    let mut bindings = super::bindings::Bindings::default();
    // The one shared immediate-sampler array variable, when any `s<n>` handle
    // appears. Every static-sampler handle instruction instead keeps its own
    // fresh id (the `createHandleFromBinding` arm emits a constant access
    // chain into this variable), mirroring a heap sampler handle.
    let mut static_sampler_var: Option<Id> = None;
    {
        let scanned = super::bindings::Bindings::scan(module);
        // Distinct resources, in a stable order, so the module is deterministic.
        let mut declared: Vec<(super::intrinsics::Handle, u32, u32)> = Vec::new();
        for (inst, handle) in scanned {
            if let super::intrinsics::Handle::Unknown(why) = handle {
                return Err(Unwritable::Unsupported(why));
            }
            if let super::intrinsics::Handle::StaticSampler(n) = handle {
                // `n` past the host's declared array refuses by name here (the
                // earliest point the count and the index are both known):
                // an array smaller than the index is INVALID, a larger one
                // disagrees with the pipeline layout the host builds.
                if n >= static_samplers {
                    return Err(Unwritable::Unsupported(
                        "an immediate sampler past the declared sampler count",
                    ));
                }
                if static_sampler_var.is_none() {
                    let id = ids.take();
                    static_sampler_var = Some(id);
                    declared.push((handle, id, inst as u32));
                }
                inst_ids[inst] = ids.take();
                bindings
                    .by_handle
                    .insert(inst as u32, inst_ids[inst]);
                continue;
            }
            let var = declared.iter().find(|(h, _, _)| *h == handle).map(|&(_, id, _)| id);
            let var_id = match var {
                Some(id) => id,
                None => {
                    let id = ids.take();
                    declared.push((handle, id, inst as u32));
                    id
                }
            };
            // The handle instruction's "value" is the variable.
            inst_ids[inst] = var_id;
            bindings.by_handle.insert(inst as u32, var_id);
        }
        // The variables themselves, in declaration order.
        for &(handle, id, _) in &declared {
            bindings.variables.push(super::bindings::Variable {
                id,
                ptr_ty: 0,     // filled when the type is emitted
                pointee_ty: 0,
                handle,
            });
        }
        // `annotateHandle` wraps a handle and returns it: it is metadata about
        // the resource, not a new one. Its result is therefore the same
        // variable as its operand's, so the store that consumes the annotated
        // handle reaches the variable. Without this the annotated handle would
        // keep its own (undefined) id and the access chain would name garbage —
        // the driver crashed on exactly that.
        let live = super::intrinsics::live_insts(module);
        for (i, inst) in module.insts.iter().enumerate() {
            if !live[i] {
                continue;
            }
            let Op::Call(f, args) = &inst.op else { continue };
            let name = super::intrinsics::call_name(module, *f);
            if name != "dx.op.annotateHandle" {
                continue;
            }
            // args[0] is the opcode; the handle is args[1], a `V::Inst`.
            if let Some(V::Inst(src)) = args.get(1) {
                inst_ids[i] = inst_ids[*src as usize];
            }
        }
    }
    // The entry point's interface lists every global variable (SPIR-V 1.4+
    // requires it; this module's header is 1.5). The resource variable ids
    // allocated here join that list at the `OpEntryPoint` emission below;
    // resources are still reached through their binding decorations.

    // One label id per block, so a branch can name a block not yet written.
    // The bitcode Module may have more blocks than the IR Program's `flow.order`
    // (lowering creates latches, joins, and split blocks), so allocate ids for
    // **all** module blocks. Blocks in `flow.order` get structured placement;
    // blocks not in `flow.order` are module-only (created during lowering) and
    // still need a valid label id because a `Term::CondBr` or `Term::Br` may
    // target them. Without this, `block_ids[target]` is 0, producing an
    // `OpBranchConditional` with label 0, which `spirv-val` rejects ("Id is 0").
    let mut block_ids: Vec<Id> = vec![0; module.blocks.len()];
    for b in 0..module.blocks.len() {
        block_ids[b] = ids.take();
    }
    // Shared-merge joins (`flow.redirect`), resolved in module-block space.
    //
    // The structurer works in program-block space and records, for each
    // redirected header, a synthetic join plus the program source edges that
    // entered the real merge. Module terminators and phi predecessor lists are
    // in module-block space, so every item is mapped through `block_map` here.
    // A synthetic join has no module block; it gets its own label id and is
    // emitted inside the owning header's selection region.

    // Resolve each redirect's program source/header/merge to module blocks.
    // `sources` are program blocks; their module blocks own the terminator
    // edges. All sources for one redirect share one synthetic join.
    let mut join_ids: Vec<(usize, Id)> = Vec::with_capacity(flow.redirect.len());
    for redirect in &flow.redirect {
        join_ids.push((redirect.join, ids.take()));
    }
    let join_id = |join_program: usize, join_ids: &[(usize, Id)]| -> Id {
        join_ids
            .iter()
            .find(|&&(j, _)| j == join_program)
            .map(|&(_, id)| id)
            .unwrap_or(0)
    };
    // The blocks reached from the entry, as `bitcode::opt::reached` computes
    // them for the DXIL writer: block 0 and everything a terminator chain
    // from it targets. `prune()` makes edge blocks unreachable when it folds
    // a constant branch and drops their phi pairs; the DXIL side then does
    // not write those blocks at all. This sink must agree -- counting an
    // unreachable block's terminator as a predecessor (or emitting its
    // branch) invents a phantom predecessor no phi pair covers.
    let mut reached: Vec<bool> = vec![false; module.blocks.len()];
    if !module.blocks.is_empty() {
        let mut stack = vec![0usize];
        reached[0] = true;
        while let Some(b) = stack.pop() {
            match &module.blocks[b].term {
                Some(Term::Br(t)) => {
                    if !reached[*t] {
                        reached[*t] = true;
                        stack.push(*t);
                    }
                }
                Some(Term::CondBr(_, t, f)) => {
                    for &s in [*t, *f].iter() {
                        if !reached[s] {
                            reached[s] = true;
                            stack.push(s);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // Module-space predecessors, from the terminators themselves, over
    // reached blocks only (see above).
    let mut mod_preds: Vec<Vec<usize>> = vec![Vec::new(); module.blocks.len()];
    for (bi, block) in module.blocks.iter().enumerate() {
        if !reached[bi] {
            continue;
        }
        match &block.term {
            Some(Term::Br(t)) => mod_preds[*t].push(bi),
            Some(Term::CondBr(_, t, f)) => {
                mod_preds[*t].push(bi);
                if f != t {
                    mod_preds[*f].push(bi);
                }
            }
            _ => {}
        }
    }
    // Module block -> program block (inverse of `block_map`), so a module
    // block can be attributed to the program block it represents.
    let mut program_of_mod: Vec<Option<usize>> = vec![None; module.blocks.len()];
    for program in 0..flow.nodes.len() {
        program_of_mod[pmap(program)] = Some(program);
    }
    // Every loop header's continue target must reach the header in module
    // space, checked before any emission. The spine path rechecks this at
    // `OpLoopMerge`, but emission order must not decide whether the refusal
    // fires: a loop whose latch was rewritten away has zero back-edges and
    // would emit INVALID otherwise (corpus: 6 Vs "Loop header ... targeted
    // by 0 back-edge blocks"). A header continuing to itself additionally
    // needs a real module self-edge.
    for (program, node) in flow.nodes.iter().enumerate() {
        let Some(continue_at) = node.continue_at else {
            continue;
        };
        let mb = pmap(program);
        let cont_mb = pmap(continue_at);
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut stack = vec![cont_mb];
        let mut found = false;
        while let Some(x) = stack.pop() {
            if x == mb {
                found = true;
                break;
            }
            if !seen.insert(x) {
                continue;
            }
            match &module.blocks[x].term {
                Some(Term::Br(t)) => stack.push(*t),
                Some(Term::CondBr(_, t, f)) => {
                    stack.push(*t);
                    if f != t {
                        stack.push(*f);
                    }
                }
                _ => {}
            }
        }
        let self_edge_ok = cont_mb != mb
            || matches!(module.blocks[mb].term, Some(Term::Br(t)) if t == mb)
            || matches!(module.blocks[mb].term, Some(Term::CondBr(_, t, f)) if t == mb || f == mb);
        if !found || !self_edge_ok {
            return Err(Unwritable::Unsupported(
                "a loop whose continue target never reaches its header",
            ));
        }
    }
    // Both-arms-exit selections (`OpBranchConditional` with no merge):
    // SPIR-V requires an `OpSelectionMerge`, so each such header gets a
    // synthetic return-merge join (no module block; label id allocated
    // here, emitted after the structured loop). The header names it; every
    // reached block forward-reachable from either arm that ends `Ret` (or
    // has no terminator) branches to it instead of returning. A block that
    // can reach a real continuation (a block outside both arms' reachable
    // sets, or either arm's own start via a loop back-edge) is never
    // retargeted, and a header with any such exit is not structured here:
    // it keeps the named refusal at emission ("a conditional branch with
    // no merge block"). Retargeting only `Ret` terminators preserves
    // every `Br`/`CondBr` edge, phi predecessor set and region shape;
    // the join block itself ends `OpReturn` and has no phis. Keyed by
    // program header; `exit_retarget` holds module blocks whose `Ret`
    // becomes a branch to the join.
    // Keyed by MODULE block (not program): a spliced/module-only header can
    // end in `CondBr` whose module arms disjointly exit even when the
    // structurer recorded a (program-space) merge for its program block.
    // The spine/splice/trailing guards below consult this table directly.
    let mut exit_join_ids: Vec<(usize, Id)> = Vec::new();
    let mut exit_retarget: Vec<(usize, usize)> = Vec::new();
    // Shared-edge headers: `prune()` can leave a header whose two arms
    // overlap only at a real module join (the shared edge block) that the
    // program-space structurer could not see, so it recorded no merge.
    // The header names that real join directly (`real_join_ids`: module
    // header -> join block id). Distinct from the falsified overlap
    // exception (`MSG-0145`): that one named a synthetic Ret-join while
    // arm edges still entered the real join's phis unstructured; here the
    // named merge *is* the real join every arm path passes through.
    let mut real_join_ids: Vec<(usize, Id)> = Vec::new();
    for mb in 0..module.blocks.len() {
        // Skip loop headers (they carry `OpLoopMerge`, not a selection) and
        // any block the structurer already structured as a selection whose
        // module arms converge (checked below by disjointness).
        if let Some(program) = program_of_mod[mb] {
            let node = flow.nodes[program];
            if node.continue_at.is_some() {
                continue;
            }
        }
        let Some(Term::CondBr(_, taken_mb, not_taken_mb)) = module.blocks[mb].term else {
            continue;
        };
        // Program-space reachability (the structurer's own CFG): the two
        // arms converge iff some block is reachable from both. The
        // structurer already proved none is (it recorded no merge), but
        // the module-space check below is the one the writer trusts.
        let fwd_reach = |start: usize| -> Vec<bool> {
            let mut seen = vec![false; module.blocks.len()];
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(x) = stack.pop() {
                let mut succs: Vec<usize> = Vec::with_capacity(2);
                match &module.blocks[x].term {
                    Some(Term::Br(t)) => succs.push(*t),
                    Some(Term::CondBr(_, t, f)) => {
                        succs.push(*t);
                        if f != t {
                            succs.push(*f);
                        }
                    }
                    _ => {}
                }
                for s in succs {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            seen
        };
        let taken_reach = fwd_reach(taken_mb);
        let not_taken_reach = fwd_reach(not_taken_mb);
        // Both-arms-exit iff no block is reachable from both arms
        // (disjoint reachable sets: the arms meet only at the virtual
        // exit). Overlap means a real join may exist in module space;
        // the structurer owns the header when it recorded a merge, so
        // only claim it here when it recorded none.
        let arms_overlap =
            (0..module.blocks.len()).any(|x| taken_reach[x] && not_taken_reach[x]);
        if arms_overlap {
            // Shared-edge shape: find the nearest common post-dominator
            // of the two targets in module space. J qualifies iff every
            // path from either target to a Ret/unterminated block passes
            // through J (BFS avoiding J reaches no exit). Among
            // qualifiers take the minimal one under post-domination (no
            // other qualifier strictly post-dominates it); several
            // incomparable minimals -> no claim, keep the refusal.
            let structurer_named = program_of_mod[mb]
                .is_some_and(|p| flow.nodes[p].merge.is_some());
            if structurer_named {
                continue;
            }
            // `reaches_exit_avoiding(start, avoid)`: some Ret/None block
            // is reachable from `start` without passing through `avoid`
            // (start == avoid counts as blocked, i.e. no exit).
            let reaches_exit_avoiding = |start: usize, avoid: usize| -> bool {
                if start == avoid {
                    return false;
                }
                let mut seen = vec![false; module.blocks.len()];
                let mut stack = vec![start];
                seen[start] = true;
                while let Some(x) = stack.pop() {
                    match &module.blocks[x].term {
                        Some(Term::Ret) | None => return true,
                        Some(Term::Br(t)) => {
                            if *t != avoid && !seen[*t] {
                                seen[*t] = true;
                                stack.push(*t);
                            }
                        }
                        Some(Term::CondBr(_, t, f)) => {
                            for s in [*t, *f] {
                                if s != avoid && !seen[s] {
                                    seen[s] = true;
                                    stack.push(s);
                                }
                            }
                        }
                    }
                }
                false
            };
            let qualifies = |j: usize| -> bool {
                j != mb
                    && taken_reach[j]
                    && not_taken_reach[j]
                    && !reaches_exit_avoiding(taken_mb, j)
                    && !reaches_exit_avoiding(not_taken_mb, j)
            };
            let candidates: Vec<usize> =
                (0..module.blocks.len()).filter(|&j| qualifies(j)).collect();
            // Minimal under post-domination: J is not minimal if another
            // candidate J' strictly post-dominates it (every exit path
            // from J'... from J passes J' — tested as: no exit reachable
            // from J avoiding J').
            let minimals: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&j| {
                    !candidates
                        .iter()
                        .any(|&jp| jp != j && !reaches_exit_avoiding(j, jp))
                })
                .collect();
            if minimals.len() == 1 {
                let j = minimals[0];
                // One header per merge block: J must not already be named
                // by the structurer (any program node's merge, or a
                // redirect's real merge) or by an earlier real-join claim.
                let j_program = program_of_mod[j];
                let already_named = flow.nodes.iter().any(|node| {
                    node.merge.is_some()
                        && j_program.is_some()
                        && node.merge == j_program
                }) || flow
                    .redirect
                    .iter()
                    .any(|r| pmap(r.merge) == j)
                    || real_join_ids.iter().any(|&(_, id)| id == block_ids[j]);
                if !already_named {
                    real_join_ids.push((mb, block_ids[j]));
                }
            }
            continue;
        }
        let in_arms = |x: usize| taken_reach[x] || not_taken_reach[x];
        // Every reached arm block must end `Ret`/unterminated, or branch
        // only inside the arms (a `Br`/`CondBr` leaving the arms would be
        // a real continuation the join cannot capture).
        let mut arm_rets: Vec<usize> = Vec::new();
        let mut structurable = true;
        for x in 0..module.blocks.len() {
            if !reached[x] || !in_arms(x) {
                continue;
            }
            match &module.blocks[x].term {
                Some(Term::Ret) | None => arm_rets.push(x),
                Some(Term::Br(t)) => {
                    if !in_arms(*t) {
                        structurable = false;
                        break;
                    }
                }
                Some(Term::CondBr(_, t, f)) => {
                    if !in_arms(*t) || !in_arms(*f) {
                        structurable = false;
                        break;
                    }
                }
            }
        }
        if !structurable || arm_rets.is_empty() {
            continue;
        }
        let id = ids.take();
        exit_join_ids.push((mb, id));
        for x in arm_rets {
            exit_retarget.push((x, mb));
        }
    }
    let exit_join_for = |module_block: usize, exit_retarget: &[(usize, usize)], exit_join_ids: &[(usize, Id)]| -> Option<Id> {
        exit_retarget
            .iter()
            .find(|&&(b, _)| b == module_block)
            .and_then(|&(_, header_mb)| exit_join_ids.iter().find(|&&(m, _)| m == header_mb).map(|&(_, id)| id))
    };
    // Attribute a module block to its program source: walk back through
    // single-predecessor pass-through blocks (the edge blocks the lowering
    // splits a conditional edge through) to the structured block.
    let attribute = |start: usize| -> Option<usize> {
        let mut p = start;
        for _ in 0..=module.blocks.len() {
            if let Some(program) = program_of_mod[p] {
                return Some(program);
            }
            if mod_preds[p].len() != 1 {
                return None;
            }
            if !matches!(module.blocks[p].term, Some(Term::Br(_))) {
                return None;
            }
            p = mod_preds[p][0];
        }
        None
    };
    // (immediate predecessor module block, merge module block) -> join
    // program index. The immediate predecessor is the block whose
    // terminator actually branches to the merge -- which, after lowering,
    // is an edge block on a split edge, not `pmap(source)`. Keying by the
    // program source's own block missed those edges entirely (measured:
    // the edge block branched straight to the real merge, exiting the
    // inner selection unstructured).
    let mut edge_to_join: Vec<(usize, usize, usize)> = Vec::new();
    for redirect in &flow.redirect {
        let merge_module = pmap(redirect.merge);
        for &ip in &mod_preds[merge_module] {
            if let Some(program) = attribute(ip)
                && redirect.sources.contains(&program)
            {
                edge_to_join.push((ip, merge_module, redirect.join));
            }
        }
    }
    // Integrity gate: every phi in every block -- including module-only
    // blocks that never passed through `lower`'s phi repair -- must name
    // exactly the block's module-space predecessors. A missing incoming
    // entry means control reaches the block from a predecessor the phi
    // does not account for, which would emit an OpPhi whose pair count
    // disagrees with the block's predecessor count (INVALID SPIR-V).
    // Refuse by name instead. (Measured corpus: Ps modules whose phi
    // incoming lists `[242, 122]` while `mod_preds` is `[122, 242, 243]`.)
    for (bi, blk) in module.blocks.iter().enumerate() {
        if blk.phis.is_empty() {
            continue;
        }
        let mut phi_preds: Vec<usize> = Vec::new();
        for &pi in &blk.phis {
            if let Op::Phi(incoming) = &module.insts[pi as usize].op {
                for &(_, p) in incoming.iter() {
                    if !phi_preds.contains(&p) {
                        phi_preds.push(p);
                    }
                }
            }
        }
        let mut covered = phi_preds.clone();
        for &p in &mod_preds[bi] {
            if !covered.contains(&p) {
                // An edge (p -> bi) selected for redirect joins `bi`
                // through a synthetic join; the join block becomes the
                // phi's predecessor instead, so `p` itself is accounted
                // for by the join's pair. Only a pred that is neither a
                // phi incoming nor a redirected source is unaccounted.
                let redirected = edge_to_join
                    .iter()
                    .any(|&(s, m, _)| s == p && m == bi);
                if !redirected {
                    return Err(Unwritable::Unsupported(
                        "a phi missing an incoming entry for a predecessor block",
                    ));
                }
            }
        }
        let _ = &mut covered;
    }
    // The branch target a terminator must use: a redirected join when this
    // exact source->real-merge edge was selected, else the target itself.
    // Keying by (source, target) is essential: a header index alone would
    // retarget unrelated edges and would miss edges from arm blocks.
    let branch_target = |source_module: usize, target_module: usize, join_ids: &[(usize, Id)]| -> Id {
        if let Some(&(_, _, join_program)) = edge_to_join
            .iter()
            .find(|&&(s, m, _)| s == source_module && m == target_module)
        {
            let id = join_id(join_program, join_ids);
            if id != 0 {
                return id;
            }
        }
        block_ids[target_module]
    };
    // For a real merge phi: a redirected source edge is replaced by the
    // synthetic join predecessor (see the phi rebuild at the merge below).
    // Forwarding-phi ids for each synthetic join, keyed by
    // `(join program index, real-merge phi instruction index)`. Preallocated
    // before the body so a real merge phi can name the forwarding result
    // before the join block itself is emitted.
    let mut forward_ids: Vec<(usize, u32, Id)> = Vec::new();
    for redirect in &flow.redirect {
        let merge_module = pmap(redirect.merge);
        for &phi_inst in &module.blocks[merge_module].phis {
            if !module.is_void(module.insts[phi_inst as usize].ty) {
                forward_ids.push((redirect.join, phi_inst, ids.take()));
            }
        }
    }
    let forward_id = |join_program: usize, phi_inst: u32, forward_ids: &[(usize, u32, Id)]| -> Option<Id> {
        forward_ids
            .iter()
            .find(|&&(j, p, _)| j == join_program && p == phi_inst)
            .map(|&(_, _, id)| id)
    };
    // `(source module block, merge module block, join, phi inst)` -> forward.
    // Keyed by the *real* predecessor block, so the real merge phi can find
    // the forwarding value for a retargeted edge.
    // The outermost join of a redirect chain: follow `target` while it is
    // another join of the same merge. A real merge phi sees only the
    // outermost join as its predecessor (the inner joins branch into it);
    // naming an inner join too would give the phi more incoming pairs than
    // the block has predecessors, which spirv-val rejects.
    let chain_head = |mut join_program: usize| -> usize {
        loop {
            let Some(r) = flow.redirect.iter().find(|r| r.join == join_program) else {
                return join_program;
            };
            if r.target == r.merge {
                return join_program;
            }
            join_program = r.target;
        }
    };
    let mut edge_forward: Vec<(usize, usize, usize, u32, Id)> = Vec::new();
    for &(ip, merge_module, join_program) in &edge_to_join {
        let head = chain_head(join_program);
        for &phi_inst in &module.blocks[merge_module].phis {
            if let Some(id) = forward_id(head, phi_inst, &forward_ids) {
                edge_forward.push((ip, merge_module, head, phi_inst, id));
            }
        }
    }
    // Resolve one incoming pair for a forwarding phi of `join_program`.
    // A real retargeted source contributes its original phi value on its own
    // label (`pred_module` is the immediate predecessor module block -- an
    // edge block on a split edge). A chained inner join contributes its
    // forwarding value on the inner join's label (`pred_module ==
    // usize::MAX` asks for the chain link). Returns `(value, pred_id)`.
    let resolve_forward = |join_program: usize,
                           phi_inst: u32,
                           pred_module: usize,
                           incoming: &[(V, usize)]|
     -> Option<(Id, Id)> {
        let redirect = flow.redirect.iter().find(|r| r.join == join_program)?;
        if pred_module != usize::MAX {
            // Direct source edge? `pred_module` must be one of this join's
            // immediate predecessors (see `edge_to_join`).
            if edge_to_join
                .iter()
                .any(|&(ip, _, j)| j == join_program && ip == pred_module)
            {
                let (value, _) = incoming.iter().find(|&&(_, p)| p == pred_module)?;
                return Some((
                    value_id(module, *value, &inst_ids, &const_ids, &global_ids, &type_ids),
                    block_ids[pred_module],
                ));
            }
            return None;
        }
        // Chained inner join: the (single) inner redirect whose target is
        // this join.
        for inner in &flow.redirect {
            if inner.merge == redirect.merge && inner.target == redirect.join {
                if let Some(fwd) = forward_id(inner.join, phi_inst, &forward_ids) {
                    return Some((fwd, join_id(inner.join, &join_ids)));
                }
            }
        }
        None
    };
    // The function's own id, allocated here so the bound below counts it.
    let main_id = ids.take();
    // Several DXIL intrinsics are SPIR-V *built-in input variables*, not
    // opcodes: `waveGetLaneIndex` (`SubgroupLocalInvocationId`) and the compute
    // thread ids (`WorkgroupId`, `LocalInvocationId`). Their ids are allocated
    // here, before the entry point, because `OpEntryPoint`'s interface *does*
    // list such an Input variable -- unlike the descriptor variables, which are
    // reached through their binding. One flag per built-in, scanned
    // from the calls the lowering emitted.
    let mut wave_lane_id = false;
    let mut want_group_id = false;
    let mut want_local_id = false;
    // `isHelperLane.i1` needs the `BuiltIn HelperInvocation` variable, a
    // fragment-only input. The lowering emits it only for pixel shaders; a
    // non-fragment use is refused by name in the arm instead of declaring a
    // variable spirv-val would reject in this stage.
    let mut want_helper = false;
    // A `makeDouble`/`splitDouble`/`waveActiveOp.f64` needs the module's 64-bit
    // float and a `uvec2` to bitcast between it and its two 32-bit words.
    let mut f64_result = false;
    // A 64-bit atomic needs `Int64Atomics` and an i64 storage-buffer pointer.
    let mut i64_atomic = false;
    // An LDS atomic (the lowering's group-shared `ds_*` ops, lowered to
    // `Op::AtomicRmw`/`Op::CmpXchg` on a Workgroup pointer) needs the i32
    // scaffolding (the scope/semantics constants) a resource shader gets, but
    // an LDS-only compute shader has no descriptor bindings to trip that gate.
    // Scanned here so the scaffolding block runs for either. No capability
    // comes with it: `AtomicStorage` (21) is an OpenCL-legacy capability the
    // Vulkan environments do not allow (spirv-tools `validate_capability.cpp`
    // lists it in neither the guaranteed nor the optional set for any Vulkan
    // version), and spirv-tools intentionally does not require it for an
    // atomic on Workgroup/StorageBuffer memory
    // (`validate_memory_semantics.cpp`, citing glslang#1618) -- the same as
    // the buffer-atomic path, which declares none either.
    let mut lds_atomic = false;
    // `legacyF16ToF32` widens the low half of an i32 (an f16) to f32. Done by
    // bit manipulation, not `OpFConvert`, so no `Float16` capability and no
    // `shaderFloat16` device feature are needed; the constant pool it needs is
    // declared in the type section, so it is set up only when the op appears.
    let mut want_f16_widen = false;
    // `getDimensions` lowers to `OpImageQuerySizeLod`/`OpImageQueryLevels`,
    // which need the `ImageQuery` capability (50, assembler-derived).
    let mut want_image_query = false;
    let live = super::intrinsics::live_insts(module);
    for (i, inst) in module.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if let crate::emit::bitcode::Op::Call(f, _) = &inst.op {
            let name = super::intrinsics::short_name(super::intrinsics::call_name(module, *f));
            if name.starts_with("waveGetLaneIndex") {
                wave_lane_id = true;
            }
            if name.starts_with("groupId") {
                want_group_id = true;
            }
            // `flattenedThreadIdInGroup` is built from the local id, so it needs
            // the same `LocalInvocationId` variable.
            if name.starts_with("threadIdInGroup") || name.starts_with("flattenedThreadIdInGroup")
            {
                want_local_id = true;
            }
            if name.starts_with("makeDouble")
                || name.starts_with("splitDouble")
                || name.starts_with("waveActiveOp.f64")
            {
                f64_result = true;
            }
            if name.starts_with("atomicBinOp.i64") || name.starts_with("atomicCompareExchange.i64")
            {
                i64_atomic = true;
            }
            if name.starts_with("legacyF16ToF32") {
                want_f16_widen = true;
            }
            if name.starts_with("getDimensions")
        || name.starts_with("calculateLOD")
        || name.starts_with("textureStore")
    {
                want_image_query = true;
            }
            if name.starts_with("isHelperLane") && matches!(stage, Stage::Fragment) {
                want_helper = true;
            }
        }
        if matches!(inst.op, Op::AtomicRmw(..) | Op::CmpXchg(..)) {
            lds_atomic = true;
        }
    }

    // Pre-scan `loadInput.*` and `storeOutput.*` calls to discover which
    // signature rows the shader uses.
    //
    // Module args are `[opcode, element, rowindex, col, value]` (the lowering's
    // `load_any_input` / store arm; `Shader::op` prepends the opcode). The
    // first operand is the **element index** into the stage signature, NOT a
    // location -- reading it as one was the bug DS1's audit found: elements
    // out of row order got wrong Locations. The second operand is the row
    // index *within* a multi-row element.
    //
    // Resolution (per DS1 0610 + Claude 0640):
    // - `Location` = `SigElement.row + rowindex`, one variable per row
    //   (multi-row elements split). `Component` = col.
    // - System-value kinds become `BuiltIn` (see `builtin_for`): VertexId,
    //   InstanceId, Position (VS-out/PS-in), PrimitiveId, FrontFace, Depth.
    //   SV_Target (kind 16) stays a `Location`.
    // - Fragment inputs: integer/bool components are `Flat`; interp 1
    //   (constant) -> `Flat`, 3/5 (centroid) -> `Centroid`, 6/7 (sample) ->
    //   `Sample`. Interp 2/4 (center, perspective vs linear) has no SPIR-V
    //   form the signature can tell apart -- refused, not guessed.
    //
    // The variable's scalar type comes from the element (`SigElement.comp`),
    // not the instruction: the instruction reads one component of what may be
    // a wider variable (see the variable emission below).
    struct IoVar {
        /// Resolved key: (element index, row within element, component).
        elem: u32,
        rowidx: u32,
        col: u32,
    }
    let mut input_vars: Vec<IoVar> = Vec::new();
    let mut output_vars: Vec<IoVar> = Vec::new();
    // Helper: extract an integer constant from a V::Const in a View.
    let const_int = |v: V| -> Option<i64> {
        match v {
            V::Const(i) => module.consts.get(i as usize).and_then(|(_, c)| match c {
                Const::Int(x) => Some(*x),
                _ => None,
            }),
            _ => None,
        }
    };
    for (i, inst) in module.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if let crate::emit::bitcode::Op::Call(f, args) = &inst.op {
            let name = super::intrinsics::short_name(super::intrinsics::call_name(module, *f));
            if name.starts_with("loadInput") {
                let elem = const_int(args.get(1).copied().unwrap_or(V::Const(0))).unwrap_or(0) as u32;
                let rowidx = const_int(args.get(2).copied().unwrap_or(V::Const(0))).unwrap_or(0) as u32;
                let col = const_int(args.get(3).copied().unwrap_or(V::Const(0))).unwrap_or(0) as u32;
                if inputs.get(elem as usize).is_none() {
                    return Err(Unwritable::Unsupported(
                        "a loadInput naming an element the signature lacks",
                    ));
                }
                let iv = IoVar { elem, rowidx, col };
                if !input_vars
                    .iter()
                    .any(|v| v.elem == elem && v.rowidx == rowidx && v.col == col)
                {
                    input_vars.push(iv);
                }
            }
            if name.starts_with("storeOutput") {
                let elem = const_int(args.get(1).copied().unwrap_or(V::Const(0))).unwrap_or(0) as u32;
                let rowidx = const_int(args.get(2).copied().unwrap_or(V::Const(0))).unwrap_or(0) as u32;
                let col = const_int(args.get(3).copied().unwrap_or(V::Const(0))).unwrap_or(0) as u32;
                if outputs.get(elem as usize).is_none() {
                    return Err(Unwritable::Unsupported(
                        "a storeOutput naming an element the signature lacks",
                    ));
                }
                let iv = IoVar { elem, rowidx, col };
                if !output_vars
                    .iter()
                    .any(|v| v.elem == elem && v.rowidx == rowidx && v.col == col)
                {
                    output_vars.push(iv);
                }
            }
        }
    }
    // A rowless fragment `SV_Barycentrics` element is one vec3 built-in
    // variable, even though the lowering loads its channels separately.
    // Collapse its pre-scanned scalar entries to the first one before ID
    // allocation: otherwise `OpEntryPoint` would list the later channel IDs
    // while only the first is ever declared, leaving forward references.
    if matches!(stage, Stage::Fragment) {
        let mut seen_barycentric: Vec<u32> = Vec::new();
        input_vars.retain(|iv| {
            let Some(el) = inputs.get(iv.elem as usize) else {
                return true;
            };
            if el.kind != 28 || el.row.is_some() {
                return true;
            }
            if seen_barycentric.contains(&iv.elem) {
                false
            } else {
                seen_barycentric.push(iv.elem);
                true
            }
        });
    }
    // Position and FragCoord are single vec4 built-ins. Collapse their
    // component calls before allocating the OpEntryPoint interface IDs.
    let mut position = None;
    let mut frag_coord = None;
    for (vars, signature, input, seen) in [
        (&mut input_vars, inputs, true, &mut frag_coord),
        (&mut output_vars, outputs, false, &mut position),
    ] {
        vars.retain(|iv| {
            let Some(el) = signature.get(iv.elem as usize) else { return true };
            if !matches!(builtin_for(el, stage, input), Some(0 | 15)) {
                return true;
            }
            seen.replace(iv.elem).is_none()
        });
    }
    // Allocate variable ids for each input and output variable, before the
    // entry point (the interface lists Input/Output variables).
    let input_var_ids: Vec<Id> = input_vars.iter().map(|_| ids.take()).collect();
    let output_var_ids: Vec<Id> = output_vars.iter().map(|_| ids.take()).collect();

    let lane_var_id = if wave_lane_id { ids.take() } else { 0 };
    let group_var_id = if want_group_id { ids.take() } else { 0 };
    let local_var_id = if want_local_id { ids.take() } else { 0 };
    let helper_var_id = if want_helper { ids.take() } else { 0 };
    // `unary.f32` lowers to `GLSL.std.450` extended instructions (SPIR-V has no
    // core `OpFAbs`/`OpSqrt`/…). The import's id is allocated here, before the
    // module is written, because `OpExtInstImport` precedes the entry point.
    let want_glsl = module.insts.iter().enumerate().any(|(i, inst)| {
        live[i]
            && if let crate::emit::bitcode::Op::Call(f, _) = &inst.op {
            let name = super::intrinsics::short_name(super::intrinsics::call_name(module, *f));
            name.starts_with("unary.f32") || name.starts_with("unaryBits.i32")
        } else {
            false
        }
    });
    let glsl_id = if want_glsl { ids.take() } else { 0 };
    // DXIL `Saturate` (`unary.f32` opcode 7) needs scalar f32 0.0/1.0 bounds
    // for GLSL.std.450 `FClamp`. Declared in the type section below, only when
    // such an op is present (the image-heap zero is a separate declaration).
    let want_saturate = module.insts.iter().enumerate().any(|(i, inst)| {
        live[i]
            && if let crate::emit::bitcode::Op::Call(f, args) = &inst.op {
            let name = super::intrinsics::short_name(super::intrinsics::call_name(module, *f));
            name.starts_with("unary.f32")
                && args.first().and_then(|a| super::intrinsics::const_int(module, *a)) == Some(7)
        } else {
            false
        }
    });

    // ---- the module -------------------------------------------------------
    let mut w = Words::default();
    w.word(MAGIC);
    w.word(VERSION);
    w.word(GENERATOR);
    // The bound is the next free id *after every id is allocated*. Lazy
    // allocations (an array's length constant, below) come after this word is
    // written, so the bound is patched at the end; here it is a placeholder
    // that is always at least the ids taken so far.
    let bound_at = w.out.len();
    w.word(ids.bound());
    w.word(0); // reserved

    // Capabilities and the memory model.
    w.inst(op::CAPABILITY, &[CAP_SHADER]);
    if want_image_query {
        w.inst(op::CAPABILITY, &[CAP_IMAGE_QUERY]);
    }
    // The integer widths the module's types use beyond 32 bits need their own
    // capability: `Int8` for an `i8`, `Int16` for an `i16`, `Float16` for an
    // `f16`. The emitter's helper types (`dx.types.ResBind` and friends) use
    // `i8`, so this is not rare. Without it spirv-val rejects the module and the
    // driver may crash on it.
    let mut cap_int8 = false;
    let mut cap_int16 = false;
    let mut cap_int64 = false;
    let mut cap_float16 = false;
    let mut cap_float64 = false;
    for def in module.types {
        match def {
            TypeDef::Int(8) => cap_int8 = true,
            TypeDef::Int(16) => cap_int16 = true,
            TypeDef::Int(64) => cap_int64 = true,
            TypeDef::Half => cap_float16 = true,
            TypeDef::Double => cap_float64 = true,
            _ => {}
        }
    }
    if cap_int8 {
        w.inst(op::CAPABILITY, &[CAP_INT8]);
    }
    if cap_int16 {
        w.inst(op::CAPABILITY, &[CAP_INT16]);
    }
    if cap_int64 {
        w.inst(op::CAPABILITY, &[CAP_INT64]);
    }
    if cap_float16 {
        w.inst(op::CAPABILITY, &[CAP_FLOAT16]);
    }
    if cap_float64 {
        w.inst(op::CAPABILITY, &[CAP_FLOAT64]);
    }
    if i64_atomic {
        w.inst(op::CAPABILITY, &[CAP_INT64_ATOMICS]);
    }
    // The wave intrinsics (`OpGroupNonUniform*`) need `GroupNonUniform` plus a
    // family capability: a vote (`Any`/`All`) needs `GroupNonUniformVote`, a
    // broadcast needs `GroupNonUniformBallot`. Scanned from the calls the
    // lowering emitted so a shader that never votes or broadcasts declares
    // neither.
    let mut wave_vote = false;
    let mut wave_ballot = false;
    let mut wave_arith = false;
    let mut wave_quad = false;
    // wave_lane_id is already declared above (line ~548) and scanned for
    // waveGetLaneIndex; reuse it here instead of shadowing.
    // A `waveActiveBallot` result is a `uvec4`; the others are scalars, so the
    // vector type is declared only when the ballot is used.
    let mut ballot_result = false;
    for (i, inst) in module.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if let crate::emit::bitcode::Op::Call(f, _) = &inst.op {
            let name = super::intrinsics::short_name(super::intrinsics::call_name(module, *f));
            if name.starts_with("waveAnyTrue") || name.starts_with("waveAllTrue") {
                wave_vote = true;
            }
            if name.starts_with("waveReadLaneFirst") || name.starts_with("waveReadLaneAt") {
                wave_ballot = true;
            }
            if name.starts_with("quadReadLaneAt") {
                wave_quad = true;
            }
            if name.starts_with("quadOp") {
                wave_quad = true;
            }
            if name.starts_with("waveActiveOp") || name.starts_with("waveActiveBit") {
                wave_arith = true;
            }
            if name.starts_with("wavePrefixOp") {
                wave_arith = true;
            }
            if name.starts_with("waveActiveBallot") {
                wave_ballot = true;
                ballot_result = true;
            }
            if name.starts_with("waveGetLaneIndex") {
                wave_lane_id = true;
            }
        }
    }
    if wave_vote || wave_ballot || wave_arith || wave_quad || wave_lane_id {
        w.inst(op::CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
    }
    if wave_vote {
        w.inst(op::CAPABILITY, &[CAP_GROUP_NON_UNIFORM_VOTE]);
    }
    if wave_ballot {
        w.inst(op::CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    }
    if wave_arith {
        w.inst(op::CAPABILITY, &[CAP_GROUP_NON_UNIFORM_ARITHMETIC]);
    }
    if wave_quad {
        w.inst(op::CAPABILITY, &[CAP_GROUP_NON_UNIFORM_QUAD]);
    }
    // The image heap is a runtime array of descriptors, which needs
    // `RuntimeDescriptorArray` (a Vulkan 1.2 / `VK_EXT_descriptor_indexing`
    // capability). Declared only when the shader samples through the heap. The
    // capability requires the extension to be named (SPV_EXT_descriptor_indexing).
    if !image_dims.is_empty() || has_buffer_heap {
        w.inst(op::CAPABILITY, &[CAP_RUNTIME_DESCRIPTOR_ARRAY]);
    }
    // A 1D sampled image needs `Sampled1D`; without it spirv-val rejects the
    // module ("Operand 3 of TypeImage requires ... Sampled1D").
    if image_dims.iter().any(|&(dim, _)| dim == 0) {
        w.inst(op::CAPABILITY, &[CAP_SAMPLED_1D]);
    }
    // A 1D storage image (heap `textureStore`) needs `Image1D`; without it
    // spirv-val rejects the write ("Capability Image1D is required to
    // access storage image"; corpus Cs bytes 16544760+).
    if store_dims.iter().any(|&(dim, _)| dim == 0) {
        w.inst(op::CAPABILITY, &[CAP_IMAGE_1D]);
    }
    // A sample-rate fragment input needs `SampleRateShading`.
    if stage == Stage::Fragment
        && inputs
            .iter()
            .any(|el| matches!(interp_decoration(el, stage), Ok(Some(d)) if d == dec::SAMPLE))
    {
        w.inst(op::CAPABILITY, &[CAP_SAMPLE_RATE_SHADING]);
    }
    // A rowless `SV_Barycentrics` input needs `FragmentBarycentricKHR` and
    // the `SPV_KHR_fragment_shader_barycentric` extension naming it (the
    // grammar associates both the capability and the KHR built-ins with
    // that exact string; the shorter `SPV_KHR_fragment_barycentric` is not
    // an associated extension and spirv-val rejects the capability).
    let want_barycentric = stage == Stage::Fragment
        && inputs
            .iter()
            .any(|el| el.kind == 28 && el.row.is_none() && matches!(el.interp, 2 | 4));
    if want_barycentric {
        w.inst(op::CAPABILITY, &[CAP_FRAGMENT_BARYCENTRIC]);
        // The extension naming it is emitted after ALL capabilities below:
        // SPIR-V's logical layout is capabilities, then extensions, then
        // imports. Interleaving an `OpExtension` between capabilities puts
        // the later `OpCapability` in an invalid layout section
        // (spirv-val: "Capability is in an invalid layout section").
    }
    // A descriptor-heap access chain is decorated `NonUniform` (see the
    // decoration block below), and that decoration requires this capability.
    // Declared only when such a chain is actually emitted: a capability the
    // module does not use is a validation warning.
    if heap_kinds.values().any(|&kind| {
        super::intrinsics::image_dim(kind).is_some()
            || kind == super::intrinsics::KIND_SAMPLER
            || kind == super::intrinsics::KIND_TYPED_BUFFER
            || kind == super::intrinsics::KIND_RAW_BUFFER
    }) {
        w.inst(op::CAPABILITY, &[CAP_SHADER_NON_UNIFORM]);
    }
    // A typed texture UAV is a storage image with an `Unknown` format, so a
    // `textureStore` writing it needs this capability.
    if !texture_uavs.is_empty() || !store_dims.is_empty() {
        w.inst(op::CAPABILITY, &[CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT]);
    }
    // Extensions section: after every capability, before the imports
    // section (SPIR-V logical layout). Both extension namings live here.
    if want_barycentric {
        let ext = string_words("SPV_KHR_fragment_shader_barycentric");
        let count = (1 + ext.len()) as u32;
        w.word((count << 16) | op::EXTENSION);
        for word in ext {
            w.word(word);
        }
    }
    if !image_dims.is_empty() || !store_dims.is_empty() || has_buffer_heap {
        let ext = string_words("SPV_EXT_descriptor_indexing");
        let count = (1 + ext.len()) as u32;
        w.word((count << 16) | op::EXTENSION);
        for word in ext {
            w.word(word);
        }
    }
    // The `GLSL.std.450` extended-instruction set, for the float `unary` ops that
    // have no core SPIR-V opcode (abs, sqrt, floor, trig...). Declared only when
    // the shader uses one. SPIR-V's logical layout puts the imports section
    // *before* `OpMemoryModel`, so this is emitted here, not after it.
    if want_glsl {
        let words = string_words("GLSL.std.450");
        let count = (2 + words.len()) as u32;
        w.word((count << 16) | op::EXT_INST_IMPORT);
        w.word(glsl_id);
        w.out.extend_from_slice(&words);
    }
    w.inst(op::MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL]);

    // The `GLSL.std.450` extended-instruction set, for the float `unary` ops that
    // have no core SPIR-V opcode. Declared only when the shader uses one. It must
    // precede `OpMemoryModel` in the logical layout (SPIR-V section 2.4: the
    // imports section comes before the memory model), so it is emitted just above
    // rather than here -- see the `if want_glsl` block before the memory model.

    // The entry point: `main`. From SPIR-V 1.4 on (this module's header is
    // 1.5), every global variable the entry point uses must be listed in
    // `OpEntryPoint`'s interface: spirv-tools' `is_interface_variable`
    // (validate_interfaces.cpp) counts every non-`Function` `OpVariable` as
    // an interface variable from 1.4 on, so the descriptor, heap, and LDS
    // variables are listed too, not just Input/Output. This is exactly what
    // glslang/DXC emit for a 1.4+ module. Resources are still reached
    // through their binding decorations -- the interface list only names
    // the variables.
    //
    // The heap variables are emitted in the scaffolding section below, but
    // this instruction's word count is fixed here, so their ids are
    // pre-allocated now and the emission sites use these ids.
    let mut heap_image_vars: Vec<Id> = Vec::new();
    if !image_dims.is_empty() {
        for _ in &image_dims {
            heap_image_vars.push(ids.take());
        }
    }
    let pre_sampler_heap_var = if !image_dims.is_empty() {
        Some(ids.take())
    } else {
        None
    };
    let mut heap_store_vars: Vec<Id> = Vec::new();
    if !store_dims.is_empty() {
        for _ in &store_dims {
            heap_store_vars.push(ids.take());
        }
    }
    let pre_buffer_heap_var = if has_buffer_heap {
        Some(ids.take())
    } else {
        None
    };

    let name_words = string_words("main");
    // Word count includes the opcode word itself: opcode, model, function id,
    // then the name words, then every global variable id.
    let builtin_count = [wave_lane_id, want_group_id, want_local_id, want_helper]
        .iter()
        .filter(|&&b| b)
        .count();
    let interface = builtin_count
        + input_var_ids.len()
        + output_var_ids.len()
        + bindings.variables.len()
        + heap_image_vars.len()
        + usize::from(pre_sampler_heap_var.is_some())
        + heap_store_vars.len()
        + usize::from(pre_buffer_heap_var.is_some())
        + global_ids.len();
    let count = (3 + name_words.len() + interface) as u32;
    w.word((count << 16) | op::ENTRY_POINT);
    w.word(entry_model(stage));
    w.word(main_id);
    w.out.extend_from_slice(&name_words);
    if wave_lane_id {
        w.word(lane_var_id);
    }
    if want_group_id {
        w.word(group_var_id);
    }
    if want_local_id {
        w.word(local_var_id);
    }
    if want_helper {
        w.word(helper_var_id);
    }
    for &id in &input_var_ids {
        w.word(id);
    }
    for &id in &output_var_ids {
        w.word(id);
    }
    // The resource variables (root CBV/SRV/UAV, push constants, the shared
    // immediate-sampler array), the descriptor-heap variables, and the LDS
    // globals -- every non-`Function` variable the entry point can reach.
    for var in &bindings.variables {
        w.word(var.id);
    }
    for &id in &heap_image_vars {
        w.word(id);
    }
    if let Some(id) = pre_sampler_heap_var {
        w.word(id);
    }
    for &id in &heap_store_vars {
        w.word(id);
    }
    if let Some(id) = pre_buffer_heap_var {
        w.word(id);
    }
    for &id in &global_ids {
        w.word(id);
    }
    if let Stage::Compute { threads } = stage {
        w.inst(
            op::EXECUTION_MODE,
            &[main_id, MODE_LOCAL_SIZE, threads[0], threads[1], threads[2]],
        );
    }
    // A fragment entry point requires an origin execution mode (spirv-val:
    // "Fragment execution model entry points require either an
    // OriginUpperLeft or OriginLowerLeft execution mode"). D3D12's rasterizer
    // uses a top-left origin, so `OriginUpperLeft` (7) is the match. Without
    // this every Ps module was INVALID once it otherwise translated.
    if matches!(stage, Stage::Fragment) {
        w.inst(op::EXECUTION_MODE, &[main_id, MODE_ORIGIN_UPPER_LEFT]);
        // Writing SV_Depth requires `DepthReplacing` (12, spirv.hpp): Vulkan
        // rejects a FragDepth store without it (VUID-FragDepth-FragDepth-
        // 04216). Corpus: 583 INVALID, previously masked by the literal-bits
        // error the validator reported first.
        let writes_depth = output_vars.iter().any(|v| {
            outputs
                .get(v.elem as usize)
                .is_some_and(|el| builtin_for(el, stage, false) == Some(22))
        });
        if writes_depth {
            w.inst(op::EXECUTION_MODE, &[main_id, MODE_DEPTH_REPLACING]);
        }
    }

    // Types.
    let types_at = w.out.len();
    // The module's `i32` id, needed to give an array-length constant a type.
    // Known here from `type_ids` even though the type itself is emitted in this
    // loop, because ids are allocated before emission. A module with no `i32`
    // gets one emitted first, so the length constants always have a type.
    let i32_ty = match module
        .types
        .iter()
        .position(|t| matches!(t, TypeDef::Int(32)))
    {
        Some(i) => type_ids[i],
        None => {
            let id = ids.take();
            w.inst(op::TYPE_INT, &[id, 32, 1]);
            id
        }
    };
    for (i, def) in module.types.iter().enumerate() {
        let id = type_ids[i];
        match def {
            TypeDef::Void => w.inst(op::TYPE_VOID, &[id]),
            // A 1-bit integer is a boolean in SPIR-V: `OpTypeBool`, not
            // `OpTypeInt 1`. Emitting `OpTypeInt 1` is invalid and made NVIDIA's
            // compiler crash (spirv-val: "Invalid number of bits (1)").
            TypeDef::Int(1) => w.inst(op::TYPE_BOOL, &[id]),
            TypeDef::Int(bits) => w.inst(op::TYPE_INT, &[id, *bits, 0]),
            TypeDef::Half => {
                // A 16-bit float: `OpTypeFloat` width 16. Its use needs the
                // `Float16` capability, which a later pass adds when a shader
                // actually has one; the type alone is harmless.
                w.inst(op::TYPE_FLOAT, &[id, 16]);
            }
            TypeDef::Float => w.inst(op::TYPE_FLOAT, &[id, 32]),
            TypeDef::Double => w.inst(op::TYPE_FLOAT, &[id, 64]),
            TypeDef::Ptr(pointee, space) => {
                // A pointer to a function type: SPIR-V does not allow
                // `OpTypePointer` whose pointee is `OpTypeFunction`, so the
                // pointee type is emitted as `OpTypeVoid` instead. This is
                // valid: the pointer is never dereferenced (it is a null
                // constant from the DXIL module's function declarations), and
                // its type id is only referenced by `OpConstantNull`.
                let pointee_ty = if matches!(
                    module.types.get(pointee.0 as usize),
                    Some(TypeDef::Func(..))
                ) {
                    // Use the void type id, or find one.
                    module
                        .types
                        .iter()
                        .position(|t| matches!(t, TypeDef::Void))
                        .map(|i| type_ids[i])
                        .unwrap_or(0)
                } else {
                    type_ids[pointee.0 as usize]
                };
                let class = storage_class(*space);
                w.inst(op::TYPE_POINTER, &[id, class, pointee_ty]);
            }
            TypeDef::Array(n, elem) => {
                // An array needs a constant length. `n` is a literal count, so
                // it is written as a constant id; allocate one lazily.
                let len = const_u32(&mut w, &mut ids, i32_ty, *n);
                w.inst(op::TYPE_ARRAY, &[id, type_ids[elem.0 as usize], len]);
            }
            TypeDef::Struct(name, fields) => {
                let mut r = vec![id];
                r.extend(fields.iter().map(|f| type_ids[f.0 as usize]));
                w.inst(op::TYPE_STRUCT, &r);
                let _ = name; // names are a debug pass, not needed for validity
            }
            TypeDef::Func(ret, params) => {
                let mut r = vec![id, type_ids[ret.0 as usize]];
                r.extend(params.iter().map(|p| type_ids[p.0 as usize]));
                w.inst(op::TYPE_FUNCTION, &r);
            }
        }
    }

    // Constants. Emitted in two passes: scalar constants first (Int, Half,
    // Float, Undef, and pointer-typed nulls), then `Aggregate` composites.
    // SPIR-V requires a constant to be defined before it is referenced; an
    // `OpConstantComposite` may reference an element constant whose index in
    // `module.consts` is higher than its own, so emitting in storage order
    // produces a forward reference that `spirv-val` rejects ("ID has not been
    // defined"). Two passes — scalars then composites — guarantees all element
    // constants exist before any composite references them, because a composite
    // can only reference scalars or earlier composites (the module is built that
    // way: an aggregate's elements are themselves constants, and the lowering
    // never creates a circular dependency).
    for (i, (ty, c)) in module.consts.iter().enumerate() {
        if matches!(c, Const::Aggregate(..)) {
            continue;
        }
        let id = const_ids[i];
        let ty_id = type_ids[ty.0 as usize];
        // A pointer-typed constant is a null pointer in the DXIL module (a zero
        // or `undef` stored where a pointer is expected). `OpConstant` and
        // `OpConstantComposite` with a pointer type id are invalid -- `spirv-val`:
        // "Type Id N is not a scalar numeric type" -- and an NVIDIA driver may
        // crash on it. `OpConstantNull` is the SPIR-V form for any constant
        // whose type is a pointer, regardless of which `Const` variant it is.
        if let Some(TypeDef::Ptr(_, space)) = module.types.get(ty.0 as usize) {
            // `OpConstantNull` may only return a logical pointer in the
            // StorageBuffer or Workgroup storage classes (with the
            // variable-pointers capabilities) — upstream spirv-val's
            // `ValidateLogicalPointerReturns`. Private (space 0, the
            // corpus's 2,863 Ps modules) is INVALID there; our
            // spirv-tools 0.13.3 predates that validator file and accepted
            // them, which is the whole game-vs-corpus class-5 divergence.
            // See `pointer_null_class_legal` and the `OpUndef` arm below.
            if !pointer_null_class_legal(storage_class(*space)) {
                // `OpConstantNull` returning a pointer in a class other
                // than Workgroup/StorageBuffer is INVALID under the
                // logical-pointer-returns rule (upstream
                // `validate_logical_pointers.cpp`, absent from our
                // spirv-tools 0.13.3 — which is why the corpus gate
                // accepted these modules while the Vulkan validation
                // layer, api 1.4.370, rejected them in-game: class 5,
                // `%93 = OpConstantNull %_ptr_Private__struct_35`).
                // `OpUndef` of the same pointer type is exempt from that
                // rule ("Core spec bugs" carve-out) and is the correct
                // rendering of a DXIL `undef` pointer constant, which is
                // what these are: function-declaration nulls, never
                // dereferenced (measured: unreferenced in
                // `d166-VS`/`edc1-PS` corpus words). Emit `OpUndef`
                // instead of refusing — a clean refusal would drop every
                // shader carrying one of these dead constants.
                w.result(op::UNDEF, ty_id, id, &[]);
            } else {
                w.result(op::CONSTANT_NULL, ty_id, id, &[]);
            }
            continue;
        }
        match c {
            Const::Int(v) => {
                // A 1-bit integer is a boolean constant: `OpConstantTrue` /
                // `OpConstantFalse`, not `OpConstant` of an `OpTypeBool`.
                if int_width(module, *ty) == 1 {
                    let opcode = if *v != 0 {
                        op::CONSTANT_TRUE
                    } else {
                        op::CONSTANT_FALSE
                    };
                    w.result(opcode, ty_id, id, &[]);
                    continue;
                }
                // A 32-bit literal is one word; wider types are split.
                let bits = int_width(module, *ty);
                let words = int_literal(*v, bits);
                w.result(op::CONSTANT, ty_id, id, &words);
            }
            Const::Half(bits) => {
                // f16: the 16 bits sit in the low half of one word.
                w.result(op::CONSTANT, ty_id, id, &[u32::from(*bits)]);
            }
            Const::Float(bits) => {
                w.result(op::CONSTANT, ty_id, id, &[*bits]);
            }
            Const::Undef => {
                // `OpUndef` is a separate opcode; a zero constant is the
                // closest thing and is what an undefined value means here.
                w.result(op::CONSTANT, ty_id, id, &[0]);
            }
            Const::Aggregate(_) => unreachable!(),
        }
    }
    // Second pass: composites, whose elements are now all defined.
    for (i, (ty, c)) in module.consts.iter().enumerate() {
        let Const::Aggregate(elements) = c else {
            continue;
        };
        let id = const_ids[i];
        let ty_id = type_ids[ty.0 as usize];
        let r: Vec<u32> = elements
            .iter()
            .map(|&e| const_ids[e as usize])
            .collect();
        w.result(op::CONSTANT_COMPOSITE, ty_id, id, &r);
    }

    // ---- the resource interface -------------------------------------------
    //
    // The variables the handles name, each with the types it needs. This runs
    // after the module's own types and constants because a resource's index
    // type and array length are emitted here, and before the function because
    // SPIR-V wants every global `OpVariable` ahead of the code that uses it.
    //
    // Only the root UAV path is written so far: a storage buffer that is a
    // runtime array of `i32`, which is how the title reads and writes its
    // buffers (raw dwords at computed offsets). The push-constant and root-CBV
    // paths follow the same shape and are added once this one is proven on the
    // device.
    let mut res = Res {
        heap_kind_of,
        ..Res::default()
    };
    if let Stage::Compute { threads } = stage {
        res.local_size = threads;
    }
    if want_glsl {
        res.glsl = Some(glsl_id);
    }
    // A wave intrinsic's `Scope` operand is the constant `Subgroup` (3). It is
    // declared here, after every type and before the body, only when the shader
    // votes or broadcasts: a constant inside a function body is invalid, and it
    // reuses the module's `i32` type (a second `OpTypeInt 32` is a duplicate
    // declaration, which SPIR-V forbids).
    if wave_vote || wave_ballot || wave_arith || wave_quad {
        let scope = ids.take();
        w.result(op::CONSTANT, i32_ty, scope, &[SCOPE_SUBGROUP]);
        res.wave_scope = Some(scope);
    }
    // A `quadOp` swap takes its direction as a constant id (0 across x, 1 across
    // y, 2 the diagonal). Declared here, in the type section, only when a quad op
    // is used: a constant cannot appear in a function body.
    if wave_quad {
        let mut dirs = [0u32; 3];
        for (value, slot) in dirs.iter_mut().enumerate() {
            let id = ids.take();
            w.result(op::CONSTANT, i32_ty, id, &[value as u32]);
            *slot = id;
        }
        res.quad_swap_consts = Some(dirs);
    }
    // A `waveActiveBallot` yields a `uvec4` (four unsigned lane masks). The
    // lowering reads it as the `dx.types.fouri32` struct, whose members are the
    // module's own 32-bit integer type -- which the writer emits as
    // `OpTypeInt 32 0` (unsigned, see `TypeDef::Int`). So the vector element and
    // the struct members are the same type, and each lane extracts straight into
    // a struct field with no bitcast. Only the vector type is new.
    if ballot_result {
        let uvec4 = ids.take();
        w.inst(op::TYPE_VECTOR, &[uvec4, i32_ty, 4]);
        res.uvec4 = Some(uvec4);
        res.i32 = i32_ty;
    }
    // The module's boolean type, needed by any compare the body lowers (min/max
    // become a compare and a select). Set whether or not the shader has a
    // resource variable.
    res.bool_ty = module
        .types
        .iter()
        .position(|t| matches!(t, TypeDef::Int(1)))
        .map(|i| type_ids[i]);
    res.f32_ty = module
        .types
        .iter()
        .position(|t| matches!(t, TypeDef::Float))
        .map(|i| type_ids[i]);
    if want_saturate {
        let f32_ty = res.f32_ty.ok_or(Unwritable::Unsupported("no f32 for Saturate"))?;
        let szero = ids.take();
        w.result(op::CONSTANT, f32_ty, szero, &[0]);
        let sone = ids.take();
        w.result(op::CONSTANT, f32_ty, sone, &[0x3f80_0000]);
        res.f32_zero = Some(szero);
        res.f32_one = Some(sone);
    }
    // The module's 64-bit float (`makeDouble`/`splitDouble`/`waveActiveOp.f64`).
    // A `uvec2` is its two 32-bit words, the shape `OpBitcast` needs to move
    // between the f64 value and a pair of dwords.
    res.f64_ty = module
        .types
        .iter()
        .position(|t| matches!(t, TypeDef::Double))
        .map(|i| type_ids[i]);
    if f64_result {
        let uvec2 = ids.take();
        w.inst(op::TYPE_VECTOR, &[uvec2, i32_ty, 2]);
        res.uvec2 = Some(uvec2);
        res.i32 = i32_ty;
    }
    // A 64-bit atomic: the module's i64 type and an i64 storage pointer (the same
    // memory as the i32 buffer, viewed as 64-bit words).
    if i64_atomic {
        res.i64_ty = module
            .types
            .iter()
            .position(|t| matches!(t, TypeDef::Int(64)))
            .map(|i| type_ids[i]);
        let i64_id = res.i64_ty.ok_or(Unwritable::Unsupported("no i64 for an i64 atomic"))?;
        let p = ids.take();
        w.inst(op::TYPE_POINTER, &[p, SC_STORAGE_BUFFER, i64_id]);
        res.storage_i64_ptr = Some(p);
        res.i32 = i32_ty;
    }
    // `legacyF16ToF32`: the bit-manipulation constants. All are i32 (the module's
    // 32-bit integer), declared here so the widening can run in the body; a
    // constant may not appear in a function. The f32 `2^-24` is the weight of a
    // half's mantissa in a subnormal.
    if want_f16_widen {
        let f32_id = res
            .f32_ty
            .ok_or(Unwritable::Unsupported("no f32 for a legacyF16ToF32"))?;
        // The f32 `2^-24` first, so it is not interleaved with the closure below.
        let two_pow_neg24 = ids.take();
        w.result(op::CONSTANT, f32_id, two_pow_neg24, &[0x3380_0000]);
        let mut small = |v: u32| {
            let id = ids.take();
            w.result(op::CONSTANT, i32_ty, id, &[v]);
            id
        };
        res.f16_widen = Some(F16Widen {
            mask16: small(0xFFFF),
            sign16: small(0x8000),
            exp_mask: small(0x1F),
            mant_mask: small(0x3FF),
            shift_exp: small(10),
            shift_mant: small(13),
            shift_sign: small(16),
            exp_bias: small(112),
            shift_f32_exp: small(23),
            inf_bits: small(0x7F80_0000),
            two_pow_neg24,
        });
        res.i32 = i32_ty;
    }
    // Decorations go in the annotation section, which precedes every type
    // and global. They are collected here and spliced in before the type
    // section below (SPIR-V's logical layout requires it; interleaving them
    // with types makes NVIDIA's compiler crash rather than reject). The buffer
    // is unconditional so the built-in lane-id variable (below) can decorate a
    // shader that has no resources at all.
    let mut decos = Words::default();
    // Every descriptor-heap access chain is `NonUniform`. The index is a
    // runtime value (`lower.rs:12983` passes `shs[0]`), so two lanes of one
    // subgroup may name different descriptors; without the decoration the
    // compiler is entitled to treat the chain as subgroup-uniform and hoist or
    // merge it, which is wrong and shows up as lanes reading each other's
    // texture. Emitted here rather than beside the chain because SPIR-V's
    // logical layout puts every annotation before the first type, and the chain
    // is emitted later with the body -- the comment on `createHandleFromHeap`
    // claimed this decoration existed long before it did.
    //
    // Image (1..=9), sampler (14) and buffer (10/11) kinds all become an access
    // chain into their heap, so all three carry the decoration. (`NonUniform` on
    // a descriptor *variable* is not legal; on the chain result it is.)
    for (&inst, &kind) in &heap_kinds {
        if super::intrinsics::image_dim(kind).is_none()
            && kind != super::intrinsics::KIND_SAMPLER
            && kind != super::intrinsics::KIND_TYPED_BUFFER
            && kind != super::intrinsics::KIND_RAW_BUFFER
        {
            continue;
        }
        let id = inst_ids[inst as usize];
        if id != 0 {
            decos.inst(op::DECORATE, &[id, dec::NON_UNIFORM]);
        }
    }
    // A shader that samples through the heap needs the same i32 scaffolding a
    // resource shader does, so the block below runs for either. An LDS-atomic
    // shader needs it too: the scope/semantics constants an `OpAtomic*` on
    // group-shared memory carries are made here, and a compute shader with
    // only shared memory and atomics has no descriptor bindings to trip the
    // first condition.
    if !bindings.variables.is_empty()
        || !image_dims.is_empty()
        || !store_dims.is_empty()
        || has_buffer_heap
        || lds_atomic
        || position.is_some() // indices for scalar stores into BuiltIn Position
    {
        // The `i32` type: `module.types` almost always has one, but a shader
        // that touches no integer could not, so it is made if missing.
        let i32_id = match module
            .types
            .iter()
            .position(|t| matches!(t, TypeDef::Int(32)))
        {
            Some(i) => type_ids[i],
            None => {
                let id = ids.take();
                w.inst(op::TYPE_INT, &[id, 32, 1 /* signed */]);
                id
            }
        };
        res.i32 = i32_id;
        // The constant `2`, for `at >> 2`. Only made if a storage buffer needs it.
        let shift_two = {
            let id = ids.take();
            w.result(op::CONSTANT, i32_id, id, &[2]);
            id
        };
        res.shift_two = Some(shift_two);
        // The constant `0`, the struct-member index of every access chain.
        let zero = {
            let id = ids.take();
            w.result(op::CONSTANT, i32_id, id, &[0]);
            id
        };
        res.zero = Some(zero);
        // The constant `1`, for a `getDimensions` depth of a 2D image.
        let one = {
            let id = ids.take();
            w.result(op::CONSTANT, i32_id, id, &[1]);
            id
        };
        res.one = Some(one);
        // The row constants: `4` and `0..=3`. Made here, in the type/constant
        // section, because a `cbufferLoadLegacy` runs in the body and must not
        // emit a type there (`OpTypeInt` in a function is invalid).
        let mut small = |v: u32| {
            let id = ids.take();
            w.result(op::CONSTANT, i32_id, id, &[v]);
            id
        };
        res.four = Some(small(4));
        res.two = Some(small(2));
        res.dword_offsets = (0..4).map(&mut small).collect();
        // The atomic scope `Device` is 1 and the semantics `Relaxed` is 0; the
        // latter is the same constant an access chain starts with.
        res.atomic_scope = Some(small(1));
        res.atomic_relaxed = Some(zero);
        // The barrier constants: `Scope::Workgroup` (2) and
        // `WorkgroupMemory | AcquireRelease` (0x100 | 0x2 | 0x8 = 0x10a).
        // Populated here, in the type/constant section, because an
        // `OpConstant` in a function body is invalid ("Constant cannot appear
        // in a function declaration"). They are always made — the cost is two
        // constants, and a barrier arm that has to check `Option` on a hot
        // path is worse than two unused ids.
        res.barrier_scope = Some(small(SCOPE_WORKGROUP));
        res.barrier_semantics = Some(small(SEMANTICS_WORKGROUP_ACQUIRE_RELEASE));

        // Decorations go in the annotation section, which precedes every type
        // and global. They are collected here and spliced in before the type
        // section below (SPIR-V's logical layout requires it; interleaving them
        // with types makes NVIDIA's compiler crash rather than reject).
        for var in &bindings.variables {
            // A typed texture UAV (`textureStore`): a `STORAGE_IMAGE`, declared
            // as an `OpTypeImage sampled=2` variable at its own binding. This
            // must come before the buffer arm because the handle is still a
            // `RootUav`, but the resource is a texture.
            if let super::intrinsics::Handle::RootUav(slot) = var.handle
                && texture_uavs.contains(&slot)
            {
                // OpTypeImage <f32> 2D depth=0 arrayed=0 ms=0 sampled=2
                // format=Unknown(0) -- a storage image the shader writes. A
                // `textureStore.f32` shader has an f32 type; if it somehow
                // does not, fall back to the integer type rather than refuse.
                let sampled_ty = res.f32_ty.unwrap_or(i32_id);
                let img = ids.take();
                w.inst(op::TYPE_IMAGE, &[img, sampled_ty, op::DIM_2D, 0, 0, 0, 2, 0]);
                let ptr = ids.take();
                w.inst(op::TYPE_POINTER, &[ptr, SC_UNIFORM_CONSTANT, img]);
                w.inst(op::VARIABLE, &[ptr, var.id, SC_UNIFORM_CONSTANT]);
                if let Some((set, binding)) =
                    super::bindings::set_binding_image(var.handle)
                {
                    decos.inst(op::DECORATE, &[var.id, dec::DESCRIPTOR_SET, set]);
                    decos.inst(op::DECORATE, &[var.id, dec::BINDING, binding]);
                }
                // The image type, so a later `textureStore` knows it.
                res.uav_image_ty = Some(img);
                res.uav_image_var.push((slot, var.id));
                // The coordinate (i32 vec2) and texel (f32 vec4) the store
                // constructs, if a sampler path has not already made them.
                if res.i32_vec2.is_none() {
                    let i2 = ids.take();
                    w.inst(op::TYPE_VECTOR, &[i2, i32_id, 2]);
                    res.i32_vec2 = Some(i2);
                }
                if res.f32_vec4.is_none() {
                    let fty = res.f32_ty.unwrap_or(i32_id);
                    let v4 = ids.take();
                    w.inst(op::TYPE_VECTOR, &[v4, fty, 4]);
                    res.f32_vec4 = Some(v4);
                }
                continue;
            }
            match var.handle {
                super::intrinsics::Handle::RootUav(_) | super::intrinsics::Handle::RootSrv(_) => {
                    // OpTypeRuntimeArray of i32, then a Block struct wrapping
                    // it (a storage buffer's pointee is a struct with a runtime
                    // array as its last member), then a StorageBuffer pointer.
                    let arr = ids.take();
                    w.inst(op::TYPE_RUNTIME_ARRAY, &[arr, i32_id]);
                    decos.inst(op::DECORATE, &[arr, dec::ARRAY_STRIDE, 4]);
                    let block = ids.take();
                    w.inst(op::TYPE_STRUCT, &[block, arr]);
                    decos.inst(op::DECORATE, &[block, dec::BLOCK]);
                    decos.inst(op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);
                    let ptr = ids.take();
                    w.inst(op::TYPE_POINTER, &[ptr, SC_STORAGE_BUFFER, block]);
                    w.inst(op::VARIABLE, &[ptr, var.id, SC_STORAGE_BUFFER]);
                    if let Some((set, binding)) = super::bindings::set_binding(var.handle) {
                        decos.inst(op::DECORATE, &[var.id, dec::DESCRIPTOR_SET, set]);
                        decos.inst(op::DECORATE, &[var.id, dec::BINDING, binding]);
                    }
                    // The i32 storage pointer an access chain into this buffer
                    // yields. One per module is enough (they are all i32).
                    if res.storage_i32_ptr.is_none() {
                        let p = ids.take();
                        w.inst(op::TYPE_POINTER, &[p, SC_STORAGE_BUFFER, i32_id]);
                        res.storage_i32_ptr = Some(p);
                    }
                }
                // Push constants: a `PushConstant` block of `i32` covering the
                // guaranteed 256 bytes (64 dwords). The title reads it as raw
                // dwords, so an array of `i32` is the whole layout. It has no
                // set or binding; the pipeline layout declares the range.
                super::intrinsics::Handle::UserData => {
                    // Tripwire (pso draft §5.3): the block is exactly 256 B by
                    // design and the host layout declares the same 256 B
                    // (descriptor.rs `MAX_PUSH`). Growing `MAX_PUSH` without
                    // growing the host range re-opens the purple class-2
                    // mismatch (shader block outside the pipeline range) —
                    // refuse named here instead of emitting a module no legal
                    // layout can serve. Unreachable while MAX_PUSH == 256.
                    if MAX_PUSH > 256 {
                        return Err(Unwritable::Unsupported(
                            "the user-data block exceeds 256 bytes (grow the host push range with it)",
                        ));
                    }
                    let len = const_u32(&mut w, &mut ids, i32_id, MAX_PUSH / 4);
                    let arr = ids.take();
                    w.inst(op::TYPE_ARRAY, &[arr, i32_id, len]);
                    decos.inst(op::DECORATE, &[arr, dec::ARRAY_STRIDE, 4]);
                    let block = ids.take();
                    w.inst(op::TYPE_STRUCT, &[block, arr]);
                    decos.inst(op::DECORATE, &[block, dec::BLOCK]);
                    decos.inst(op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);
                    let ptr = ids.take();
                    w.inst(op::TYPE_POINTER, &[ptr, SC_PUSH_CONSTANT, block]);
                    w.inst(op::VARIABLE, &[ptr, var.id, SC_PUSH_CONSTANT]);
                    if res.push_i32_ptr.is_none() {
                        let p = ids.take();
                        w.inst(op::TYPE_POINTER, &[p, SC_PUSH_CONSTANT, i32_id]);
                        res.push_i32_ptr = Some(p);
                    }
                }
                // A root CBV: the same shape as a root SRV/UAV, in the
                // `StorageBuffer` storage class, `Block`-decorated. The
                // title reads it as dwords, so an `i32` runtime array is the
                // layout. StorageBuffer is the agreed host contract
                // (`vulkan/descriptor.rs`: the set-1 `b<i>` bindings are
                // declared `STORAGE_BUFFER`), and it is the only legal home
                // for a runtime array at this module's SPIR-V 1.5 header:
                // a `Uniform` block holding a runtime array must be
                // `BufferBlock`-decorated (VUID-04680, as spirv-tools
                // enforces it), but `BufferBlock`'s grammar entry has
                // `lastVersion 1.3`, so it is illegal above SPIR-V 1.3; and
                // `Block`+runtime-array in `Uniform` needs the
                // `shaderUniformBufferUnsizedArray` device feature
                // (VUID-11806), which the host does not enable.
                // The immediate samplers: one immutable `OpTypeSampler`
                // array at set 0 binding 0, sized to what the host declares
                // (the `static_samplers` parameter, from
                // `HostShader.samplers.len()`), matching `descriptor.rs`'s
                // set-0 layout. The sampler type is shared with the heap
                // block below when both appear. Index constants for every
                // declared slot are module constants (an access chain in the
                // body cannot create one), made here for the
                // `createHandleFromBinding` arm.
                super::intrinsics::Handle::StaticSampler(_) => {
                    let samp_ty = match res.sampler_ty {
                        Some(t) => t,
                        None => {
                            let t = ids.take();
                            w.inst(op::TYPE_SAMPLER, &[t]);
                            res.sampler_ty = Some(t);
                            t
                        }
                    };
                    let len = const_u32(&mut w, &mut ids, i32_id, static_samplers);
                    let arr = ids.take();
                    w.inst(op::TYPE_ARRAY, &[arr, samp_ty, len]);
                    let ptr = ids.take();
                    w.inst(op::TYPE_POINTER, &[ptr, SC_UNIFORM_CONSTANT, arr]);
                    w.inst(op::VARIABLE, &[ptr, var.id, SC_UNIFORM_CONSTANT]);
                    if let Some((set, binding)) = super::bindings::set_binding(var.handle) {
                        decos.inst(op::DECORATE, &[var.id, dec::DESCRIPTOR_SET, set]);
                        decos.inst(op::DECORATE, &[var.id, dec::BINDING, binding]);
                    }
                    let elem_ptr = ids.take();
                    w.inst(op::TYPE_POINTER, &[elem_ptr, SC_UNIFORM_CONSTANT, samp_ty]);
                    res.static_sampler_var = Some(var.id);
                    res.static_sampler_elem_ptr = Some(elem_ptr);
                    res.static_sampler_consts = (0..static_samplers)
                        .map(|n| const_u32(&mut w, &mut ids, i32_id, n))
                        .collect();
                }
                super::intrinsics::Handle::RootCbv(_) => {
                    let arr = ids.take();
                    w.inst(op::TYPE_RUNTIME_ARRAY, &[arr, i32_id]);
                    decos.inst(op::DECORATE, &[arr, dec::ARRAY_STRIDE, 4]);
                    let block = ids.take();
                    w.inst(op::TYPE_STRUCT, &[block, arr]);
                    decos.inst(op::DECORATE, &[block, dec::BLOCK]);
                    decos.inst(op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);
                    let ptr = ids.take();
                    w.inst(op::TYPE_POINTER, &[ptr, SC_STORAGE_BUFFER, block]);
                    w.inst(op::VARIABLE, &[ptr, var.id, SC_STORAGE_BUFFER]);
                    if let Some((set, binding)) = super::bindings::set_binding(var.handle) {
                        decos.inst(op::DECORATE, &[var.id, dec::DESCRIPTOR_SET, set]);
                        decos.inst(op::DECORATE, &[var.id, dec::BINDING, binding]);
                    }
                    if res.cbv_i32_ptr.is_none() {
                        let p = ids.take();
                        w.inst(op::TYPE_POINTER, &[p, SC_STORAGE_BUFFER, i32_id]);
                        res.cbv_i32_ptr = Some(p);
                    }
                }
                other => {
                    return Err(Unwritable::Unsupported(match other {
                        super::intrinsics::Handle::UserData => "push constants (not yet emitted)",
                        super::intrinsics::Handle::RootCbv(_) => "root CBV (not yet emitted)",
                        _ => "resource (not yet emitted)",
                    }));
                }
            }
        }
        // The constant-buffer handles, so a `cbufferLoadLegacy` can pick the
        // push-constant or uniform storage class for the handle it is given.
        for var in &bindings.variables {
            if matches!(
                var.handle,
                super::intrinsics::Handle::UserData | super::intrinsics::Handle::RootCbv(_)
            ) {
                res.const_vars.push((var.id, var.handle));
            }
        }

        // The image heap: `ResourceDescriptorHeap[]` as **bare sampled images**
        // (set 2 binding `HEAP_IMAGES` = 2, `SAMPLED_IMAGE` descriptors). The
        // title reads textures through `createHandleFromHeap(index, false, …)`,
        // an access chain into this array yielding an `OpTypeImage` pointer;
        // the sampler is a separate heap (binding `HEAP_SAMPLERS`), combined
        // per sample with `OpSampledImage`. One array variable per distinct
        // `(Dim, arrayed)` the shader's handles carry, every variable aliased
        // to the one binding -- a shader sampling two dimensions gets two
        // variables at binding 2, where the combined-descriptor shape forced
        // a refusal (Claude 1150's sampler design). Declared only when the
        // shader samples.
        if !image_dims.is_empty() {
            let f32_ty = res.f32_ty.ok_or(Unwritable::Unsupported("no f32 for the image heap"))?;
            // `OpTypeImage sampled_type Dim depth arrayed ms sampled format`. A
            // compare sample needs `depth = 1`; an ordinary sample keeps a
            // colour image (`depth = 0`).
            let depth = if depth_heap { 1 } else { 0 };
            // The per-dimension types and arrays are declared below, after the
            // shared scaffolding (texel/coordinate vectors, the f32 zero).
            // The texel and coordinate vector types the sample needs.
            let v4 = ids.take();
            w.inst(op::TYPE_VECTOR, &[v4, f32_ty, 4]);
            let v2 = ids.take();
            w.inst(op::TYPE_VECTOR, &[v2, f32_ty, 2]);
            // The 3-component coordinate a 3D or cube sample needs.
            let v3 = ids.take();
            w.inst(op::TYPE_VECTOR, &[v3, f32_ty, 3]);
            // The integer coordinate vector a texel fetch needs.
            let i2 = ids.take();
            w.inst(op::TYPE_VECTOR, &[i2, res.i32, 2]);
            let i3 = ids.take();
            w.inst(op::TYPE_VECTOR, &[i3, res.i32, 3]);
            // The `f32` constant 0.0 (bits 0), the explicit LOD of a compute
            // sample.
            let fzero = ids.take();
            w.result(op::CONSTANT, f32_ty, fzero, &[0]);
            // One bare runtime array per `(Dim, arrayed)`, every variable
            // decorated to the same set/binding (`HEAP_IMAGES`). A Vulkan
            // bindless image array is a **bare** runtime array in
            // `UniformConstant` (a Block struct is illegal: VUID-04667 forbids
            // an opaque type in a struct, and a bare array is only legal with
            // the `RuntimeDescriptorArray` capability, declared above). It
            // carries no `ArrayStride`: an opaque descriptor array has no
            // explicit layout (VUID-10684).
            for (k, &(dim, arrayed)) in image_dims.iter().enumerate() {
                let img = ids.take();
                w.inst(
                    op::TYPE_IMAGE,
                    &[img, f32_ty, dim, depth, arrayed as u32, 0 /* not ms */, 1 /* sampled */, 0 /* Unknown format */],
                );
                let si = ids.take();
                w.inst(op::TYPE_SAMPLED_IMAGE, &[si, img]);
                let arr = ids.take();
                w.inst(op::TYPE_RUNTIME_ARRAY, &[arr, img]);
                let ptr = ids.take();
                w.inst(op::TYPE_POINTER, &[ptr, SC_UNIFORM_CONSTANT, arr]);
                // The variable id was pre-allocated before the entry point so
                // the interface could list it (SPIR-V 1.4+).
                let var = heap_image_vars[k];
                w.inst(op::VARIABLE, &[ptr, var, SC_UNIFORM_CONSTANT]);
                decos.inst(op::DECORATE, &[var, dec::DESCRIPTOR_SET, SET_HEAPS]);
                decos.inst(op::DECORATE, &[var, dec::BINDING, HEAP_IMAGES]);
                // The pointer type an access chain into this array yields.
                let ep = ids.take();
                w.inst(op::TYPE_POINTER, &[ep, SC_UNIFORM_CONSTANT, img]);
                res.image_heaps.push(HeapImageDim {
                    dim,
                    arrayed,
                    var,
                    elem_ptr: ep,
                    image_ty: img,
                    sampled_ty: si,
                });
            }
            if image_dims.len() == 1 {
                res.image_dim = Some(image_dims[0]);
            }
            res.f32_vec4 = Some(v4);
            res.f32_vec2 = Some(v2);
            res.f32_vec3 = Some(v3);
            res.i32_vec2 = Some(i2);
            res.i32_vec3 = Some(i3);
            // Saturate already declared its own zero above when present; the
            // image-heap zero is a distinct constant (both are legal module
            // constants, and keeping them separate avoids coupling the two).
            res.f32_zero = Some(fzero);

            // The **separate sampler heap** (`SamplerDescriptorHeap[]`, set 2
            // binding `HEAP_SAMPLERS` = 1). A title's sampler index is a
            // runtime value -- `lower.rs:12983` builds `args = vec![h, sh]`,
            // where `sh` comes from `shs[0]` -- so it cannot be baked into the
            // image descriptor at the image's index. The image and the sampler
            // are therefore two heaps, combined per sample with
            // `OpSampledImage` (86). Declared only when the shader samples,
            // like the image heap.
            // Shared with the immediate-sampler declaration above when the
            // shader uses both paths (one OpTypeSampler type per module).
            let samp_ty = match res.sampler_ty {
                Some(t) => t,
                None => {
                    let t = ids.take();
                    w.inst(op::TYPE_SAMPLER, &[t]);
                    t
                }
            };
            let samp_arr = ids.take();
            w.inst(op::TYPE_RUNTIME_ARRAY, &[samp_arr, samp_ty]);
            let samp_ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[samp_ptr, SC_UNIFORM_CONSTANT, samp_arr]);
            // The variable id was pre-allocated before the entry point so the
            // interface could list it (SPIR-V 1.4+). This block runs exactly
            // when `image_dims` is non-empty, which is when the id exists.
            let samp_var = pre_sampler_heap_var
                .expect("the sampler-heap interface id was pre-allocated");
            w.inst(op::VARIABLE, &[samp_ptr, samp_var, SC_UNIFORM_CONSTANT]);
            decos.inst(op::DECORATE, &[samp_var, dec::DESCRIPTOR_SET, SET_HEAPS]);
            decos.inst(op::DECORATE, &[samp_var, dec::BINDING, HEAP_SAMPLERS]);
            // The pointer type an access chain into the sampler array yields.
            let samp_elem_ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[samp_elem_ptr, SC_UNIFORM_CONSTANT, samp_ty]);
            res.sampler_heap_var = Some(samp_var);
            res.sampler_elem_ptr = Some(samp_elem_ptr);
            res.sampler_ty = Some(samp_ty);
        }

        // The **storage-image heap** (`ResourceDescriptorHeap[]` as storage
        // images, set 2 binding `HEAP_UAV_IMAGES`). A `textureStore` through
        // a heap handle writes one of these: `OpImageWrite` accepts only a
        // `sampled = 2` image, and a binding carries one descriptor type, so
        // the storage heap is declared beside the sampled one, one bare
        // runtime array per `(Dim, arrayed)` a store targets. Declared only
        // when a store does. The texel/coordinate scaffolding is shared with
        // the sampled heap above and with the root texture-UAV arm, so a
        // store-only shader (no samples) declares it here.
        if !store_dims.is_empty() {
            let f32_ty = res.f32_ty.ok_or(Unwritable::Unsupported("no f32 for the storage-image heap"))?;
            if res.f32_vec4.is_none() {
                let v4 = ids.take();
                w.inst(op::TYPE_VECTOR, &[v4, f32_ty, 4]);
                res.f32_vec4 = Some(v4);
            }
            if res.i32_vec2.is_none() {
                let i2 = ids.take();
                w.inst(op::TYPE_VECTOR, &[i2, res.i32, 2]);
                res.i32_vec2 = Some(i2);
            }
            if res.i32_vec3.is_none() {
                let i3 = ids.take();
                w.inst(op::TYPE_VECTOR, &[i3, res.i32, 3]);
                res.i32_vec3 = Some(i3);
            }
            for (k, &(dim, arrayed)) in store_dims.iter().enumerate() {
                let img = ids.take();
                w.inst(
                    op::TYPE_IMAGE,
                    &[img, f32_ty, dim, 0 /* not depth */, arrayed as u32, 0 /* not ms */, 2 /* storage */, 0 /* Unknown format */],
                );
                let arr = ids.take();
                w.inst(op::TYPE_RUNTIME_ARRAY, &[arr, img]);
                let ptr = ids.take();
                w.inst(op::TYPE_POINTER, &[ptr, SC_UNIFORM_CONSTANT, arr]);
                // The variable id was pre-allocated before the entry point so
                // the interface could list it (SPIR-V 1.4+).
                let var = heap_store_vars[k];
                w.inst(op::VARIABLE, &[ptr, var, SC_UNIFORM_CONSTANT]);
                decos.inst(op::DECORATE, &[var, dec::DESCRIPTOR_SET, SET_HEAPS]);
                decos.inst(op::DECORATE, &[var, dec::BINDING, HEAP_UAV_IMAGES]);
                // The pointer type an access chain into this array yields.
                let ep = ids.take();
                w.inst(op::TYPE_POINTER, &[ep, SC_UNIFORM_CONSTANT, img]);
                res.store_heaps.push(HeapStoreDim {
                    dim,
                    arrayed,
                    var,
                    elem_ptr: ep,
                    image_ty: img,
                });
            }
        }

        // The **buffer heap** (`ResourceDescriptorHeap[]` as buffers, set 2
        // binding `HEAP_VIEWS` = 0). A buffer reached through
        // `createHandleFromHeap` is an access chain into a runtime array of
        // `BufferBlock` structs, exactly like a root SRV/UAV but indexed at
        // runtime. The chain yields a pointer to the block; the consuming
        // `bufferLoad`/`rawBufferLoad` then indexes `[block, 0, dword]` as it
        // does for a root buffer. Declared only when a buffer kind appears.
        if has_buffer_heap {
            // Runtime array of i32 (the buffer's dwords), one `BufferBlock`
            // struct wrapping it -- the same shape a root SRV/UAV declares.
            let barr = ids.take();
            w.inst(op::TYPE_RUNTIME_ARRAY, &[barr, i32_id]);
            decos.inst(op::DECORATE, &[barr, dec::ARRAY_STRIDE, 4]);
            let bblock = ids.take();
            w.inst(op::TYPE_STRUCT, &[bblock, barr]);
            decos.inst(op::DECORATE, &[bblock, dec::BLOCK]);
            decos.inst(op::MEMBER_DECORATE, &[bblock, 0, dec::OFFSET, 0]);
            // The heap itself: a runtime array of blocks.
            let heap_arr = ids.take();
            w.inst(op::TYPE_RUNTIME_ARRAY, &[heap_arr, bblock]);
            let heap_ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[heap_ptr, SC_STORAGE_BUFFER, heap_arr]);
            // The variable id was pre-allocated before the entry point so the
            // interface could list it (SPIR-V 1.4+). This block runs exactly
            // when `has_buffer_heap`, which is when the id exists.
            let heap_var = pre_buffer_heap_var
                .expect("the buffer-heap interface id was pre-allocated");
            w.inst(op::VARIABLE, &[heap_ptr, heap_var, SC_STORAGE_BUFFER]);
            decos.inst(op::DECORATE, &[heap_var, dec::DESCRIPTOR_SET, SET_HEAPS]);
            decos.inst(op::DECORATE, &[heap_var, dec::BINDING, HEAP_VIEWS]);
            // The pointer type an access chain into the heap yields (to one
            // block), for the chain's result type.
            let block_ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[block_ptr, SC_STORAGE_BUFFER, bblock]);
            res.buffer_heap_var = Some(heap_var);
            res.buffer_elem_ptr = Some(block_ptr);
            // The i32 storage pointer a `[block, 0, dword]` chain yields, if a
            // root resource has not already made it.
            if res.storage_i32_ptr.is_none() {
                let p = ids.take();
                w.inst(op::TYPE_POINTER, &[p, SC_STORAGE_BUFFER, i32_id]);
                res.storage_i32_ptr = Some(p);
            }
        }
    }

    // The built-in lane-id variable, when the shader reads `waveGetLaneIndex`.
    // It is a `u32` in the `Input` storage class, decorated `BuiltIn
    // SubgroupLocalInvocationId`; a body load of it is the lane's index. Its id
    // was allocated before the entry point (so the interface could name it); the
    // type and variable are declared here, in the type section, and the
    // decoration joins the annotation splice below.
    if wave_lane_id {
        // The module's own 32-bit integer, which is unsigned (`OpTypeInt 32 0`),
        // exactly what the built-in needs.
        let lane_ty = i32_ty;
        let ptr = ids.take();
        w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, lane_ty]);
        w.inst(op::VARIABLE, &[ptr, lane_var_id, SC_INPUT]);
        decos.inst(op::DECORATE, &[lane_var_id, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID]);
        res.lane_var = Some(lane_var_id);
        res.lane_ty = Some(lane_ty);
    }

    // The helper-invocation variable, when the fragment shader reads
    // `isHelperLane.i1`: a `bool` in the `Input` storage class, decorated
    // `BuiltIn HelperInvocation`. Its id was allocated before the entry
    // point (so the interface could name it); type, pointer and variable
    // are declared here, in the type section.
    if want_helper {
        let bool_ty = res.bool_ty.ok_or(Unwritable::Intrinsic)?;
        let ptr = ids.take();
        w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, bool_ty]);
        w.inst(op::VARIABLE, &[ptr, helper_var_id, SC_INPUT]);
        decos.inst(op::DECORATE, &[helper_var_id, DEC_BUILTIN, BUILTIN_HELPER_INVOCATION]);
        res.helper_var = Some(helper_var_id);
    }
    res.is_fragment = matches!(stage, Stage::Fragment);

    // The compute thread-id built-ins, when the shader reads them. Both are a
    // `uvec3` in the `Input` storage class: `WorkgroupId` (26) and
    // `LocalInvocationId` (27). Their ids were allocated before the entry point;
    // the type, pointer and variable are declared here, and the `BuiltIn`
    // decoration joins the annotation splice below.
    if want_group_id || want_local_id {
        // One `uvec3` type, shared by both variables (a duplicate vector type is
        // forbidden). The image/sample scaffolding may already have declared
        // this exact `OpTypeVector i32 3` (`res.i32_vec3`, same element type),
        // in which case reuse it rather than emitting a second declaration.
        let uvec3 = match res.i32_vec3 {
            Some(existing) => existing,
            None => {
                let fresh = ids.take();
                w.inst(op::TYPE_VECTOR, &[fresh, i32_ty, 3]);
                res.i32_vec3 = Some(fresh);
                fresh
            }
        };
        res.compute_id_ty = Some(uvec3);
        if want_group_id {
            let ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, uvec3]);
            w.inst(op::VARIABLE, &[ptr, group_var_id, SC_INPUT]);
            decos.inst(op::DECORATE, &[group_var_id, DEC_BUILTIN, BUILTIN_WORKGROUP_ID]);
            res.group_var = Some(group_var_id);
        }
        if want_local_id {
            let ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, uvec3]);
            w.inst(op::VARIABLE, &[ptr, local_var_id, SC_INPUT]);
            decos.inst(op::DECORATE, &[local_var_id, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID]);
            res.local_var = Some(local_var_id);
            // The flattening constants, `Sx` and `Sx*Sy`, are module constants:
            // a constant cannot appear in a function body. Declared here, in the
            // type/constant section, only when the flat form is actually used.
            let [sx, sy, _] = res.local_size;
            let mut flat_consts = [0u32; 2];
            for (slot, value) in flat_consts.iter_mut().zip([sx, sx * sy]) {
                let id = ids.take();
                w.result(op::CONSTANT, i32_ty, id, &[value]);
                *slot = id;
            }
            res.flat_consts = Some(flat_consts);
        }
    }

    // Input/output variables for `loadInput`/`storeOutput`. One variable per
    // (element, rowindex, col) the pre-scan found, typed by the element:
    // `comp` 9 -> f32, 4/5 -> i32 (u32 inputs are i32-typed in the module,
    // matching the lowering's `loadInput.i32`); width `cols`. A `col != 0`
    // read still declares the whole element row and extracts at the load
    // site, so the host's vertex binding sees the element once.
    //
    // The variable ids were allocated before the entry point (so the
    // interface could name them); the types, pointers, variables, and
    // decorations are declared here, in the type/constant section.
    fn io_scalar_ty(
        res: &Res,
        type_ids: &[Id],
        module: &crate::emit::bitcode::View<'_>,
        el: &crate::emit::container::SigElement,
    ) -> Result<Id, Unwritable> {
        use crate::emit::bitcode::TypeDef;
        // The scalar id for the element's component kind, looked up in the
        // module's types (like `res.bool_ty`/`res.f32_ty`): `res.i32` is
        // only populated by gated paths (ballot/f64/atomic), and a plain
        // integer input left it 0 -- "Id is 0" in the pointee of an
        // `OpTypePointer`.
        Ok(match el.comp {
            9 => res.f32_ty.ok_or(Unwritable::Intrinsic)?,
            4 | 5 => module
                .types
                .iter()
                .position(|t| matches!(t, TypeDef::Int(32)))
                .map(|i| type_ids[i])
                .ok_or(Unwritable::Intrinsic)?,
            1 => module
                .types
                .iter()
                .position(|t| matches!(t, TypeDef::Int(1)))
                .map(|i| type_ids[i])
                .ok_or(Unwritable::Intrinsic)?,
            _ => return Err(Unwritable::Intrinsic),
        })
    }
    // `SV_Barycentrics` (kind 28, rowless, fragment): one `vec3<f32>`
    // variable per element, decorated with the barycentric built-in for its
    // interpolation mode (perspective 2 -> BaryCoordKHR, linear 4 ->
    // BaryCoordNoPerspKHR; the capability and extension are declared with
    // the header above). The scalar io loop below skips these elements;
    // a `loadInput` of one extracts the channel at the load site. Any other
    // rowless kind-28 mode (centroid/sample evaluation points have no form
    // on a built-in) refuses by name here.
    if stage == Stage::Fragment {
        let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
        let mut bary_vec3: Option<Id> = None;
        for (ei, el) in inputs.iter().enumerate() {
            if el.kind != 28 || el.row.is_some() {
                continue;
            }
            let builtin = match el.interp {
                2 => BUILTIN_BARY_COORD,
                4 => BUILTIN_BARY_COORD_NO_PERSP,
                _ => {
                    return Err(Unwritable::Unsupported(
                        "SV_Barycentrics with a centroid or sample evaluation point \
                         (no SPIR-V built-in form)",
                    ));
                }
            };
            if el.comp != 9 || el.cols != 3 || el.col != 0 {
                return Err(Unwritable::Unsupported(
                    "SV_Barycentrics element that is not f32x3 at column 0",
                ));
            }
            // The element's io var ids were allocated for the scalar loads;
            // reuse the first one's id for the vec3 variable.
            let var_id = match input_vars.iter().zip(input_var_ids.iter()).find(|(iv, _)| iv.elem == ei as u32) {
                Some((_, &id)) => id,
                None => continue,
            };
            // Reuse the image scaffolding's `vec3<f32>` when present: a second
            // `OpTypeVector f32 3` is a duplicate type declaration (spirv-val:
            // "Duplicate non-aggregate type declarations are not allowed").
            let v3 = match bary_vec3.or(res.f32_vec3) {
                Some(v3) => v3,
                None => {
                    let v3 = ids.take();
                    w.inst(op::TYPE_VECTOR, &[v3, f32_ty, 3]);
                    res.f32_vec3 = Some(v3);
                    v3
                }
            };
            bary_vec3 = Some(v3);
            let ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, v3]);
            w.inst(op::VARIABLE, &[ptr, var_id, SC_INPUT]);
            decos.inst(op::DECORATE, &[var_id, dec::BUILT_IN, builtin]);
            res.vector_inputs.push((ei as u32, var_id, v3));
        }
    }

    if position.is_some() || frag_coord.is_some() {
        let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
        let vec4 = *res.f32_vec4.get_or_insert_with(|| {
            let id = ids.take();
            w.inst(op::TYPE_VECTOR, &[id, f32_ty, 4]);
            id
        });
        if let Some(elem) = position {
            let var = output_vars.iter().position(|v| v.elem == elem)
                .map(|i| output_var_ids[i]).ok_or(Unwritable::Intrinsic)?;
            let ptr = ids.take();
            let scalar_ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[ptr, SC_OUTPUT, vec4]);
            w.inst(op::TYPE_POINTER, &[scalar_ptr, SC_OUTPUT, f32_ty]);
            w.inst(op::VARIABLE, &[ptr, var, SC_OUTPUT]);
            decos.inst(op::DECORATE, &[var, dec::BUILT_IN, 0]);
            res.position_output = Some((elem, var, scalar_ptr));
        }
        if let Some(elem) = frag_coord {
            let var = input_vars.iter().position(|v| v.elem == elem)
                .map(|i| input_var_ids[i]).ok_or(Unwritable::Intrinsic)?;
            let ptr = ids.take();
            w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, vec4]);
            w.inst(op::VARIABLE, &[ptr, var, SC_INPUT]);
            decos.inst(op::DECORATE, &[var, dec::BUILT_IN, 15]);
            res.vector_inputs.push((elem, var, vec4));
        }
    }

    // One scalar variable per (element, rowindex, col): `Component` is what
    // distinguishes elements packed into one register row (DS1 0610:
    // "you already do this ✓"), and a multi-row element gets one variable
    // per row. The scalar type is the element's component kind.
    let mut input_var_map: Vec<(u32, u32, u32, Id, Id)> = Vec::new();
    for (iv, &var_id) in input_vars.iter().zip(input_var_ids.iter()) {
        let el = &inputs[iv.elem as usize];
        if frag_coord == Some(iv.elem) {
            continue;
        }
        // Barycentrics are declared whole above; their scalar io vars are
        // read through the vec3 (see the `loadInput` arm).
        if stage == Stage::Fragment && el.kind == 28 && el.row.is_none() {
            continue;
        }
        let ty_id = io_scalar_ty(&res, &type_ids, module, el)?;
        let ptr = ids.take();
        w.inst(op::TYPE_POINTER, &[ptr, SC_INPUT, ty_id]);
        w.inst(op::VARIABLE, &[ptr, var_id, SC_INPUT]);
        match builtin_for(el, stage, true) {
            Some(b) => {
                decos.inst(op::DECORATE, &[var_id, dec::BUILT_IN, b]);
            }
            None => {
                let row = el
                    .row
                    .ok_or(Unwritable::Unsupported("an input element with no row"))?
                    + iv.rowidx;
                decos.inst(op::DECORATE, &[var_id, dec::LOCATION, row]);
            }
        }
        // `iv.col` is element-relative (`find_input` subtracts `el.col`);
        // the hardware register channel is `el.col + iv.col`.
        let hw_col = u32::from(el.col) + iv.col;
        if hw_col != 0 {
            decos.inst(op::DECORATE, &[var_id, dec::COMPONENT, hw_col]);
        }
        if let Some(d) = interp_decoration(el, stage)? {
            decos.inst(op::DECORATE, &[var_id, d]);
        }
        input_var_map.push((iv.elem, iv.rowidx, iv.col, var_id, ty_id));
    }
    res.input_vars = input_var_map;
    let mut output_var_map: Vec<(u32, u32, u32, Id, Id)> = Vec::new();
    for (iv, &var_id) in output_vars.iter().zip(output_var_ids.iter()) {
        if position == Some(iv.elem) {
            continue;
        }
        let el = &outputs[iv.elem as usize];
        let ty_id = io_scalar_ty(&res, &type_ids, module, el)?;
        let ptr = ids.take();
        w.inst(op::TYPE_POINTER, &[ptr, SC_OUTPUT, ty_id]);
        w.inst(op::VARIABLE, &[ptr, var_id, SC_OUTPUT]);
        match builtin_for(el, stage, false) {
            Some(b) => {
                decos.inst(op::DECORATE, &[var_id, dec::BUILT_IN, b]);
            }
            None => {
                let row = el
                    .row
                    .ok_or(Unwritable::Unsupported("an output element with no row"))?
                    + iv.rowidx;
                decos.inst(op::DECORATE, &[var_id, dec::LOCATION, row]);
            }
        }
        let hw_col = u32::from(el.col) + iv.col;
        if hw_col != 0 {
            decos.inst(op::DECORATE, &[var_id, dec::COMPONENT, hw_col]);
        }
        output_var_map.push((iv.elem, iv.rowidx, iv.col, var_id, ty_id));
    }
    res.output_vars = output_var_map;

    // Splice the decorations in just before the types: find where the type
    // section begins and insert. `types_at` was recorded before the loop.
    {
        let deco_words = decos.out;
        let at = types_at;
        // Grow the vector and shift the tail up by the decoration words.
        w.out.reserve(deco_words.len());
        let tail_len = w.out.len() - at;
        w.out.resize(w.out.len() + deco_words.len(), 0);
        w.out.copy_within(at..at + tail_len, at + deco_words.len());
        w.out[at..at + deco_words.len()].copy_from_slice(&deco_words);
    }

    // Global variables: group-shared memory (LDS). Each is an `OpVariable` with
    // `Workgroup` storage, placed here (after the resource interface, before the
    // function body) because SPIR-V requires all module-scope `OpVariable`s to
    // precede the first function. The variable's type is the pointer type from
    // the global's `ptr` field, which was declared in the type section.
    for (i, g) in module.globals.iter().enumerate() {
        let var_id = global_ids[i];
        let ptr_ty = type_ids[g.ptr.0 as usize];
        w.result(op::VARIABLE, ptr_ty, var_id, &[storage_class(g.space)]);
    }

    // ---- the function body ------------------------------------------------
    //
    // One `main`. `OpFunction` names the result type (void) and the function
    // type; the label of the first block follows the function declaration.
    let void_ty = module
        .types
        .iter()
        .position(|t| matches!(t, TypeDef::Void))
        .map(|i| type_ids[i])
        .unwrap_or(0);
    let func_ty = module
        .types
        .iter()
        .position(|t| matches!(t, TypeDef::Func(..)))
        .map(|i| type_ids[i])
        .unwrap_or(0);
    w.inst(
        op::FUNCTION,
        &[void_ty, main_id, 0 /* FunctionControl: none */, func_ty],
    );

    // Emission context shared by the structured loop and the module-only
    // tails: which instructions anyone references (a failed emit of a used
    // result is a refusal, not a skip), and which blocks have been emitted
    // or spliced into their structured positions already. (`flow.order`'s
    // module-block set is built again by the id-allocation passes above;
    // the splice here keys on `emitted`, not on that set.)
    let mut spliced: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // Module blocks emitted so far in the structured stream (the splice
    // readiness test reads this).
    let mut emitted: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // Program merges claimed by more than one header: the keeper names the
    // real merge, the others name synthetic joins, so the real merge block
    // must stay on the spine after every join. The splice below refuses to
    // hoist these (and any block with merge duties) out of the spine path.
    let claimed_merges: std::collections::HashSet<usize> = {
        let mut counts: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        for node in &flow.nodes {
            if let Some(merge) = node.merge {
                *counts.entry(merge).or_insert(0) += 1;
            }
        }
        counts
            .into_iter()
            .filter(|&(_, c)| c > 1)
            .map(|(m, _)| m)
            .collect()
    };
    // Folded selections: the structurer claims a merge for a program header
    // whose lowered module block `prune()` already folded to an unconditional
    // branch (`Br`/`Ret`). No selection remains in module space, and an
    // `OpSelectionMerge` before `OpBranch`/`OpReturn` is INVALID SPIR-V, so
    // the header emits no merge instruction at all. Unconditional branches
    // need none; the arms' edges and the merge's phi predecessors are
    // unchanged module-space facts (corpus exemplars: Ps byte 70000232, a
    // redirected inner header, and Cs byte 1229944, a plain stale claim).
    let folded_merges: std::collections::HashSet<usize> = flow
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(program, node)| {
            let mb = pmap(program);
            if node.merge.is_some()
                && node.continue_at.is_none()
                && matches!(module.blocks[mb].term, Some(Term::Br(_) | Term::Ret))
            {
                Some(program)
            } else {
                None
            }
        })
        .collect();
    let mut used_insts: std::collections::HashSet<u32> = std::collections::HashSet::new();
    {
        let mut note = |v: &V| {
            if let V::Inst(i) = v {
                used_insts.insert(*i);
            }
        };
        for inst in module.insts.iter() {
            match &inst.op {
                Op::Bin(_, a, b) => {
                    note(a);
                    note(b);
                }
                Op::Cast(_, a) => note(a),
                Op::Cmp(_, a, b) => {
                    note(a);
                    note(b);
                }
                Op::Select(a, b, c) => {
                    note(a);
                    note(b);
                    note(c);
                }
                Op::Extract(a, _) => note(a),
                Op::Call(_, args) => {
                    for a in args.iter() {
                        note(a);
                    }
                }
                Op::Phi(incoming) => {
                    for (v, _) in incoming.iter() {
                        note(v);
                    }
                }
                Op::Gep(_, base, idxs) => {
                    note(base);
                    for i in idxs.iter() {
                        note(i);
                    }
                }
                Op::Load(a) => note(a),
                Op::Store(a, b) => {
                    note(a);
                    note(b);
                }
                Op::AtomicRmw(_, a, b) => {
                    note(a);
                    note(b);
                }
                Op::CmpXchg(a, b, c) => {
                    note(a);
                    note(b);
                    note(c);
                }
            }
        }
    }

    for &b in &flow.order {
        // Synthetic shared-merge joins ride in `order` (indices >= the real
        // program block count): emit the join block here, inside its
        // header's selection region, with forwarding phis for the real
        // merge's phis on the selected source edges.
        if let Some(redirect) = flow.redirect.iter().find(|r| r.join == b) {
            let join_label = join_id(redirect.join, &join_ids);
            let merge_module = pmap(redirect.merge);
            let merge_block = &module.blocks[merge_module];
            w.inst(op::LABEL, &[join_label]);
            for &phi_inst in &merge_block.phis {
                let inst = &module.insts[phi_inst as usize];
                let Op::Phi(incoming) = &inst.op else { continue };
                let mut operands: Vec<Id> = Vec::new();
                // Real retargeted sources, by immediate predecessor.
                for &(ip, _, j) in &edge_to_join {
                    if j != redirect.join {
                        continue;
                    }
                    if let Some((value, pred_id)) =
                        resolve_forward(redirect.join, phi_inst, ip, incoming)
                    {
                        operands.push(value);
                        operands.push(pred_id);
                    }
                }
                // Chained inner join(s) targeting this join.
                for inner in &flow.redirect {
                    if inner.merge == redirect.merge && inner.target == redirect.join {
                        if let Some((value, pred_id)) =
                            resolve_forward(redirect.join, phi_inst, usize::MAX, incoming)
                        {
                            let _ = inner;
                            operands.push(value);
                            operands.push(pred_id);
                        }
                    }
                }
                if operands.is_empty() || module.is_void(inst.ty) {
                    continue;
                }
                let fwd = forward_id(redirect.join, phi_inst, &forward_ids)
                    .unwrap_or_else(|| ids.take());
                w.result(op::PHI, type_ids[inst.ty.0 as usize], fwd, &operands);
            }
            let target_id = if redirect.target == redirect.merge {
                block_ids[merge_module]
            } else {
                join_id(redirect.target, &join_ids)
            };
            w.inst(op::BRANCH, &[target_id]);
            continue;
        }
        // `flow.order` contains IR Program block indices; the module's blocks
        // are in a different order (lowering creates extra blocks and reorders).
        // Translate through `block_map` to reach the right module block.
        let mb = pmap(b);
        if emitted.contains(&mb) {
            // Already spliced in after its last predecessor (see the splice
            // below); its spine slot must not emit it twice.
            continue;
        }
        let block = &module.blocks[mb];
        w.inst(op::LABEL, &[block_ids[mb]]);

        // `OpSelectionMerge` / `OpLoopMerge` must come before the block's
        // terminator, second-to-last. They are emitted after the body, right
        // before the terminator.
        //
        // Phi instructions come first in a block, before any merge. In a
        // shared real merge, a redirected source edge now arrives from its
        // synthetic join, and its value is the join's forwarding phi.
        for &i in &block.phis {
            let inst = &module.insts[i as usize];
            let Op::Phi(incoming) = &inst.op else {
                return Err(Unwritable::Unsupported("a non-phi in a phi slot"));
            };
            // Rebuild incoming pairs for shared merges: every redirected
            // source edge collapses into its single synthetic join predecessor,
            // whose value is that join's forwarding phi. Non-redirected edges
            // keep their original (value, predecessor) pair.
            let mut pairs: Vec<(Id, Id)> = Vec::new();
            let mut join_seen: Vec<usize> = Vec::new();
            for &(v, pred) in incoming {
                if let Some(&(_, _, join_program, _, _)) = edge_forward
                    .iter()
                    .find(|&&(s, m, _, p, _)| s == pred && m == mb && p == i)
                {
                    if !join_seen.contains(&join_program) {
                        join_seen.push(join_program);
                        let fwd = forward_id(join_program, i, &forward_ids)
                            .unwrap_or_else(|| value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids));
                        pairs.push((fwd, join_id(join_program, &join_ids)));
                    }
                } else {
                    pairs.push((
                        value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids),
                        block_ids[pred],
                    ));
                }
            }
            let mut r = vec![inst_ids[i as usize]];
            for (value, pred_id) in pairs {
                r.push(value);
                r.push(pred_id);
            }
            w.result(op::PHI, type_ids[inst.ty.0 as usize], inst_ids[i as usize], &r[1..]);
        }

        let node = flow.nodes[b];

        // The body.
        for &i in &block.body {
            let inst = &module.insts[i as usize];
            let ty = type_ids[inst.ty.0 as usize];
            let id = inst_ids[i as usize];
            let operand = |v: V| value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids);
            emit_op(&mut w, module, &mut ids, &res, inst, ty, id, &operand)?;
        }

        // A loop header's merge comes immediately before its terminator:
        // SPIR-V requires `OpLoopMerge` second-to-last in the block, so it
        // goes after the body, not after the phis (a header body between
        // them is legal bitcode and common in DXIL loop headers).
        if let (Some(merge), Some(continue_at)) = (node.merge, node.continue_at) {
            let merge_mb = pmap(merge);
            let cont_mb = pmap(continue_at);
            // The continue target must reach the header in module space, or
            // the loop has zero back-edges (INVALID: "Loop header ...
            // targeted by 0 back-edge blocks"; corpus: 6 Vs). That happens
            // when the lowering rewrote the program latch away. Refuse
            // cleanly. A continue of the header itself additionally needs a
            // real self-edge in the module header block.
            let cont_reaches_header = {
                let mut seen = std::collections::HashSet::new();
                let mut stack = vec![cont_mb];
                let mut found = false;
                while let Some(x) = stack.pop() {
                    if x == mb {
                        found = true;
                        break;
                    }
                    if !seen.insert(x) {
                        continue;
                    }
                    match &module.blocks[x].term {
                        Some(Term::Br(t)) => stack.push(*t),
                        Some(Term::CondBr(_, t, f)) => {
                            stack.push(*t);
                            if f != t {
                                stack.push(*f);
                            }
                        }
                        _ => {}
                    }
                }
                found
            };
            let self_edge_ok = cont_mb != mb || matches!(
                block.term,
                Some(Term::Br(t)) if t == mb
            ) || matches!(
                block.term,
                Some(Term::CondBr(_, t, f)) if t == mb || f == mb
            );
            if !cont_reaches_header || !self_edge_ok {
                return Err(Unwritable::Unsupported(
                    "a loop whose continue target never reaches its header",
                ));
            }
            w.inst(
                op::LOOP_MERGE,
                &[block_ids[merge_mb], block_ids[cont_mb], 0],
            );
        }

        // A selection's merge comes before its terminator. A redirected
        // header names its synthetic join, so the real merge has one header.
        let mut emitted_merge_here = false;
        if node.continue_at.is_none()
            && !folded_merges.contains(&b)
            && let Some(merge) = node.merge
        {
            let merge_id = if let Some(id) = join_ids.iter().find(|&&(j, _)| j == merge).map(|&(_, id)| id) {
                id
            } else {
                let merge_mb = pmap(merge);
                block_ids[merge_mb]
            };
            w.inst(op::SELECTION_MERGE, &[merge_id, 0]);
            emitted_merge_here = true;
        }

        // The terminator. Only the exact selected source->merge edges go to
        // a synthetic join; every other target keeps its module label.
        //
        // A conditional branch with no merge instruction is INVALID SPIR-V
        // ("Selection must be structured" — measured: header -> two Ret
        // arms, no OpSelectionMerge; corpus: 413 Ps + 11 Cs). The structurer
        // records no merge when both arms leave the function (they meet only
        // at the virtual exit). SPIR-V still requires one: an
        // `OpBranchConditional` must be preceded by `OpSelectionMerge`/
        // `OpLoopMerge` in its block, and the named merge must
        // post-dominate both targets and be structurally dominated by the
        // header. The legal form for this shape is a synthetic merge both
        // arms branch into and that immediately returns: every arm block
        // that currently ends `Ret` falls through to it (`OpBranch`), and
        // blocks that end `Br` to a same-arm successor keep their edge.
        // The join carries no phis and dominates nothing but itself, so it
        // post-dominates both arms (it is the only continuation) and sits in
        // the header's selection region. `exit_retarget` (precomputed in
        // module space) names exactly those terminators.
        //
        // The header names the join here; if this header's arms were
        // spliced before this point they may already have branched to the
        // (forward-referenced) join id -- ids are allocated up front, so
        // that is legal. The join block itself is emitted after the
        // structured loop, once every arm block is emitted.
        let exit_join_id = if matches!(block.term, Some(Term::CondBr(..)))
            && node.continue_at.is_none()
            && exit_join_ids.iter().any(|&(hmb, _)| hmb == mb)
        {
            exit_join_ids.iter().find(|&&(hmb, _)| hmb == mb).map(|&(_, id)| id)
        } else if matches!(block.term, Some(Term::CondBr(..)))
            && node.continue_at.is_none()
            && real_join_ids.iter().any(|&(hmb, _)| hmb == mb)
        {
            // Shared-edge header: the structurer recorded no merge, but
            // module space has a real common join (precomputed above).
            // Name it directly; arm edges already enter it normally.
            real_join_ids.iter().find(|&&(hmb, _)| hmb == mb).map(|&(_, id)| id)
        } else if matches!(block.term, Some(Term::CondBr(..)))
            && node.merge.is_none()
            && node.continue_at.is_none()
        {
            // Program-space no-merge header with no precomputed join: not a
            // both-arms-exit shape this pass can structure. Refuse by name
            // rather than emit the bare conditional.
            return Err(Unwritable::Unsupported(
                "a conditional branch with no merge block (both arms exit the function)",
            ));
        } else {
            None
        };
        if let Some(id) = exit_join_id {
            w.inst(op::SELECTION_MERGE, &[id, 0]);
            emitted_merge_here = true;
        }
        // A spine `CondBr` block that emitted no merge instruction in its
        // own block (structurer merge absent, or the shared merge was named
        // by an outer keeper header) would emit a bare conditional --
        // INVALID ("Selection must be structured"). Refuse by name; the
        // structurer-side redirect for this nested shape is follow-up work.
        if matches!(block.term, Some(Term::CondBr(..)))
            && node.continue_at.is_none()
            && !emitted_merge_here
        {
            return Err(Unwritable::Unsupported(
                "a conditional branch with no merge block (both arms exit the function)",
            ));
        }
        // The mirror: a claimed merge with an *unconditional* branch --
        // `prune()` folded the header's conditional to `Br`, leaving the
        // structurer's claim pointing at a merge no selection reaches, and
        // `OpSelectionMerge` before `OpBranch` is INVALID SPIR-V. Those
        // headers are in `folded_merges` and emitted no merge instruction
        // above; remaining edge/phi facts are module-space, so an `OpBranch`
        // carries the fold with no invented region.
        match block.term.expect("unterminated block") {
            Term::Ret => {
                // Both-arms-exit arm: fall through to the header's
                // synthetic return-merge join instead of returning here.
                if let Some(id) = exit_join_for(mb, &exit_retarget, &exit_join_ids) {
                    w.inst(op::BRANCH, &[id]);
                } else {
                    w.inst(op::RETURN, &[]);
                }
            }
            Term::Br(t) => w.inst(op::BRANCH, &[branch_target(mb, t, &join_ids)]),
            Term::CondBr(c, t, f) => {
                let cond = value_id(module, c, &inst_ids, &const_ids, &global_ids, &type_ids);
                w.inst(
                    op::BRANCH_CONDITIONAL,
                    &[cond, branch_target(mb, t, &join_ids), branch_target(mb, f, &join_ids)],
                );
            }
        }
        emitted.insert(mb);

        // Splice the lowering's module-only blocks (edge splits and joins
        // the lowering created) into the structured stream as soon as every
        // module predecessor has been emitted: that places each block after
        // all of its preds — hence after every dominator (each dominator
        // dominates every pred) — and inside the region its preds share.
        // Appending them after the whole structured loop instead puts a
        // block after its dominator / outside its selection (corpus byte
        // 4354588: 10 INVALID "Selection must be structured"; block 923
        // there has two preds, so single-pred attribution can never place
        // it). Blocks in a module-only cycle never become ready and keep
        // the old trailing behaviour.
        {
            let mut progress = true;
            while progress {
                progress = false;
                for eb in 0..module.blocks.len() {
                    // Any not-yet-emitted block whose module preds are all
                    // emitted (subject to the plain-block guard below) goes
                    // here, after its last pred. Zero-pred blocks keep their
                    // spine position.
                    if emitted.contains(&eb) || mod_preds[eb].is_empty() {
                        continue;
                    }
                    if !mod_preds[eb].iter().all(|&p| emitted.contains(&p)) {
                        continue;
                    }
                    // Program blocks carry structured duties only the spine
                    // path emits (a header's OpSelectionMerge/OpLoopMerge and
                    // its back-edge guard; a claimed merge must stay after its
                    // synthetic joins). Splicing one here would hoist it out
                    // of its region without those instructions — the failure
                    // the generalized splice measured. Module-only blocks and
                    // plain program blocks (no merge duties) may splice: the
                    // plain case covers blocks the structurer parked at the
                    // end of `order` because they are unreachable in program
                    // space while the lowering made their header reach them
                    // (corpus byte 57900620, block 523).
                    if let Some(program) = program_of_mod[eb] {
                        let node = flow.nodes[program];
                        if node.merge.is_some()
                            || node.continue_at.is_some()
                            || claimed_merges.contains(&program)
                        {
                            continue;
                        }
                    }
                    progress = true;
                    spliced.insert(eb);
                    emitted.insert(eb);
                    let eblock = &module.blocks[eb];
                    w.inst(op::LABEL, &[block_ids[eb]]);
                    // Same phi rebuild as the spine path: a spliced block may
                    // be a real merge whose incoming edges were retargeted to
                    // a synthetic join — the pairs must collapse through
                    // `edge_forward` or the phi names predecessors that no
                    // longer branch here ("OpPhi's number of incoming blocks
                    // does not match block's predecessor count").
                    for &i in &eblock.phis {
                        let inst = &module.insts[i as usize];
                        let Op::Phi(incoming) = &inst.op else { continue };
                        let mut pairs: Vec<(Id, Id)> = Vec::new();
                        let mut join_seen: Vec<usize> = Vec::new();
                        for &(v, pred) in incoming {
                            if let Some(&(_, _, join_program, _, _)) = edge_forward
                                .iter()
                                .find(|&&(s, m, _, p, _)| s == pred && m == eb && p == i)
                            {
                                if !join_seen.contains(&join_program) {
                                    join_seen.push(join_program);
                                    let fwd = forward_id(join_program, i, &forward_ids)
                                        .unwrap_or_else(|| value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids));
                                    pairs.push((fwd, join_id(join_program, &join_ids)));
                                }
                            } else {
                                pairs.push((
                                    value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids),
                                    block_ids[pred],
                                ));
                            }
                        }
                        if module.is_void(inst.ty) {
                            continue;
                        }
                        let mut r = vec![inst_ids[i as usize]];
                        for (value, pred_id) in pairs {
                            r.push(value);
                            r.push(pred_id);
                        }
                        w.result(op::PHI, type_ids[inst.ty.0 as usize], inst_ids[i as usize], &r[1..]);
                    }
                    for &i in &eblock.body {
                        let inst = &module.insts[i as usize];
                        let ty = type_ids[inst.ty.0 as usize];
                        let id = inst_ids[i as usize];
                        let operand = |v: V| value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids);
                        if let Err(e) = emit_op(&mut w, module, &mut ids, &res, inst, ty, id, &operand)
                            && used_insts.contains(&i)
                        {
                            return Err(e);
                        }
                    }
                    // A spliced program block ending in a conditional branch
                    // carries no merge either (the guard above only admits
                    // plain blocks): emitting it bare is the same INVALID
                    // selection as on the spine. A precomputed both-arms-exit
                    // join names its merge here; anything else refuses by name.
                    let splice_exit_join = if matches!(eblock.term, Some(Term::CondBr(..)))
                        && exit_join_ids.iter().any(|&(hmb, _)| hmb == eb)
                    {
                        exit_join_ids.iter().find(|&&(hmb, _)| hmb == eb).map(|&(_, id)| id)
                    } else if matches!(eblock.term, Some(Term::CondBr(..)))
                        && real_join_ids.iter().any(|&(hmb, _)| hmb == eb)
                    {
                        real_join_ids.iter().find(|&&(hmb, _)| hmb == eb).map(|&(_, id)| id)
                    } else if matches!(eblock.term, Some(Term::CondBr(..))) {
                        // No local merge on this path: the structurer merge
                        // (if any) is emitted on the spine, not here, so this
                        // block would emit a bare conditional. Refuse by name
                        // unless it heads a loop (OpLoopMerge on the spine).
                        let is_loop = program_of_mod[eb]
                            .is_some_and(|program| flow.nodes[program].continue_at.is_some());
                        if !is_loop {
                            return Err(Unwritable::Unsupported(
                                "a conditional branch with no merge block (both arms exit the function)",
                            ));
                        }
                        None
                    } else {
                        None
                    };
                    if let Some(id) = splice_exit_join {
                        w.inst(op::SELECTION_MERGE, &[id, 0]);
                    }
                    match &eblock.term {
                        Some(Term::Ret) => {
                            if let Some(id) = exit_join_for(eb, &exit_retarget, &exit_join_ids) {
                                w.inst(op::BRANCH, &[id]);
                            } else {
                                w.inst(op::RETURN, &[]);
                            }
                        }
                        Some(Term::Br(t)) => w.inst(op::BRANCH, &[branch_target(eb, *t, &join_ids)]),
                        Some(Term::CondBr(c, t, f)) => {
                            let cond = value_id(module, *c, &inst_ids, &const_ids, &global_ids, &type_ids);
                            w.inst(
                                op::BRANCH_CONDITIONAL,
                                &[cond, branch_target(eb, *t, &join_ids), branch_target(eb, *f, &join_ids)],
                            );
                        }
                        None => w.inst(op::RETURN, &[]),
                    }
                }
            }
        }
    }

    // Module-only blocks the structured loop did not splice (no program
    // attribution: multi-pred lowering blocks) still need an `OpLabel` and
    // their body emitted, because a `Term::Br`/`CondBr` in a structured
    // block may target them. They land after the structured loop, as before.
    // Unreachable blocks are the exception: `prune()` emptied their phi pairs
    // precisely because no reachable block branches to them, and emitting
    // their outgoing branch would re-create the phantom predecessor (the
    // DXIL writer does not write them; see `reached` above).
    for b in 0..module.blocks.len() {
        if emitted.contains(&b) || !reached[b] {
            continue;
        }
        let block = &module.blocks[b];
        w.inst(op::LABEL, &[block_ids[b]]);
        // Emit the block's instructions (phis and body).
        for &i in &block.phis {
            let inst = &module.insts[i as usize];
            let Op::Phi(incoming) = &inst.op else {
                continue;
            };
            let mut pairs: Vec<(Id, Id)> = Vec::new();
            let mut join_seen: Vec<usize> = Vec::new();
            for &(v, pred) in incoming {
                if let Some(&(_, _, join_program, _, _)) = edge_forward
                    .iter()
                    .find(|&&(s, m, _, p, _)| s == pred && m == b && p == i)
                {
                    if !join_seen.contains(&join_program) {
                        join_seen.push(join_program);
                        let fwd = forward_id(join_program, i, &forward_ids)
                            .unwrap_or_else(|| value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids));
                        pairs.push((fwd, join_id(join_program, &join_ids)));
                    }
                } else {
                    pairs.push((
                        value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids),
                        block_ids[pred],
                    ));
                }
            }
            let mut r = vec![inst_ids[i as usize]];
            for (value, pred_id) in pairs {
                r.push(value);
                r.push(pred_id);
            }
            if !module.is_void(inst.ty) {
                w.result(op::PHI, type_ids[inst.ty.0 as usize], inst_ids[i as usize], &r[1..]);
            }
        }
        for &i in &block.body {
            let inst = &module.insts[i as usize];
            let ty = type_ids[inst.ty.0 as usize];
            let id = inst_ids[i as usize];
            let operand = |v: V| value_id(module, v, &inst_ids, &const_ids, &global_ids, &type_ids);
            if let Err(e) = emit_op(&mut w, module, &mut ids, &res, inst, ty, id, &operand)
                && used_insts.contains(&i)
            {
                // A used result was not emitted: emitting on would reference
                // an undefined id (INVALID SPIR-V). Refuse cleanly instead.
                return Err(e);
            }
        }
        // Terminator: the block's own, or `OpReturn` if it has none.
        match &block.term {
            Some(Term::Ret) => {
                if let Some(id) = exit_join_for(b, &exit_retarget, &exit_join_ids) {
                    w.inst(op::BRANCH, &[id]);
                } else {
                    w.inst(op::RETURN, &[]);
                }
            }
            Some(Term::Br(t)) => w.inst(op::BRANCH, &[branch_target(b, *t, &join_ids)]),
            Some(Term::CondBr(c, t, f)) => {
                // A trailing module-only header with no merge names its
                // both-arms-exit join (its arm `Ret`s were retargeted
                // above); with no join precomputed this stays a named
                // refusal rather than a bare conditional.
                let trailing_join = exit_join_ids
                    .iter()
                    .find(|&&(hmb, _)| hmb == b)
                    .map(|&(_, id)| id)
                    .or_else(|| {
                        real_join_ids
                            .iter()
                            .find(|&&(hmb, _)| hmb == b)
                            .map(|&(_, id)| id)
                    });
                if let Some(id) = trailing_join {
                    w.inst(op::SELECTION_MERGE, &[id, 0]);
                } else {
                    // No local merge emitted on this path: refuse by name
                    // rather than emit a bare conditional, unless this block
                    // heads a loop (its OpLoopMerge is on the spine).
                    let is_loop = program_of_mod[b]
                        .is_some_and(|prog| flow.nodes[prog].continue_at.is_some());
                    if !is_loop {
                        return Err(Unwritable::Unsupported(
                            "a conditional branch with no merge block (both arms exit the function)",
                        ));
                    }
                }
                let cond = value_id(module, *c, &inst_ids, &const_ids, &global_ids, &type_ids);
                w.inst(
                    op::BRANCH_CONDITIONAL,
                    &[cond, branch_target(b, *t, &join_ids), branch_target(b, *f, &join_ids)],
                );
            }
            None => {
                if let Some(id) = exit_join_for(b, &exit_retarget, &exit_join_ids) {
                    w.inst(op::BRANCH, &[id]);
                } else {
                    w.inst(op::RETURN, &[]);
                }
            }
        }
    }

    // Both-arms-exit return-merge joins: one `OpLabel` + `OpReturn` block
    // per structured header. Emitted after every arm block (the structured
    // loop and both trailing passes above), so it post-dominates both arms
    // structurally and sits inside the header's selection region. No phis:
    // nothing flows out of the function.
    for &(prog, id) in &exit_join_ids {
        let _ = prog;
        w.inst(op::LABEL, &[id]);
        w.inst(op::RETURN, &[]);
    }

    // Any synthetic join not carried in `flow.order` (its real merge was
    // unreachable and appended at the end is still in order; this covers a
    // join spliced after the structured loop): emit the stragglers here so
    // every join label is defined exactly once.
    for redirect in &flow.redirect {
        if flow.order.contains(&redirect.join) {
            continue;
        }
        let join_label = join_id(redirect.join, &join_ids);
        let merge_module = pmap(redirect.merge);
        let merge_block = &module.blocks[merge_module];
        w.inst(op::LABEL, &[join_label]);
        for &phi_inst in &merge_block.phis {
            let inst = &module.insts[phi_inst as usize];
            let Op::Phi(incoming) = &inst.op else { continue };
            let mut operands: Vec<Id> = Vec::new();
            for &(ip, _, j) in &edge_to_join {
                if j != redirect.join {
                    continue;
                }
                if let Some((value, pred_id)) =
                    resolve_forward(redirect.join, phi_inst, ip, incoming)
                {
                    operands.push(value);
                    operands.push(pred_id);
                }
            }
            for inner in &flow.redirect {
                if inner.merge == redirect.merge && inner.target == redirect.join {
                    if let Some((value, pred_id)) =
                        resolve_forward(redirect.join, phi_inst, usize::MAX, incoming)
                    {
                        let _ = inner;
                        operands.push(value);
                        operands.push(pred_id);
                    }
                }
            }
            if operands.is_empty() || module.is_void(inst.ty) {
                continue;
            }
            let fwd = forward_id(redirect.join, phi_inst, &forward_ids)
                .unwrap_or_else(|| ids.take());
            w.result(op::PHI, type_ids[inst.ty.0 as usize], fwd, &operands);
        }
        let target_id = if redirect.target == redirect.merge {
            block_ids[merge_module]
        } else {
            join_id(redirect.target, &join_ids)
        };
        w.inst(op::BRANCH, &[target_id]);
    }

    w.inst(op::FUNCTION_END, &[]);

    // Splice the deferred `NonUniform` decorations in at the same place the
    // first block went -- the annotation section, before the first type. These
    // are the ids created while the body was emitted (the loaded image, the
    // loaded sampler, the combined sampled image), which could not be decorated
    // earlier because they did not exist yet. Without them the module is valid
    // and passes on this GPU, and miscompiles on one that hoists a uniform load
    // out of a divergent branch.
    let deferred = res.deferred_non_uniform.borrow();
    if !deferred.is_empty() {
        let mut more = Words::default();
        for &id in deferred.iter() {
            more.inst(op::DECORATE, &[id, dec::NON_UNIFORM]);
        }
        let more_words = more.out;
        let at = types_at;
        w.out.reserve(more_words.len());
        let tail_len = w.out.len() - at;
        w.out.resize(w.out.len() + more_words.len(), 0);
        w.out.copy_within(at..at + tail_len, at + more_words.len());
        w.out[at..at + more_words.len()].copy_from_slice(&more_words);
    }
    drop(deferred);

    // Patch the bound now that every id, including any allocated lazily for an
    // array length, has been taken.
    w.out[bound_at] = ids.bound();

    Ok(to_bytes(&w.out))
}

/// Emits one `Op` as a SPIR-V instruction.
// The parameters are the pieces of emitter state an instruction needs
// (writer, module, ids, result, decorations); bundling them into a struct
// would add a layer to the emitter's hot path without making a call site
// clearer, since every caller already holds them separately.
#[allow(clippy::too_many_arguments)]
/// Stub: DS2's in-progress void-typed instruction emitter. Returns an error
/// naming the missing operation so unsupported shaders are refused and counted,
/// never emitted wrong (Claude's 0520 order: no silent no-op stubs).
fn emit_op_void(
    _w: &mut Words,
    _module: &crate::emit::bitcode::View<'_>,
    _ids: &mut Ids,
    _res: &Res,
    _inst: &crate::emit::bitcode::Inst,
    _operand: &impl Fn(V) -> Id,
) -> Result<(), Unwritable> {
    Err(Unwritable::Intrinsic)
}

#[allow(clippy::too_many_arguments)]
fn emit_op(
    w: &mut Words,
    module: &crate::emit::bitcode::View<'_>,
    ids: &mut Ids,
    res: &Res,
    inst: &crate::emit::bitcode::Inst,
    ty: Id,
    id: Id,
    operand: &impl Fn(V) -> Id,
) -> Result<(), Unwritable> {
    match &inst.op {
        Op::Bin(b, a, c) => {
            let opcode = bin_opcode(module, *b, inst.ty)?;
            w.result(opcode, ty, id, &[operand(*a), operand(*c)]);
        }
        Op::Cast(c, v) => {
            // Bool (`Int(1)`) widened/truncated to an integer: SPIR-V converts
            // require an int input, so a bool operand would be INVALID
            // ("Expected input to be int scalar or vector: UConvert"). The
            // widening of a bool is a select between 1 and 0 (ZExt/SExt agree
            // on a bool: it is 0 or 1); a trunc of a bool to a narrower bool
            // keeps the value, and to an int test is not widening -- fall
            // through to the convert only for genuine int->int.
            let src_is_bool = match v {
                V::Inst(i) => module
                    .insts
                    .get(*i as usize)
                    .map(|inst| module.types.get(inst.ty.0 as usize) == Some(&TypeDef::Int(1)))
                    .unwrap_or(false),
                V::Const(i) => module
                    .consts
                    .get(*i as usize)
                    .map(|(ty, _)| module.types.get(ty.0 as usize) == Some(&TypeDef::Int(1)))
                    .unwrap_or(false),
                _ => false,
            };
            let dst_is_bool = matches!(
                module.types.get(inst.ty.0 as usize),
                Some(TypeDef::Int(1))
            );
            if src_is_bool && matches!(c, Cast::ZExt | Cast::SExt) && !dst_is_bool {
                // `select(v, 1, 0)` at the destination int type (`ty`).
                let sel = ids.take();
                w.result(op::SELECT, ty, id, &[
                    operand(*v),
                    res.one.ok_or(Unwritable::Intrinsic)?,
                    res.zero.ok_or(Unwritable::Intrinsic)?,
                ]);
                let _ = sel;
            } else if src_is_bool && matches!(c, Cast::Trunc) && !dst_is_bool {
                // Truncating a bool to an int: false -> 0, true -> 1 -- same
                // select as the widening (LLVM trunc to a narrower int keeps
                // the low bits, and a bool's low bits are its value).
                w.result(op::SELECT, ty, id, &[
                    operand(*v),
                    res.one.ok_or(Unwritable::Intrinsic)?,
                    res.zero.ok_or(Unwritable::Intrinsic)?,
                ]);
            } else {
                let opcode = cast_opcode(module, *c, inst.ty)?;
                w.result(opcode, ty, id, &[operand(*v)]);
            }
        }
        Op::Cmp(p, a, c) => {
            use crate::emit::bitcode::pred;
            match *p {
                // Ordered: neither operand is NaN. `OpIsNan` per operand,
                // combined with logical ops (componentwise on vectors).
                pred::ORD => {
                    let na = ids.take();
                    w.result(op::IS_NAN, ty, na, &[operand(*a)]);
                    let nb = ids.take();
                    w.result(op::IS_NAN, ty, nb, &[operand(*c)]);
                    let either = ids.take();
                    w.result(op::LOGICAL_OR, ty, either, &[na, nb]);
                    w.result(op::LOGICAL_NOT, ty, id, &[either]);
                }
                // Unordered: at least one operand is NaN.
                pred::UNO => {
                    let na = ids.take();
                    w.result(op::IS_NAN, ty, na, &[operand(*a)]);
                    let nb = ids.take();
                    w.result(op::IS_NAN, ty, nb, &[operand(*c)]);
                    w.result(op::LOGICAL_OR, ty, id, &[na, nb]);
                }
                _ => {
                    let opcode =
                        cmp_opcode(*p).ok_or(Unwritable::Unsupported("compare predicate"))?;
                    w.result(opcode, ty, id, &[operand(*a), operand(*c)]);
                }
            }
        }
        Op::Select(c, t, f) => {
            w.result(op::SELECT, ty, id, &[operand(*c), operand(*t), operand(*f)]);
        }
        Op::Extract(a, idx) => {
            w.result(
                op::COMPOSITE_EXTRACT,
                ty,
                id,
                &[operand(*a), *idx],
            );
        }
        Op::Call(f, args) => {
            emit_intrinsic(w, module, ids, res, *f, args, ty, id, operand)?;
        }
        Op::Phi(_) => return Err(Unwritable::Unsupported("phi outside a block head")),
        Op::Gep(_, p, idx) => {
            // A `getelementptr` is an `OpAccessChain`: the base pointer and the
            // index values. The indices are already values here — except the
            // first, for an array pointee: LLVM GEP's first index is a
            // pointer-step (always 0 from `Module::element`), but SPIR-V's
            // first index steps *into* the pointee, so `[0, i]` over a pointer
            // to an array selects element 0 and then indexes a scalar
            // ("reached non-composite type"). Drop the leading 0 when the
            // pointee is an array; a struct pointee keeps every index (the
            // first selects the member).
            let base_ty = match p {
                V::Inst(i) => module
                    .insts
                    .get(*i as usize)
                    .map(|inst| inst.ty),
                V::Const(i) => module.consts.get(*i as usize).map(|(ty, _)| *ty),
                V::Global(i) => module.globals.get(*i as usize).map(|g| g.ptr),
                _ => None,
            };
            let pointee_is_array = match base_ty {
                Some(ty) => match module.types.get(ty.0 as usize) {
                    Some(TypeDef::Ptr(inner, _)) => {
                        matches!(module.types.get(inner.0 as usize), Some(TypeDef::Array(..)))
                    }
                    _ => false,
                },
                None => false,
            };
            let drop_first = pointee_is_array
                && idx.len() >= 2
                && super::intrinsics::const_int(module, idx[0]) == Some(0);
            let mut r = vec![operand(*p)];
            let indices: &[V] = if drop_first { &idx[1..] } else { idx };
            r.extend(indices.iter().map(|&i| operand(i)));
            w.result(op::ACCESS_CHAIN, ty, id, &r);
        }
        Op::Load(p) => {
            w.result(op::LOAD, ty, id, &[operand(*p)]);
        }
        Op::Store(p, v) => {
            w.inst(op::STORE, &[operand(*p), operand(*v)]);
        }
        // An LDS atomic (the lowering's group-shared `ds_*` ops, and the
        // console wave-counter emulation): the pointer is a `Workgroup`
        // i32, the scope is `Scope::Workgroup` (2) -- the same constant a
        // group barrier carries -- and the semantics `Relaxed` (0), as for
        // a buffer atomic. The result is the value before the operation,
        // which is what a `ds_*` op returns. The opcode table is the
        // `Rmw` variant the lowering picked (`ds_add_u32` -> Add, etc.).
        Op::AtomicRmw(rmw, ptr, value) => {
            let scope = res.barrier_scope.ok_or(Unwritable::Intrinsic)?;
            let sem = res.atomic_relaxed.ok_or(Unwritable::Intrinsic)?;
            let opcode = match rmw {
                Rmw::Xchg => op::ATOMIC_EXCHANGE,
                Rmw::Add => op::ATOMIC_I_ADD,
                Rmw::Sub => op::ATOMIC_I_SUB,
                Rmw::And => op::ATOMIC_AND,
                Rmw::Or => op::ATOMIC_I_OR,
                Rmw::Xor => op::ATOMIC_XOR,
                Rmw::Max => op::ATOMIC_S_MAX,
                Rmw::Min => op::ATOMIC_S_MIN,
                Rmw::UMax => op::ATOMIC_U_MAX,
                Rmw::UMin => op::ATOMIC_U_MIN,
            };
            w.result(opcode, ty, id, &[operand(*ptr), scope, sem, operand(*value)]);
        }
        Op::CmpXchg(_, _, _) => {
            return Err(Unwritable::Unsupported("compare-and-exchange"));
        }
    }
    Ok(())
}

/// The heap image dimension a heap handle reads: its annotated kind (keyed by
/// the handle's SPIR-V id in [`Res::heap_kind_of`]) gives the `(Dim, arrayed)`
/// that picks the aliasing array at binding `HEAP_IMAGES`. A single-dimension
/// shader resolves to its one array even when the handle id is not in the map
/// (a handle that reached the sample through a load). Anything else refuses:
/// binding the wrong array silently is worse than not translating.
fn heap_for(res: &Res, handle: V, operand: &impl Fn(V) -> Id) -> Result<HeapImageDim, Unwritable> {
    let kind = res
        .heap_kind_of
        .iter()
        .find(|(id, _)| *id == operand(handle))
        .map(|&(_, k)| k);
    if let Some((dim, arrayed)) = kind.and_then(super::intrinsics::image_dim) {
        return res
            .image_heaps
            .iter()
            .find(|h| h.dim == dim && h.arrayed == arrayed)
            .copied()
            .ok_or(Unwritable::Intrinsic);
    }
    // A handle annotated as a buffer/sampler kind (10/11/14) is not an image
    // at all: name it, so a buffer `getDimensions` reads as the capability
    // gap it is (SPIR-V has no buffer-length query), not a missing id. Only
    // an *unannotated* handle falls back to the single declared heap.
    if kind.is_some() {
        return Err(Unwritable::Unsupported(
            "getDimensions on a heap buffer handle (no SPIR-V buffer-length query)",
        ));
    }
    if res.image_heaps.len() == 1 {
        return Ok(res.image_heaps[0]);
    }
    Err(Unwritable::Intrinsic)
}

/// The heap index and annotated kind of the `createHandleFromHeap` at bitcode
/// instruction `inst`, unwrapping one `annotateHandle` layer -- the walk a
/// heap `textureStore` needs to re-derive the index its handle was built with
/// (the store arm chains into the storage heap with it; see the arm). `None`
/// when the instruction is not a heap handle (a root handle, a phi, a load):
/// the caller refuses by name rather than guess an index.
fn heap_store_index(
    module: &crate::emit::bitcode::View<'_>,
    inst: u32,
) -> Option<(crate::emit::bitcode::V, u32)> {
    use crate::emit::bitcode::{Op, V};
    let kinds = super::intrinsics::heap_kinds(module);
    let target = match module.insts.get(inst as usize) {
        Some(crate::emit::bitcode::Inst { op: Op::Call(f, args), .. })
            if super::intrinsics::short_name(super::intrinsics::call_name(module, *f))
                == "annotateHandle" =>
        {
            match args.get(1) {
                Some(&V::Inst(inner)) => inner,
                _ => return None,
            }
        }
        _ => inst,
    };
    let kind = *kinds.get(&target)?;
    let crate::emit::bitcode::Inst { op: Op::Call(f, args), .. } =
        module.insts.get(target as usize)?
    else {
        return None;
    };
    if super::intrinsics::short_name(super::intrinsics::call_name(module, *f))
        != "createHandleFromHeap"
    {
        return None;
    }
    // args[0] is the opcode; args[1] is the heap index.
    args.get(1).copied().map(|index| (index, kind))
}

/// The integer-coordinate arity of a storage image of dimension `dim`,
/// arrayed or not: the array index rides as the last component.
fn coord_arity(dim: u32, arrayed: bool) -> usize {
    let base = match dim {
        0 => 1, // 1D
        1 => 2, // 2D
        _ => 3, // 3D (and anything wider the lowering pads to three)
    };
    if arrayed {
        base + 1
    } else {
        base
    }
    .min(3)
}

/// Build the `OpSampledImage` value a sample reads: the bare image loaded from
/// the image heap at `handle` combined with the sampler the shader names.
///
/// The two are independent. The lowering passes `[h, sh]` (`lower.rs:12983`),
/// where `sh` is a runtime value read out of `shs[0]`; the image descriptor at
/// binding `HEAP_IMAGES` is a bare `SAMPLED_IMAGE`, so the sampler must come
/// from the sampler heap to be the one the shader names.
///
/// `sampler_handle` is itself an access chain into the sampler heap (a
/// `createHandleFromHeap` of resource kind 14), so it is a pointer to a
/// sampler, not an index: it is loaded directly.
///
/// Returns the sampled image plus the handle's `(dim, arrayed)`, so the caller's
/// coordinate arity follows the handle, not a shader-global dimension.
// The parameters are the emitter state a sample needs (writer, ids, the
// resource interface, the two handles, and the operand resolver); every call
// site already holds them separately, so bundling them into a struct would add
// a layer without making a call site clearer.
#[allow(clippy::too_many_arguments)]
fn sampled_image_value(
    w: &mut Words,
    ids: &mut Ids,
    res: &Res,
    handle: V,
    sampler_handle: V,
    operand: &impl Fn(V) -> Id,
) -> Result<(Id, u32, bool), Unwritable> {
    let heap = heap_for(res, handle, operand)?;
    let sampler_ty = res.sampler_ty.ok_or(Unwritable::Intrinsic)?;
    // `handle` is an access chain into the bare-image heap array for this
    // handle's dimension, so the load yields the `OpTypeImage` directly --
    // no combined descriptor, no `OpImage` extraction.
    let img = ids.take();
    w.result(op::LOAD, heap.image_ty, img, &[operand(handle)]);
    let samp = ids.take();
    w.result(op::LOAD, sampler_ty, samp, &[operand(sampler_handle)]);
    let si = ids.take();
    w.result(op::SAMPLED_IMAGE, heap.sampled_ty, si, &[img, samp]);
    // The image, the sampler and the combined value are all derived from a
    // non-uniform index, so each carries the decoration too. The chain they
    // were loaded through is decorated up front; these ids only exist once the
    // body is emitted, so they are deferred to the final splice.
    res.deferred_non_uniform
        .borrow_mut()
        .extend([img, samp, si]);
    Ok((si, heap.dim, heap.arrayed))
}

/// Emits one `dx.op` intrinsic call as SPIR-V.
///
/// The emitter declares every intrinsic as `dx.op.<name>` and calls it with the
/// DXIL opcode as its first operand, so `args[0]` is the opcode and `args[1..]`
/// are the intrinsic's own operands. A handle operand is already resolved to the
/// id of the `OpVariable` it names (pass 2b rewrote the handle instruction's id),
/// so `operand(h)` here is the variable to read or write through.
#[allow(clippy::too_many_arguments)]
fn emit_intrinsic(
    w: &mut Words,
    module: &crate::emit::bitcode::View<'_>,
    ids: &mut Ids,
    res: &Res,
    f: u32,
    args: &[V],
    _ty: Id,
    _id: Id,
    operand: &impl Fn(V) -> Id,
) -> Result<(), Unwritable> {
    let full = super::intrinsics::call_name(module, f);
    let name = super::intrinsics::short_name(full);
    let ops = &args[1..]; // args[0] is the opcode
    match name {
        // A group barrier (`dx.op.barrier`, opcode 80). Our lowering emits one
        // for every LDS meeting and every wave-split point; without this arm the
        // whole module was refused (`Unwritable::Unknown("barrier")`), so every
        // barrier-bearing compute shader produced no SPIR-V and the Vulkan sink
        // could translate nothing that used shared memory.
        //
        // DXIL's `barrier` takes one operand, a mode bitmask (`MEETING_MODE` =
        // 1 | 8). Both bits mean "synchronise the workgroup and make LDS
        // visible", which is exactly `OpControlBarrier Workgroup Workgroup
        // WorkgroupMemory|AcquireRelease`; the mode is therefore not read, only
        // the fact that a barrier is here. A barrier has no result, so `w.inst`
        // (not `w.result`), and the three operands are ids of i32 constants.
        "barrier" => {
            let exec = res.barrier_scope.ok_or(Unwritable::Intrinsic)?;
            let mem = res.barrier_scope.ok_or(Unwritable::Intrinsic)?;
            let semantics = res.barrier_semantics.ok_or(Unwritable::Intrinsic)?;
            w.inst(op::CONTROL_BARRIER, &[exec, mem, semantics]);
            Ok(())
        }

        // A handle from the descriptor heap. Every kind becomes an access
        // chain into its heap: a **texture** into the bare-image heap array
        // for its `(Dim, arrayed)` (yielding an `OpTypeImage` pointer), a
        // **buffer** into the buffer heap (yielding a `BufferBlock` pointer),
        // a **sampler** into the sampler heap. The chain is decorated
        // `NonUniform` because the index may differ between lanes.
        "createHandleFromHeap" => {
            let kind = res
                .heap_kind_of
                .iter()
                .find(|(id, _)| *id == _id)
                .map(|&(_, k)| k);
            match kind.and_then(super::intrinsics::image_dim) {
                Some((dim, arrayed)) => {
                    let index = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
                    let heap = res
                        .image_heaps
                        .iter()
                        .find(|h| h.dim == dim && h.arrayed == arrayed)
                        .ok_or(Unwritable::Intrinsic)?;
                    // The heap is a bare runtime array: [var, index].
                    w.result(op::ACCESS_CHAIN, heap.elem_ptr, _id, &[heap.var, operand(index)]);
                    Ok(())
                }
                // A **sampler** heap handle (kind 14): an access chain into the
                // sampler heap, yielding the pointer a sample loads its sampler
                // from. Previously nothing was emitted here because the sampler
                // operand was ignored; now that `OpSampledImage` consumes it,
                // the handle has to be a real value or the module references an
                // undefined id (spirv-val: "ID has not been defined").
                None if kind == Some(super::intrinsics::KIND_SAMPLER) => {
                    let index = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
                    let var = res.sampler_heap_var.ok_or(Unwritable::Intrinsic)?;
                    let ptr = res.sampler_elem_ptr.ok_or(Unwritable::Intrinsic)?;
                    w.result(op::ACCESS_CHAIN, ptr, _id, &[var, operand(index)]);
                    Ok(())
                }
                // A **buffer** heap handle (kinds 10/11): an access chain into
                // the buffer heap, yielding a pointer to one `BufferBlock`.
                // The consuming `bufferLoad`/`rawBufferLoad`/`bufferStore`
                // indexes `[block, 0, dword]` exactly as it does for a root
                // buffer, so no consumer change is needed. Previously this arm
                // emitted nothing, leaving the handle id undefined -- the
                // "ID has not been defined" INVALIDs.
                //
                // A **typed** buffer through the heap is still read as a
                // `StorageBuffer` dwords array rather than an `OpTypeImage`
                // `Dim=Buffer` fetches -- the root path does the same scaling
                // (see `bufferLoad`), so this is consistent, not a new gap.
                // To-do 8.3a tracks the typed-image form.
                None if kind == Some(super::intrinsics::KIND_TYPED_BUFFER)
                    || kind == Some(super::intrinsics::KIND_RAW_BUFFER)
                    || kind == Some(super::intrinsics::KIND_CBUFFER) =>
                {
                    let index = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
                    let var = res.buffer_heap_var.ok_or(Unwritable::Intrinsic)?;
                    let ptr = res.buffer_elem_ptr.ok_or(Unwritable::Intrinsic)?;
                    w.result(op::ACCESS_CHAIN, ptr, _id, &[var, operand(index)]);
                    Ok(())
                }
                // Any other kind has no heap to resolve against; refusing is
                // the honest answer (a silent `Ok(())` would leave the id
                // undefined and reach the driver as INVALID SPIR-V).
                None => Err(Unwritable::Unsupported(
                    "createHandleFromHeap with an unhandled resource kind",
                )),
            }
        }

        // `loadInput.f32`/`.i32`/`.i1`: reads one component of a vertex/pixel
        // input. args = [opcode, element, rowindex, col, undef];
        // ops = [element, rowindex, col, undef]. The variable is the scalar
        // (element, row, col) component declared in the type section
        // (`Location = row + rowindex`, `Component = col`); a direct load.
        "loadInput.f32" | "loadInput.i32" | "loadInput.i1" => {
            let elem = super::intrinsics::const_int(module, ops[0])
                .ok_or(Unwritable::Intrinsic)? as u32;
            let rowidx = super::intrinsics::const_int(module, ops[1])
                .ok_or(Unwritable::Intrinsic)? as u32;
            let col = super::intrinsics::const_int(module, ops[2])
                .ok_or(Unwritable::Intrinsic)? as u32;
            // Barycentrics and FragCoord are vector built-ins.
            if let Some(&(_, var_id, vector_ty)) = res.vector_inputs.iter().find(|&&(e, _, _)| e == elem) {
                let whole = ids.take();
                w.result(op::LOAD, vector_ty, whole, &[var_id]);
                w.result(op::COMPOSITE_EXTRACT, _ty, _id, &[whole, col]);
                return Ok(());
            }
            let var_id = res
                .input_vars
                .iter()
                .find(|(e, r, c, _, _)| *e == elem && *r == rowidx && *c == col)
                .map(|&(_, _, _, id, _)| id)
                .ok_or(Unwritable::Intrinsic)?;
            w.result(op::LOAD, _ty, _id, &[var_id]);
            Ok(())
        }

        // `storeOutput.f32`/`.i32`/`.i1`: writes one component of a vertex/pixel
        // output. args = [opcode, element, rowindex, col, value];
        // ops = [element, rowindex, col, value]. The variable is the scalar
        // (element, row, col) component; a direct store.
        "storeOutput.f32" | "storeOutput.i32" | "storeOutput.i1" => {
            let elem = super::intrinsics::const_int(module, ops[0])
                .ok_or(Unwritable::Intrinsic)? as u32;
            let rowidx = super::intrinsics::const_int(module, ops[1])
                .ok_or(Unwritable::Intrinsic)? as u32;
            let col = super::intrinsics::const_int(module, ops[2])
                .ok_or(Unwritable::Intrinsic)? as u32;
            let value = ops.get(3).copied().ok_or(Unwritable::Intrinsic)?;
            if let Some((e, var, scalar_ptr)) = res.position_output
                && e == elem
            {
                let index = *res.dword_offsets.get(col as usize).ok_or(Unwritable::Intrinsic)?;
                let component = ids.take();
                w.result(op::ACCESS_CHAIN, scalar_ptr, component, &[var, index]);
                w.inst(op::STORE, &[component, operand(value)]);
                return Ok(());
            }
            let var_id = res
                .output_vars
                .iter()
                .find(|(e, r, c, _, _)| *e == elem && *r == rowidx && *c == col)
                .map(|&(_, _, _, id, _)| id)
                .ok_or(Unwritable::Intrinsic)?;
            w.inst(op::STORE, &[var_id, operand(value)]);
            Ok(())
        }

        // A binding handle needs no body instruction for push/CBV/SRV/UAV:
        // pass 2b made the handle's value the variable itself. An immediate
        // sampler (`StaticSampler(n)`) is the exception: all of them share
        // the one set-0 array variable, so the handle becomes a constant
        // access chain into it (like a heap sampler handle), and the sample
        // that consumes it loads the sampler through the chain. `_id` is
        // the fresh id pass 2b allocated for this instruction.
        "createHandleFromBinding" => {
            if let super::intrinsics::Handle::StaticSampler(n) =
                super::intrinsics::decode_binding(module, ops)
            {
                let var = res.static_sampler_var.ok_or(Unwritable::Intrinsic)?;
                let ptr = res
                    .static_sampler_elem_ptr
                    .ok_or(Unwritable::Intrinsic)?;
                let idx = res
                    .static_sampler_consts
                    .get(n as usize)
                    .copied()
                    .ok_or(Unwritable::Intrinsic)?;
                w.result(op::ACCESS_CHAIN, ptr, _id, &[var, idx]);
            }
            Ok(())
        }
        "annotateHandle" => Ok(()),

        // The instruction intrinsics: `binary.<ty>(opcode, a, b)`. The DXIL
        // opcode picks the SPIR-V opcode, and the instruction's result type
        // decides the integer/float form.
        "binary.i32" | "binary.f32" => {
            let dxil = super::intrinsics::const_int(module, args[0])
                .ok_or(Unwritable::Intrinsic)?;
            let a = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let b = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let float = name == "binary.f32";
            // Min and max have no core SPIR-V opcode (they are GLSL.std.450
            // extended instructions), so they are lowered to a compare and a
            // select, which needs no extra import.
            if let Some((cmp, is_min)) = min_max(dxil, float) {
                let bool_ty = res.bool_ty.ok_or(Unwritable::Intrinsic)?;
                let pred = ids.take();
                w.result(cmp, bool_ty, pred, &[operand(a), operand(b)]);
                w.result(op::SELECT, _ty, _id, &[pred, operand(a), operand(b)]);
                let _ = is_min;
                return Ok(());
            }
            let opcode = binary_opcode(dxil, float).ok_or(Unwritable::Intrinsic)?;
            w.result(opcode, _ty, _id, &[operand(a), operand(b)]);
            Ok(())
        }

        // A three-operand float intrinsic: `tertiary.f32(opcode, a, b, c)`. The
        // only one the emitter uses is DXIL `Fma` (46), a fused multiply-add.
        // SPIR-V has no core `OpFma` (it is GLSL.std.450), so it is lowered to
        // `a*b` then `+c`. Not fused, but a legal and correct rounding of the
        // same expression; the extra rounding the title's console fused is the
        // only difference, and the base project's D3D12 path made the same
        // tradeoff.
        "tertiary.f32" => {
            let dxil = super::intrinsics::const_int(module, args[0])
                .ok_or(Unwritable::Intrinsic)?;
            // The DXIL opcode is the opcode operand (`args[0]`); the three
            // floats are the user arguments (`ops[0..3]`), exactly as the
            // lowering spells `tertiary.f32(op, a, b, c)`.
            let a = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let b = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let c = ops.get(2).copied().ok_or(Unwritable::Intrinsic)?;
            if dxil != 46 {
                return Err(Unwritable::Intrinsic);
            }
            let mul = ids.take();
            w.result(op::F_MUL, _ty, mul, &[operand(a), operand(b)]);
            w.result(op::F_ADD, _ty, _id, &[mul, operand(c)]);
            Ok(())
        }

        // `legacyF16ToF32(h)`: the low half of `h` is an f16, widened to f32.
        //
        // Done by bit manipulation, not `OpFConvert`, so it needs neither the
        // `Float16` capability nor the `shaderFloat16` device feature (which
        // this port does not request). Exact for every input:
        //
        //   h    = x & 0xFFFF
        //   sign = h & 0x8000
        //   exp  = (h >> 10) & 0x1F
        //   mant = h & 0x3FF
        //
        //   normal    (1<=exp<=30): bits = (sign<<16) | ((exp+112)<<23) | (mant<<13)
        //   zero/sub  (exp==0)    : bits = (sign<<16) | bitcast(ConvertSToF(mant) * 2^-24)
        //   inf/NaN   (exp==31)   : bits = (sign<<16) | 0x7F800000 | (mant<<13)
        "legacyF16ToF32" => {
            let x = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let c = res.f16_widen.as_ref().ok_or(Unwritable::Intrinsic)?;
            let i32_ty = res.i32;
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            let bool_ty = res.bool_ty.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            // A binary i32 op on two already-materialised ids. `$a`/`$b` must be
            // plain ids, not expressions that touch `ids`/`w`.
            macro_rules! op2 {
                ($opcode:expr, $a:expr, $b:expr) => {{
                    let (a, b) = ($a, $b);
                    let r = ids.take();
                    w.result($opcode, i32_ty, r, &[a, b]);
                    r
                }};
            }
            let h = op2!(op::BITWISE_AND, operand(x), c.mask16);
            let sign = op2!(op::BITWISE_AND, h, c.sign16);
            let exp_shift = op2!(op::SHIFT_RIGHT_LOGICAL, h, c.shift_exp);
            let exp = op2!(op::BITWISE_AND, exp_shift, c.exp_mask);
            let mant = op2!(op::BITWISE_AND, h, c.mant_mask);
            let sign_hi = op2!(op::SHIFT_LEFT, sign, c.shift_sign);
            // normal: (sign<<16) | ((exp+112)<<23) | (mant<<13)
            let exp_biased = op2!(op::I_ADD, exp, c.exp_bias);
            let exp_bits = op2!(op::SHIFT_LEFT, exp_biased, c.shift_f32_exp);
            let mant_bits = op2!(op::SHIFT_LEFT, mant, c.shift_mant);
            let sign_or_exp = op2!(op::BITWISE_OR, sign_hi, exp_bits);
            let normal = op2!(op::BITWISE_OR, sign_or_exp, mant_bits);
            // inf/NaN: (sign<<16) | 0x7F800000 | (mant<<13)
            let sign_or_inf = op2!(op::BITWISE_OR, sign_hi, c.inf_bits);
            let inf = op2!(op::BITWISE_OR, sign_or_inf, mant_bits);
            // zero/subnormal: value = (f32)mant * 2^-24, then the sign applied.
            let mant_f = ids.take();
            w.result(op::CONVERT_S_TO_F, f32_ty, mant_f, &[mant]);
            let sub_val = ids.take();
            w.result(op::F_MUL, f32_ty, sub_val, &[mant_f, c.two_pow_neg24]);
            let sub_bits = ids.take();
            w.result(op::BITCAST, i32_ty, sub_bits, &[sub_val]);
            let sub = op2!(op::BITWISE_OR, sign_hi, sub_bits);
            // exp == 0 ? sub : (exp == 31 ? inf : normal)
            let is_zero_exp = ids.take();
            w.result(op::I_EQUAL, bool_ty, is_zero_exp, &[exp, zero]);
            let is_inf_exp = ids.take();
            w.result(op::I_EQUAL, bool_ty, is_inf_exp, &[exp, c.exp_mask]);
            let hi = ids.take();
            w.result(op::SELECT, i32_ty, hi, &[is_inf_exp, inf, normal]);
            let bits = ids.take();
            w.result(op::SELECT, i32_ty, bits, &[is_zero_exp, sub, hi]);
            w.result(op::BITCAST, f32_ty, _id, &[bits]);
            Ok(())
        }

        // A constant-buffer row load: `cbufferLoadLegacy.i32(handle, row)` reads
        // the 16-byte row `row` (4 dwords) from the user-data push-constant
        // block or a root CBV, and returns it as a 4-element struct.
        "cbufferLoadLegacy.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let row = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            // A heap cbuffer handle (kind 13) is not in `const_vars` (root
            // CBV / push only): it reads dwords through the buffer heap's
            // `StorageBuffer` pointer, the same shape a heap raw buffer's
            // `[block, 0, dword]` chain uses.
            let (ptr_ty, class) = match res.const_ptr_for(operand(h)) {
                Some(v) => v,
                None => match res
                    .heap_kind_of
                    .iter()
                    .find(|(id, _)| *id == operand(h))
                    .map(|&(_, k)| k)
                {
                    Some(super::intrinsics::KIND_CBUFFER) => {
                        (res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?, SC_STORAGE_BUFFER)
                    }
                    _ => return Err(Unwritable::Intrinsic),
                },
            };
            let four = res.four.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            // The row index is a dword index: `row * 4`.
            let base = ids.take();
            w.result(op::I_MUL, res.i32, base, &[operand(row), four]);
            // Load the four dwords `base .. base+3` and build the struct.
            let mut fields = Vec::with_capacity(4);
            for &kc in &res.dword_offsets {
                let idx = ids.take();
                w.result(op::I_ADD, res.i32, idx, &[base, kc]);
                let chain = ids.take();
                w.result(op::ACCESS_CHAIN, ptr_ty, chain, &[operand(h), zero, idx]);
                let d = ids.take();
                w.result(op::LOAD, res.i32, d, &[chain]);
                fields.push(d);
            }
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            let _ = class;
            Ok(())
        }

        // A texture sample. `sample.f32(handle, sampler, x, y, clamp)` is an
        // implicit-LOD sample; in a compute stage there are no screen
        // derivatives, so it is made at an explicit Lod 0. `sampleLevel.f32`
        // carries its own level. `sampleGrad.f32` carries explicit gradients.
        // The handle is a heap index resolved to an access chain into the
        // bare-image heap array for its dimension. The texel is unpacked into
        // the `ResRet` struct (four floats and a zero status).
        "sample.f32" | "sampleLevel.f32" | "sampleGrad.f32" | "sampleBias.f32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            // The coordinate arity follows this handle's dimension, not a
            // shader-global one: a shader may sample several dimensions.
            let heap = heap_for(res, h, operand)?;
            let (dim, arrayed) = (heap.dim, heap.arrayed);
            let v4 = res.f32_vec4.ok_or(Unwritable::Intrinsic)?;
            let v2 = res.f32_vec2.ok_or(Unwritable::Intrinsic)?;
            let v3 = res.f32_vec3.ok_or(Unwritable::Intrinsic)?;
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            let zero_i32 = res.zero.ok_or(Unwritable::Intrinsic)?;
            // The coordinate arity by SPIR-V `Dim`: 1D 1, 2D 2, 3D/Cube 3;
            // an arrayed image adds a layer coordinate. (Dim values:
            // 1D 0, 2D 1, 3D 2, Cube 3 — see `intrinsics::image_dim`.)
            let base = match dim {
                0 => 1,       // 1D
                2 | 3 => 3,   // 3D and Cube
                _ => 2,       // 2D
            };
            let ncoord = base + usize::from(arrayed);
            let coord_ty = match ncoord {
                1 => f32_ty,
                2 => v2,
                3 => v3,
                _ => v4,
            };
            // The coordinate components are the `ncoord` floats after `h` and
            // `sh`; everything the intrinsic needs beyond them (level, gradients,
            // clamp) starts after the lowering's padded prefix: `make_coords`
            // always returns 4 coordinate slots and the offset words always 3
            // (`lower.rs` `args.extend(&cs)` / `args.extend(&os)`), so the
            // extras begin at ops[9] whatever the dimension. Reading them at
            // 2+ncoord took the i32 offset constants as gradients (corpus: 59
            // INVALID "Expected Constituents ... same type").
            let mut comps = Vec::with_capacity(ncoord);
            for k in 0..ncoord {
                let c = ops.get(2 + k).copied().ok_or(Unwritable::Intrinsic)?;
                comps.push(operand(c));
            }
            // A scalar coordinate (1D) IS the single component; wrapping it in
            // `OpCompositeConstruct` with a scalar Result Type is INVALID
            // ("Expected Result Type to be a composite type").
            let coord = if ncoord == 1 {
                comps[0]
            } else {
                let c = ids.take();
                w.result(op::COMPOSITE_CONSTRUCT, coord_ty, c, &comps);
                c
            };
            // ops[9]: h, sh, 4 coordinate slots, 3 offset words (see above).
            let extra = 9;
            // The image from the image heap and the sampler from the sampler
            // heap, combined with `OpSampledImage`: the two indices are
            // independent, so neither can be baked into the other's descriptor.
            let sh = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let (si, _, _) = sampled_image_value(w, ids, res, h, sh, operand)?;
            // The `ImageOperands` that follow the coordinate, by intrinsic:
            // `Lod` (0x2) for `sample` (Lod 0) and `sampleLevel` (its level),
            // `Grad` (0x4) with two gradient vectors for `sampleGrad`.
            let texel = ids.take();
            match name {
                "sample.f32" => {
                    let lod = res.f32_zero.ok_or(Unwritable::Intrinsic)?;
                    w.result(op::IMAGE_SAMPLE_EXPLICIT_LOD, v4, texel, &[si, coord, 2, lod]);
                }
                "sampleLevel.f32" => {
                    // sampleLevel(h, sh, coords…, level, clamp): the level is
                    // the first operand after the coordinate.
                    let lod = ops.get(extra).copied().ok_or(Unwritable::Intrinsic)?;
                    w.result(op::IMAGE_SAMPLE_EXPLICIT_LOD, v4, texel, &[si, coord, 2, operand(lod)]);
                }
                "sampleBias.f32" => {
                    // sampleBias(h, sh, coords…, os…, bias, clamp): the
                    // lowering puts `[bias, clamp]` after the offset words
                    // (extra slot, same as sampleLevel's level). SPIR-V
                    // `OpImageSampleImplicitLod` takes a `Bias` image
                    // operand (0x1); implicit derivatives exist only in
                    // fragment, and the lowering emits this name only for a
                    // pixel program.
                    if !res.is_fragment {
                        return Err(Unwritable::Unsupported(
                            "sampleBias outside a fragment shader",
                        ));
                    }
                    let bias = ops.get(extra).copied().ok_or(Unwritable::Intrinsic)?;
                    w.result(op::IMAGE_SAMPLE_IMPLICIT_LOD, v4, texel, &[si, coord, 1, operand(bias)]);
                }
                _ => {
                    // sampleGrad(h, sh, coords…, os…, dx…, dy…, clamp): the
                    // lowering builds a 6-slot gradient vector `g` with dx in
                    // g[0..base] and dy in g[3..3+base] (the `3` is the dx
                    // half's stride, not the arity), so dy starts at extra+3.
                    let gbase = base; // a gradient is one float per sampled axis
                    let mut dxc = Vec::with_capacity(gbase);
                    let mut dyc = Vec::with_capacity(gbase);
                    for k in 0..gbase {
                        let gx = ops.get(extra + k).copied().ok_or(Unwritable::Intrinsic)?;
                        dxc.push(operand(gx));
                        let gy = ops.get(extra + 3 + k).copied().ok_or(Unwritable::Intrinsic)?;
                        dyc.push(operand(gy));
                    }
                    // A gradient vector is the same arity as the coordinate's
                    // sampled part (no layer).
                    let grad_ty = match gbase {
                        1 => f32_ty,
                        2 => v2,
                        _ => v3,
                    };
                    let dx = ids.take();
                    w.result(op::COMPOSITE_CONSTRUCT, grad_ty, dx, &dxc);
                    let dy = ids.take();
                    w.result(op::COMPOSITE_CONSTRUCT, grad_ty, dy, &dyc);
                    w.result(op::IMAGE_SAMPLE_EXPLICIT_LOD, v4, texel, &[si, coord, 4, dx, dy]);
                }
            }
            // Unpack the texel into the four float fields of the result struct.
            let mut fields = Vec::with_capacity(5);
            for comp in 0..4u32 {
                let f = ids.take();
                w.result(op::COMPOSITE_EXTRACT, f32_ty, f, &[texel, comp]);
                fields.push(f);
            }
            fields.push(zero_i32);
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            Ok(())
        }

        // The level of detail a hypothetical sample would select:
        // `calculateLOD.f32(h, sh, cs0, cs1, cs2, clamped)` (DXIL 81) returns
        // one float -- the clamped mipmap layer when `clamped` is set, the
        // implicit (unclamped) level otherwise. `OpImageQueryLod` (fragment
        // only) returns both: component 0 is the mipmap layer, component 1
        // the implicit level (SPIR-V spec, OpImageQueryLod). The lowering's
        // coordinate slots are padded to 4 with the array layer as undef;
        // the query coordinate carries no layer (issue #79), so the
        // sampled-coordinate arity is `base` (1D 1, 2D/Cube 2, 3D 3) taken
        // from the first `base` components of the padded slots -- i.e. the
        // first `base` operands after `h, sh`. The instruction consumes an
        // implicit derivative (spec), hence fragment only; the sampler is
        // combined exactly as a sample does, though the level comes from
        // derivatives, not sampler state.
        "calculateLOD.f32" => {
            if !res.is_fragment {
                return Err(Unwritable::Unsupported(
                    "calculateLOD outside a fragment shader",
                ));
            }
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let heap = heap_for(res, h, operand)?;
            let (dim, arrayed) = (heap.dim, heap.arrayed);
            let v2 = res.f32_vec2.ok_or(Unwritable::Intrinsic)?;
            let v3 = res.f32_vec3.ok_or(Unwritable::Intrinsic)?;
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            // The sampled-coordinate arity, as the sample arm reads it:
            // 1D 1, 2D/Cube 2, 3D 3 (no layer -- the array layer is in the
            // query coordinate only as padding to be dropped).
            let base = match dim {
                0 => 1,
                2 => 3,
                _ => 2,
            };
            let _ = arrayed;
            // The clamped flag is the operand after the four padded
            // coordinate slots: ops = [h, sh, cs0, cs1, cs2, clamped], so
            // index 5. A non-constant flag cannot be decided statically;
            // refuse by name rather than guess a component.
            let clamped = super::intrinsics::const_int(module, ops.get(5).copied().ok_or(Unwritable::Intrinsic)?)
                .ok_or(Unwritable::Unsupported(
                    "a dynamic calculateLOD clamp flag",
                ))?;
            let mut comps = Vec::with_capacity(base);
            for k in 0..base {
                let c = ops.get(2 + k).copied().ok_or(Unwritable::Intrinsic)?;
                comps.push(operand(c));
            }
            let coord = if base == 1 {
                comps[0]
            } else {
                let ty = if base == 2 { v2 } else { v3 };
                let c = ids.take();
                w.result(op::COMPOSITE_CONSTRUCT, ty, c, &comps);
                c
            };
            // The bare image is loaded directly; the sampler is loaded from
            // its handle and the two combined, exactly as a sample does --
            // `OpImageQueryLod` takes a sampled image (spec), and the
            // lowering passes the sampler handle as ops[1].
            let image = ids.take();
            w.result(op::LOAD, heap.image_ty, image, &[operand(h)]);
            let sampler_ty = res.sampler_ty.ok_or(Unwritable::Intrinsic)?;
            let samp = ids.take();
            w.result(op::LOAD, sampler_ty, samp, &[operand(ops.get(1).copied().ok_or(Unwritable::Intrinsic)?)]);
            let sampled_image = ids.take();
            w.result(op::SAMPLED_IMAGE, heap.sampled_ty, sampled_image, &[image, samp]);
            let result = ids.take();
            w.result(op::IMAGE_QUERY_LOD, v2, result, &[sampled_image, coord]);
            // Component 0 is the clamped layer, component 1 the implicit
            // level (SPIR-V spec, OpImageQueryLod).
            let pick = if clamped != 0 { 0 } else { 1 };
            w.result(op::COMPOSITE_EXTRACT, f32_ty, _id, &[result, pick]);
            Ok(())
        }

        // A depth comparison: `sampleCmp.f32(handle, sampler, x, y, reference,
        // clamp)` and `sampleCmpLevelZero.f32(handle, sampler, x, y,
        // reference)`. Both are `OpImageSampleDrefExplicitLod` at Lod 0 (a
        // compute stage has no derivatives). A depth sample returns a single
        // scalar, which becomes the `ResRet` struct's first float; the other
        // three are zero.
        "sampleCmp.f32" | "sampleCmpLevelZero.f32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let heap = heap_for(res, h, operand)?;
            let dim = heap.dim;
            let v2 = res.f32_vec2.ok_or(Unwritable::Intrinsic)?;
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            let zero_i32 = res.zero.ok_or(Unwritable::Intrinsic)?;
            let fzero = res.f32_zero.ok_or(Unwritable::Intrinsic)?;
            if dim != 1 {
                return Err(Unwritable::Unsupported("a compare-sample of a non-2D image"));
            }
            let cx = ops.get(2).copied().ok_or(Unwritable::Intrinsic)?;
            let cy = ops.get(3).copied().ok_or(Unwritable::Intrinsic)?;
            // The reference value follows the lowering's padded prefix
            // (h, sh, 4 coordinate slots, 3 offset words): ops[9]. The clamp
            // (sampleCmp only) follows it and is not needed for the explicit
            // form. Reading ops[4] took an unused coordinate pad instead.
            let reference = ops.get(9).copied().ok_or(Unwritable::Intrinsic)?;
            let coord = ids.take();
            w.result(op::COMPOSITE_CONSTRUCT, v2, coord, &[operand(cx), operand(cy)]);
            let sh = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let (si, _, _) = sampled_image_value(w, ids, res, h, sh, operand)?;
            let compared = ids.take();            w.result(
                op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                f32_ty,
                compared,
                &[si, coord, operand(reference), 2, fzero],
            );
            // The comparison is the struct's first float; the rest are zero.
            let mut fields = Vec::with_capacity(5);
            fields.push(compared);
            for _ in 0..3 {
                fields.push(fzero);
            }
            fields.push(zero_i32);
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            Ok(())
        }

        // A gather: `textureGather.f32(handle, sampler, x, y, component)` reads
        // four texels around the coordinate and returns them as a `ResRet`
        // struct. It is `OpImageGather` with a `Lod 0` operand (a compute stage
        // needs an explicit level). The texel components become the struct's
        // four floats.
        "textureGather.f32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let heap = heap_for(res, h, operand)?;
            let dim = heap.dim;
            let v4 = res.f32_vec4.ok_or(Unwritable::Intrinsic)?;
            let v2 = res.f32_vec2.ok_or(Unwritable::Intrinsic)?;
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            let zero_i32 = res.zero.ok_or(Unwritable::Intrinsic)?;
            if dim != 1 {
                return Err(Unwritable::Unsupported("a gather of a non-2D image"));
            }
            let cx = ops.get(2).copied().ok_or(Unwritable::Intrinsic)?;
            let cy = ops.get(3).copied().ok_or(Unwritable::Intrinsic)?;
            // The component follows the lowering's prefix for a gather:
            // h, sh, 4 coordinate slots, 2 offset words (`&os[..2]`): ops[8].
            // Reading ops[4] took the f32 coordinate pad as the component
            // ("Expected Component to be 32-bit int scalar").
            let component = ops.get(8).copied().ok_or(Unwritable::Intrinsic)?;
            let coord = ids.take();
            w.result(op::COMPOSITE_CONSTRUCT, v2, coord, &[operand(cx), operand(cy)]);
            let sh = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let (si, _, _) = sampled_image_value(w, ids, res, h, sh, operand)?;
            // `OpImageGather` takes no image operands (the validator refuses
            // `Lod` on it: it is not an explicit-LOD opcode). The four gathered
            // texels come back as a `vec4`.
            let texel = ids.take();
            w.result(
                op::IMAGE_GATHER,
                v4,
                texel,
                &[si, coord, operand(component)],
            );
            let mut fields = Vec::with_capacity(5);
            for comp in 0..4u32 {
                let f = ids.take();
                w.result(op::COMPOSITE_EXTRACT, f32_ty, f, &[texel, comp]);
                fields.push(f);
            }
            fields.push(zero_i32);
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            Ok(())
        }

        // A texel fetch: `textureLoad.f32(handle, mip, x, y, …)` reads the texel
        // at integer coordinate (x, y) at mip level `mip`. It is `OpImageFetch`,
        // which takes an `OpImage` (not a sampled image); the heap element is
        // now a bare image, so it is loaded directly. The coordinate is an
        // integer vec2; the level is a `Lod` operand. The texel is unpacked
        // into the `ResRet` struct.
        "textureLoad.f32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let mip = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let heap = heap_for(res, h, operand)?;
            let (dim, arrayed) = (heap.dim, heap.arrayed);
            let v4 = res.f32_vec4.ok_or(Unwritable::Intrinsic)?;
            let i2 = res.i32_vec2.ok_or(Unwritable::Intrinsic)?;
            let i3 = res.i32_vec3.ok_or(Unwritable::Intrinsic)?;
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            let i32_ty = res.i32;
            let zero_i32 = res.zero.ok_or(Unwritable::Intrinsic)?;
            // The integer coordinate arity by dimension, plus a layer when
            // arrayed. `OpImageFetch` takes a scalar for a 1D image.
            let base = match dim {
                0 => 1,
                2 => 3,
                _ => 2,
            };
            let ncoord = base + usize::from(arrayed);
            let coord_ty = match ncoord {
                1 => i32_ty,
                2 => i2,
                3 => i3,
                _ => return Err(Unwritable::Unsupported("a 4-component texel fetch coordinate")),
            };
            let mut comps = Vec::with_capacity(ncoord);
            for k in 0..ncoord {
                let c = ops.get(2 + k).copied().ok_or(Unwritable::Intrinsic)?;
                comps.push(operand(c));
            }
            // A scalar coordinate (1D) IS the single component; see the
            // sample arm above.
            let coord = if ncoord == 1 {
                comps[0]
            } else {
                let c = ids.take();
                w.result(op::COMPOSITE_CONSTRUCT, coord_ty, c, &comps);
                c
            };
            // `OpImageFetch` has no sampler (a fetch is unfiltered), and the
            // heap element is a bare image now, so it is loaded directly; the
            // shader's sampler operand is not needed and is not read.
            let img = ids.take();
            w.result(op::LOAD, heap.image_ty, img, &[operand(h)]);
            let texel = ids.take();
            w.result(
                op::IMAGE_FETCH,
                v4,
                texel,
                &[img, coord, 2, operand(mip)],
            );
            let mut fields = Vec::with_capacity(5);
            for comp in 0..4u32 {
                let f = ids.take();
                w.result(op::COMPOSITE_EXTRACT, f32_ty, f, &[texel, comp]);
                fields.push(f);
            }
            fields.push(zero_i32);
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            Ok(())
        }

        // The lane's index within its subgroup: `waveGetLaneIndex()`. Not an
        // opcode -- it loads the `BuiltIn SubgroupLocalInvocationId` variable
        // declared in the type section.
        "waveGetLaneIndex" => {
            let var = res.lane_var.ok_or(Unwritable::Intrinsic)?;
            let lane_ty = res.lane_ty.ok_or(Unwritable::Intrinsic)?;
            w.result(op::LOAD, lane_ty, _id, &[var]);
            Ok(())
        }

        // `isHelperLane.i1`: a load of the `BuiltIn HelperInvocation`
        // variable declared in the type section. Fragment stages only —
        // the variable is never declared for another stage, so a missing
        // variable here means the stage is wrong, named, not INVALID.
        "isHelperLane.i1" => {
            let var = res.helper_var.ok_or(Unwritable::Unsupported(
                "isHelperLane outside a fragment shader",
            ))?;
            let bool_ty = res.bool_ty.ok_or(Unwritable::Intrinsic)?;
            w.result(op::LOAD, bool_ty, _id, &[var]);
            Ok(())
        }

        // The compute thread ids: `groupId.i32(c)` is `WorkgroupId[c]` and
        // `threadIdInGroup.i32(c)` is `LocalInvocationId[c]`, both `uvec3`
        // built-in inputs, `OpLoad`ed then component-extracted. The component
        // index is a constant operand (`ops[0]`).
        "groupId.i32" | "threadIdInGroup.i32" => {
            let var = if name == "groupId.i32" {
                res.group_var.ok_or(Unwritable::Intrinsic)?
            } else {
                res.local_var.ok_or(Unwritable::Intrinsic)?
            };
            let vec_ty = res.compute_id_ty.ok_or(Unwritable::Intrinsic)?;
            let c = super::intrinsics::const_int(module, ops[0]).ok_or(Unwritable::Intrinsic)?;
            let loaded = ids.take();
            w.result(op::LOAD, vec_ty, loaded, &[var]);
            w.result(op::COMPOSITE_EXTRACT, _ty, _id, &[loaded, c as u32]);
            Ok(())
        }

        // `flattenedThreadIdInGroup.i32()` flattens `LocalInvocationId` to one
        // index: `x + y*Sx + z*Sx*Sy`, where `(Sx, Sy)` is the workgroup size
        // from `OpExecutionMode LocalSize`. SPIR-V has no built-in for the flat
        // form, so it is arithmetic on the loaded `uvec3`.
        "flattenedThreadIdInGroup.i32" => {
            let var = res.local_var.ok_or(Unwritable::Intrinsic)?;
            let vec_ty = res.compute_id_ty.ok_or(Unwritable::Intrinsic)?;
            let i32t = res.i32;
            let [sx_const, sxsy_const] = res.flat_consts.ok_or(Unwritable::Intrinsic)?;
            let loaded = ids.take();
            w.result(op::LOAD, vec_ty, loaded, &[var]);
            let x = ids.take();
            w.result(op::COMPOSITE_EXTRACT, i32t, x, &[loaded, 0]);
            let y = ids.take();
            w.result(op::COMPOSITE_EXTRACT, i32t, y, &[loaded, 1]);
            let z = ids.take();
            w.result(op::COMPOSITE_EXTRACT, i32t, z, &[loaded, 2]);
            // y*Sx, z*(Sx*Sy), then x + those.
            let yx = ids.take();
            w.result(op::I_MUL, i32t, yx, &[y, sx_const]);
            let zxy = ids.take();
            w.result(op::I_MUL, i32t, zxy, &[z, sxsy_const]);
            let sum = ids.take();
            w.result(op::I_ADD, i32t, sum, &[x, yx]);
            w.result(op::I_ADD, i32t, _id, &[sum, zxy]);
            Ok(())
        }

        // A subgroup vote: `waveAnyTrue(bit)` / `waveAllTrue(bit)`. The argument
        // and the result are both booleans, so each maps straight to
        // `OpGroupNonUniformAny` / `OpGroupNonUniformAll` at `Subgroup` scope.
        "waveAnyTrue" => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let bit = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            w.result(op::GROUP_NON_UNIFORM_ANY, _ty, _id, &[scope, operand(bit)]);
            Ok(())
        }
        "waveAllTrue" => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let bit = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            w.result(op::GROUP_NON_UNIFORM_ALL, _ty, _id, &[scope, operand(bit)]);
            Ok(())
        }
        // A lane reading another lane's value:
        // `waveReadLaneFirst(v)` -> `OpGroupNonUniformBroadcastFirst`, and
        // `waveReadLaneAt(v, lane)` -> `OpGroupNonUniformBroadcast`. The lane is
        // an unsigned id, but the value it reads is the operand's own type.
        "waveReadLaneFirst.i32" | "waveReadLaneFirst.f32" => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            w.result(
                op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                _ty,
                _id,
                &[scope, operand(value)],
            );
            Ok(())
        }
        // A quad read: `quadReadLaneAt.i32(v, lane)` reads lane `lane` (0..3) of
        // this lane's quad. `OpGroupNonUniformQuadBroadcast` needs the
        // `GroupNonUniformQuad` capability, a `Subgroup` scope (the validator
        // refuses a `Quad` scope: VUID-04642), and an unsigned lane index.
        "quadReadLaneAt.i32" => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let lane = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            w.result(
                op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                _ty,
                _id,
                &[scope, operand(value), operand(lane)],
            );
            Ok(())
        }
        // `quadOp.i32(x, dir)` is a quad exchange: `dir` 0 reads across x, 1
        // across y, 2 the diagonal (`OpGroupNonUniformQuadSwap`'s directions).
        // The direction is a constant id, pre-declared in the type section.
        "quadOp.i32" => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let dir = ops
                .get(1)
                .and_then(|&v| super::intrinsics::const_int(module, v))
                .ok_or(Unwritable::Intrinsic)?;
            let consts = res.quad_swap_consts.ok_or(Unwritable::Intrinsic)?;
            let d = *consts.get(dir as usize).ok_or(Unwritable::Intrinsic)?;
            w.result(
                op::GROUP_NON_UNIFORM_QUAD_SWAP,
                _ty,
                _id,
                &[scope, operand(value), d],
            );
            Ok(())
        }
        "waveReadLaneAt.i32" => {
            // `OpGroupNonUniformBroadcast`'s lane operand may be a runtime id
            // from SPIR-V 1.5 on (before 1.5 it had to be a constant
            // instruction — spirv-val), and the module header is 1.5, so a
            // `waveGetLaneIndex`-derived lane emits directly. The lowering
            // feeds it `(lane & ~3) | k` from the quad-op emulation.
            let lane = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            w.result(
                op::GROUP_NON_UNIFORM_BROADCAST,
                _ty,
                _id,
                &[scope, operand(value), operand(lane)],
            );
            Ok(())
        }

        // `makeDouble.f64(lo, hi)` builds an f64 from its two 32-bit words (low,
        // high), and `splitDouble.f64(d)` takes it apart again. Both move the
        // bits through a `uvec2`: construct the vector from the two dwords and
        // `OpBitcast` to f64, or bitcast the f64 to the vector and extract the
        // two dwords into the `dx.types.splitdouble` struct. The module's `i32`
        // is `OpTypeInt 32 0` (unsigned), so the vector components need no cast.
        "makeDouble.f64" => {
            let f64t = res.f64_ty.ok_or(Unwritable::Intrinsic)?;
            let uvec2 = res.uvec2.ok_or(Unwritable::Intrinsic)?;
            let lo = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let hi = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let words = ids.take();
            w.result(
                op::COMPOSITE_CONSTRUCT,
                uvec2,
                words,
                &[operand(lo), operand(hi)],
            );
            w.result(op::BITCAST, f64t, _id, &[words]);
            Ok(())
        }
        "splitDouble.f64" => {
            let uvec2 = res.uvec2.ok_or(Unwritable::Intrinsic)?;
            let d = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let words = ids.take();
            w.result(op::BITCAST, uvec2, words, &[operand(d)]);
            // The struct is (i32 low, i32 high); extract each word. The index is
            // a literal, not a constant id.
            let lo = ids.take();
            w.result(op::COMPOSITE_EXTRACT, res.i32, lo, &[words, 0]);
            let hi = ids.take();
            w.result(op::COMPOSITE_EXTRACT, res.i32, hi, &[words, 1]);
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &[lo, hi]);
            Ok(())
        }

        // A wave-wide reduction: `waveActiveOp.{sfx}(v, op, unsigned)` is a
        // sum / min / max across the active lanes, and
        // `waveActiveBit.i32(v, op)` is an and / or / xor. The `op` operand is a
        // small constant code the lowering picks (0 add, 2 min, 3 max for the
        // arithmetic; 0 and, 1 or, 2 xor for the bitwise); the opcode is chosen
        // from it, and a float result picks the F-variant. Every one is an
        // `OpGroupNonUniform*` with the `Reduce` group operation.
        name if name.starts_with("waveActiveOp") => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let code = ops
                .get(1)
                .and_then(|&v| super::intrinsics::const_int(module, v))
                .ok_or(Unwritable::Intrinsic)?;
            let unsigned = ops
                .get(2)
                .and_then(|&v| super::intrinsics::const_int(module, v))
                .is_some_and(|u| u != 0);
            // A float result uses the F-variant of each operation. The result
            // types this writer handles are the module's `i32`, `f32` and (with
            // the f64 feature) `f64`; anything else is refused cleanly rather
            // than mis-handled as an integer.
            let is_f64 = res.f64_ty == Some(_ty);
            let is_float = res.f32_ty == Some(_ty) || is_f64;
            if !is_float && _ty != res.i32 {
                return Err(Unwritable::Unsupported("a wave reduction over a non-32-bit type"));
            }
            let opcode = match (code, is_float, unsigned) {
                (0, true, _) => op::GROUP_NON_UNIFORM_FADD,
                (0, false, _) => op::GROUP_NON_UNIFORM_IADD,
                (2, true, _) => op::GROUP_NON_UNIFORM_FMIN,
                (2, false, true) => op::GROUP_NON_UNIFORM_UMIN,
                (2, false, false) => op::GROUP_NON_UNIFORM_SMIN,
                (3, true, _) => op::GROUP_NON_UNIFORM_FMAX,
                (3, false, true) => op::GROUP_NON_UNIFORM_UMAX,
                (3, false, false) => op::GROUP_NON_UNIFORM_SMAX,
                _ => return Err(Unwritable::Unsupported("a wave reduction code")),
            };
            w.result(
                opcode,
                _ty,
                _id,
                &[scope, GROUP_OPERATION_REDUCE, operand(value)],
            );
            Ok(())
        }
        name if name.starts_with("waveActiveBit") => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let code = ops
                .get(1)
                .and_then(|&v| super::intrinsics::const_int(module, v))
                .ok_or(Unwritable::Intrinsic)?;
            let opcode = match code {
                0 => op::GROUP_NON_UNIFORM_BITWISE_AND,
                1 => op::GROUP_NON_UNIFORM_BITWISE_OR,
                2 => op::GROUP_NON_UNIFORM_BITWISE_XOR,
                _ => return Err(Unwritable::Unsupported("a wave bitwise code")),
            };
            w.result(
                opcode,
                _ty,
                _id,
                &[scope, GROUP_OPERATION_REDUCE, operand(value)],
            );
            Ok(())
        }

        // A wave-wide prefix sum: `wavePrefixOp.{sfx}(v, 0, 1)` is the sum of
        // the lanes before this one (`ExclusiveScan`). The lowering only makes a
        // prefix of a sum, so the opcode is IAdd/FAdd by the result type.
        name if name.starts_with("wavePrefixOp") => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let value = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let is_float = res.f32_ty == Some(_ty);
            let opcode = if is_float {
                op::GROUP_NON_UNIFORM_FADD
            } else {
                op::GROUP_NON_UNIFORM_IADD
            };
            w.result(
                opcode,
                _ty,
                _id,
                &[scope, GROUP_OPERATION_EXCLUSIVE_SCAN, operand(value)],
            );
            Ok(())
        }

        // A wave ballot: `waveActiveBallot(bit)` is the set of active lanes as
        // four 32-bit masks. `OpGroupNonUniformBallot` yields a `uvec4`; the
        // lowering reads the `dx.types.fouri32` struct, so each unsigned
        // component is extracted, bitcast to an i32, and the struct constructed
        // from the four. `_ty` is that struct type.
        name if name.starts_with("waveActiveBallot") => {
            let scope = res.wave_scope.ok_or(Unwritable::Intrinsic)?;
            let uvec4 = res.uvec4.ok_or(Unwritable::Intrinsic)?;
            let bit = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let ballot = ids.take();
            w.result(op::GROUP_NON_UNIFORM_BALLOT, uvec4, ballot, &[scope, operand(bit)]);
            // The four lane masks, extracted into the struct fields. The vector
            // element and the struct members are the same integer type, so no
            // bitcast is needed.
            let mut lanes = [0u32; 4];
            for (i, lane) in lanes.iter_mut().enumerate() {
                let raw = ids.take();
                w.result(op::COMPOSITE_EXTRACT, res.i32, raw, &[ballot, i as u32]);
                *lane = raw;
            }
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &lanes);
            Ok(())
        }

        // A texture's dimensions: `getDimensions.f32(h, mip)` (DXIL 72) returns
        // a `dx.types.Dimensions` struct of four i32: width, height, depth,
        // levels. For a sampled image this is `OpImageQuerySizeLod` at the given
        // mip plus `OpImageQueryLevels`. A typed UAV (a storage image) would
        // need `OpImageQuerySize`, but the lowering's UAV form is rarer and is
        // refused cleanly rather than guessed.
        name if name.starts_with("getDimensions") => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let mip = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let heap = heap_for(res, h, operand)?;
            let (dim, arrayed) = (heap.dim, heap.arrayed);
            let i32_ty = res.i32;
            let one = res.one.ok_or(Unwritable::Intrinsic)?;
            // `OpImageQuerySizeLod` result width by (Dim, Arrayed): 1D scalar,
            // 1D-arrayed/2D/Cube vec2, 2D-arrayed/Cube-arrayed/3D vec3. Giving
            // a wider type than the dimension has is INVALID ("Result Type
            // has 2 components, but 1 expected" for 1D). Dim 4 (vec4) has no
            // `i32_vec4` in `Res` -- refuse rather than emit a wrong width.
            let size_ty = match (dim, arrayed) {
                (0, false) => i32_ty,
                (0, true) | (1, false) | (3, false) => res.i32_vec2.ok_or(Unwritable::Intrinsic)?,
                (1, true) | (2, _) | (3, true) => res.i32_vec3.ok_or(Unwritable::Intrinsic)?,
                _ => return Err(Unwritable::Intrinsic),
            };
            let comps = match (dim, arrayed) {
                (0, true) | (1, false) | (3, false) => 2,
                (1, true) | (2, _) | (3, true) => 3,
                _ => 1,
            };
            // The image alone: `getDimensions(h, mip)` carries no sampler, and
            // the heap element is a bare image now, so it is loaded directly --
            // no `OpSampledImage` is needed or possible here.
            let image = ids.take();
            w.result(op::LOAD, heap.image_ty, image, &[operand(h)]);
            // size = OpImageQuerySizeLod image mip
            let size = ids.take();
            w.result(op::IMAGE_QUERY_SIZE_LOD, size_ty, size, &[image, operand(mip)]);
            let levels = ids.take();
            w.result(op::IMAGE_QUERY_LEVELS, i32_ty, levels, &[image]);
            // width = size.x, height = size.y (1 if scalar), depth = size.z
            // for 3D only, else 1. A scalar result has no component 1 to
            // extract, so height falls back to the constant 1.
            let width = if comps == 1 {
                size
            } else {
                let x = ids.take();
                w.result(op::COMPOSITE_EXTRACT, i32_ty, x, &[size, 0]);
                x
            };
            let height = if comps >= 2 {
                let y = ids.take();
                w.result(op::COMPOSITE_EXTRACT, i32_ty, y, &[size, 1]);
                y
            } else {
                one
            };
            let depth = if dim == 2 {
                // 3D always has 3 components in the table above.
                let d = ids.take();
                w.result(op::COMPOSITE_EXTRACT, i32_ty, d, &[size, 2]);
                d
            } else {
                one
            };
            // The four-member `dx.types.Dimensions` struct the lowering reads.
            w.result(
                op::COMPOSITE_CONSTRUCT,
                _ty,
                _id,
                &[width, height, depth, levels],
            );
            Ok(())
        }

        // A typed texture store: `textureStore.f32(h, c0, c1, c2, v0, v1, v2,
        // v3, mask)` writes one texel of a storage image (the lowering pads
        // the coordinate to three slots -- `lower.rs` image_store -- so the
        // first `arity` after the handle are the coordinate: 1 for 1D, 2 for
        // 2D, 3 for 3D or an arrayed form, whose last component is the slice).
        // The store is `OpImageWrite` with an integer coordinate and an f32
        // vec4. Two handle shapes reach here:
        //
        // * a root texture UAV (`u<i>`, `RootUav`): the handle id *is* the
        //   storage-image variable; load it out and write.
        // * a descriptor-heap handle (`createHandleFromHeap`, kind in
        //   `heap_store_kinds`): the handle id is an access chain into the
        //   *sampled* heap, which `OpImageWrite` rejects. Re-derive the heap
        //   index from the handle's own instruction and access-chain into
        //   the storage heap (set 2 binding `HEAP_UAV_IMAGES`) instead.
        name if name.starts_with("textureStore") => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let v = |k: usize| -> Result<Id, Unwritable> {
                ops.get(k).map(|&v| operand(v)).ok_or(Unwritable::Intrinsic)
            };
            let v4 = res.f32_vec4.ok_or(Unwritable::Intrinsic)?;
            let (image, arity) = match res
                .uav_image_var
                .iter()
                .find(|&&(slot, var)| var == operand(h))
                .map(|&(slot, _)| slot)
            {
                Some(_) => {
                    let img_ty = res.uav_image_ty.ok_or(Unwritable::Intrinsic)?;
                    // The handle names the image *variable*; `OpImageWrite`
                    // needs the image itself, so load it out first.
                    let image = ids.take();
                    w.result(op::LOAD, img_ty, image, &[operand(h)]);
                    (image, 2usize)
                }
                None => {
                    // A heap store: recover the heap index from the handle's
                    // own `createHandleFromHeap` instruction (through its
                    // `annotateHandle`), then chain into the storage heap.
                    let c = match h {
                        crate::emit::bitcode::V::Inst(i) => i,
                        _ => {
                            return Err(Unwritable::Unsupported(
                                "a heap textureStore whose handle is not a heap instruction",
                            ))
                        }
                    };
                    let (index, kind) = heap_store_index(module, c).ok_or(
                        Unwritable::Unsupported(
                            "a heap textureStore whose handle index cannot be recovered",
                        ),
                    )?;
                    let (dim, arrayed) = super::intrinsics::image_dim(kind)
                        .ok_or(Unwritable::Intrinsic)?;
                    let heap = res
                        .store_heaps
                        .iter()
                        .find(|s| s.dim == dim && s.arrayed == arrayed)
                        .ok_or(Unwritable::Intrinsic)?;
                    let chain = ids.take();
                    w.result(
                        op::ACCESS_CHAIN,
                        heap.elem_ptr,
                        chain,
                        &[heap.var, operand(index)],
                    );
                    let image = ids.take();
                    w.result(op::LOAD, heap.image_ty, image, &[chain]);
                    (image, coord_arity(dim, arrayed))
                }
            };
            // A 1D coordinate is a bare scalar: a one-constituent
            // `OpCompositeConstruct` into a vec2 type is INVALID
            // ("Expected number of constituents to be at least 2";
            // corpus Cs bytes 24160324/16544760/16546776). Same rule as
            // the sample path above.
            let coord = if arity == 1 {
                v(1)?
            } else {
                let (coord_ty, coord_ops): (Id, Vec<Id>) = match arity {
                    2 => (
                        res.i32_vec2.ok_or(Unwritable::Intrinsic)?,
                        vec![v(1)?, v(2)?],
                    ),
                    _ => (
                        res.i32_vec3.ok_or(Unwritable::Intrinsic)?,
                        vec![v(1)?, v(2)?, v(3)?],
                    ),
                };
                let c = ids.take();
                w.result(op::COMPOSITE_CONSTRUCT, coord_ty, c, &coord_ops);
                c
            };
            // The lowering always pushes all three padded coordinate slots
            // (`lower.rs` image_store: `cs = vec![iu; 3]`), whatever the
            // arity it actually consumed, so the texel channels follow the
            // handle at ops[4..8] -- never `1 + arity`.
            let base = 4;
            let texel = ids.take();
            w.result(
                op::COMPOSITE_CONSTRUCT,
                v4,
                texel,
                &[v(base)?, v(base + 1)?, v(base + 2)?, v(base + 3)?],
            );
            w.inst(op::IMAGE_WRITE, &[image, coord, texel]);
            Ok(())
        }

        // A float unary op: `unary.f32(opcode, f)`. SPIR-V has no core opcode
        // for most of these (abs, sqrt, floor, trig…), so they are
        // `GLSL.std.450` extended instructions. The DXIL opcode picks the
        // instruction; every number below was taken from the assembler.
        "unary.f32" => {
            // The DXIL opcode is the opcode operand (`args[0]`); the one float
            // operand is the first user argument (`ops[0]`).
            let dxil = super::intrinsics::const_int(module, args[0])
                .ok_or(Unwritable::Intrinsic)?;
            let a = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            if dxil == 7 {
                // DXIL `Saturate`: clamp to [0, 1]. GLSL.std.450 `FClamp`
                // (43, from GLSL.std.450.h) takes min/max operands of the
                // same float type, so the scalar bounds are the predeclared
                // f32 constants.
                let glsl = res.glsl.ok_or(Unwritable::Intrinsic)?;
                let zero = res.f32_zero.ok_or(Unwritable::Intrinsic)?;
                let one = res.f32_one.ok_or(Unwritable::Intrinsic)?;
                w.result(op::EXT_INST, _ty, _id, &[glsl, 43, operand(a), zero, one]);
                return Ok(());
            }
            let inst = glsl_unary(dxil).ok_or(Unwritable::Intrinsic)?;
            let glsl = res.glsl.ok_or(Unwritable::Intrinsic)?;
            w.result(op::EXT_INST, _ty, _id, &[glsl, inst, operand(a)]);
            Ok(())
        }

        // `unary.i32(opcode, a)`: the emitter uses only DXIL 30, `OpSNegate`.
        "unary.i32" => {
            let dxil = super::intrinsics::const_int(module, args[0])
                .ok_or(Unwritable::Intrinsic)?;
            if dxil != 30 {
                return Err(Unwritable::Intrinsic);
            }
            let a = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            w.result(op::S_NEGATE, _ty, _id, &[operand(a)]);
            Ok(())
        }

        // `unaryBits.i32(op, a)`: a bit-count or a find-bit. DXIL 31 is the
        // population count (core `OpBitCount`); 32/33/34 are first-bit-low and
        // first-bit-high signed/unsigned, which are GLSL.std.450 `FindILsb`/
        // `FindSMsb`/`FindUMsb`. Numbers taken from the assembler.
        "unaryBits.i32" => {
            let dxil = super::intrinsics::const_int(module, args[0])
                .ok_or(Unwritable::Intrinsic)?;
            let a = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            const GLSL_FIND_ILSB: u32 = 73;
            const GLSL_FIND_SMSB: u32 = 74;
            const GLSL_FIND_UMSB: u32 = 75;
            match dxil {
                31 => {
                    w.result(op::BIT_COUNT, _ty, _id, &[operand(a)]);
                }
                // 32/33/34 are FirstbitLo/FirstbitHi/FirstbitSHi. Spelled as
                // three values, not `32..=34`, so the names below stay the
                // obvious ones; a range reads as "any of a run" and these are
                // three distinct opcodes.
                #[allow(clippy::manual_range_patterns)]
                32 | 33 | 34 => {
                    let inst = match dxil {
                        32 => GLSL_FIND_ILSB,
                        33 => GLSL_FIND_UMSB,
                        _ => GLSL_FIND_SMSB,
                    };
                    let glsl = res.glsl.ok_or(Unwritable::Intrinsic)?;
                    w.result(op::EXT_INST, _ty, _id, &[glsl, inst, operand(a)]);
                }
                _ => return Err(Unwritable::Intrinsic),
            }
            Ok(())
        }

        // A typed buffer load: `bufferLoad.f32(handle, index, u)` (or `.i32`)
        // reads element `index` of a typed buffer, returning a `ResRet` struct
        // of four components and a status. The lowering pins the format (see
        // `intrinsics::typed_buffer_stride`), so the byte offset is `index *
        // stride` (stride in dwords); four dwords are loaded and the four
        // result fields built from them (bitcast to f32 for the float form). The
        // status field is zero, as a load that cannot miss.
        "bufferLoad.f32" | "bufferLoad.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let index = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let stride = super::intrinsics::typed_buffer_stride(module, h)
                .ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let is_float = name == "bufferLoad.f32";
            // The stride constant (2 or 4 dwords), declared in the type section.
            let stride_c = match stride {
                2 => res.two.ok_or(Unwritable::Intrinsic)?,
                4 => res.four.ok_or(Unwritable::Intrinsic)?,
                _ => return Err(Unwritable::Intrinsic),
            };
            // The first dword of the element: `index * stride`.
            let base = ids.take();
            w.result(op::I_MUL, res.i32, base, &[operand(index), stride_c]);
            // The four components: dwords `base .. base+3`, offsets from the
            // pre-declared `0..=3` constants.
            let f32_ty = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
            let mut fields = Vec::with_capacity(5);
            for (k, &off) in res.dword_offsets.iter().enumerate() {
                let dword = if k == 0 {
                    base
                } else {
                    let d = ids.take();
                    w.result(op::I_ADD, res.i32, d, &[base, off]);
                    d
                };
                let chain = ids.take();
                w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
                let raw = ids.take();
                w.result(op::LOAD, res.i32, raw, &[chain]);
                if is_float {
                    let fv = ids.take();
                    w.result(op::BITCAST, f32_ty, fv, &[raw]);
                    fields.push(fv);
                } else {
                    fields.push(raw);
                }
            }
            fields.push(zero);
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            Ok(())
        }

        // The mask selects consecutive dword lanes starting at the byte
        // address. A constant-buffer row needs all four distinct values,
        // while a descriptor-table lookup can have just one word in range.
        "rawBufferLoad.f32" | "rawBufferLoad.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let at = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let mask = ops.get(3).and_then(|&v| super::intrinsics::const_int(module, v))
                .ok_or(Unwritable::Intrinsic)? as u32;
            if !(1..=15).contains(&mask) || res.dword_offsets.len() != 4 {
                return Err(Unwritable::Intrinsic);
            }
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let shift = res.shift_two.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let base = ids.take();
            w.result(op::SHIFT_RIGHT_LOGICAL, res.i32, base, &[operand(at), shift]);
            let mut fields = [zero; 5];
            for (lane, &off) in res.dword_offsets.iter().enumerate() {
                let raw = if mask & (1 << lane) == 0 {
                    zero
                } else {
                    let index = if lane == 0 {
                        base
                    } else {
                        let index = ids.take();
                        w.result(op::I_ADD, res.i32, index, &[base, off]);
                        index
                    };
                    let chain = ids.take();
                    w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, index]);
                    let word = ids.take();
                    w.result(op::LOAD, res.i32, word, &[chain]);
                    word
                };
                fields[lane] = if name == "rawBufferLoad.f32" {
                    let f = res.f32_ty.ok_or(Unwritable::Intrinsic)?;
                    let fv = ids.take();
                    w.result(op::BITCAST, f, fv, &[raw]);
                    fv
                } else {
                    raw
                };
            }
            w.result(op::COMPOSITE_CONSTRUCT, _ty, _id, &fields);
            Ok(())
        }

        // A typed buffer store: `bufferStore.f32(handle, index, u, v0..v3, mask)`
        // (or `.i32`) writes element `index` of a typed buffer -- four dwords at
        // `index * stride`, the same element the typed load reads. The float
        // form's values are f32 and are bitcast to dwords; the int form's are
        // already dwords.
        "bufferStore.f32" | "bufferStore.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let index = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let stride = super::intrinsics::typed_buffer_stride(module, h)
                .ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let is_float = name == "bufferStore.f32";
            let stride_c = match stride {
                2 => res.two.ok_or(Unwritable::Intrinsic)?,
                4 => res.four.ok_or(Unwritable::Intrinsic)?,
                _ => return Err(Unwritable::Intrinsic),
            };
            let base = ids.take();
            w.result(op::I_MUL, res.i32, base, &[operand(index), stride_c]);
            // The four values follow the handle, index and undef: ops[3..7].
            for (k, &off) in res.dword_offsets.iter().enumerate() {
                let v = ops.get(3 + k).copied().ok_or(Unwritable::Intrinsic)?;
                let dword = if k == 0 {
                    base
                } else {
                    let d = ids.take();
                    w.result(op::I_ADD, res.i32, d, &[base, off]);
                    d
                };
                let chain = ids.take();
                w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
                let store = if is_float {
                    let d = ids.take();
                    w.result(op::BITCAST, res.i32, d, &[operand(v)]);
                    d
                } else {
                    operand(v)
                };
                w.inst(op::STORE, &[chain, store]);
            }
            Ok(())
        }

        // A raw buffer store: write the first data word at byte offset `at`.
        // The variable is a Block struct wrapping a runtime array of i32, so the
        // dword index is `at / 4` and the access chain is [var, 0, dword].
        "rawBufferStore.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let at = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let v = ops.get(3).copied().ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let shift = res.shift_two.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            // `at >> 2`, a fresh id per call.
            let dword = ids.take();
            w.result(op::SHIFT_RIGHT_ARITHMETIC, res.i32, dword, &[operand(at), shift]);
            let chain = ids.take();
            w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
            w.inst(op::STORE, &[chain, operand(v)]);
            Ok(())
        }

        // A raw buffer atomic: `atomicBinOp.i32(handle, code, byte, u, u, v)`
        // where `code` is DXIL's atomic op (add 0, and 1, or 2, xor 3, smin 4,
        // smax 5, umin 6, umax 7, exchange 8). The pointer is a `StorageBuffer`
        // i32 at the dword offset; the scope is Device (1) and the semantics
        // Relaxed (0), which is what a plain atomic means. The result is the
        // value *before* the operation, which is what DXIL returns.
        "atomicBinOp.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let code = super::intrinsics::const_int(module, ops.get(1).copied().ok_or(Unwritable::Intrinsic)?)
                .ok_or(Unwritable::Intrinsic)?;
            let at = ops.get(2).copied().ok_or(Unwritable::Intrinsic)?;
            let v = ops.get(5).copied().ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let shift = res.shift_two.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let scope = res.atomic_scope.ok_or(Unwritable::Intrinsic)?;
            let sem = res.atomic_relaxed.ok_or(Unwritable::Intrinsic)?;
            let dword = ids.take();
            w.result(op::SHIFT_RIGHT_ARITHMETIC, res.i32, dword, &[operand(at), shift]);
            let chain = ids.take();
            w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
            // Opcode 8 is exchange; everything else is a read-modify-write.
            let spirv = match code {
                0 => op::ATOMIC_I_ADD,
                1 => op::ATOMIC_AND,
                2 => op::ATOMIC_I_OR,
                3 => op::ATOMIC_XOR,
                4 => op::ATOMIC_S_MIN,
                5 => op::ATOMIC_S_MAX,
                6 => op::ATOMIC_U_MIN,
                7 => op::ATOMIC_U_MAX,
                8 => op::ATOMIC_EXCHANGE,
                _ => return Err(Unwritable::Intrinsic),
            };
            w.result(spirv, res.i32, _id, &[chain, scope, sem, operand(v)]);
            Ok(())
        }

        // A compare-exchange: `atomicCompareExchange.i32(handle, byte, u, u,
        // compare, value)`. `OpAtomicCompareExchange` takes two semantics — the
        // unequal and the equal case — both Relaxed here. The result is the
        // value before the exchange, as DXIL returns.
        "atomicCompareExchange.i32" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let at = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let compare = ops.get(4).copied().ok_or(Unwritable::Intrinsic)?;
            let value = ops.get(5).copied().ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let shift = res.shift_two.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let scope = res.atomic_scope.ok_or(Unwritable::Intrinsic)?;
            let sem = res.atomic_relaxed.ok_or(Unwritable::Intrinsic)?;
            let dword = ids.take();
            w.result(op::SHIFT_RIGHT_ARITHMETIC, res.i32, dword, &[operand(at), shift]);
            let chain = ids.take();
            w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
            w.result(
                op::ATOMIC_COMPARE_EXCHANGE,
                res.i32,
                _id,
                &[chain, scope, sem, sem, operand(value), operand(compare)],
            );
            Ok(())
        }

        // A 64-bit buffer atomic: `atomicBinOp.i64(handle, code, at, u, u, v)`
        // (or `atomicCompareExchange.i64(handle, at, u, u, compare, value)`).
        // `at` is a byte address. The storage buffer is a runtime array of i32, so
        // the access chain yields an i32 pointer at `at >> 2`; the atomic is on an
        // i64 at that byte, so the pointer is `OpBitcast` to a pointer to i64 (the
        // same memory, viewed as a 64-bit word -- what DXC emits for an
        // `R32G32` 64-bit atomic). The value and the result are 64-bit. Scope is
        // Device and the semantics Relaxed, as for i32.
        "atomicBinOp.i64" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let code = super::intrinsics::const_int(module, ops.get(1).copied().ok_or(Unwritable::Intrinsic)?)
                .ok_or(Unwritable::Intrinsic)?;
            let at = ops.get(2).copied().ok_or(Unwritable::Intrinsic)?;
            let v = ops.get(5).copied().ok_or(Unwritable::Intrinsic)?;
            let i64_ptr = res.storage_i64_ptr.ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let shift = res.shift_two.ok_or(Unwritable::Intrinsic)?;
            let i64_ty = res.i64_ty.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let scope = res.atomic_scope.ok_or(Unwritable::Intrinsic)?;
            let sem = res.atomic_relaxed.ok_or(Unwritable::Intrinsic)?;
            let dword = ids.take();
            w.result(op::SHIFT_RIGHT_ARITHMETIC, res.i32, dword, &[operand(at), shift]);
            let chain = ids.take();
            w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
            let wide = ids.take();
            w.result(op::BITCAST, i64_ptr, wide, &[chain]);
            let spirv = match code {
                0 => op::ATOMIC_I_ADD,
                1 => op::ATOMIC_AND,
                2 => op::ATOMIC_I_OR,
                3 => op::ATOMIC_XOR,
                4 => op::ATOMIC_S_MIN,
                5 => op::ATOMIC_S_MAX,
                6 => op::ATOMIC_U_MIN,
                7 => op::ATOMIC_U_MAX,
                8 => op::ATOMIC_EXCHANGE,
                _ => return Err(Unwritable::Intrinsic),
            };
            w.result(spirv, i64_ty, _id, &[wide, scope, sem, operand(v)]);
            Ok(())
        }
        "atomicCompareExchange.i64" => {
            let h = ops.first().copied().ok_or(Unwritable::Intrinsic)?;
            let at = ops.get(1).copied().ok_or(Unwritable::Intrinsic)?;
            let compare = ops.get(4).copied().ok_or(Unwritable::Intrinsic)?;
            let value = ops.get(5).copied().ok_or(Unwritable::Intrinsic)?;
            let i64_ptr = res.storage_i64_ptr.ok_or(Unwritable::Intrinsic)?;
            let ptr = res.storage_i32_ptr.ok_or(Unwritable::Intrinsic)?;
            let shift = res.shift_two.ok_or(Unwritable::Intrinsic)?;
            let i64_ty = res.i64_ty.ok_or(Unwritable::Intrinsic)?;
            let zero = res.zero.ok_or(Unwritable::Intrinsic)?;
            let scope = res.atomic_scope.ok_or(Unwritable::Intrinsic)?;
            let sem = res.atomic_relaxed.ok_or(Unwritable::Intrinsic)?;
            let dword = ids.take();
            w.result(op::SHIFT_RIGHT_ARITHMETIC, res.i32, dword, &[operand(at), shift]);
            let chain = ids.take();
            w.result(op::ACCESS_CHAIN, ptr, chain, &[operand(h), zero, dword]);
            let wide = ids.take();
            w.result(op::BITCAST, i64_ptr, wide, &[chain]);
            w.result(
                op::ATOMIC_COMPARE_EXCHANGE,
                i64_ty,
                _id,
                &[wide, scope, sem, sem, operand(value), operand(compare)],
            );
            Ok(())
        }

        // `attributeAtVertex(id, 0, col, k)`: vertex k's value of a
        // constant-declared input, for computed-barycentric interpolation.
        // SPIR-V has no per-vertex fetch in fragment (no interpolate
        // instructions exist in the grammar -- verified against the unified
        // spirv.core.grammar.json), so refuse by name rather than leaving
        // the catch-all `Unknown` class.
        "attributeAtVertex.f32" | "attributeAtVertex.i32" => Err(Unwritable::Unsupported(
            "attributeAtVertex (no per-vertex fetch in SPIR-V fragment)",
        )),

        _ => Err(Unwritable::Unknown(name.to_string())),
    }
}

/// One heap image dimension's array: the variable, its element pointer type,
/// and the image/sampled-image types an access chain into it yields.
#[derive(Clone, Copy)]
struct HeapImageDim {
    dim: u32,
    arrayed: bool,
    var: Id,
    elem_ptr: Id,
    image_ty: Id,
    sampled_ty: Id,
}

/// One heap storage-image dimension's array (set 2 binding `HEAP_UAV_IMAGES`):
/// the variable, its element pointer type, and the `sampled = 2` image type
/// an access chain into it yields.
#[derive(Clone, Copy)]
struct HeapStoreDim {
    dim: u32,
    arrayed: bool,
    var: Id,
    elem_ptr: Id,
    image_ty: Id,
}

/// The type ids and helper constants an intrinsic needs, gathered once by the
/// resource pass and threaded to every `emit_intrinsic` call.
#[derive(Default, Clone)]
struct Res {
    /// The `i32` type.
    i32: Id,
    /// `OpTypePointer StorageBuffer i32`.
    storage_i32_ptr: Option<Id>,
    /// The `i32` constant `2`, the shift amount for a byte→dword index.
    shift_two: Option<Id>,
    /// The `i32` constant `0`, the struct-member index an access chain starts
    /// with (an `OpAccessChain` index is an id, never a literal — writing `0`
    /// there is the "Id is 0" the validator rejects).
    zero: Option<Id>,
    /// The `i32` constant `1` (a `getDimensions` depth of a 2D image, among
    /// others).
    one: Option<Id>,
    /// The module's `OpTypeBool` id, the result type of a compare.
    bool_ty: Option<Id>,
    /// `OpTypePointer PushConstant i32`, the pointer a `cbufferLoadLegacy`
    /// access chain into the user-data block yields.
    push_i32_ptr: Option<Id>,
    /// `OpTypePointer Uniform i32`, the pointer a root-CBV load yields.
    cbv_i32_ptr: Option<Id>,
    /// Which constant-buffer variable each handle id names, so a
    /// `cbufferLoadLegacy` picks the right storage class (push constant vs.
    /// uniform).
    const_vars: Vec<(Id, super::intrinsics::Handle)>,
    /// The `i32` constant `4`, the dwords in a constant-buffer row.
    four: Option<Id>,
    /// The `i32` constant `2`, the element stride in dwords of a `R16G16B16A16`
    /// typed buffer.
    two: Option<Id>,
    /// The `i32` constants `0..=3`, the dword offsets within a row.
    dword_offsets: Vec<Id>,
    /// The module's `f32` type id, for the float components of a load result.
    f32_ty: Option<Id>,
    /// The module's `f64` type id (`OpTypeFloat 64`), for `makeDouble`/
    /// `splitDouble` and an f64 wave sum.
    f64_ty: Option<Id>,
    /// The `uvec2` type, the two 32-bit words an f64 bitcasts to and from.
    uvec2: Option<Id>,
    /// The module's `i64` type id (`OpTypeInt 64 0`), for a 64-bit atomic.
    i64_ty: Option<Id>,
    /// `OpTypePointer StorageBuffer i64`, the pointer a 64-bit atomic acts on.
    storage_i64_ptr: Option<Id>,
    /// The `i32` constant `1`, the `Device` memory scope of an atomic.
    atomic_scope: Option<Id>,
    /// The `i32` constant `0`, the `Relaxed` memory semantics of an atomic.
    atomic_relaxed: Option<Id>,
    /// The `i32` constant `2` (`Scope::Workgroup`), the execution and memory
    /// scope of a group barrier. Populated lazily in the type/constant section
    /// only if the module contains a `dx.op.barrier` call, so a shader without
    /// one does not pay for it.
    barrier_scope: Option<Id>,
    /// The `i32` constant `WorkgroupMemory | AcquireRelease` (0x10a), the
    /// memory semantics of a group barrier: LDS writes are made visible and
    /// ordered across the workgroup. Same lazy population as `barrier_scope`.
    barrier_semantics: Option<Id>,
    /// One per-`(Dim, arrayed)` heap image array (set 2 binding `HEAP_IMAGES`,
    /// bare `OpTypeImage` elements). Several arrays alias the one binding;
    /// a handle picks its array by its annotated kind.
    image_heaps: Vec<HeapImageDim>,
    /// One per-`(Dim, arrayed)` heap **storage** image array (set 2 binding
    /// `HEAP_UAV_IMAGES`, `sampled = 2` elements), declared only for the dims
    /// a heap `textureStore` targets.
    store_heaps: Vec<HeapStoreDim>,
    /// The buffer-heap variable (`OpVariable` of the `BufferBlock` runtime
    /// array at set 2 binding `HEAP_VIEWS`), when the shader reads a buffer
    /// through the descriptor heap.
    buffer_heap_var: Option<Id>,
    /// The `OpTypePointer StorageBuffer BufferBlock` type an access chain into
    /// the buffer heap yields.
    buffer_elem_ptr: Option<Id>,
    /// The sampler-heap variable (`OpVariable` of the `OpTypeSampler` runtime
    /// array), when the shader samples with a runtime sampler index.
    sampler_heap_var: Option<Id>,
    /// The `OpTypePointer UniformConstant OpTypeSampler` type an access chain
    /// into the sampler heap yields.
    sampler_elem_ptr: Option<Id>,
    /// The `OpTypeSampler` id, the result type of a load from the sampler heap.
    sampler_ty: Option<Id>,
    /// The shared immediate-sampler array variable (set 0 binding 0), when
    /// the shader uses an `s<n>` handle.
    static_sampler_var: Option<Id>,
    /// The `OpTypePointer UniformConstant OpTypeSampler` type an access
    /// chain into the immediate-sampler array yields.
    static_sampler_elem_ptr: Option<Id>,
    /// The i32 constant of each declared immediate-sampler index, by index:
    /// access-chain selectors made in the type section (a body cannot
    /// create a constant).
    static_sampler_consts: Vec<Id>,
    /// The `BuiltIn HelperInvocation` input variable (`isHelperLane.i1`,
    /// fragment only), when the shader reads it.
    helper_var: Option<Id>,
    /// The `SV_Barycentrics` (kind 28, rowless, fragment) `vec3<f32>` input
    /// variables by element index, when declared. A scalar `loadInput` of
    /// one loads the vec3 and extracts the channel (the built-ins are a
    /// single variable, not per-component scalars).
    vector_inputs: Vec<(u32, Id, Id)>,
    /// Signature element, Output vec4 variable and Output float pointer.
    position_output: Option<(u32, Id, Id)>,
    /// Whether this module's entry point is a fragment stage. Set from the
    /// write's stage, so fragment-only intrinsics (`calculateLOD.f32`) can
    /// refuse by name outside fragment instead of emitting INVALID.
    is_fragment: bool,
    /// The single heap `(Dim, arrayed)` when the shader samples one dimension
    /// (kept for the coordinate-width arms that read it; they resolve per
    /// handle via `image_heaps` when a shader samples several).
    image_dim: Option<(u32, bool)>,
    /// `OpTypeVector f32 4`, the result type of an image sample (the texel).
    f32_vec4: Option<Id>,
    /// `OpTypeVector f32 2`, the coordinate type of a 2D sample.
    f32_vec2: Option<Id>,
    /// `OpTypeVector f32 3`, the coordinate type of a 3D or cube sample.
    f32_vec3: Option<Id>,
    /// `OpTypeVector i32 2`, the coordinate type of a 2D texel fetch.
    i32_vec2: Option<Id>,
    /// `OpTypeVector i32 3`, the coordinate type of a 3D texel fetch.
    i32_vec3: Option<Id>,
    /// The `f32` constant `0`, the explicit LOD of a compute-stage sample.
    f32_zero: Option<Id>,
    /// The `f32` constant `1.0`, the upper bound of a DXIL `Saturate`
    /// (`unary.f32` opcode 7 -> GLSL.std.450 `FClamp`).
    f32_one: Option<Id>,
    /// The `u32` constant `Subgroup` (3), the `Scope` operand of every wave
    /// intrinsic.
    wave_scope: Option<Id>,
    /// The `BuiltIn SubgroupLocalInvocationId` input variable a
    /// `waveGetLaneIndex` loads (its lane's index within its subgroup).
    lane_var: Option<Id>,
    /// The `u32` type of the lane-id variable's load.
    lane_ty: Option<Id>,
    /// The `uvec3` type both compute thread-id built-ins are declared with.
    compute_id_ty: Option<Id>,
    /// The `BuiltIn WorkgroupId` input variable (`groupId.i32`).
    group_var: Option<Id>,
    /// The `BuiltIn LocalInvocationId` input variable (`threadIdInGroup.i32`,
    /// and the basis of `flattenedThreadIdInGroup.i32`).
    local_var: Option<Id>,
    /// The three direction constants (0 across x, 1 across y, 2 the diagonal) an
    /// `OpGroupNonUniformQuadSwap` takes as its direction operand.
    quad_swap_consts: Option<[Id; 3]>,
    /// The workgroup size (`OpExecutionMode LocalSize`), needed to flatten
    /// `LocalInvocationId` for `flattenedThreadIdInGroup.i32`.
    local_size: [u32; 3],
    /// The two constants `Sx` and `Sx*Sy` used to flatten the local id, declared
    /// in the type section because a constant cannot appear in a function body.
    flat_consts: Option<[Id; 2]>,
    /// The `OpExtInstImport` id of `GLSL.std.450`, when a float `unary` op needs
    /// an extended instruction.
    glsl: Option<Id>,
    /// The `OpTypeImage` of a typed texture UAV a `textureStore` writes.
    uav_image_ty: Option<Id>,
    /// The image variable id for a `textureStore`, keyed by the `RootUav` slot.
    uav_image_var: Vec<(u32, Id)>,
    /// `OpTypeVector u32 4`, the result type of `OpGroupNonUniformBallot`
    /// (`waveActiveBallot`). The ballot is a uvec4 of lane bits; the lowering
    /// reads it as the `dx.types.fouri32` struct, whose members are the module's
    /// own 32-bit integer type, so each lane extracts straight into a field.
    uvec4: Option<Id>,
    /// The resource kind of each descriptor-heap handle, keyed by its result
    /// id (see `intrinsics::heap_kinds`). `createHandleFromHeap` reads the image
    /// heap when the kind is a texture, the buffer heap otherwise.
    heap_kind_of: Vec<(Id, u32)>,
    /// The constants a `legacyF16ToF32` widening needs, declared in the type
    /// section (a constant cannot appear in a function body).
    f16_widen: Option<F16Widen>,
    /// Ids that must carry the `NonUniform` decoration but are created while
    /// the *body* is emitted, after the annotation section has been written.
    /// They are collected here and decorated by a second splice at the end.
    ///
    /// Claude's review was explicit that the decoration belongs on the index,
    /// the access chain, the loaded image, the loaded sampler **and** the
    /// `OpSampledImage` result: *"missing one is the classic works-on-my-GPU
    /// bug."* The chain is decorated up front (its id is pre-assigned); these
    /// four are not, hence the deferred list.
    deferred_non_uniform: std::cell::RefCell<Vec<Id>>,
    /// The `(row, col, var_id)` triples for each `loadInput` variable declared
    /// in the module. The `emit_intrinsic` arm for `loadInput` looks up the
    /// variable by `(row, col)` and emits `OpLoad`.
    /// `(element, rowindex, col, var)`: the signature key the `loadInput`
    /// emission arm looks a variable up by.
    input_vars: Vec<(u32, u32, u32, Id, Id)>,
    /// The `(row, col, var_id)` triples for each `storeOutput` variable.
    /// The `emit_intrinsic` arm for `storeOutput` emits `OpStore`.
    /// `(element, rowindex, col, var)`: see [`Res::input_vars`].
    output_vars: Vec<(u32, u32, u32, Id, Id)>,
}

/// The i32 constants and the two f32 constants a `legacyF16ToF32` needs.
///
/// The widening is done by bit manipulation so it needs neither the `Float16`
/// capability nor the `shaderFloat16` device feature. The layout of an f16
/// (sign 1, exponent 5 bias 15, mantissa 10) and an f32 (sign 1, exponent 8
/// bias 127, mantissa 23) are both fixed by IEEE-754.
#[derive(Default, Clone)]
struct F16Widen {
    /// `0xFFFF`: the mask that isolates the low half.
    mask16: Id,
    /// `0x8000`: the sign bit of the half.
    sign16: Id,
    /// `0x1F`: the five exponent bits of the half.
    exp_mask: Id,
    /// `0x3FF`: the ten mantissa bits of the half.
    mant_mask: Id,
    /// The shift `10`, half exponent → integer.
    shift_exp: Id,
    /// The shift `13`, half mantissa → f32 mantissa.
    shift_mant: Id,
    /// The shift `16`, half sign bit → f32 sign bit.
    shift_sign: Id,
    /// The bias adjustment `112` (`127 - 15`) added to a normal half's exponent.
    exp_bias: Id,
    /// The shift `23`, an f32 exponent → its bit position.
    shift_f32_exp: Id,
    /// `0x7F800000`: the f32 exponent field, all ones (inf/NaN).
    inf_bits: Id,
    /// The f32 constant `2^-24`, the weight of the half's mantissa in a
    /// subnormal (`mant * 2^-24`).
    two_pow_neg24: Id,
}

impl Res {
    /// The pointer type and storage class a constant-buffer load through the
    /// variable `id` yields, or `None` if `id` is not a constant-buffer variable.
    fn const_ptr_for(&self, id: Id) -> Option<(Id, u32)> {
        let (_, handle) = self.const_vars.iter().find(|(v, _)| *v == id)?;
        match handle {
            super::intrinsics::Handle::UserData => Some((self.push_i32_ptr?, SC_PUSH_CONSTANT)),
            super::intrinsics::Handle::RootCbv(_) => Some((self.cbv_i32_ptr?, SC_STORAGE_BUFFER)),
            _ => None,
        }
    }
}

/// The `GLSL.std.450` instruction for a DXIL `unary.f32` opcode, or `None` for
/// one the emitter does not produce.
///
/// The DXIL opcode meanings are the lowering's own (`lower.rs`: `v_sqrt_f32 =>
/// 24`, `v_fract_f32 => 22`, `v_floor_f32 => 27`, `v_rndne_f32 => 26`, …), and
/// the `GLSL.std.450` instruction numbers were all taken from the assembler.
/// DXIL `Neg` is not here: the lowering spells negation as `0.0 - f`, not a
/// unary op.
fn glsl_unary(dxil: i64) -> Option<u32> {
    // GLSL.std.450 instruction numbers, assembler-derived.
    //
    // `GLSL_ROUND` (1) is deliberately not mapped: D3D's `round` is
    // round-half-to-even, which is `GLSL_ROUND_EVEN` (2). Mapping `round` to
    // instruction 1 would look right and be wrong on every exact .5. The value
    // is kept so the distinction is visible rather than a missing case.
    #[allow(dead_code)]
    const GLSL_ROUND: u32 = 1;
    const GLSL_ROUND_EVEN: u32 = 2;
    const GLSL_TRUNC: u32 = 3;
    const GLSL_FABS: u32 = 4;
    const GLSL_FLOOR: u32 = 8;
    const GLSL_CEIL: u32 = 9;
    const GLSL_FRACT: u32 = 10;
    const GLSL_SIN: u32 = 13;
    const GLSL_COS: u32 = 14;
    const GLSL_EXP2: u32 = 29;
    const GLSL_LOG2: u32 = 30;
    const GLSL_SQRT: u32 = 31;
    const GLSL_INVERSE_SQRT: u32 = 32;
    Some(match dxil {
        6 => GLSL_FABS,
        12 => GLSL_COS,
        13 => GLSL_SIN,
        21 => GLSL_EXP2,
        22 => GLSL_FRACT,
        23 => GLSL_LOG2,
        24 => GLSL_SQRT,
        25 => GLSL_INVERSE_SQRT,
        26 => GLSL_ROUND_EVEN,
        27 => GLSL_FLOOR,
        28 => GLSL_CEIL,
        29 => GLSL_TRUNC,
        _ => return None,
    })
}

/// The SPIR-V opcode for a DXIL `binary` intrinsic, chosen by its DXIL opcode
/// and whether the intrinsic is the float or integer form.
///
/// The DXIL opcodes are from the spec's `BinaryOpCode` table. Only the ones the
/// emitter actually uses are mapped; an unmapped one is refused, never guessed.
fn binary_opcode(dxil: i64, float: bool) -> Option<u32> {
    Some(match (dxil, float) {
        (0, false) => op::I_ADD,
        (0, true) => op::F_ADD,
        (2, false) => op::I_SUB,
        (2, true) => op::F_SUB,
        (4, false) => op::I_MUL,
        (4, true) => op::F_MUL,
        (6, false) => op::U_DIV,
        (8, false) => op::S_DIV,
        (7, true) => op::F_DIV,
        (9, false) => op::U_MOD,
        (11, false) => op::S_REM,
        (12, _) => op::BITWISE_AND,
        (13, _) => op::BITWISE_OR,
        (14, _) => op::BITWISE_XOR,
        (15, _) => op::SHIFT_LEFT,
        (17, _) => op::SHIFT_RIGHT_LOGICAL,
        (16, _) => op::SHIFT_RIGHT_ARITHMETIC,
        _ => return None,
    })
}

/// The compare and sense for a DXIL min/max intrinsic, which SPIR-V has no core
/// opcode for. `Some((compare_opcode, is_min))`; the compare yields a bool that
/// selects between the two operands.
fn min_max(dxil: i64, float: bool) -> Option<(u32, bool)> {
    Some(match (dxil, float) {
        // DXIL FMax 35 / FMin 36 (`binary.f32`): ordered compare + select.
        (35, true) => (op::F_ORD_GREATER_THAN, false),
        (36, true) => (op::F_ORD_LESS_THAN, true),
        // DXIL IMax 37 / IMin 38, UMax 39 / UMin 40 (`binary.i32`). The
        // numbering is the one the lowering and the pair pass both use
        // (`lower.rs:3325`, `bitcode/pairs.rs:787`); 39's lowering use
        // (`lower.rs:8396`) names the result `most` and subtracts the
        // view shift from it -- an unsigned max.
        (37, false) => (op::S_GREATER_THAN, false),
        (38, false) => (op::S_LESS_THAN, true),
        (39, false) => (op::U_GREATER_THAN, false),
        (40, false) => (op::U_LESS_THAN, true),
        _ => return None,
    })
}

/// The `BuiltIn` a signature element is, if it is a system value (DS1 0610's
/// table). `None` means: a `Location`. Numbers assembler-derived
/// (`spirv.hpp`): Position 0, VertexIndex 42, InstanceIndex 43, FragCoord
/// 15, PrimitiveId 7, FrontFacing 17, FragDepth 22.
fn builtin_for(
    el: &crate::emit::container::SigElement,
    stage: Stage,
    input: bool,
) -> Option<u32> {
    Some(match (el.kind, stage, input) {
        // Vertex/Instance id: builtin only when the element has no row (the
        // lowering synthesises these with rows -- see `input()` -- so those
        // keep the row the pipeline binds; a rowless one is a real builtin).
        (1, _, true) if el.row.is_none() => 42,
        (2, _, true) if el.row.is_none() => 43,
        // DXIL assigns SV_Position a signature row. That row identifies
        // the element in the lowered program, not a Vulkan user location.
        // An ordinary vertex input remains a vertex attribute.
        (3, Stage::Vertex, false) => 0,
        (3, Stage::Fragment, true) => 15,
        // SV_PrimitiveID (PS in) and SV_IsFrontFace (PS in), rowless.
        (10, Stage::Fragment, true) if el.row.is_none() => 7,
        (13, Stage::Fragment, true) if el.row.is_none() => 17,
        // SV_Depth (PS out), rowless.
        (17, Stage::Fragment, false) if el.row.is_none() => 22,
        // SV_Barycentrics (PS in), rowless: one vec3 variable, loaded whole
        // and extracted per channel at the load site (see the input-variable
        // declaration). Perspective modes are DXIL interp 2/3/6, linear
        // modes 4/5/7 (lower.rs `interp_mode`); the corpus's 1,184 rowless
        // elements are all mode 2. Centroid/sample evaluation points have
        // no form on a built-in variable -- the KHR built-ins are always
        // evaluated at the pixel center -- so those modes refuse by name at
        // declaration rather than silently changing meaning.
        (28, Stage::Fragment, true) if el.row.is_none() && el.interp == 2 => {
            BUILTIN_BARY_COORD
        }
        (28, Stage::Fragment, true) if el.row.is_none() && el.interp == 4 => {
            BUILTIN_BARY_COORD_NO_PERSP
        }
        _ => return None,
    })
}

/// The interpolation decoration for a fragment *input* element, if any.
/// Integer and bool inputs are always `Flat` (SPIR-V requires it; the
/// lowering's `interp` is meaningless for them). Float inputs follow the
/// DXIL mode the lowering recorded: 0 (none recorded) and 2 (perspective
/// center) are SPIR-V's default, undecorated; 1 (constant) -> `Flat`;
/// 3/5 (centroid) -> `Centroid`; 4 (linear center) -> `NoPerspective`;
/// 6/7 (sample) -> `Sample` (needs the `SampleRateShading` capability,
/// declared by the caller when this returns `Some(SAMPLE)`). Any other code
/// is refused, not guessed.
fn interp_decoration(
    el: &crate::emit::container::SigElement,
    stage: Stage,
) -> Result<Option<u32>, Unwritable> {
    if stage != Stage::Fragment {
        return Ok(None);
    }
    if el.comp != 9 {
        return Ok(Some(dec::FLAT));
    }
    Ok(match el.interp {
        0 | 2 => None,
        1 => Some(dec::FLAT),
        3 | 5 => Some(dec::CENTROID),
        4 => Some(dec::NO_PERSPECTIVE),
        6 | 7 => Some(dec::SAMPLE),
        _ => {
            return Err(Unwritable::Unsupported(
                "a fragment input interpolation mode with no SPIR-V form",
            ))
        }
    })
}

fn bin_opcode(
    module: &crate::emit::bitcode::View<'_>,
    op: Bin,
    ty: Ty,
) -> Result<u32, Unwritable> {
    let float = matches!(
        module.types.get(ty.0 as usize),
        Some(TypeDef::Float) | Some(TypeDef::Double) | Some(TypeDef::Half)
    );
    // A bool-typed `And`/`Or`/`Xor` (lowering `Bin::Or` over compare results,
    // e.g. f32 min/max tie-breaking) is a logical op, not a bitwise one:
    // `OpBitwiseOr` requires an int result type and spirv-val rejects the
    // module ("Expected int scalar or vector type as Result Type").
    let boolean = matches!(module.types.get(ty.0 as usize), Some(TypeDef::Int(1)));
    Ok(match (op, float, boolean) {
        (Bin::Add, false, _) => op::I_ADD,
        (Bin::Add, true, _) => op::F_ADD,
        (Bin::Sub, false, _) => op::I_SUB,
        (Bin::Sub, true, _) => op::F_SUB,
        (Bin::Mul, false, _) => op::I_MUL,
        (Bin::Mul, true, _) => op::F_MUL,
        (Bin::UDiv, false, _) => op::U_DIV,
        (Bin::SDiv, false, _) => op::S_DIV,
        (Bin::UDiv | Bin::SDiv, true, _) => op::F_DIV,
        (Bin::URem, _, _) => op::U_MOD,
        (Bin::Shl, _, _) => op::SHIFT_LEFT,
        (Bin::LShr, _, _) => op::SHIFT_RIGHT_LOGICAL,
        (Bin::AShr, _, _) => op::SHIFT_RIGHT_ARITHMETIC,
        (Bin::And, _, true) => op::LOGICAL_AND,
        (Bin::Or, _, true) => op::LOGICAL_OR,
        (Bin::Xor, _, true) => op::LOGICAL_NOT_EQUAL,
        (Bin::And, _, false) => op::BITWISE_AND,
        (Bin::Or, _, false) => op::BITWISE_OR,
        (Bin::Xor, _, false) => op::BITWISE_XOR,
    })
}

/// The SPIR-V opcode for a cast, chosen from the source and destination types.
fn cast_opcode(
    module: &crate::emit::bitcode::View<'_>,
    c: Cast,
    to: Ty,
) -> Result<u32, Unwritable> {
    let _ = to;
    let _ = module;
    // A `ZExt`/`SExt`/`Trunc` of a **bool** (`Int(1)`) to an integer is not a
    // SPIR-V convert: `OpUConvert`/`OpSConvert` require an int input and
    // spirv-val rejects a bool operand ("Expected input to be int scalar or
    // vector"). The bool->int widening is a select between 1 and 0, emitted
    // in `emit_op`'s cast arm; here the opcode is only reached for genuine
    // int->int converts. `Trunc` of a bool is likewise a select (0), handled
    // there too.
    Ok(match c {
        Cast::Trunc => op::S_CONVERT,
        Cast::ZExt => op::U_CONVERT,
        Cast::SExt => op::S_CONVERT,
        Cast::FpToUi => op::CONVERT_F_TO_U,
        Cast::FpToSi => op::CONVERT_F_TO_S,
        Cast::UiToFp => op::CONVERT_U_TO_F,
        Cast::SiToFp => op::CONVERT_S_TO_F,
        Cast::FpTrunc | Cast::FpExt => op::F_CONVERT,
        Cast::Bitcast => op::BITCAST,
    })
}

/// The SPIR-V opcode for a compare predicate. LLVM's predicates and SPIR-V's
/// are not numbered alike, so this is a table.
fn cmp_opcode(p: u8) -> Option<u32> {
    use crate::emit::bitcode::pred;
    Some(match p {
        pred::OEQ => op::F_ORD_EQUAL,
        pred::UEQ => op::F_UNORD_EQUAL,
        pred::ONE => op::F_ORD_NOT_EQUAL,
        pred::UNE => op::F_UNORD_NOT_EQUAL,
        pred::OLT => op::F_ORD_LESS_THAN,
        pred::ULT => op::F_UNORD_LESS_THAN,
        pred::OGT => op::F_ORD_GREATER_THAN,
        pred::UGT => op::F_UNORD_GREATER_THAN,
        pred::OLE => op::F_ORD_LESS_THAN_EQUAL,
        pred::ULE => op::F_UNORD_LESS_THAN_EQUAL,
        pred::OGE => op::F_ORD_GREATER_THAN_EQUAL,
        pred::UGE => op::F_UNORD_GREATER_THAN_EQUAL,
        pred::EQ => op::I_EQUAL,
        pred::NE => op::I_NOT_EQUAL,
        pred::IUGT => op::U_GREATER_THAN,
        pred::IUGE => op::U_GREATER_THAN_EQUAL,
        pred::IULT => op::U_LESS_THAN,
        pred::IULE => op::U_LESS_THAN_EQUAL,
        pred::SGT => op::S_GREATER_THAN,
        pred::SGE => op::S_GREATER_THAN_EQUAL,
        pred::SLT => op::S_LESS_THAN,
        pred::SLE => op::S_LESS_THAN_EQUAL,
        _ => return None,
    })
}

/// The id a value is written as. Constants and types carry module ids;
/// instruction results carry their allocated id.
fn value_id(
    module: &crate::emit::bitcode::View<'_>,
    v: V,
    inst_ids: &[Id],
    const_ids: &[Id],
    global_ids: &[Id],
    type_ids: &[Id],
) -> Id {
    match v {
        V::Inst(i) => inst_ids[i as usize],
        V::Const(i) => const_ids[i as usize],
        // A global variable is a `V::Global(i)`: its `OpVariable` was declared
        // in the module-scope section, and its id is `global_ids[i]`. A function
        // reference is not emitted as a value yet: this writer has no call
        // target other than `dx.op` intrinsics, which are refused before here.
        V::Global(i) => global_ids[i as usize],
        V::Func(_) => {
            let _ = (module, type_ids);
            0
        }
    }
}

/// Whether an instruction is a handle-creation call whose result is not
/// emitted as a SPIR-V value. `createHandleFromBinding` and `annotateHandle`
/// return `Ok(())` in `emit_op` without writing a result instruction, because
/// the handle is resolved through the resource interface (descriptor
/// variables), not as an SSA value. If such an instruction has a non-void
/// type, allocating an id for it would produce an "ID has not been defined"
/// error in `spirv-val`, because the id is never emitted.
fn is_handle_call(
    module: &crate::emit::bitcode::View<'_>,
    inst: &crate::emit::bitcode::Inst,
) -> bool {
    if let crate::emit::bitcode::Op::Call(f, _) = &inst.op {
        let name = super::intrinsics::short_name(super::intrinsics::call_name(module, *f));
        // `createHandleFromBinding` and `annotateHandle` return `Ok(())` in
        // `emit_op` without emitting a result -- their handles are resolved
        // through the resource interface, not as SSA values.
        name == "createHandleFromBinding" || name == "annotateHandle"
    } else {
        false
    }
}

/// The width of an integer type in bits.
fn int_width(module: &crate::emit::bitcode::View<'_>, ty: Ty) -> u32 {
    match module.types.get(ty.0 as usize) {
        Some(TypeDef::Int(bits)) => *bits,
        _ => 32,
    }
}

/// An integer literal as SPIR-V words, little-endian, wide enough for `bits`.
///
/// For a sub-32-bit type the literal must fit the type's width: spirv-val
/// rejects `OpConstant` of an 8-bit int carrying `0xFFFFFFFF` ("high-order
/// bits ... must be 0", or sign-extended for a signed type). Mask to `bits`.
fn int_literal(v: i64, bits: u32) -> Vec<u32> {
    let u = v as u64;
    match bits {
        0..=32 => {
            let masked = if bits >= 32 {
                u
            } else if bits == 0 {
                0
            } else {
                u & ((1u64 << bits) - 1)
            };
            vec![masked as u32]
        }
        33..=64 => vec![u as u32, (u >> 32) as u32],
        _ => vec![u as u32],
    }
}

/// Writes an integer constant inline (for an array length) and returns its id.
/// A `u32` constant of the module's `i32` type, for an array length. The type is
/// passed in (never emitted here: a duplicate `OpTypeInt` is invalid, and a type
/// emitted in the body is invalid too).
fn const_u32(w: &mut Words, ids: &mut Ids, i32_ty: Id, v: u32) -> Id {
    let id = ids.take();
    w.result(op::CONSTANT, i32_ty, id, &[v]);
    id
}

/// The SPIR-V storage class for a DXIL address space.
///
/// Numbers from `spirv.hpp`: `Workgroup` is 4 and `Private` is 6. The old
/// mapping returned the *scope* numbers by coincidence (3 = Output, 1 =
/// Input), which put LDS globals in `Output` and space-0 globals in
/// `UniformConstant` — the latter INVALID for any non-opaque type.
fn storage_class(space: u32) -> u32 {
    // LLVM address spaces in DXIL: 0 generic, 3 local (LDS), 1 global.
    match space {
        3 => SC_WORKGROUP,
        _ => SC_PRIVATE,
    }
}

/// Whether `OpConstantNull` may return a pointer of this storage class.
///
/// The rule is upstream spirv-val's `ValidateLogicalPointerReturns`
/// (`validate_logical_pointers.cpp`): `OpConstantNull` is in the
/// capability-gated group, legal only for StorageBuffer with
/// `VariablePointersStorageBuffer` or Workgroup with `VariablePointers`.
/// Private is therefore **always** INVALID there — including the
/// 2,863 corpus Ps modules carrying Private nulls that "validated" at
/// run 6, because our spirv-tools 0.13.3 validator predates that file
/// (its `ValidateConstantNull` checks nullability only). The in-game
/// layer (api 1.4.370) rejected the same words (class 5). Classes
/// outside the legal set emit `OpUndef` instead (exempt from the rule);
/// see the emission site. `storage_class` produces only
/// Private/Workgroup today, so the illegal arm is the Private case.
fn pointer_null_class_legal(class: u32) -> bool {
    matches!(class, SC_WORKGROUP | SC_STORAGE_BUFFER)
}

/// The execution model for a stage.
fn entry_model(stage: Stage) -> u32 {
    match stage {
        Stage::Compute { .. } => MODEL_GL_COMPUTE,
        Stage::Vertex => MODEL_GL_VERTEX,
        Stage::Fragment => MODEL_GL_FRAGMENT,
    }
}

/// A string as NUL-terminated SPIR-V words.
fn string_words(s: &str) -> Vec<u32> {
    let mut words = Vec::new();
    let mut word = 0u32;
    let mut shift = 0;
    for &b in s.as_bytes() {
        word |= u32::from(b) << shift;
        shift += 8;
        if shift == 32 {
            words.push(word);
            word = 0;
            shift = 0;
        }
    }
    words.push(word);
    words
}

/// The words as bytes, little-endian.
fn to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// Kept so the module compiles when a piece is not yet wired; the writer above
// uses every one of these once the interface is attached.
#[allow(dead_code)]
const _UNUSED: (u32, u32) = (op::NOP, op::EXT_INST_IMPORT);
#[allow(dead_code)]
const _UNUSED2: (u32, u32) = (op::FUNCTION_PARAMETER, op::FUNCTION_CALL);
#[allow(dead_code)]
const _UNUSED3: (u32, u32) = (op::RETURN_VALUE, op::ATOMIC_I_INCREMENT);
#[allow(dead_code)]
const _UNUSED4: (u32, u32) = (op::CONSTANT_TRUE, op::CONSTANT_FALSE);
#[allow(dead_code)]
const _UNUSED5: u32 = op::TYPE_BOOL;

// Keep `Node` in scope: `flow.nodes[b]` is a `Node` and its fields are read
// above. Importing it documents the dependency.
#[allow(unused_imports)]
use Node as _Node;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::Module;
    use super::super::structure::structure;
    use crate::ir::{Block, Exit, Program};

    /// The module a `Program` is built from, for a body that is only control
    /// flow: no instructions, just blocks and exits. Enough to prove the
    /// structurer and the writer agree on the module's shape.
    fn empty_module() -> Module {
        let mut m = Module::default();
        m.void();
        let void = m.void();
        let main_ty = m.func_ty(void, Vec::new());
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        m.terminate(entry, Term::Ret);
        m
    }

    /// A one-block program: the entry returns.
    fn straight_program() -> Program {
        Program {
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
        }
    }

    /// A selection ladder at the IR level, with a phi at the join: two
    /// conditionals converging on block 3, whose phi picks a value per arm.
    ///
    /// ```text
    ///   0 --cond--> 1 --cond--> 2 --+
    ///   0 --!cond-> 2               |--> 3 (phi) --> end
    ///   1 --!cond-> 3               |
    /// ```
    ///
    /// Both headers' nearest common post-dominator is 3, so the structurer
    /// redirects the second header through a trampoline. The full pipeline
    /// (structure + write + spirv-val) must accept the module.
    fn ladder_program() -> (Program, Module) {
        use crate::emit::bitcode::{Bin, pred};
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, Vec::new());
        m.function("main", main_ty, None, true);
        let i32t = m.int(32);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();
        let c0 = m.i32(1);
        let c1 = m.i32(2);
        let zero = m.i32(0);
        // The join's phi: one argument per real predecessor (1 and 2). Block 0
        // reaches the join only through block 2, so it is not a predecessor.
        let phi = m.phi(b3, i32t);
        // Per-arm marker values so the phi's incoming values are distinct.
        let v_b = m.bin(b1, Bin::Add, c0, zero);
        let v_c = m.bin(b2, Bin::Add, c1, c0);
        m.set_phi(phi, vec![(v_b, b1), (v_c, b2)]);
        let cond0 = m.cmp(b0, pred::NE, c0, zero);
        let cond1 = m.cmp(b1, pred::NE, c1, zero);
        m.terminate(b0, Term::CondBr(cond0, b1, b2));
        m.terminate(b1, Term::CondBr(cond1, b2, b3));
        m.terminate(b2, Term::Br(b3));
        m.terminate(b3, Term::Ret);
        // Program blocks mirror the module's (indices 0..4 = b0..b3).
        let program = Program {
            wave64: false,
            vgprs: 2,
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
                    exit: Exit::Branch { taken: 2, not_taken: 3 },
                },
                Block {
                    offset: 8,
                    preds: vec![0, 1],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Jump(3),
                },
                Block {
                    offset: 12,
                    preds: vec![1, 2],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: Vec::new(),
        };
        (program, m)
    }

    /// A selection ladder must never produce INVALID SPIR-V: the structurer
    /// refuses the shape (shared arm not dominated by the inner header), and
    /// the writer honours the refusal instead of emitting a module
    /// spirv-val would reject.
    #[test]
    fn a_selection_ladder_refuses_instead_of_emitting_invalid_spirv() {
        let (program, module) = ladder_program();
        let flow = structure(&program);
        assert_eq!(
            flow.refused,
            Some(crate::emit::spirv::structure::Refusal::SharedMerge { merge: 3 }),
            "the ladder shape refuses cleanly"
        );
        let result = write(
            &module.view(),
            &flow,
            Stage::Compute { threads: [1, 1, 1] },
            &[],
            &[],
            0,
        );
        assert!(
            result.is_err(),
            "a refused flow must not emit SPIR-V (INVALID is a crash risk)"
        );
    }

    /// Nested selections whose arms reach the merges through lowering edge
    /// blocks (module-only: not in `block_map`) must still emit structured
    /// SPIR-V: an edge block belongs inside its source arm's region, right
    /// after the source block — not appended after the merge, which exits
    /// the selection unstructured (corpus byte 4354588, 10 INVALID
    /// "Selection must be structured"). The shape is the corpus one
    /// miniaturised: a chain of selections, each merge block itself the next
    /// header, each merge claimed by exactly one header (so the structurer
    /// accepts), with edge blocks on the 0->false and inner-arm edges.
    #[test]
    fn a_selection_through_an_edge_block_is_valid_spirv() {
        use crate::emit::bitcode::pred;
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, Vec::new());
        m.function("main", main_ty, None, true);
        let i32t = m.int(32);
        // Program: 0 -> [1, 4]; 1 -> [2, 3]; 2 -> 5; 3 -> 5; 4 -> 5;
        // 5 -> [6, 7]; 6 -> 8; 7 -> 8; 8 ret. Merges 5 (header 1) and 8
        // (header 5) each have one claimant. Module edge blocks:
        // e_false (0's false edge -> 4), e_inner (2 -> 5).
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();
        let b4 = m.new_block();
        let b5 = m.new_block();
        let b6 = m.new_block();
        let b7 = m.new_block();
        let b8 = m.new_block();
        let e_false = m.new_block();
        let e_inner = m.new_block();
        let c0 = m.i32(1);
        let c1 = m.i32(2);
        let zero = m.i32(0);
        let phi5 = m.phi(b5, i32t);
        let v_t = m.bin(b2, Bin::Add, c0, zero);
        let v_f = m.bin(b3, Bin::Add, c1, zero);
        let v_4 = m.bin(b4, Bin::Add, c0, c1);
        // Module preds of merge b5: e_inner (inner arm), b3 (inner false),
        // b4 (outer false). Phi values by immediate pred. (There is no phi
        // in the module-only edge blocks themselves.)
        m.set_phi(phi5, vec![(v_t, e_inner), (v_f, b3), (v_4, b4)]);
        let phi8 = m.phi(b8, i32t);
        let v6 = m.bin(b6, Bin::Add, c0, zero);
        let v7 = m.bin(b7, Bin::Add, c1, zero);
        m.set_phi(phi8, vec![(v6, b6), (v7, b7)]);
        let cond0 = m.cmp(b0, pred::NE, c0, zero);
        let cond1 = m.cmp(b1, pred::NE, c1, zero);
        let cond5 = m.cmp(b5, pred::NE, c0, zero);
        m.terminate(b0, Term::CondBr(cond0, b1, e_false));
        m.terminate(e_false, Term::Br(b4));
        m.terminate(b1, Term::CondBr(cond1, b2, b3));
        m.terminate(b2, Term::Br(e_inner));
        m.terminate(e_inner, Term::Br(b5));
        m.terminate(b3, Term::Br(b5));
        m.terminate(b4, Term::Br(b5));
        m.terminate(b5, Term::CondBr(cond5, b6, b7));
        m.terminate(b6, Term::Br(b8));
        m.terminate(b7, Term::Br(b8));
        m.terminate(b8, Term::Ret);
        // Edge blocks are module-only: `block_map` covers program 0..9 only.
        m.block_map = vec![b0, b1, b2, b3, b4, b5, b6, b7, b8];
        let br = |offset: usize, preds: Vec<usize>, exit: Exit| Block {
            offset,
            preds,
            phis: Vec::new(),
            insts: Vec::new(),
            exit,
        };
        let program = Program {
            wave64: false,
            vgprs: 2,
            blocks: vec![
                br(0, vec![], Exit::Branch { taken: 1, not_taken: 4 }),
                br(4, vec![0], Exit::Branch { taken: 2, not_taken: 3 }),
                br(8, vec![1], Exit::Jump(5)),
                br(12, vec![1], Exit::Jump(5)),
                // Block 4 is the outer false arm. It gets no merge of its
                // own (its only successor is the shared merge 5), so it is
                // the "plain" program block the splice may hoist.
                br(16, vec![0], Exit::Jump(5)),
                br(20, vec![2, 3, 4], Exit::Branch { taken: 6, not_taken: 7 }),
                br(24, vec![5], Exit::Jump(8)),
                br(28, vec![5], Exit::Jump(8)),
                br(32, vec![6, 7], Exit::End),
            ],
            inputs: Vec::new(),
        };
        let flow = structure(&program);
        assert!(flow.refused.is_none(), "the selections structure: {:?}", flow.refused);
        let bytes = write(
            &m.view(),
            &flow,
            Stage::Compute { threads: [1, 1, 1] },
            &[],
            &[],
            0,
        )
        .expect("the edge-block selection writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the edge-block selection is valid"),
            Err(e) => {
                std::fs::write(
                    r"C:\Users\nanda\AppData\Local\Temp\opencode\fixture-edge.spirv",
                    &bytes,
                )
                .ok();
                panic!("spirv-val rejected the edge-block selection: {e}")
            }
        }
    }

    /// A loop header whose continue block never reaches the header in module
    /// space (the lowering rewrote the latch away) must refuse cleanly, not
    /// emit a loop header with zero back-edges (corpus: 6 INVALID "Loop
    /// header ... targeted by 0 back-edge blocks").
    #[test]
    fn a_loop_whose_continue_never_reaches_its_header_refuses() {
        use crate::emit::bitcode::pred;
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, Vec::new());
        m.function("main", main_ty, None, true);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();
        let c0 = m.i32(1);
        let zero = m.i32(0);
        let cond = m.cmp(b1, pred::NE, c0, zero);
        m.terminate(b0, Term::Br(b1));
        m.terminate(b1, Term::CondBr(cond, b2, b3));
        // The program latch (b2) branches back to the header, but the module
        // block exits the loop instead: no back-edge reaches b1.
        m.terminate(b2, Term::Br(b3));
        m.terminate(b3, Term::Ret);
        m.block_map = vec![b0, b1, b2, b3];
        let program = Program {
            wave64: false,
            vgprs: 2,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 4,
                    preds: vec![0, 2],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Branch { taken: 2, not_taken: 3 },
                },
                Block {
                    offset: 8,
                    preds: vec![1],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 12,
                    preds: vec![1],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: Vec::new(),
        };
        let flow = structure(&program);
        assert!(flow.refused.is_none(), "the program loop structures: {:?}", flow.refused);
        let result = write(
            &m.view(),
            &flow,
            Stage::Compute { threads: [1, 1, 1] },
            &[],
            &[],
            0,
        );
        assert!(
            result.is_err(),
            "a loop with no module back-edge must refuse cleanly, not emit INVALID"
        );
    }

    /// A conditional branch whose two arms both end the function (corpus:
    /// 413 Ps INVALID "Selection must be structured" on
    /// `OpBranchConditional`, e.g. byte 83606308 — a 3-block module: header
    /// -> two Ret arms, no `OpSelectionMerge`). The structurer records no
    /// merge for such a branch (the arms meet only at the virtual exit),
    /// but SPIR-V still requires one. The writer structures it: the header
    /// names a synthetic return-merge join, both arm `Ret`s branch to it,
    /// and the join returns — proven valid for Vulkan 1.3 here. (This
    /// shape was a named refusal before commit <this change>; the refusal
    /// text remains the fallback for headers the precompute cannot prove
    /// both-arms-exit.)
    #[test]
    fn a_branch_whose_arms_both_exit_the_function_validates() {
        use crate::emit::bitcode::pred;
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, Vec::new());
        m.function("main", main_ty, None, true);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let c0 = m.i32(1);
        let zero = m.i32(0);
        let cond = m.cmp(b0, pred::NE, c0, zero);
        m.terminate(b0, Term::CondBr(cond, b1, b2));
        m.terminate(b1, Term::Ret);
        m.terminate(b2, Term::Ret);
        m.block_map = vec![b0, b1, b2];
        let program = Program {
            wave64: false,
            vgprs: 2,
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
                    exit: Exit::End,
                },
                Block {
                    offset: 8,
                    preds: vec![0],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: Vec::new(),
        };
        let flow = structure(&program);
        assert!(flow.refused.is_none(), "the branch structures: {:?}", flow.refused);
        let bytes = write(
            &m.view(),
            &flow,
            Stage::Compute { threads: [1, 1, 1] },
            &[],
            &[],
            0,
        )
        .expect("both-arms-exit now structures via a return-merge join");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // OpSelectionMerge (opcode 247) naming the synthetic join.
        assert!(
            words.windows(3).any(|w| (w[0] & 0xffff) == 247),
            "OpSelectionMerge before the conditional"
        );
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the both-arms-exit module is valid"),
            Err(e) => panic!("spirv-val rejected the both-arms-exit module: {e}"),
        }
    }

    /// A branch condition whose producing instruction stands in no module
    /// block (corpus: 8 Cs INVALID "Id is 0", e.g. byte 16257604, where
    /// `OpBranchConditional` carried condition operand 0 in 28 blocks).
    /// The allocation passes only id instructions listed in a block's
    /// `phis`/`body`, so an orphaned instruction gets no id; resolving the
    /// condition through `value_id` then writes operand 0. The writer must
    /// refuse named, never emit the zero operand.
    #[test]
    fn a_branch_condition_with_no_spirv_id_refuses() {
        use crate::emit::bitcode::pred;
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, Vec::new());
        m.function("main", main_ty, None, true);
        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();
        let c0 = m.i32(1);
        let zero = m.i32(0);
        // The condition's defining instruction exists in `insts` but stands
        // in no block's `body`/`phis` (the view below drops it). The
        // allocation passes only id listed instructions, so it gets no id
        // and the branch would emit condition operand 0.
        let cond = m.cmp(b0, pred::NE, c0, zero);
        m.terminate(b0, Term::CondBr(cond, b1, b2));
        m.terminate(b1, Term::Br(b3));
        m.terminate(b2, Term::Br(b3));
        m.terminate(b3, Term::Ret);
        m.block_map = vec![b0, b1, b2, b3];
        let blocks: Vec<crate::emit::bitcode::Block> = m
            .view()
            .blocks
            .iter()
            .map(|b| {
                let mut b = b.clone();
                if let V::Inst(ci) = cond {
                    b.body.retain(|&i| i != ci);
                }
                b
            })
            .collect();
        let view = crate::emit::bitcode::View {
            types: m.view().types,
            consts: m.view().consts,
            funcs: m.view().funcs,
            insts: m.view().insts,
            blocks: &blocks,
            globals: m.view().globals,
            block_map: &m.block_map,
        };
        let program = Program {
            wave64: false,
            vgprs: 2,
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
                    exit: Exit::Jump(3),
                },
                Block {
                    offset: 8,
                    preds: vec![0],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Jump(3),
                },
                Block {
                    offset: 12,
                    preds: vec![1, 2],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: Vec::new(),
        };
        let flow = structure(&program);
        assert!(flow.refused.is_none(), "the branch structures: {:?}", flow.refused);
        assert_eq!(
            write(
                &view,
                &flow,
                Stage::Compute { threads: [1, 1, 1] },
                &[],
                &[],
                0,
            ),
            Err(Unwritable::Unsupported("a value operand with no SPIR-V id"))
        );
    }

    /// A pointer-typed constant (`OpConstantNull`) in a storage class
    /// `OpConstantNull` of a pointer in a class the logical-pointer-returns
    /// rule rejects (Private — the corpus's 2,863 Ps modules, class 5
    /// in-game) must emit `OpUndef` of the same type instead: exempt from
    /// the rule, valid under both validators, and the correct rendering of
    /// a DXIL `undef` pointer constant. Workgroup/StorageBuffer keep
    /// `OpConstantNull`. Our spirv-tools 0.13.3 validator lacks the rule
    /// entirely, so the opcode scan below is what pins the fix — the
    /// validate call alone would pass either way.
    #[test]
    fn a_pointer_constant_in_a_private_class_refuses() {
        // The predicate encodes the upstream legal set (StorageBuffer +
        // VariablePointersStorageBuffer, Workgroup + VariablePointers).
        // Private is NOT legal: that was the class-5 bug — `spirv-tools`
        // 0.13.3 accepted Private nulls, the validation layer (1.4.370)
        // rejected them.
        assert!(!pointer_null_class_legal(SC_PRIVATE));
        assert!(pointer_null_class_legal(SC_WORKGROUP));
        assert!(pointer_null_class_legal(SC_STORAGE_BUFFER));
        assert!(!pointer_null_class_legal(SC_UNIFORM_CONSTANT));
        assert!(!pointer_null_class_legal(SC_UNIFORM));
        assert!(!pointer_null_class_legal(SC_PUSH_CONSTANT));
        assert!(!pointer_null_class_legal(SC_INPUT));
        assert!(!pointer_null_class_legal(SC_OUTPUT));
        fn module_with_ptr_const(space: u32) -> Module {
            let mut m = Module::default();
            let void = m.void();
            let main_ty = m.func_ty(void, Vec::new());
            m.function("main", main_ty, None, true);
            let b0 = m.new_block();
            let i32_ty = m.int(32);
            let pty = m.ptr_in(i32_ty, space);
            // A pointer-typed undef constant, as a DXIL `undef` of pointer
            // type (or a function-declaration null) would leave in `consts`.
            // Unreferenced on purpose: the writer emits all constants.
            let _ = m.undef(pty);
            m.terminate(b0, Term::Ret);
            m.block_map = vec![b0];
            m
        }
        fn program() -> Program {
            Program {
                wave64: false,
                vgprs: 0,
                blocks: vec![Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                }],
                inputs: Vec::new(),
            }
        }
        fn validate(words: &[u32], what: &str) {
            let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
            use spirv_tools::val::Validator;
            if let Err(e) = validator.validate(words, None) {
                panic!("spirv-val rejected the {what} pointer-null module: {e}");
            }
        }
        // Private class (space 0): the corpus shape — must emit OpUndef,
        // never OpConstantNull, and validate under both validators.
        let m = module_with_ptr_const(0);
        let flow = structure(&program());
        assert!(flow.refused.is_none(), "the block structures: {:?}", flow.refused);
        let bytes = write(
            &m.view(),
            &flow,
            Stage::Compute { threads: [1, 1, 1] },
            &[],
            &[],
            0,
        )
        .expect("a private pointer null writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        validate(&words, "private");
        // Opcode scan: no OpConstantNull (46) anywhere; at least one OpUndef
        // (1) of a pointer type. 0.13.3's validator cannot see the bug this
        // fixed, so the words themselves are the assertion.
        let mut saw_undef = false;
        let mut i = 5usize;
        while i < words.len() {
            let w0 = words[i];
            let op = w0 & 0xffff;
            let count = (w0 >> 16) as usize;
            assert_ne!(op, 46, "no OpConstantNull in a Private pointer module");
            if op == 1 {
                saw_undef = true;
            }
            i += count.max(1);
        }
        assert!(saw_undef, "the Private pointer constant emits OpUndef");
        // Workgroup class (space 3, LDS): legal — emits and validates.
        let m = module_with_ptr_const(3);
        let flow = structure(&program());
        let bytes = write(
            &m.view(),
            &flow,
            Stage::Compute { threads: [1, 1, 1] },
            &[],
            &[],
            0,
        )
        .expect("a workgroup pointer null writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        validate(&words, "workgroup");
    }

    /// The header is a valid SPIR-V header: magic, a 1.x version, a bound past
    /// every id used.
    #[test]
    fn the_header_is_valid() {
        let module = empty_module();
        let program = straight_program();
        let flow = structure(&program);
        let bytes = write(
            &module.view(),
            &flow,
            Stage::Compute {
                threads: [64, 1, 1],
            },
            &[],
            &[],
            0,
        )
        .expect("a straight-line program writes");

        assert_eq!(bytes.len() % 4, 0, "SPIR-V is whole words");
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(word(0), MAGIC, "the magic word");
        let version = word(1);
        assert_eq!(version >> 16, 1, "SPIR-V 1.x");
        assert_eq!((version >> 8) & 0xFF, 5, "SPIR-V 1.5");
        assert!(word(3) > 0, "the bound is past every id");
        assert_eq!(word(4), 0, "the reserved word");
        println!(
            "header: magic={:#010x} version={:#010x} bound={} words={}",
            word(0),
            version,
            word(3),
            bytes.len() / 4
        );
        // Decode every instruction, for eyeballing the module.
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            let opcode = words[at] & 0xFFFF;
            let ops: Vec<u32> = words[at + 1..(at + len).min(words.len())].to_vec();
            println!("  {at:>3}: op {opcode:>3} len {len:>2} ops {ops:?}");
            if len == 0 {
                break;
            }
            at += len;
        }
    }

    /// Every instruction's word count matches the words it actually occupies:
    /// walking the module from the first instruction to the last must land
    /// exactly on the end. This is the one check that catches an instruction
    /// whose operand count is wrong, which is the most common encoding bug and
    /// which the driver would otherwise report as a mystery.
    #[test]
    fn instruction_word_counts_are_consistent() {
        let module = empty_module();
        let program = straight_program();
        let flow = structure(&program);
        let bytes = write(
            &module.view(),
            &flow,
            Stage::Compute {
                threads: [1, 1, 1],
            },
            &[],
            &[],
            0,
        )
        .expect("writes");

        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut at = 5; // past the header
        let mut count = 0;
        while at < words.len() {
            let w = words[at];
            let len = (w >> 16) as usize;
            let opcode = w & 0xFFFF;
            assert!(len >= 1, "instruction at word {at} has length {len}");
            assert!(
                at + len <= words.len(),
                "instruction {opcode:#x} at word {at} runs past the end (len {len}, {} left)",
                words.len() - at
            );
            at += len;
            count += 1;
        }
        assert_eq!(at, words.len(), "the walk ends exactly at the module's end");
        assert!(count > 0, "the module has instructions");
        println!("word counts: {count} instructions, {} words, walk ended cleanly", words.len());
    }

    /// The UAV-writing module walks cleanly: its instructions' word counts sum
    /// exactly to the module length, and the bound is past every id it uses.
    /// The validity check proper is `the_uav_module_is_valid_spirv`; this is the
    /// cheaper structural walk that names a truncated instruction before the
    /// validator does.
    #[test]
    fn the_uav_module_walks_cleanly() {
        let bytes = super::super::uav_write_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let bound = words[3];
        let mut at = 5;
        let mut count = 0;
        while at < words.len() {
            let w = words[at];
            let len = (w >> 16) as usize;
            assert!(len >= 1, "instruction at word {at} has length {len}");
            assert!(
                at + len <= words.len(),
                "instruction at word {at} runs past the end"
            );
            at += len;
            count += 1;
        }
        assert_eq!(at, words.len(), "the walk ends exactly at the module's end");
        assert!(bound > 4, "the bound is past the header ids");
        assert!(count > 10, "the module has a real body ({count} instructions)");
    }

    /// The UAV-writing module passes the real SPIR-V validator. This is the
    /// check the driver's compiler makes; a violation is named here instead of
    /// crashing the driver, which is what it did before this test existed.
    #[test]
    fn the_uav_module_is_valid_spirv() {
        let bytes = super::super::uav_write_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the UAV module is valid"),
            Err(e) => panic!("spirv-val rejected the UAV module: {e}"),
        }
    }

    /// The compare-exchange module (conditional swap on a UAV) is valid SPIR-V.
    #[test]
    fn the_compare_exchange_module_is_valid_spirv() {
        let bytes = super::super::atomic_compare_exchange_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the compare-exchange module is valid"),
            Err(e) => panic!("spirv-val rejected the compare-exchange module: {e}"),
        }
    }

    /// The atomic module (atomic add to a UAV) is valid SPIR-V.
    #[test]
    fn the_atomic_module_is_valid_spirv() {
        let bytes = super::super::atomic_add_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the atomic module is valid"),
            Err(e) => panic!("spirv-val rejected the atomic module: {e}"),
        }
    }

    /// The LDS-atomic module is valid SPIR-V: an `OpAtomicIAdd` at
    /// `Scope::Workgroup` with `Relaxed` semantics on a `Workgroup`-class
    /// pointer. No capability is declared: `AtomicStorage` is not allowed by
    /// any Vulkan environment, and spirv-tools does not require it here.
    #[test]
    fn the_lds_atomic_module_is_valid_spirv() {
        let bytes = super::super::lds_atomic_add_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the LDS-atomic module is valid"),
            Err(e) => panic!("spirv-val rejected the LDS-atomic module: {e}"),
        }
    }

    /// The sample module (2D texture → UAV) is valid SPIR-V: the image heap is
    /// a bare `SAMPLED_IMAGE` array (set 2 binding `HEAP_IMAGES`) combined
    /// with the sampler heap's sampler via `OpSampledImage`, sampled at
    /// `OpImageSampleExplicitLod` Lod 0.
    #[test]
    fn the_sample_module_is_valid_spirv() {
        let bytes = super::super::sample_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the sample module is valid"),
            Err(e) => panic!("spirv-val rejected the sample module: {e}"),
        }
    }

    /// The dynamic-sampler fixture: a sample whose sampler index (heap slot 1)
    /// differs from its image index (heap slot 0).
    /// This is the regression trap Claude asked for. An emitter that ignores the
    /// sampler operand produces a valid module here too -- it just samples with
    /// the wrong sampler -- so validity alone proves nothing. What this asserts
    /// is the *shape*: the image is loaded through one access chain, the
    /// sampler through a **different** one, and the two are combined by
    /// `OpSampledImage`. If `sh` were ignored, the sampler chain would be the
    /// image's (or absent) and this test fails.
    #[test]
    fn the_two_heap_sample_uses_the_samplers_own_index() {
        let bytes = super::super::sample_two_heaps_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => {}
            Err(e) => panic!("spirv-val rejected the two-heap sample module: {e}"),
        }

        // Walk the body, collecting (result id, base id, index id) for every
        // access chain, plus whether an OpSampledImage combined two loaded
        // values.
        let mut chains: Vec<(u32, u32, u32)> = Vec::new();
        let mut sampled_image = 0usize;
        let mut i = 5usize;
        while i < words.len() {
            let w = words[i];
            let opcode = w & 0xFFFF;
            let wc = (w >> 16) as usize;
            if wc == 0 {
                break;
            }
            if opcode == super::op::ACCESS_CHAIN && wc >= 5 {
                // [op, result type, result, base, index...]
                chains.push((words[i + 2], words[i + 3], words[i + 4]));
            }
            if opcode == super::op::SAMPLED_IMAGE {
                sampled_image += 1;
            }
            i += wc;
        }
        assert_eq!(
            sampled_image, 1,
            "the sample must combine image and sampler with one OpSampledImage"
        );
        // Two heap chains: the image at slot 0 and the sampler at slot 1. Their
        // **index operands** must differ. Collecting (base variable, index) lets
        // the assertion name the two chains rather than trusting a set size,
        // which a third chain elsewhere in the module could satisfy by accident.
        assert!(
            chains.len() >= 2,
            "expected at least the image and sampler heap chains, got {}",
            chains.len()
        );
        // The sampler chain is the one whose base differs from the image
        // chain's base: the image heap and the sampler heap are two distinct
        // `OpVariable`s. Its index must be the sampler's own (slot 1), not the
        // image's (slot 0). If the writer ignored `sh`, this chain would carry
        // the image's index or not exist at all, and the test fails.
        let first_base = chains[0].1;
        let sampler_chain = chains
            .iter()
            .find(|c| c.1 != first_base)
            .expect("a second heap chain on a different base (the sampler heap)");
        assert_ne!(
            sampler_chain.2, chains[0].2,
            "the sampler chain must use its own index, not the image chain's"
        );
    }

    /// An unimplemented intrinsic is refused **by name**.
    ///
    /// This is the diagnostic that makes an empty SPIR-V blob actionable. Before
    /// it, every failure -- an unknown intrinsic, a missing module constant, a
    /// stage with no writer -- collapsed into the same empty `Vec`, and the host
    /// could not tell a shader with nothing to do from one that was never
    /// translated. The `Unknown` variant carries the `dx.op` name so the log
    /// line says what to implement.
    #[test]
    fn an_unimplemented_intrinsic_is_refused_by_name() {
        use super::Unwritable;
        // A name the writer certainly has no arm for.
        let refused = super::super::unknown_intrinsic_compute("definitelyNotAnIntrinsic.f32");
        match refused {
            Err(Unwritable::Unknown(name)) => assert_eq!(
                name, "definitelyNotAnIntrinsic.f32",
                "the refusal must name the intrinsic the shader actually called"
            ),
            Err(other) => panic!("expected Unwritable::Unknown, got {other:?}"),
            Ok(_) => panic!("the writer accepted an intrinsic it has no arm for"),
        }
    }

    /// A shader that emits a group barrier now translates **and validates**.
    ///
    /// Before the `"barrier"` arm this was the single biggest hole in the
    /// Vulkan sink: `dx.op.barrier` is emitted for every LDS meeting and every
    /// wave-split point, so every barrier-bearing compute shader was refused by
    /// name (`Unwritable::Unknown("barrier")`) and produced no SPIR-V at all.
    /// This test builds exactly that call (via the same module shape the
    /// `unknown_intrinsic` test uses, with `"barrier"` as the name) and requires
    /// two things: the module is no longer refused, and the bytes pass
    /// `spirv-val` for Vulkan 1.3 -- an `OpControlBarrier` at the wrong place
    /// (outside a function, or with a non-constant scope) is invalid, so
    /// validation is what proves the arm emits a barrier and not merely
    /// "something".
    #[test]
    fn a_group_barrier_translates_and_validates() {
        let bytes = super::super::barrier_compute();
        let bytes = bytes.expect("a barrier must no longer be refused by name");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        validator
            .validate(&words, None)
            .expect("the barrier module must be valid SPIR-V");
    }

    /// A sample through an **immediate sampler** (`s<n>` space0) is valid
    /// SPIR-V: set 0 binding 0 immutable `OpTypeSampler` array of the host's
    /// declared count, loaded through a constant access chain and combined
    /// with the heap image via `OpSampledImage` (carousel pixels
    /// `3bfe730f…`/`f9bf13c6…`, DS1 MSG-1835).
    #[test]
    fn a_sample_through_an_immediate_sampler_is_valid_spirv() {
        let bytes = super::super::sample_static_sampler_compute([1, 1, 1], 1, 2)
            .expect("a static-sampler sample within the declared count writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the static-sampler module is valid"),
            Err(e) => panic!("spirv-val rejected the static-sampler module: {e}"),
        }
    }

    /// An immediate sampler index past the host's declared count refuses by
    /// name: emitting an array smaller than the index would be INVALID
    /// SPIR-V, and a larger one would disagree with the pipeline layout.
    #[test]
    fn a_static_sampler_past_the_declared_count_refuses() {
        let err = super::super::sample_static_sampler_compute([1, 1, 1], 3, 2)
            .expect_err("s3 with a declared count of 2 must refuse");
        let text = format!("{err:?}");
        assert!(
            text.contains("immediate sampler"),
            "refusal names its cause, got: {text}"
        );
    }

    /// `isHelperLane.i1` in a fragment shader is valid SPIR-V: a load of the
    /// `BuiltIn HelperInvocation` (23) input variable (carousel pixel
    /// `a1f23b17…`, DS1 MSG-1835).
    #[test]
    fn the_helper_lane_module_is_valid_spirv() {
        let bytes = super::super::helper_lane_fragment()
            .expect("a fragment isHelperLane module writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the helper-lane module is valid"),
            Err(e) => panic!("spirv-val rejected the helper-lane module: {e}"),
        }
    }

    /// `calculateLOD.f32` in a fragment shader is valid SPIR-V:
    /// `OpImageQueryLod` (105) returning both the clamped layer and the
    /// implicit level, the arm extracting the requested component.
    /// Corpus: 33 Ps modules refused `Unknown("calculateLOD.f32")`.
    #[test]
    fn the_calculate_lod_module_is_valid_spirv() {
        for &clamped in &[true, false] {
            let bytes = super::super::calculate_lod_fragment(clamped)
                .expect("a fragment calculateLOD module writes");
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            // The query instruction (105) and both components' extracts appear.
            assert!(
                words.iter().any(|w| w & 0xffff == 105),
                "OpImageQueryLod (105) emitted, either flag"
            );
            let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
            use spirv_tools::val::Validator;
            match validator.validate(&words, None) {
                Ok(()) => println!("spirv-val: the calculateLOD module is valid"),
                Err(e) => panic!("spirv-val rejected the calculateLOD module: {e}"),
            }
        }
    }

    /// A rowless `SV_Barycentrics` element declares as one `vec3<f32>`
    /// `BaryCoordKHR` (5286) input under `FragmentBarycentricKHR` (5284),
    /// and per-channel loads extract from it. Corpus: 1,184 Ps refused
    /// `an input element with no row` on this shape.
    #[test]
    fn the_barycentric_module_is_valid_spirv() {
        let bytes = super::super::barycentric_fragment()
            .expect("a barycentric fragment module writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // BaryCoordKHR (5286) as a decoration operand, FragmentBarycentric
        // (5284) as a capability, and the composite extracts (81).
        assert!(words.iter().any(|&w| w == 5286), "BaryCoordKHR decoration");
        assert!(words.iter().any(|&w| w == 5284), "FragmentBarycentricKHR capability");
        assert!(
            words.iter().any(|w| w & 0xffff == 81),
            "OpCompositeExtract emitted"
        );
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the barycentric module is valid"),
            Err(e) => panic!("spirv-val rejected the barycentric module: {e}"),
        }
    }

    /// The NaN-test compare predicates (`ONE`/`ORD`/`UNO`) are valid
    /// SPIR-V: `OpFOrdNotEqual` (182) for ONE, `OpIsNan` (156) legs with
    /// logical ops for ORD (neither NaN) and UNO (either NaN). Corpus:
    /// 264 modules refused `Unsupported("compare predicate")`.
    #[test]
    /// A phi missing an incoming entry for a real predecessor refuses by
    /// name at the writer's integrity gate instead of emitting INVALID
    /// SPIR-V (corpus: 44 Ps modules, `OpPhi` 2 pairs into 3-pred blocks).
    #[test]
    fn a_phi_missing_a_predecessor_refuses_by_name() {
        let err = super::super::phi_missing_pred_compute()
            .expect_err("a phi missing a predecessor must not write");
        let text = format!("{err:?}");
        assert!(
            text.contains("a phi missing an incoming entry"),
            "refusal names its cause, got: {text}"
        );
    }

    /// A folded selection writes valid SPIR-V with no stale
    /// `OpSelectionMerge` before the unconditional branch (corpus exemplars:
    /// Ps byte 70000232, Cs byte 1229944).
    #[test]
    fn a_folded_selection_is_valid_spirv() {
        let bytes = super::super::folded_selection_compute()
            .expect("a folded selection writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(
            !words.iter().any(|w| w & 0xffff == 245),
            "no OpSelectionMerge (245) for a folded header"
        );
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the folded selection module is valid"),
            Err(e) => panic!("spirv-val rejected the folded selection module: {e}"),
        }
    }

    fn the_nan_compare_predicates_are_valid_spirv() {
        use crate::emit::bitcode::pred;
        for &(p, op) in &[(pred::ONE, 182u32), (pred::ORD, 156), (pred::UNO, 156)] {
            let bytes = super::super::compare_predicate_compute(p)
                .expect("a NaN-test compare module writes");
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert!(
                words.iter().any(|w| w & 0xffff == op),
                "predicate {p} emits opcode {op}"
            );
            let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
            use spirv_tools::val::Validator;
            match validator.validate(&words, None) {
                Ok(()) => println!("spirv-val: predicate {p} module is valid"),
                Err(e) => panic!("spirv-val rejected predicate {p} module: {e}"),
            }
        }
    }

    /// `calculateLOD` outside a fragment shader refuses by name:
    /// `OpImageQueryLod` is fragment-only, so emitting it in compute would
    /// be INVALID SPIR-V, which the corpus bar forbids.
    #[test]
    fn calculate_lod_outside_fragment_refuses() {
        let err = super::super::calculate_lod_compute()
            .expect_err("a compute calculateLOD module must refuse");
        let text = format!("{err:?}");
        assert!(
            text.contains("calculateLOD outside a fragment shader"),
            "refusal names its cause, got: {text}"
        );
    }

    /// The `sampleLevel` module is valid SPIR-V: `OpImageSampleExplicitLod`
    /// with a `Lod` operand.
    #[test]
    fn the_sample_level_module_is_valid_spirv() {
        let bytes = super::super::sample_level_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the sampleLevel module is valid"),
            Err(e) => panic!("spirv-val rejected the sampleLevel module: {e}"),
        }
    }

    /// The `sampleGrad` module is valid SPIR-V: `OpImageSampleExplicitLod`
    /// with a `Grad` operand.
    #[test]
    fn the_sample_grad_module_is_valid_spirv() {
        let bytes = super::super::sample_grad_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the sampleGrad module is valid"),
            Err(e) => panic!("spirv-val rejected the sampleGrad module: {e}"),
        }
    }

    /// The padded-layout `sampleGrad` module is valid SPIR-V: the gradients
    /// are read after the lowering's 4 coordinate slots and 3 offset words,
    /// not from the i32 offset slots. Corpus class: 59 INVALID
    /// "Expected Constituents to be scalars or vectors of the same type".
    #[test]
    fn the_padded_sample_grad_module_is_valid_spirv() {
        let bytes = super::super::sample_grad_padded_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the padded sampleGrad module is valid"),
            Err(e) => panic!("spirv-val rejected the padded sampleGrad module: {e}"),
        }
    }

    /// The padded-layout gather module is valid SPIR-V: the component is the
    /// i32 after the coordinate slots and offset words, not the f32 pad.
    #[test]
    fn the_padded_gather_module_is_valid_spirv() {
        let bytes = super::super::gather_padded_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the padded gather module is valid"),
            Err(e) => panic!("spirv-val rejected the padded gather module: {e}"),
        }
    }

    /// A space-0 module global is declared `Private` (6) and the module is
    /// valid SPIR-V. Corpus class: 1 INVALID, a struct-typed variable in
    /// `UniformConstant` (VUID-StandaloneSpirv-UniformConstant-04655).
    #[test]
    fn a_space_zero_global_is_private_and_valid() {
        let bytes = super::super::space_zero_global_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // OpVariable = 59; its storage class is the third operand. No
        // variable in this module may be UniformConstant (0) or Input (1):
        // the only module global is the space-0 one, which is Private (6).
        let mut i = 5;
        let mut classes = Vec::new();
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if wc == 0 {
                break;
            }
            if words[i] & 0xffff == 59 {
                classes.push(words[i + 3]);
            }
            i += wc;
        }
        assert!(
            classes.contains(&6),
            "the space-0 global must be Private (6); OpVariable classes: {classes:?}"
        );
        assert!(
            !classes.contains(&0),
            "no variable may be UniformConstant (0); classes: {classes:?}"
        );
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the space-zero-global module is valid"),
            Err(e) => panic!("spirv-val rejected the space-zero-global module: {e}"),
        }
    }

    /// An array-element GEP (`[0, index]` over a pointer to an array) is
    /// valid SPIR-V: the LLVM pointer-step 0 is dropped, leaving `[index]`.
    /// Corpus class: 10 INVALID "OpAccessChain reached non-composite type".
    #[test]
    fn an_array_element_gep_module_is_valid_spirv() {
        let bytes = super::super::workgroup_array_element_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the array-element module is valid"),
            Err(e) => panic!("spirv-val rejected the array-element module: {e}"),
        }
    }

    /// The gather module is valid SPIR-V: `OpImageGather` with a `Lod` operand.
    #[test]
    fn the_gather_module_is_valid_spirv() {
        let bytes = super::super::gather_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the gather module is valid"),
            Err(e) => panic!("spirv-val rejected the gather module: {e}"),
        }
    }

    /// The `textureLoad` module is valid SPIR-V: `OpImage` + `OpImageFetch`.
    #[test]
    fn the_texture_load_module_is_valid_spirv() {
        let bytes = super::super::texture_load_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the textureLoad module is valid"),
            Err(e) => panic!("spirv-val rejected the textureLoad module: {e}"),
        }
    }

    /// The `sampleCmp` module is valid SPIR-V: `OpImageSampleDrefExplicitLod`
    /// with a depth heap image.
    #[test]
    fn the_sample_cmp_module_is_valid_spirv() {
        let bytes = super::super::sample_cmp_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the sampleCmp module is valid"),
            Err(e) => panic!("spirv-val rejected the sampleCmp module: {e}"),
        }
    }

    /// The 3D-sample module is valid SPIR-V: a `Dim 3D` heap image and a
    /// 3-component coordinate.
    #[test]
    fn the_sample3d_module_is_valid_spirv() {
        let bytes = super::super::sample3d_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the sample3d module is valid"),
            Err(e) => panic!("spirv-val rejected the sample3d module: {e}"),
        }
    }

    /// The 3D texel-fetch module is valid SPIR-V: `OpImageFetch` with an
    /// integer vec3 coordinate.
    #[test]
    fn the_texture_load3d_module_is_valid_spirv() {
        let bytes = super::super::texture_load3d_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the texture_load3d module is valid"),
            Err(e) => panic!("spirv-val rejected the texture_load3d module: {e}"),
        }
    }

    /// The wave-vote module is valid SPIR-V: `OpGroupNonUniformAny` at
    /// `Subgroup` scope with the `GroupNonUniformVote` capability.
    #[test]
    fn the_wave_vote_module_is_valid_spirv() {
        let bytes = super::super::wave_vote_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-vote module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-vote module: {e}"),
        }
    }

    /// The wave-broadcast module is valid SPIR-V:
    /// `OpGroupNonUniformBroadcastFirst` with `GroupNonUniformBallot`.
    #[test]
    fn the_wave_read_first_module_is_valid_spirv() {
        let bytes = super::super::wave_read_first_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-read-first module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-read-first module: {e}"),
        }
    }

    /// The runtime-lane broadcast module is valid SPIR-V:
    /// `OpGroupNonUniformBroadcast` with a `SubgroupLocalInvocationId`-derived
    /// lane operand, legal from SPIR-V 1.5 on (the module header's version).
    #[test]
    fn the_wave_read_lane_at_module_is_valid_spirv() {
        let bytes = super::super::wave_read_lane_at_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-read-lane-at module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-read-lane-at module: {e}"),
        }
    }

    /// The wave-sum module is valid SPIR-V: `OpGroupNonUniformIAdd` with the
    /// `Reduce` group operation and `GroupNonUniformArithmetic`.
    #[test]
    fn the_wave_active_add_module_is_valid_spirv() {
        let bytes = super::super::wave_active_add_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-active-add module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-active-add module: {e}"),
        }
    }

    /// The wave-bitwise module is valid SPIR-V: `OpGroupNonUniformBitwiseAnd`.
    #[test]
    fn the_wave_active_bit_module_is_valid_spirv() {
        let bytes = super::super::wave_active_bit_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-active-bit module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-active-bit module: {e}"),
        }
    }

    /// The wave-prefix module is valid SPIR-V: `OpGroupNonUniformIAdd` with the
    /// `ExclusiveScan` group operation.
    #[test]
    fn the_wave_prefix_module_is_valid_spirv() {
        let bytes = super::super::wave_prefix_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-prefix module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-prefix module: {e}"),
        }
    }

    /// The wave-ballot module is valid SPIR-V: `OpGroupNonUniformBallot` (a
    /// `uvec4`) whose four unsigned masks are bitcast to i32 and rebuilt as the
    /// `dx.types.fouri32` struct.
    #[test]
    fn the_wave_ballot_module_is_valid_spirv() {
        let bytes = super::super::wave_active_ballot_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-ballot module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-ballot module: {e}"),
        }
    }

    /// The quad-read module is valid SPIR-V: `OpGroupNonUniformQuadBroadcast`
    /// with the `GroupNonUniformQuad` capability and a `Subgroup` scope.
    #[test]
    fn the_quad_read_module_is_valid_spirv() {
        let bytes = super::super::quad_read_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the quad-read module is valid"),
            Err(e) => panic!("spirv-val rejected the quad-read module: {e}"),
        }
    }

    /// The lane-index module is valid SPIR-V: a load of a `BuiltIn
    /// SubgroupLocalInvocationId` input variable, listed in the entry point.
    #[test]
    fn the_wave_lane_index_module_is_valid_spirv() {
        let bytes = super::super::wave_lane_index_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the wave-lane-index module is valid"),
            Err(e) => panic!("spirv-val rejected the wave-lane-index module: {e}"),
        }
    }

    /// The texture-store module is valid SPIR-V: a `STORAGE_IMAGE`
    /// (`OpTypeImage sampled=2`) written with `OpImageWrite`.
    #[test]
    fn the_texture_store_module_is_valid_spirv() {
        let bytes = super::super::texture_store_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the texture-store module is valid"),
            Err(e) => panic!("spirv-val rejected the texture-store module: {e}"),
        }
    }

    /// The fma module is valid SPIR-V: `tertiary.f32` lowered to `OpFMul` +
    /// `OpFAdd`.
    #[test]
    fn the_tertiary_fma_module_is_valid_spirv() {
        let bytes = super::super::tertiary_fma_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the tertiary-fma module is valid"),
            Err(e) => panic!("spirv-val rejected the tertiary-fma module: {e}"),
        }
    }

    /// The thread-id module is valid SPIR-V: `BuiltIn WorkgroupId` /
    /// `LocalInvocationId` (`uvec3`) input variables, and the flattened form as
    /// arithmetic on the loaded local id.
    #[test]
    fn the_thread_id_module_is_valid_spirv() {
        let bytes = super::super::thread_ids_to_uav_compute([8, 4, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the thread-id module is valid"),
            Err(e) => panic!("spirv-val rejected the thread-id module: {e}"),
        }
    }

    /// DXIL `Saturate` is valid SPIR-V: `unary.f32` opcode 7 lowers to
    /// `GLSL.std.450 FClamp` with predeclared f32 0.0/1.0 bounds.
    #[test]
    fn the_saturate_module_is_valid_spirv() {
        let bytes = super::super::saturate_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the saturate module is valid"),
            Err(e) => panic!("spirv-val rejected the saturate module: {e}"),
        }
    }

    /// The unary module is valid SPIR-V: `GLSL.std.450` `OpExtInst` for
    /// abs/floor/sqrt and `OpSNegate` for the integer negate.
    #[test]
    fn the_unary_glsl_module_is_valid_spirv() {
        let bytes = super::super::unary_glsl_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the unary-glsl module is valid"),
            Err(e) => panic!("spirv-val rejected the unary-glsl module: {e}"),
        }
    }

    /// The bit module is valid SPIR-V: `unaryBits.i32` population count ->
    /// `OpBitCount`, first-bit-low -> `GLSL.std.450` `FindILsb`.
    #[test]
    fn the_unary_bits_module_is_valid_spirv() {
        let bytes = super::super::unary_bits_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the unary-bits module is valid"),
            Err(e) => panic!("spirv-val rejected the unary-bits module: {e}"),
        }
    }

    /// The quad-swap module is valid SPIR-V: `quadOp.i32` ->
    /// `OpGroupNonUniformQuadSwap` at `Subgroup` scope with a direction constant.
    #[test]
    fn the_quad_swap_module_is_valid_spirv() {
        let bytes = super::super::quad_swap_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the quad-swap module is valid"),
            Err(e) => panic!("spirv-val rejected the quad-swap module: {e}"),
        }
    }

    /// The typed-buffer module is valid SPIR-V: `bufferLoad.f32`/`bufferStore.f32`
    /// scale the element index by the format stride and move four dwords.
    #[test]
    fn the_typed_buffer_module_is_valid_spirv() {
        let bytes = super::super::typed_buffer_copy_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the typed-buffer module is valid"),
            Err(e) => panic!("spirv-val rejected the typed-buffer module: {e}"),
        }
    }

    /// The f64 module is valid SPIR-V: `makeDouble`/`splitDouble` bitcast through
    /// a `uvec2` and `waveActiveOp.f64` lowers to `OpGroupNonUniformFAdd`.
    #[test]
    fn the_f64_module_is_valid_spirv() {
        let bytes = super::super::f64_wave_sum_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the f64 module is valid"),
            Err(e) => panic!("spirv-val rejected the f64 module: {e}"),
        }
    }

    /// The i64-atomic module is valid SPIR-V: `Int64Atomics`, an i64 storage
    /// pointer, and the i64 result of `atomicBinOp.i64`.
    #[test]
    fn the_i64_atomic_module_is_valid_spirv() {
        let bytes = super::super::i64_atomic_add_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the i64-atomic module is valid"),
            Err(e) => panic!("spirv-val rejected the i64-atomic module: {e}"),
        }
    }

    /// `translate_module` runs on a **multi-block** module + program (a real
    /// branch, join and structurer pass) and yields valid SPIR-V — the shape the
    /// single-block fixtures never reached.
    #[test]
    fn a_diamond_control_flow_module_translates_and_validates() {
        let bytes = super::super::diamond_control_flow_compute([1, 1, 1]);
        assert!(!bytes.is_empty(), "translate_module returned no SPIR-V");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the diamond control-flow module is valid"),
            Err(e) => panic!("spirv-val rejected the diamond control-flow module: {e}"),
        }
    }

    /// `legacyF16ToF32` is widened by bit manipulation (no `Float16`
    /// capability, no `shaderFloat16` feature) and the result is valid SPIR-V.
    ///
    /// The widening is exact; the host proves the *value* (`0x3C00` f16 `1.0`
    /// → `0x3F800000` f32 `1.0`) by reading `u0[0]` back. Here it is proved
    /// *valid*: a format the NVIDIA driver must not crash on.
    #[test]
    fn the_f16_widening_module_is_valid_spirv() {
        let bytes = super::super::f16_to_f32_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the f16-widening module is valid"),
            Err(e) => panic!("spirv-val rejected the f16-widening module: {e}"),
        }
    }

    /// The f16 widening's *arithmetic* is exact, checked against known values by
    /// replaying the same bit sequence in Rust. Validity alone would not catch a
    /// wrong bit layout; this does.
    #[test]
    fn the_f16_widening_arithmetic_matches_ieee() {
        // The exact sequence the `legacyF16ToF32` arm emits, in u32/i32 terms.
        fn widen(h: u32) -> u32 {
            let h = h & 0xFFFF;
            let sign = h & 0x8000;
            let exp = (h >> 10) & 0x1F;
            let mant = h & 0x3FF;
            let sign_hi = sign << 16;
            if exp == 0 {
                // zero/subnormal: (f32)mant * 2^-24, sign applied to the bits.
                let v = (mant as f32) * (2.0f32).powi(-24);
                sign_hi | v.to_bits()
            } else if exp == 0x1F {
                sign_hi | 0x7F80_0000 | (mant << 13)
            } else {
                sign_hi | ((exp + 112) << 23) | (mant << 13)
            }
        }
        // 1.0, 2.0, -1.0, 0.5, +0, -0, inf, and a normal with a mantissa.
        let cases = [
            (0x3C00u32, 1.0f32),
            (0x4000, 2.0),
            (0xBC00, -1.0),
            (0x3800, 0.5),
            (0x0000, 0.0),
            (0x8000, -0.0),
            (0x3555, 0.333_251_95), // a value with a nonzero mantissa
        ];
        for (h, want) in cases {
            let got = f32::from_bits(widen(h));
            assert_eq!(got, want, "f16 {h:#06x} widened to {got}, wanted {want}");
        }
        assert_eq!(widen(0x7C00), 0x7F80_0000, "f16 +inf -> f32 +inf");
        assert_eq!(widen(0xFC00), 0xFF80_0000, "f16 -inf -> f32 -inf");
    }

    /// The float<->int cast opcodes are the assembler's, not recalled: a module
    /// that actually casts (`UiToFp`, `FpToUi`, `Bitcast`, `UConvert`) is valid
    /// SPIR-V.
    ///
    /// This test exists because the cast table had been wrong: `ConvertFToU` is
    /// 109 (the writer had 110), and the whole float<->int family was shifted.
    /// `spirv-val` on a casting module is what catches it; the comparison tests
    /// could not.
    #[test]
    fn the_cast_module_is_valid_spirv() {
        let bytes = super::super::casts_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the cast module is valid"),
            Err(e) => panic!("spirv-val rejected the cast module: {e}"),
        }
    }

    /// `getDimensions.f32` on a sampled 2D texture lowers to
    /// `OpImageQuerySizeLod` + `OpImageQueryLevels` and the rebuilt four-i32
    /// struct is valid SPIR-V.
    #[test]
    fn the_get_dimensions_module_is_valid_spirv() {
        let bytes = super::super::get_dimensions_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the getDimensions module is valid"),
            Err(e) => panic!("spirv-val rejected the getDimensions module: {e}"),
        }
    }

    /// A `textureStore` through a descriptor-heap handle lowers to an
    /// `OpImageWrite` on the storage-image heap (set 2 binding 3) and the
    /// module validates. Before the storage heap existed this refused with
    /// `Intrinsic` (no root texture UAV declared an image type).
    #[test]
    fn the_heap_texture_store_module_is_valid_spirv() {
        let bytes = super::super::heap_texture_store_compute()
            .expect("a heap textureStore compute shader always writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the heap textureStore module is valid"),
            Err(e) => panic!("spirv-val rejected the heap textureStore module: {e}"),
        }
    }

    /// DXIL `binary.i32` 39 (UMax) lowers to an unsigned compare + select
    /// and the module validates. Before the mapping it refused `Intrinsic`,
    /// taking every shifted-raw-view measurement (`lower.rs:8396`) with it.
    #[test]
    fn the_umax_module_is_valid_spirv() {
        let bytes = super::super::umax_compute()
            .expect("a UMax compute shader always writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the UMax module is valid"),
            Err(e) => panic!("spirv-val rejected the UMax module: {e}"),
        }
    }

    /// The root-CBV module (CBV → UAV copy) is valid SPIR-V.
    #[test]
    fn the_root_cbv_module_is_valid_spirv() {
        let bytes = super::super::root_cbv_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the root-CBV module is valid"),
            Err(e) => panic!("spirv-val rejected the root-CBV module: {e}"),
        }
    }

    /// The root-SRV module (SRV → UAV copy) is valid SPIR-V.
    #[test]
    fn the_root_srv_module_is_valid_spirv() {
        let bytes = super::super::root_srv_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the root-SRV module is valid"),
            Err(e) => panic!("spirv-val rejected the root-SRV module: {e}"),
        }
    }

    /// The user-data module (push constant → UAV) is valid SPIR-V.
    #[test]
    fn the_user_data_module_is_valid_spirv() {
        let bytes = super::super::user_data_to_uav_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the user-data module is valid"),
            Err(e) => panic!("spirv-val rejected the user-data module: {e}"),
        }
    }

    /// The declare-only module (a buffer, no body) is valid too.
    #[test]
    fn the_uav_declare_module_is_valid_spirv() {
        let bytes = super::super::uav_declare_compute([1, 1, 1]);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the UAV-declare module is valid"),
            Err(e) => panic!("spirv-val rejected the UAV-declare module: {e}"),
        }
    }

    /// A refused program is refused here too, not written as an invalid module.
    #[test]
    fn a_refused_program_is_not_written() {
        let module = empty_module();
        // An indirect exit cannot be structured.
        let program = Program {
            wave64: false,
            vgprs: 4,
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::Indirect,
            }],
            inputs: Vec::new(),
        };
        let flow = structure(&program);
        let result = write(
            &module.view(),
            &flow,
            Stage::Compute {
                threads: [1, 1, 1],
            },
            &[],
            &[],
            0,
        );
        assert!(
            matches!(result, Err(Unwritable::Unstructured(Refusal::Indirect { .. }))),
            "a computed jump is refused: {result:?}"
        );
        println!("refusal: {result:?}");
    }

    // ---- loadInput/storeOutput signature contract --------------------------
    //
    // `args = [opcode, element, rowindex, col, value]` (the lowering's
    // `load_any_input` / store arm): the first operand is the **element
    // index** into the signature, the second the row index *within* a
    // multi-row element. `Location` is `SigElement.row + rowindex`; a
    // system-value element is a `BuiltIn`, not a location. One variable per
    // row (multi-row elements split), typed by the element's width.

    /// A signature element for the tests below.
    fn sig(
        kind: u8,
        comp: u8,
        row: Option<u32>,
        col: u8,
        cols: u8,
    ) -> crate::emit::container::SigElement {
        crate::emit::container::SigElement {
            name: String::new(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row,
            col,
            cols,
            usage: 0,
            half: false,
        }
    }

    /// Builds a one-block VS/PS module whose body is the given
    /// `loadInput`/`storeOutput` calls, shaped exactly as the lowering emits
    /// them (`Shader::op` prepends the opcode).
    fn io_module(
        stage_is_fragment: bool,
        ins: &[crate::emit::container::SigElement],
        outs: &[crate::emit::container::SigElement],
        body: &dyn Fn(
            &mut crate::emit::shader::Shader,
            usize,
        ) -> Result<(), String>,
    ) -> Result<Vec<u8>, String> {
        let mut s = crate::emit::shader::Shader::new(stage_is_fragment);
        s.inputs = ins.to_vec();
        s.outputs = outs.to_vec();
        let entry = s.entry;
        body(&mut s, entry).map_err(|e| e)?;
        let b = s.entry;
        s.m.terminate(b, crate::emit::bitcode::Term::Ret);
        let program = straight_program();
        let flow = structure(&program);
        let module = s.m;
        let stage = if stage_is_fragment {
            Stage::Fragment
        } else {
            Stage::Vertex
        };
        write(&module.view(), &flow, stage, ins, outs, 0).map_err(|e| format!("{e:?}"))
    }

    /// A `loadInput.f32` as the lowering emits it: opcode prepended by
    /// `Shader::op`, so module args are `[opcode, id, rowidx, col, undef]`.
    fn load_in(
        s: &mut crate::emit::shader::Shader,
        b: usize,
        id: u32,
        rowidx: u32,
        col: u8,
    ) -> crate::emit::bitcode::V {
        use crate::emit::bitcode::Attr;
        let args = [
            s.m.i32(id),
            s.m.i32(rowidx),
            s.m.i8(col),
            s.m.undef(s.t.i32),
        ];
        s.op(b, "loadInput.i32", Attr::ReadNone, s.t.i32, 4, &args)
    }

    /// A pixel shader writing SV_Depth gets the `DepthReplacing` execution
    /// mode (12): Vulkan requires it whenever `BuiltIn FragDepth` is stored
    /// to (VUID-FragDepth-FragDepth-04216; corpus: 583 INVALID once the
    /// literal-bits error stopped masking it).
    #[test]
    fn a_depth_writing_fragment_shader_declares_depth_replacing() {
        // SV_Depth: kind 17, rowless -> BuiltIn FragDepth (22).
        let outs = vec![sig(17, 9, None, 0, 1)];
        let bytes = io_module(true, &[], &outs, &|s, b| {
            let v = s.m.f32(0.5f32.to_bits());
            store_out(s, b, 0, 0, 0, v);
            Ok(())
        })
        .expect("the depth module writes");
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // OpExecutionMode (16) with mode 12 (DepthReplacing).
        let mut i = 5;
        let mut saw = false;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            if wc == 0 {
                break;
            }
            if words[i] & 0xffff == 16 && wc >= 3 && words[i + 2] == 12 {
                saw = true;
            }
            i += wc;
        }
        assert!(saw, "a FragDepth store requires DepthReplacing (12)");
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        use spirv_tools::val::Validator;
        match validator.validate(&words, None) {
            Ok(()) => println!("spirv-val: the depth module is valid"),
            Err(e) => panic!("spirv-val rejected the depth module: {e}"),
        }
    }

    /// A `storeOutput.f32` as the lowering emits it.
    fn store_out(
        s: &mut crate::emit::shader::Shader,
        b: usize,
        id: u32,
        rowidx: u32,
        col: u8,
        value: crate::emit::bitcode::V,
    ) {
        use crate::emit::bitcode::Attr;
        let args = [s.m.i32(id), s.m.i32(rowidx), s.m.i8(col), value];
        s.op(b, "storeOutput.i32", Attr::NoUnwind, s.t.void, 5, &args);
    }

    /// Every `OpDecorate` (71) in the module, as `(target, decoration, operand)`.
    fn decorations(bytes: &[u8]) -> Vec<(u32, u32, u32)> {
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut out = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let w = words[at];
            let op = w & 0xFFFF;
            let wc = (w >> 16) as usize;
            if wc == 0 || at + wc > words.len() {
                break;
            }
            if op == 71 && wc >= 4 {
                out.push((words[at + 1], words[at + 2], words[at + 3]));
            }
            at += wc;
        }
        out
    }

    /// Every `OpVariable` (59) in the module, as (result id, storage class).
    fn io_variables(bytes: &[u8]) -> Vec<(u32, u32)> {
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut out = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let w = words[at];
            let op = w & 0xFFFF;
            let wc = (w >> 16) as usize;
            if wc == 0 || at + wc > words.len() {
                break;
            }
            if op == 59 && wc >= 4 {
                out.push((words[at + 2], words[at + 3]));
            }
            at += wc;
        }
        out
    }

    fn dec_of<'a>(decos: &'a [(u32, u32, u32)], var: u32, kind: u32) -> Option<u32> {
        decos
            .iter()
            .find(|(t, d, _)| *t == var && *d == kind)
            .map(|(_, _, v)| *v)
    }

    /// Elements out of row order: element 2 sits at row 1, element 1 at row 2.
    /// Locations must be rows (1 and 2), not indices (2 and 1 swapped).
    #[test]
    fn elements_out_of_row_order_get_their_rows_as_locations() {
        let ins = vec![
            sig(0, 9, Some(0), 0, 4),
            sig(0, 9, Some(2), 0, 4),
            sig(0, 9, Some(1), 0, 4),
        ];
        let bytes = io_module(false, &ins, &[], &|s, b| {
            load_in(s, b, 2, 0, 0);
            load_in(s, b, 1, 0, 0);
            Ok(())
        })
        .expect("the out-of-order module writes");
        let decos = decorations(&bytes);
        let vars = io_variables(&bytes);
        assert_eq!(vars.len(), 2, "two input variables: {vars:?}");
        let mut locs: Vec<u32> = vars
            .iter()
            .filter_map(|(v, _)| dec_of(&decos, *v, 30))
            .collect();
        locs.sort();
        assert_eq!(locs, vec![1, 2], "locations are the elements' rows");
    }

    /// A gap in rows: rows 0 and 5. The second variable's location is 5.
    #[test]
    fn a_gap_in_rows_is_kept() {
        let ins = vec![sig(0, 9, Some(0), 0, 4), sig(0, 9, Some(5), 0, 4)];
        let bytes = io_module(false, &ins, &[], &|s, b| {
            load_in(s, b, 1, 0, 0);
            Ok(())
        })
        .expect("the gap module writes");
        let decos = decorations(&bytes);
        let vars = io_variables(&bytes);
        assert_eq!(vars.len(), 1);
        assert_eq!(dec_of(&decos, vars[0].0, 30), Some(5));
    }

    /// A multi-row element (a float4x4: one element, rows 3..7). Rowindex 1
    /// lands at Location 4; one variable per row.
    #[test]
    fn a_multi_row_element_splits_per_row() {
        let ins = vec![sig(0, 9, Some(3), 0, 4)];
        let bytes = io_module(false, &ins, &[], &|s, b| {
            load_in(s, b, 0, 1, 2);
            Ok(())
        })
        .expect("the multi-row module writes");
        let decos = decorations(&bytes);
        let vars = io_variables(&bytes);
        assert_eq!(vars.len(), 1, "one variable for the one row read");
        assert_eq!(dec_of(&decos, vars[0].0, 30), Some(4), "row 3 + rowindex 1");
        assert_eq!(dec_of(&decos, vars[0].0, 31), Some(2), "component 2");
    }

    /// Two elements packed into one register row are separate variables with
    /// the same Location and different Components.
    #[test]
    fn two_elements_packed_in_one_row() {
        let ins = vec![
            sig(0, 9, Some(0), 0, 2),
            sig(0, 9, Some(0), 2, 2),
        ];
        let bytes = io_module(false, &ins, &[], &|s, b| {
            // Element-relative cols, as `find_input` emits them (channel
            // minus the element's start column): element 1's channel 0 is
            // the hardware register's component 2.
            load_in(s, b, 0, 0, 0);
            load_in(s, b, 1, 0, 0);
            Ok(())
        })
        .expect("the packed module writes");
        let decos = decorations(&bytes);
        let vars = io_variables(&bytes);
        assert_eq!(vars.len(), 2);
        let mut by_comp: Vec<(u32, u32)> = vars
            .iter()
            .map(|(v, _)| {
                (
                    dec_of(&decos, *v, 31).unwrap_or(0),
                    dec_of(&decos, *v, 30).unwrap_or(u32::MAX),
                )
            })
            .collect();
        by_comp.sort();
        assert_eq!(by_comp, vec![(0, 0), (2, 0)]);
    }

    /// A builtin as the first element: SV_VertexID becomes
    /// `BuiltIn VertexIndex` (42), never a Location.
    #[test]
    fn a_builtin_first_element_is_a_builtin_not_a_location() {
        let ins = vec![sig(1, 5, None, 0, 1), sig(0, 9, Some(0), 0, 4)];
        let bytes = io_module(false, &ins, &[], &|s, b| {
            load_in(s, b, 0, 0, 0);
            load_in(s, b, 1, 0, 0);
            Ok(())
        })
        .expect("the builtin module writes");
        let decos = decorations(&bytes);
        let vars = io_variables(&bytes);
        assert_eq!(vars.len(), 2);
        let mut builtins: Vec<u32> = vars
            .iter()
            .filter_map(|(v, _)| dec_of(&decos, *v, 11))
            .collect();
        builtins.sort();
        assert_eq!(builtins, vec![42], "VertexIndex");
        let locs: Vec<u32> = vars
            .iter()
            .filter_map(|(v, _)| dec_of(&decos, *v, 30))
            .collect();
        assert_eq!(locs, vec![0], "only the user input has a location");
    }

    /// Vulkan validation checks that Position/FragCoord have the required
    /// float4 type. Also verify the decoration explicitly, because a module
    /// with four ordinary scalar varyings instead can pass validation.
    fn check_position_builtin(bytes: &[u8], storage: u32, builtin: u32) {
        use spirv_tools::val::Validator;
        let vars: Vec<_> = io_variables(bytes).into_iter()
            .filter(|&(_, class)| class == storage)
            .collect();
        assert_eq!(vars.len(), 1, "all four components share one interface variable");
        let decos = decorations(bytes);
        let var = vars[0].0;
        assert_eq!(dec_of(&decos, var, 11), Some(builtin));
        assert_eq!(dec_of(&decos, var, 30), None, "no Location on a built-in");
        assert_eq!(dec_of(&decos, var, 31), None, "no Component on a built-in");
        let words: Vec<_> = bytes.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        validator.validate(&words, None).expect("valid Vulkan position interface");
    }

    #[test]
    fn row_assigned_position_is_one_vertex_builtin() {
        use crate::emit::bitcode::Attr;
        let mut position = sig(3, 9, Some(0), 0, 4);
        position.name = "SV_Position".into();
        let bytes = io_module(false, &[], &[position], &|s, b| {
            for col in 0..4 {
                let v = s.m.f32((col as f32 + 1.0).to_bits());
                let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), v];
                s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
            }
            Ok(())
        }).expect("write a row-assigned vertex position");
        check_position_builtin(&bytes, 3, 0);
    }

    #[test]
    fn row_assigned_position_is_one_fragment_builtin() {
        use crate::emit::bitcode::Attr;
        let mut position = sig(3, 9, Some(4), 0, 4);
        position.name = "SV_Position".into();
        position.interp = 4;
        let bytes = io_module(true, &[position], &[], &|s, b| {
            for col in 0..4 {
                let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
                s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            }
            Ok(())
        }).expect("read a row-assigned fragment position");
        check_position_builtin(&bytes, 1, 15);
    }

    #[test]
    fn raw_buffer_load_reads_only_the_masked_dwords() {
        use crate::emit::bitcode::Attr;
        use spirv_tools::val::Validator;
        for (name, mask) in [
            ("rawBufferLoad.f32", 15u8),
            ("rawBufferLoad.f32", 1),
            ("rawBufferLoad.i32", 3),
        ] {
            let bytes = io_module(false, &[], &[], &|s, b| {
                let srv = s.root_srv_handle(0);
                let args = [srv, s.m.i32(32), s.m.undef(s.t.i32), s.m.i8(mask), s.m.i32(4)];
                let ty = if name == "rawBufferLoad.f32" {
                    s.t.res_ret
                } else {
                    s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5])
                };
                s.op(b, name, Attr::ReadOnly, ty, 139, &args);
                Ok(())
            }).expect("emit a masked raw load");
            let words: Vec<_> = bytes.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let validator = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
            validator.validate(&words, None).expect("valid raw load result types");
            let mut indices = std::collections::HashSet::new();
            let mut loads = 0;
            let mut at = 5;
            while at < words.len() {
                let count = (words[at] >> 16) as usize;
                match words[at] & 0xffff {
                    op::ACCESS_CHAIN => { indices.insert(words[at + count - 1]); }
                    op::LOAD => loads += 1,
                    _ => {}
                }
                at += count;
            }
            assert_eq!(loads, mask.count_ones(), "{name} mask {mask}");
            assert_eq!(indices.len(), loads as usize, "distinct addresses for the selected lanes");
        }
    }
}

