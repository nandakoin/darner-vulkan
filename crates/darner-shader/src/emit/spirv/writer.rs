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

use std::collections::HashMap;

use crate::emit::bitcode::{Bin, Cast, Const, Op, Term, Ty, TypeDef, V};
use super::structure::{Flow, Node, Refusal};

// ---- SPIR-V words --------------------------------------------------------

/// `0x07230203`, little-endian: the first word of every SPIR-V module.
const MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.3, which every Vulkan 1.1+ driver accepts. 1.3 is chosen over 1.0
/// because `OpExecutionModeId` and the subgroup capabilities this needs are
/// clean here; 1.6 would force a newer driver than the floor allows.
const VERSION: u32 = (1 << 16) | (3 << 8);
/// The generator word: the low 16 bits are a tool id, the high 16 a version.
/// Zero is "unknown", which is honest — this is not a registered tool.
const GENERATOR: u32 = 0;

// Opcodes, from the SPIR-V specification's instruction table.
mod op {
    pub const NOP: u32 = 0;
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_ARRAY: u32 = 28;
    pub const CONSTANT_TRUE: u32 = 41;
    pub const CONSTANT_FALSE: u32 = 42;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_COMPOSITE: u32 = 44;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_PARAMETER: u32 = 55;
    pub const FUNCTION_END: u32 = 56;
    pub const FUNCTION_CALL: u32 = 57;
    pub const LABEL: u32 = 248;
    pub const RETURN: u32 = 253;
    pub const RETURN_VALUE: u32 = 254;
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
    pub const S_REM: u32 = 139;
    pub const SHIFT_LEFT: u32 = 196;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    pub const BITWISE_AND: u32 = 199;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_XOR: u32 = 198;
    pub const F_ADD: u32 = 129;
    pub const F_SUB: u32 = 131;
    pub const F_MUL: u32 = 133;
    pub const F_DIV: u32 = 136;
    pub const I_EQUAL: u32 = 170;
    pub const I_NOT_EQUAL: u32 = 171;
    pub const U_GREATER_THAN: u32 = 172;
    pub const U_GREATER_THAN_EQUAL: u32 = 173;
    pub const U_LESS_THAN: u32 = 176;
    pub const U_LESS_THAN_EQUAL: u32 = 177;
    pub const S_GREATER_THAN: u32 = 174;
    pub const S_GREATER_THAN_EQUAL: u32 = 175;
    pub const S_LESS_THAN: u32 = 178;
    pub const S_LESS_THAN_EQUAL: u32 = 179;
    pub const F_ORD_EQUAL: u32 = 180;
    pub const F_UNORD_EQUAL: u32 = 181;
    pub const F_ORD_LESS_THAN: u32 = 184;
    pub const F_UNORD_LESS_THAN: u32 = 185;
    pub const F_ORD_GREATER_THAN: u32 = 186;
    pub const F_UNORD_GREATER_THAN: u32 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u32 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u32 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u32 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u32 = 191;
    pub const SELECT: u32 = 169;
    pub const S_CONVERT: u32 = 114;
    pub const U_CONVERT: u32 = 113;
    pub const F_CONVERT: u32 = 112;
    pub const BITCAST: u32 = 124;
    pub const CONVERT_F_TO_S: u32 = 111;
    pub const CONVERT_F_TO_U: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 109;
    pub const CONVERT_U_TO_F: u32 = 108;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ATOMIC_I_INCREMENT: u32 = 234;
}

// Execution models and modes.
const MODEL_GL_COMPUTE: u32 = 5;
const MODEL_GL_FRAGMENT: u32 = 4;
const MODEL_GL_VERTEX: u32 = 0;
const MODE_LOCAL_SIZE: u32 = 17;

// Capabilities.
const CAP_SHADER: u32 = 1;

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

    /// Writes a string operand as NUL-terminated words.
    fn string(&mut self, s: &str) {
        let bytes = s.as_bytes();
        let mut word = 0u32;
        let mut shift = 0;
        for &b in bytes {
            word |= u32::from(b) << shift;
            shift += 8;
            if shift == 32 {
                self.out.push(word);
                word = 0;
                shift = 0;
            }
        }
        // Always terminate, even if the string ended on a word boundary.
        self.out.push(word);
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
    Intrinsic,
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
pub(crate) fn write(
    module: &crate::emit::bitcode::View<'_>,
    flow: &Flow,
    stage: Stage,
) -> Result<Vec<u8>, Unwritable> {
    if let Some(refusal) = &flow.refused {
        return Err(Unwritable::Unstructured(refusal.clone()));
    }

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

    // Function declarations take an id too (they are `OpFunction` with a body
    // that is empty), but the title's shaders call `dx.op` functions, which are
    // refused below, so no call target is emitted yet.

    // ---- pass 2: allocate an id per instruction result --------------------
    //
    // A void instruction has no result, so no id. Everything else gets one, in
    // the block order the structurer chose, so the body reads in id order.
    let mut inst_ids: Vec<Id> = vec![0; module.insts.len()];
    for &b in &flow.order {
        let block = &module.blocks[b];
        for &i in block.phis.iter().chain(&block.body) {
            let inst = &module.insts[i as usize];
            if !module.is_void(inst.ty) {
                inst_ids[i as usize] = ids.take();
            }
        }
    }
    // One label id per block, so a branch can name a block not yet written.
    let mut block_ids: Vec<Id> = vec![0; module.blocks.len()];
    for &b in &flow.order {
        block_ids[b] = ids.take();
    }
    // The function's own id, allocated here so the bound below counts it.
    let main_id = ids.take();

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
    w.inst(op::MEMORY_MODEL, &[ADDRESSING_LOGICAL, MEMORY_GLSL]);

    // The entry point: `main`, with no interface variables yet (this writes the
    // instruction half of a shader; the resource interface comes with the host
    // binding model). `OpEntryPoint` takes the execution model, the function
    // id, the name, and then its interface ids — none, for now.
    let name_words = string_words("main");
    // Word count includes the opcode word itself: opcode, model, function id,
    // then the name words.
    let count = (3 + name_words.len()) as u32;
    w.word((count << 16) | op::ENTRY_POINT);
    w.word(entry_model(stage));
    w.word(main_id);
    w.out.extend_from_slice(&name_words);
    if let Stage::Compute { threads } = stage {
        w.inst(
            op::EXECUTION_MODE,
            &[main_id, MODE_LOCAL_SIZE, threads[0], threads[1], threads[2]],
        );
    }

    // Types.
    for (i, def) in module.types.iter().enumerate() {
        let id = type_ids[i];
        match def {
            TypeDef::Void => w.inst(op::TYPE_VOID, &[id]),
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
                // A logical pointer: storage class from the address space.
                let class = storage_class(*space);
                w.inst(op::TYPE_POINTER, &[id, class, type_ids[pointee.0 as usize]]);
            }
            TypeDef::Array(n, elem) => {
                // An array needs a constant length. `n` is a literal count, so
                // it is written as a constant id; allocate one lazily.
                let len = const_u32(&mut w, &mut ids, *n);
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

    // Constants.
    for (i, (ty, c)) in module.consts.iter().enumerate() {
        let id = const_ids[i];
        let ty_id = type_ids[ty.0 as usize];
        match c {
            Const::Int(v) => {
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
            Const::Aggregate(elements) => {
                let mut r: Vec<u32> = elements
                    .iter()
                    .map(|&e| const_ids[e as usize])
                    .collect();
                let _ = &mut r;
                w.result(op::CONSTANT_COMPOSITE, ty_id, id, &r);
            }
        }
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

    for &b in &flow.order {
        let block = &module.blocks[b];
        w.inst(op::LABEL, &[block_ids[b]]);

        // `OpSelectionMerge` / `OpLoopMerge` must come before the block's terminator
        // and, for a loop, before any other instruction in the header except phis
        // and labels. They are emitted right after the label for a header, and
        // right before the terminator for a selection.
        //
        // Phi instructions come first in a block, before any merge.
        for &i in &block.phis {
            let inst = &module.insts[i as usize];
            let Op::Phi(incoming) = &inst.op else {
                return Err(Unwritable::Unsupported("a non-phi in a phi slot"));
            };
            let mut r = vec![inst_ids[i as usize]];
            for &(v, pred) in incoming {
                r.push(value_id(module, v, &inst_ids, &const_ids, &type_ids));
                r.push(block_ids[pred]);
            }
            w.result(op::PHI, type_ids[inst.ty.0 as usize], inst_ids[i as usize], &r[1..]);
        }

        // A loop header's merge comes immediately after its phis.
        let node = flow.nodes[b];
        if let (Some(merge), Some(continue_at)) = (node.merge, node.continue_at) {
            w.inst(
                op::LOOP_MERGE,
                &[block_ids[merge], block_ids[continue_at], 0],
            );
        }

        // The body.
        for &i in &block.body {
            let inst = &module.insts[i as usize];
            let ty = type_ids[inst.ty.0 as usize];
            let id = inst_ids[i as usize];
            let operand = |v: V| value_id(module, v, &inst_ids, &const_ids, &type_ids);
            emit_op(&mut w, module, inst, ty, id, &operand)?;
        }

        // A selection's merge comes before its terminator.
        if node.merge.is_some() && node.continue_at.is_none() {
            if let Some(merge) = node.merge {
                w.inst(op::SELECTION_MERGE, &[block_ids[merge], 0]);
            }
        }

        // The terminator.
        match block.term.expect("unterminated block") {
            Term::Ret => w.inst(op::RETURN, &[]),
            Term::Br(t) => w.inst(op::BRANCH, &[block_ids[t]]),
            Term::CondBr(c, t, f) => {
                let cond = value_id(module, c, &inst_ids, &const_ids, &type_ids);
                w.inst(op::BRANCH_CONDITIONAL, &[cond, block_ids[t], block_ids[f]]);
            }
        }
    }

    w.inst(op::FUNCTION_END, &[]);

    // Patch the bound now that every id, including any allocated lazily for an
    // array length, has been taken.
    w.out[bound_at] = ids.bound();

    Ok(to_bytes(&w.out))
}

/// Emits one `Op` as a SPIR-V instruction.
fn emit_op(
    w: &mut Words,
    module: &crate::emit::bitcode::View<'_>,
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
            let opcode = cast_opcode(module, *c, inst.ty)?;
            w.result(opcode, ty, id, &[operand(*v)]);
        }
        Op::Cmp(p, a, c) => {
            let opcode = cmp_opcode(*p).ok_or(Unwritable::Unsupported("compare predicate"))?;
            w.result(opcode, ty, id, &[operand(*a), operand(*c)]);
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
        Op::Call(_, _) => return Err(Unwritable::Intrinsic),
        Op::Phi(_) => return Err(Unwritable::Unsupported("phi outside a block head")),
        Op::Gep(_, p, idx) => {
            // A `getelementptr` is an `OpAccessChain`: the base pointer and the
            // index values. The indices are already values here.
            let mut r = vec![operand(*p)];
            r.extend(idx.iter().map(|&i| operand(i)));
            w.result(op::ACCESS_CHAIN, ty, id, &r);
        }
        Op::Load(p) => {
            w.result(op::LOAD, ty, id, &[operand(*p), 0, 0]);
        }
        Op::Store(p, v) => {
            w.inst(op::STORE, &[operand(*p), operand(*v), 0, 0]);
        }
        Op::AtomicRmw(_, _, _) => {
            return Err(Unwritable::Unsupported("atomic read-modify-write"));
        }
        Op::CmpXchg(_, _, _) => {
            return Err(Unwritable::Unsupported("compare-and-exchange"));
        }
    }
    Ok(())
}

/// The SPIR-V opcode for a binary operation. Integer and float forms differ,
/// so the instruction's type decides which one.
fn bin_opcode(
    module: &crate::emit::bitcode::View<'_>,
    op: Bin,
    ty: Ty,
) -> Result<u32, Unwritable> {
    let float = matches!(
        module.types.get(ty.0 as usize),
        Some(TypeDef::Float) | Some(TypeDef::Double) | Some(TypeDef::Half)
    );
    Ok(match (op, float) {
        (Bin::Add, false) => op::I_ADD,
        (Bin::Add, true) => op::F_ADD,
        (Bin::Sub, false) => op::I_SUB,
        (Bin::Sub, true) => op::F_SUB,
        (Bin::Mul, false) => op::I_MUL,
        (Bin::Mul, true) => op::F_MUL,
        (Bin::UDiv, false) => op::U_DIV,
        (Bin::SDiv, false) => op::S_DIV,
        (Bin::UDiv | Bin::SDiv, true) => op::F_DIV,
        (Bin::URem, _) => op::U_MOD,
        (Bin::Shl, _) => op::SHIFT_LEFT,
        (Bin::LShr, _) => op::SHIFT_RIGHT_LOGICAL,
        (Bin::AShr, _) => op::SHIFT_RIGHT_ARITHMETIC,
        (Bin::And, _) => op::BITWISE_AND,
        (Bin::Or, _) => op::BITWISE_OR,
        (Bin::Xor, _) => op::BITWISE_XOR,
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
    type_ids: &[Id],
) -> Id {
    match v {
        V::Inst(i) => inst_ids[i as usize],
        V::Const(i) => const_ids[i as usize],
        // A global or function reference is not emitted as a value yet: this
        // writer has no variables. It is only reachable through a `dx.op`
        // call, which is refused before here.
        V::Global(_) | V::Func(_) => {
            let _ = (module, type_ids);
            0
        }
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
fn int_literal(v: i64, bits: u32) -> Vec<u32> {
    let u = v as u64;
    match bits {
        0..=32 => vec![u as u32],
        33..=64 => vec![u as u32, (u >> 32) as u32],
        _ => vec![u as u32],
    }
}

/// Writes an integer constant inline (for an array length) and returns its id.
fn const_u32(w: &mut Words, ids: &mut Ids, v: u32) -> Id {
    let id = ids.take();
    // The type: a fresh `OpTypeInt 32 0` would need a slot, but a length is
    // read as an unsigned 32-bit value, and SPIR-V accepts any integer type
    // constant here. Emit a local `OpTypeInt`/`OpConstant` pair. This is the
    // only place a type is created late; arrays with a literal length are rare
    // and it keeps the type section simple.
    let ty = ids.take();
    w.inst(op::TYPE_INT, &[ty, 32, 0]);
    w.result(op::CONSTANT, ty, id, &[v]);
    id
}

/// The SPIR-V storage class for a DXIL address space.
fn storage_class(space: u32) -> u32 {
    // LLVM address spaces in DXIL: 0 generic, 3 local (LDS), 1 global.
    match space {
        3 => 3, // Workgroup
        1 => 1, // CrossWorkgroup (global)
        _ => 0, // Function
    }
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
        )
        .expect("a straight-line program writes");

        assert_eq!(bytes.len() % 4, 0, "SPIR-V is whole words");
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(word(0), MAGIC, "the magic word");
        let version = word(1);
        assert_eq!(version >> 16, 1, "SPIR-V 1.x");
        assert_eq!((version >> 8) & 0xFF, 3, "SPIR-V 1.3");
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
        );
        assert!(
            matches!(result, Err(Unwritable::Unstructured(Refusal::Indirect { .. }))),
            "a computed jump is refused: {result:?}"
        );
        println!("refusal: {result:?}");
    }
}

