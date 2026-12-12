//! The `dx.op` intrinsic library: mapping the DirectX intrinsics a lowered
//! shader calls onto Vulkan operations.
//!
//! # Why this is the bulk of the shader work
//!
//! [`super::writer`] encodes instructions — `Op::Bin`, `Op::Load`, `Op::Phi` and
//! the rest. But a real shader also calls the `dx.op.*` intrinsics the console's
//! compiler defined, and those are not instructions: they are a library of
//! named functions, each of which means one or a few SPIR-V operations.
//!
//! The emitter (`emit/shader.rs`, `emit/lower.rs`) calls about fifty of them —
//! `createHandleFromBinding`, `cbufferLoadLegacy`, `bufferLoad`, `rawBufferLoad`,
//! `sampleLevel`, `waveReadLaneAt`, `atomicBinOp`, and so on. Each is a table
//! entry here, not a general translator, because each is a fixed meaning.
//!
//! # How a handle names its memory
//!
//! The resource intrinsics take a *handle*, which the shader makes with
//! `createHandleFromBinding`:
//!
//! ```text
//!   createHandleFromBinding(bind, index, nonuniform)
//!     bind = ConstantComposite [lowerBound, upperBound, space, rangeKind]
//! ```
//!
//! `space` and `rangeKind` say *which* resource, and `index` says which one of a
//! table. That is exactly the information the host's descriptor model
//! (`darner-gpu`'s `vulkan/descriptor.rs`) turned into a fixed set and binding,
//! so the mapping here is: decode the handle, look up the `OpVariable` the
//! writer declared for that set/binding, and read or write through it.
//!
//! # What is written so far
//!
//! The frame — decoding a call's name and operands, and resolving a handle to
//! the variable it names — and the constant-buffer path, which is the one every
//! shader uses for its push constants and root CBVs. The remaining groups
//! (buffers, textures, atomics, wave, ray query) are added to
//! [`intrinsic`] one table at a time, each with a test.

use crate::emit::bitcode::{Const, Op, V};

/// What a `createHandleFromBinding` handle refers to, decoded from its `bind`
/// aggregate and `index` operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Handle {
    /// `b0 space0`: the push constants (or, when too large, a device-address
    /// buffer read the same way).
    UserData,
    /// `space1 b<i>`: the root CBV at root parameter `i`.
    RootCbv(u32),
    /// `space1 t<i>`: the root SRV at root parameter `i`.
    RootSrv(u32),
    /// `space1 u<i>`: the root UAV at root parameter `i`.
    RootUav(u32),
    /// `s<n> space0`: the immediate sampler at static index `n`. The host
    /// binds all of them as one immutable array (set 0 binding 0,
    /// `descriptor.rs`), so every `StaticSampler(n)` reaches that one array
    /// variable through a constant access chain, unlike the per-resource
    /// variables above.
    StaticSampler(u32),
    /// A handle this module does not decode yet, named for the refusal.
    Unknown(&'static str),
}

/// The value of a constant integer, if `v` is one.
pub(crate) fn const_int(view: &crate::emit::bitcode::View<'_>, v: V) -> Option<i64> {
    match v {
        V::Const(i) => match &view.consts.get(i as usize)?.1 {
            Const::Int(n) => Some(*n),
            _ => None,
        },
        _ => None,
    }
}

/// The elements of a constant aggregate, if `v` is one.
fn const_aggregate(view: &crate::emit::bitcode::View<'_>, v: V) -> Option<Vec<V>> {
    match v {
        V::Const(i) => match &view.consts.get(i as usize)?.1 {
            Const::Aggregate(elements) => Some(elements.iter().map(|&e| V::Const(e)).collect()),
            _ => None,
        },
        _ => None,
    }
}

/// Decodes a `createHandleFromBinding` call into the resource it names.
///
/// The operands are `[bind, index, nonuniform]`, `bind` a constant aggregate
/// `[lower, upper, space, rangeKind]`. The DXIL range kinds
/// (`D3D12_DESCRIPTOR_RANGE_TYPE`) are `0` SRV, `1` UAV, `2` CBV, `3` sampler,
/// so `space` plus the kind names the resource exactly as the host's descriptor
/// model split them.
pub(crate) fn decode_binding(
    view: &crate::emit::bitcode::View<'_>,
    args: &[V],
) -> Handle {
    let Some(bind) = args.first().and_then(|&b| const_aggregate(view, b)) else {
        return Handle::Unknown("createHandleFromBinding without a constant bind");
    };
    if bind.len() < 4 {
        return Handle::Unknown("createHandleFromBinding bind has fewer than four fields");
    }
    let space = const_int(view, bind[2]).unwrap_or(-1);
    let kind = const_int(view, bind[3]).unwrap_or(-1);
    // The register the handle names: the `index` operand, or the bind's lower
    // bound when it is absent.
    let index = args
        .get(1)
        .and_then(|&i| const_int(view, i))
        .or_else(|| const_int(view, bind[0]))
        .unwrap_or(0);
    match (space, kind) {
        // b0 space0: the user-data block (push constants).
        (0, 2) if index == 0 => Handle::UserData,
        // space1: the root signature, split by kind.
        (1, 2) => Handle::RootCbv(index as u32),
        (1, 0) => Handle::RootSrv(index as u32),
        (1, 1) => Handle::RootUav(index as u32),
        // s<n> space0: an immediate sampler, which the host binds at set 0.
        (0, 3) => Handle::StaticSampler(index as u32),
        _ => Handle::Unknown("a handle binding this module does not decode"),
    }
}

/// The name of the intrinsic a `Call` targets.
pub(crate) fn call_name<'a>(view: &'a crate::emit::bitcode::View<'_>, f: u32) -> &'a str {
    view.funcs
        .get(f as usize)
        .map(|f| f.name.as_str())
        .unwrap_or("<unknown>")
}

/// Whether `op` is a call to a `dx.op` intrinsic (as opposed to the writer's
/// own `main`). The emitter names every intrinsic `dx.op.<name>`
/// (`shader.rs`'s `op()`), so the prefix is the whole test.
///
/// Not called yet: the writer currently dispatches on the exact name it is
/// handed. Kept because it is the predicate that says what an intrinsic *is*,
/// which is the thing a reader of this module wants stated.
#[allow(dead_code)]
pub(crate) fn is_intrinsic(view: &crate::emit::bitcode::View<'_>, op: &Op) -> bool {
    matches!(op, Op::Call(f, _) if call_name(view, *f).starts_with("dx.op."))
}

/// The instruction indices that are live: present in some block's phis or body.
///
/// `optimise`'s `merge` removes replaced instructions from block bodies but
/// leaves them in `insts`, and `drop_unused_functions` then compacts the func
/// table remapping only live calls — so an orphaned instruction's callee
/// index can alias an unrelated intrinsic (observed: a dead `unary.i32`
/// aliasing `createHandleFromBinding`, refusing 71 compute containers by
/// name). Every name-matching scan in this module and the writer must
/// therefore skip non-live instructions. Index `i` is live iff `live[i]`.
pub(crate) fn live_insts(view: &crate::emit::bitcode::View<'_>) -> Vec<bool> {
    let mut live = vec![false; view.insts.len()];
    for block in view.blocks {
        for &i in block.phis.iter().chain(block.body.iter()) {
            if let Some(slot) = live.get_mut(i as usize) {
                *slot = true;
            }
        }
    }
    live
}

/// Whether the module makes any depth-comparison sample (`sampleCmp` /
/// `sampleCmpLevelZero`). A compare sample needs the heap's `OpTypeImage` to be
/// a **depth** image (`depth = 1`), because `OpImageSampleDref*` only accepts a
/// depth image. The heap is one binding, so one image type: a shader that
/// compares through the heap declares it depth. Returns `false` when no compare
/// sample is present, so an ordinary `sample` keeps a colour image.
pub(crate) fn samples_depth(view: &crate::emit::bitcode::View<'_>) -> bool {
    let live = live_insts(view);
    live.iter()
        .zip(view.insts.iter())
        .any(|(&live, inst)| {
            live && match &inst.op {
                Op::Call(f, _) => {
                    let name = short_name(call_name(view, *f));
                    name.starts_with("sampleCmp")
                }
                _ => false,
            }
        })
}

/// The DXIL `ResourceKind` of a sampler (`props0 & 0x1F`). It is not an image
/// kind, so [`image_dim`] returns `None` for it; a caller that needs to tell a
/// sampler handle from a buffer handle compares against this.
pub(crate) const KIND_SAMPLER: u32 = 14;

/// The DXIL `ResourceKind` of a **typed** buffer (`Buffer<T>` / `RWBuffer<T>`).
///
/// Not a sampled image, so [`image_dim`] returns `None` for it. In SPIR-V a
/// typed buffer is an `OpTypeImage` with `Dim = Buffer` (5), read with
/// `OpImageFetch`/`OpImageRead` and written with `OpImageWrite`, backed by a
/// `TEXEL_BUFFER` descriptor.
///
/// The writer handles a typed buffer bound at a **root** register (`t<i>` /
/// `u<i>`) -- `bufferLoad`/`bufferStore` scale the element index by the format
/// stride. What it does *not* handle is a typed buffer bound through a
/// **descriptor heap**, which currently falls through to a raw-buffer load.
/// Kept as a named constant rather than a bare `10` so that gap is greppable,
/// and so the to-do item (8.3a) has something to test against.
#[allow(dead_code)]
pub(crate) const KIND_TYPED_BUFFER: u32 = 10;

/// The DXIL `ResourceKind` of a **cbuffer** (`container.rs`: 13 cbuffer,
/// 14 sampler). A cbuffer reached through the descriptor heap
/// (`createHandleFromHeap` annotated kind 13) resolves to the buffer heap
/// exactly like a raw buffer: `cbufferLoadLegacy` indexes `[block, 0,
/// dword]` in the `StorageBuffer` class (see the arm in `writer.rs`).
pub(crate) const KIND_CBUFFER: u32 = 13;

/// The DXIL `ResourceKind` of a raw buffer (`Buffer` / `RWByteAddressBuffer`),
/// which really is a `StorageBuffer` read with `OpLoad`, so treating it as one
/// is correct rather than a shortcut. Named so the difference from
/// [`KIND_TYPED_BUFFER`] is visible at the call site; the writer does not branch
/// on it today because both fall through the same buffer arm.
#[allow(dead_code)]
pub(crate) const KIND_RAW_BUFFER: u32 = 11;

/// The SPIR-V image dimension (`Dim`) a DXIL resource kind names, or `None`
/// when the kind is not a sampled image (a buffer, a structured buffer, a
/// sampler). DXIL's `ResourceKind` low five bits (`props0 & 0x1F`) are:
///
/// | kind | resource | `Dim` |
/// |---|---|---|
/// | 1 | `Texture1D` | `1D` (0) |
/// | 2 | `Texture2D` | `2D` (1) |
/// | 3 | `Texture2DMS` | `2D` (1) |
/// | 4 | `Texture3D` | `3D` (2) |
/// | 5 | `TextureCube` | `Cube` (3) |
/// | 6 | `Texture1DArray` | `1D` arrayed |
/// | 7 | `Texture2DArray` | `2D` arrayed |
/// | 8 | `Texture2DMSArray` | `2D` arrayed |
/// | 9 | `TextureCubeArray` | `Cube` arrayed |
/// | 10 | `TypedBuffer` | a buffer |
/// | 11 | `RawBuffer` | a buffer |
/// | 14 | `Sampler` | a sampler |
///
/// The arrayed kinds map to the same `Dim` as their non-arrayed form but set
/// the `arrayed` operand; the caller needs both, so this returns the `Dim`
/// number and whether the image is arrayed.
pub(crate) fn image_dim(kind: u32) -> Option<(u32, bool)> {
    // `Dim`: 1D 0, 2D 1, 3D 2, Cube 3, Buffer 5, SubpassData 6.
    Some(match kind {
        1 => (0, false),  // 1D
        2 => (1, false),  // 2D
        3 => (1, false),  // 2D multisampled (not arrayed)
        4 => (2, false),  // 3D
        5 => (3, false),  // Cube
        6 => (0, true),   // 1D array
        7 => (1, true),   // 2D array
        8 => (1, true),   // 2D MS array
        9 => (3, true),   // Cube array
        _ => return None,
    })
}

/// The DXIL resource kind each descriptor-heap handle was annotated with,
/// keyed by the instruction index of its `createHandleFromHeap`.
///
/// The emitter builds a heap handle as `createHandleFromHeap(index, sampler,
/// nonuniform)` and then wraps it in `annotateHandle(handle, props)` where
/// `props = [props0, props1]`; `props0 & 0x1F` is the resource kind (see
/// [`image_dim`]). The writer needs that kind to know whether a heap access
/// reads the buffer heap or the image heap, so this pass follows every
/// `annotateHandle` back to the `createHandleFromHeap` it wraps.
pub(crate) fn heap_kinds(
    view: &crate::emit::bitcode::View<'_>,
) -> std::collections::BTreeMap<u32, u32> {
    let mut kinds = std::collections::BTreeMap::new();
    let live = live_insts(view);
    for (i, inst) in view.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let Op::Call(f, args) = &inst.op else { continue };
        if short_name(call_name(view, *f)) != "annotateHandle" {
            continue;
        }
        // args[0] is the opcode, args[1] the wrapped handle, args[2] the props
        // aggregate `[props0, props1]`.
        let Some(V::Inst(h)) = args.get(1) else { continue };
        let Some(props) = args.get(2).and_then(|&p| const_aggregate(view, p)) else {
            continue;
        };
        let Some(props0) = props.first().and_then(|&p| const_int(view, p)) else {
            continue;
        };
        let kind = (props0 as u32) & 0x1F;
        // A **buffer** kind (10/11) that wraps a `createHandleFromBinding` is a
        // root buffer, not a heap handle: pass 2b already resolved its id to
        // the root variable, so recording it here would make the writer
        // decorate that variable `NonUniform` (illegal) and declare a buffer
        // heap the shader never uses. Only buffer kinds wrapping a
        // `createHandleFromHeap` are heap handles. Image/sampler kinds keep
        // the historical behaviour (recorded either way).
        if kind == KIND_TYPED_BUFFER || kind == KIND_RAW_BUFFER {
            let Some(wrapped) = view.insts.get(*h as usize) else {
                continue;
            };
            let Op::Call(wf, _) = &wrapped.op else {
                continue;
            };
            if short_name(call_name(view, *wf)) != "createHandleFromHeap" {
                continue;
            }
        }
        kinds.insert(*h, kind);
    }
    kinds
}

/// The intrinsic's short name (`createHandleFromBinding`) from the declared
/// `dx.op.createHandleFromBinding`.
pub(crate) fn short_name(full: &str) -> &str {
    full.strip_prefix("dx.op.").unwrap_or(full)
}

/// The root-UAV slots a `textureStore.f32` writes, i.e. the `u<i>` resources
/// that are **textures**, not buffers.
///
/// A root UAV handle is `RootUav(slot)` whether its resource is a buffer or a
/// texture: the emitter does not record which, and `createHandleFromBinding`
/// carries only the register, not the resource kind. But only a texture can be
/// the target of a `textureStore`, so following each store's handle operand
/// back to the binding it names is enough to tell the two apart. The writer
/// declares these as storage images (`ROOT_UAV_IMAGE_BASE + slot`) rather than
/// storage buffers (`ROOT_UAV_BASE + slot`), which a single
/// `VkDescriptorSetLayoutBinding` could not be both of.
pub(crate) fn texture_uav_slots(
    view: &crate::emit::bitcode::View<'_>,
) -> std::collections::BTreeSet<u32> {
    let mut slots = std::collections::BTreeSet::new();
    let live = live_insts(view);
    for (i, inst) in view.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let Op::Call(f, args) = &inst.op else { continue };
        if !short_name(call_name(view, *f)).starts_with("textureStore") {
            continue;
        }
        // args[0] is the opcode; args[1] is the handle, a `V::Inst` naming the
        // instruction that produced it.
        let Some(V::Inst(h)) = args.get(1) else { continue };
        // The handle is usually wrapped in an `annotateHandle`, so follow that
        // back to the `createHandleFromBinding` it wraps before decoding.
        let Some(handle_inst) = view.insts.get(*h as usize) else {
            continue;
        };
        let Op::Call(hf, hargs) = &handle_inst.op else {
            continue;
        };
        let (hf, hargs) = if short_name(call_name(view, *hf)) == "annotateHandle" {
            // args[1] of the annotate is the wrapped handle.
            let Some(V::Inst(inner)) = hargs.get(1) else {
                continue;
            };
            let Some(inner_inst) = view.insts.get(*inner as usize) else {
                continue;
            };
            let Op::Call(inf, inargs) = &inner_inst.op else {
                continue;
            };
            (inf, inargs)
        } else {
            (hf, hargs)
        };
        if short_name(call_name(view, *hf)) != "createHandleFromBinding" {
            continue;
        }
        if let Handle::RootUav(slot) = decode_binding(view, &hargs[1..]) {
            slots.insert(slot);
        }
    }
    slots
}

/// The `(Dim, arrayed)` pair of each descriptor-heap handle a
/// `textureStore` writes, keyed by the instruction index of its
/// `createHandleFromHeap`.
///
/// A heap texture store's target is a **storage** image (`sampled = 2`) at
/// set 2 binding 3, not the sampled-image heap the same handle points into at
/// binding 2 -- one binding carries one descriptor type, and `OpImageWrite`
/// rejects a `sampled = 1` image. Which dims the writer must declare a
/// storage array for is knowable only by following each store's handle
/// operand back through its `annotateHandle` to the heap handle it names --
/// the same walk [`texture_uav_slots`] does for root UAVs -- and reading that
/// handle's annotated kind ([`heap_kinds`]).
pub(crate) fn heap_store_kinds(
    view: &crate::emit::bitcode::View<'_>,
) -> std::collections::BTreeMap<u32, u32> {
    let kinds = heap_kinds(view);
    let mut stores: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    let live = live_insts(view);
    for (i, inst) in view.insts.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let Op::Call(f, args) = &inst.op else { continue };
        if !short_name(call_name(view, *f)).starts_with("textureStore") {
            continue;
        }
        // args[1] is the store's handle, usually wrapped in an `annotateHandle`.
        let Some(V::Inst(h)) = args.get(1) else { continue };
        let Some(handle_inst) = view.insts.get(*h as usize) else {
            continue;
        };
        let Op::Call(hf, hargs) = &handle_inst.op else {
            continue;
        };
        let wrapped = if short_name(call_name(view, *hf)) == "annotateHandle" {
            hargs.get(1).copied()
        } else {
            Some(V::Inst(*h))
        };
        let Some(V::Inst(inner)) = wrapped else { continue };
        if let Some(&kind) = kinds.get(&inner) {
            stores.insert(inner, kind);
        }
    }
    stores
}

/// The element stride, in dwords, of a **typed** buffer handle, or `None` if the
/// handle is not a typed buffer.
///
/// The lowering builds a typed-buffer handle as `handle(..., (10 | u, format))`
/// (`lower.rs`): the `annotateHandle`'s props aggregate is `[kind|flags,
/// format]`. Only two formats reach `bufferLoad`/`bufferStore` -- the lowering
/// pins them (`lower.rs`):
///
/// | format | DXGI | element | stride |
/// |---|---|---|---|
/// | `0x409` | `R32G32B32A32_FLOAT` | 4 x f32 | 4 dwords |
/// | `0x405` | `R16G16B16A16_UINT`  | 4 x u16 | 2 dwords |
///
/// A typed `bufferLoad(h, index, u)` indexes **elements**, so its byte offset is
/// `index * stride`, and its dword index is `index * stride` (stride already in
/// dwords).
pub(crate) fn typed_buffer_stride(
    view: &crate::emit::bitcode::View<'_>,
    h: V,
) -> Option<u32> {
    // The handle is a `V::Inst` naming the `annotateHandle` that wraps the
    // `createHandleFromBinding`. Its props aggregate's second element is the
    // format.
    let V::Inst(idx) = h else { return None };
    let inst = view.insts.get(idx as usize)?;
    let Op::Call(f, args) = &inst.op else { return None };
    if short_name(call_name(view, *f)) != "annotateHandle" {
        return None;
    }
    // args[0] is the opcode; args[1] the handle; args[2] the props aggregate.
    let props = const_aggregate(view, *args.get(2)?)?;
    let format = const_int(view, *props.get(1)?)?;
    match format {
        0x409 => Some(4), // R32G32B32A32_FLOAT: four dwords
        0x405 => Some(2), // R16G16B16A16_UINT:  eight bytes, two dwords
        _ => None,
    }
}
