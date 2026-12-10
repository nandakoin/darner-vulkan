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
        (0, 3) => Handle::Unknown("immediate sampler"),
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
pub(crate) fn is_intrinsic(view: &crate::emit::bitcode::View<'_>, op: &Op) -> bool {
    matches!(op, Op::Call(f, _) if call_name(view, *f).starts_with("dx.op."))
}

/// The intrinsic's short name (`createHandleFromBinding`) from the declared
/// `dx.op.createHandleFromBinding`.
pub(crate) fn short_name(full: &str) -> &str {
    full.strip_prefix("dx.op.").unwrap_or(full)
}
