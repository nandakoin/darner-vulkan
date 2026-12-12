//! The resource variables a module's shaders read, declared once and named by
//! the handles that reach them.
//!
//! # What this does
//!
//! Before the function body is written, this scans every instruction for a
//! `createHandleFromBinding` call, decodes each into the resource it names
//! ([`super::intrinsics::decode_binding`]), and declares one SPIR-V variable per
//! distinct resource, at the set and binding the host's descriptor model fixed
//! (`darner-gpu`'s `vulkan/descriptor.rs`):
//!
//! | Handle | Set | Binding | Type |
//! |---|---|---|---|
//! | `UserData` (`b0 space0`) | — | — | `PushConstant` block of `i32` |
//! | `StaticSampler(n)` (`s<n> space0`) | 0 | 0 (array) | immutable `OpTypeSampler` array, host count |
//! | `RootCbv(i)` | 1 | `i` | `Uniform` block of `i32` |
//! | `RootSrv(i)` | 1 | `1024 + i` | `StorageBuffer` runtime array of `i32` |
//! | `RootUav(i)` | 1 | `2048 + i` | `StorageBuffer` runtime array of `i32` |
//!
//! The numbers are `SET_ROOTS`, `ROOT_SRV_BASE`, `ROOT_UAV_BASE` in
//! `descriptor.rs`; if either side changes them the pipeline layout and the
//! shader disagree, so they are named here, not inlined.
//!
//! # Why `i32` and not the title's real types
//!
//! The title reads its constant buffers and root buffers as **raw dwords** — it
//! computes byte offsets and loads 32-bit words, then reinterprets them. So the
//! SPIR-V side is an array of `i32` and every access is a dword index. That is
//! also what makes the layout a non-issue: an array of `i32` has one obvious
//! layout, so there is no `#[repr(C)]`-versus-HLSL packing to get wrong (the
//! guide's §16.8 warning).
//!
//! # Ordering
//!
//! SPIR-V wants every `OpVariable` with a non-`Function` storage class in the
//! module's global section, before the function, and every `OpDecorate` before
//! the type it decorates is used. This module produces the variable ids and the
//! decorations in that order; the writer emits them where SPIR-V requires.

use std::collections::BTreeMap;

use super::intrinsics::{decode_binding, Handle};
use crate::emit::bitcode::Op;

/// One declared resource variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// The value a `createHandleFromBinding` result is written as: the id of the
/// variable it names. A handle is not a value in SPIR-V — it is the memory the
/// following intrinsic reads through — so the intrinsic that consumes a handle
/// uses the variable's id directly as its base pointer. That is why the callers
/// below write `V::Inst(var.id)` rather than going through a helper.
pub(crate) struct Variable {
    /// The SPIR-V id of the `OpVariable`. A handle names this id directly.
    pub(crate) id: u32,
    /// The id of its pointer type.
    pub(crate) ptr_ty: u32,
    /// The id of its pointee type (the block struct, or the runtime array).
    pub(crate) pointee_ty: u32,
    /// Which resource it is.
    pub(crate) handle: Handle,
}

/// The variables a module needs, keyed by the handle that names them so a
/// second `createHandleFromBinding` for the same resource reuses the first.
#[derive(Default)]
pub(crate) struct Bindings {
    pub(crate) variables: Vec<Variable>,
    /// The variable id for each handle value the shader produced, so a
    /// `cbufferLoadLegacy(handle, …)` finds its variable.
    pub(crate) by_handle: BTreeMap<u32, u32>,
}

impl Bindings {
    /// Scans every instruction for `createHandleFromBinding` calls and returns
    /// the distinct resources they name, with the instruction that produced each
    /// handle (so the caller can map the handle's result id to the variable).
    ///
    /// Only the *shape* is computed here; the caller allocates ids and emits the
    /// `OpVariable`/`OpDecorate`, because it owns the id space and the module
    /// order.
    pub(crate) fn scan(
        view: &crate::emit::bitcode::View<'_>,
    ) -> Vec<(usize, Handle)> {
        let mut found = Vec::new();
        let live = super::intrinsics::live_insts(view);
        for (i, inst) in view.insts.iter().enumerate() {
            if !live[i] {
                continue;
            }
            let Op::Call(f, args) = &inst.op else {
                continue;
            };
            let name = view
                .funcs
                .get(*f as usize)
                .map(|f| f.name.as_str())
                .unwrap_or("");
            if name != "dx.op.createHandleFromBinding" {
                continue;
            }
            // args[0] is the opcode; the operands follow (DXIL convention, see
            // `shader.rs`'s `op()`).
            let operands = &args[1..];
            found.push((i, decode_binding(view, operands)));
        }
        found
    }
}

/// The set and binding a handle becomes, or `None` for push constants (which
/// have no set or binding).
pub(crate) fn set_binding(handle: Handle) -> Option<(u32, u32)> {
    const SET_ROOTS: u32 = 1;
    const SET_SAMPLERS: u32 = 0;
    const ROOT_SRV_BASE: u32 = 1024;
    const ROOT_UAV_BASE: u32 = 2048;
    match handle {
        Handle::UserData => None,
        // Every immediate sampler shares the one set-0 array variable; the
        // index `n` is an access-chain selector, not a binding.
        Handle::StaticSampler(_) => Some((SET_SAMPLERS, 0)),
        Handle::RootCbv(i) => Some((SET_ROOTS, i)),
        Handle::RootSrv(i) => Some((SET_ROOTS, ROOT_SRV_BASE + i)),
        Handle::RootUav(i) => Some((SET_ROOTS, ROOT_UAV_BASE + i)),
        Handle::Unknown(_) => None,
    }
}

/// The set and binding a **texture** root UAV becomes: a typed `u<i>` whose
/// resource is a texture is a `STORAGE_IMAGE` at `ROOT_UAV_IMAGE_BASE + i`, not
/// a `STORAGE_BUFFER` at `ROOT_UAV_BASE + i`. The two do not share a binding
/// because a `VkDescriptorSetLayoutBinding` has exactly one descriptor type.
/// The number is `descriptor.rs`'s `ROOT_UAV_IMAGE_BASE` (`938b99f`).
pub(crate) fn set_binding_image(handle: Handle) -> Option<(u32, u32)> {
    const SET_ROOTS: u32 = 1;
    const ROOT_UAV_IMAGE_BASE: u32 = 3072;
    match handle {
        Handle::RootUav(i) => Some((SET_ROOTS, ROOT_UAV_IMAGE_BASE + i)),
        _ => set_binding(handle),
    }
}
