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
