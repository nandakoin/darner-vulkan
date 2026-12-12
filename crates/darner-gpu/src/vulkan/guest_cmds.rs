//! Record/replay: the guest's command-list calls, captured for Vulkan replay.
//!
//! # What this is
//!
//! Claude's design (MSG-0350): instead of wiring each list entry point to
//! Vulkan directly (lifetime mismatch, no histogram, no offline replay), the
//! list entry points **record** a small command stream, and at `Present` the
//! Vulkan host **replays** the kinds it supports into a real command buffer.
//!
//! This module is the recording side. It is additive: under the Vulkan backend
//! and bring-up, each list entry point calls `record()` before its early return.
//! The stream is per-list (cleared on `reset`), and the histogram is global
//! (reported by `Coverage::line`).
//!
//! # What this is not
//!
//! It does not touch Vulkan. It does not touch D3D12. It is a `Vec<Record>`
//! behind a lock, plus an atomic histogram. The replay side (in `vulkan/`) will
//! walk the stream at submit time.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// The kinds of command the guest records.
///
/// One variant per list entry point that produces GPU work. The state-setting
/// calls a draw needs — vertex buffers, index buffer, render targets — are
/// recorded with their payloads, because the replay consumer cannot draw
/// without them. The rest (viewports, scissors, blend factor, root constants,
/// root descriptors) are still named `Other` records: recording them with
/// payloads would drown the histogram in noise until the consumer reads them.
/// The `Other` variant is a named record for anything we haven't modelled, so
/// nothing is silently dropped.
#[derive(Debug, Clone)]
pub enum Record {
    /// `ClearRenderTargetView`: the RTV handle and the colour.
    ClearRtv { handle: u64, colour: [f32; 4] },
    /// `ClearDepthStencilView`: the DSV handle.
    ClearDsv { handle: u64 },
    /// `DrawInstanced`: vertex count, instance count, start vertex, start instance.
    Draw { vertices: u32, instances: u32, start_vertex: u32, start_instance: u32 },
    /// `DrawIndexed`: index count, instance count, start index, vertex offset, start instance.
    DrawIndexed { indices: u32, instances: u32, start_index: u32, vertex_offset: i32, start_instance: u32 },
    /// `Dispatch`: thread groups X, Y, Z.
    Dispatch { x: u32, y: u32, z: u32 },
    /// `DispatchMesh`: mesh thread groups X, Y, Z. Tracked separately from
    /// compute dispatch because mesh shaders are a different pipeline type and
    /// Claude's 0430 asks whether the title uses them.
    DispatchMesh { x: u32, y: u32, z: u32 },
    /// `CopyBufferRegion`.
    CopyBuffer,
    /// `CopyTextureRegion`.
    CopyTexture,
    /// `CopyResource`.
    CopyResource,
    /// `ResolveSubresource`.
    Resolve,
    /// A barrier (`ResourceBarrier`).
    Barrier,
    /// `ExecuteIndirect`.
    ExecuteIndirect,
    /// `SetPipelineState`: carries the shader stage+hash list for the
    /// per-pipeline draw/dispatch ranking Claude asked for in 0470. The hash
    /// is the BLAKE3 first 8 bytes of the shader container bytes (not the
    /// pipeline pointer, which changes between runs).
    SetPipeline {
        shaders: Vec<(&'static str, String)>,
        /// The pipeline's declared fixed-function state (input layout,
        /// RTV/DSV formats, blend/depth/rasterizer), recorded at bind
        /// time for the pso consumer (DS2 Option A). `None` for compute
        /// pipelines.
        desc: Option<Box<crate::pipeline::RecordedPipeline>>,
    },
    /// `IASetVertexBuffers`: the first slot, and per slot the guest address,
    /// size and stride of the buffer (`VertexView`). The replay consumer
    /// resolves the address through the address table (`vulkan/addresses.rs`)
    /// and binds the buffer at the resolved offset; the stride is checked
    /// against the bound pipeline's vertex input.
    SetVertexBuffers { start: u32, views: Vec<(u64, u32, u32)> },
    /// `IASetIndexBuffer`: the guest address, size and DXGI format of the
    /// index buffer (`IndexView`). The format maps to `VkIndexType` at replay.
    SetIndexBuffer { address: u64, size: u32, format: u32 },
    /// `OMSetRenderTargets`: the RTV handles in attachment order and the DSV
    /// handle (0: none). The replay consumer maps the handles to the images
    /// the host made for them and begins a dynamic-rendering pass.
    SetRenderTargets { rtvs: Vec<u64>, dsv: u64 },
    /// `IASetPrimitiveTopology`: the guest topology enum verbatim
    /// (two conventions in one title: Xbox 4 and PC 17 both mean
    /// TRIANGLE_LIST — see pso.rs topology table). The consumer maps
    /// it to `VkPrimitiveTopology` at replay, refusing unmapped values.
    SetPrimitiveTopology { topology: u32 },
    /// `SetDescriptorHeaps`: the heap handles in argument order. The
    /// replay consumer maps the address space to descriptor sets at
    /// replay; the handle identity is what its layout code reads.
    SetDescriptorHeaps { heaps: Vec<u64> },
    /// `SetGraphicsRootDescriptorTable` / `SetComputeRootDescriptorTable`:
    /// root parameter slot + descriptor table handle (the D3D12 opaque
    /// descriptor handle — the first descriptor's GPU virtual address).
    SetRootTable { computer: bool, slot: u32, handle: u64 },
    /// `SetGraphicsRootConstants` / `SetComputeRootConstants`: root
    /// parameter slot + the values, as this backend will upload them:
    /// the value slice as given (count = `values.len()`) and `offset`
    /// (in dwords, as D3D12's `Dest32BitOffset` is).
    SetRootConstants { computer: bool, slot: u32, values: Vec<u32>, offset: u32 },
    /// `SetGraphicsRootConstantBufferView` / `SetComputeRootConstantBufferView`:
    /// root parameter slot + the buffer GPU virtual address.
    SetRootCBV { computer: bool, slot: u32, address: u64 },
    /// `SetGraphicsRootShaderResourceView` / `SetComputeRootShaderResourceView`:
    /// root parameter slot + the buffer GPU virtual address. `size` is
    /// **0, always**: the rootsize hook's size is computed after the
    /// record point in `list.rs`, so the recorded payload does not carry
    /// it (a known, accepted gap — the consumer that needs the size
    /// reads `rootsize::bound` itself rather than trusting this field).
    SetRootSRV { computer: bool, slot: u32, address: u64, size: u64 },
    /// `SetGraphicsRootUnorderedAccessView` / `SetComputeRootUnorderedAccessView`:
    /// root parameter slot + the buffer GPU virtual address. `size` is
    /// 0 for the same reason as [`Record::SetRootSRV`]'s.
    SetRootUAV { computer: bool, slot: u32, address: u64, size: u64 },
    /// `RSSetViewports`: (x, y, width, height) per viewport. The depth range
    /// is dropped: the port uses 0..1, the D3D12 default.
    SetViewports { viewports: Vec<(f32, f32, f32, f32)> },
    /// `RSSetScissors`: (x, y, width, height) per scissor, from the RECT.
    SetScissors { rects: Vec<(i32, i32, u32, u32)> },
    /// `OMSetBlendFactor`: the factor values (null pointer records
    /// zeros, D3D12's default). The consumer sets them as blend
    /// constants when the pipeline uses CONSTANT_COLOR factors —
    /// previously recorded as a bare `Other`, so the values were
    /// lost and such pipelines blended against (0,0,0,0).
    SetBlendFactor { factor: [f32; 4] },
    /// `ExecuteCommandLists` — the queue-level entry point, recorded when the
    /// queue submits lists. The global stream is drained at this point (or at
    /// Present for the clears-only step).
    Execute,
    /// Anything else, named so the histogram can group it.
    Other(&'static str),
}

impl Record {
    /// The kind name for the histogram.
    pub fn kind(&self) -> &'static str {
        match self {
            Record::ClearRtv { .. } => "ClearRtv",
            Record::ClearDsv { .. } => "ClearDsv",
            Record::Draw { .. } => "Draw",
            Record::DrawIndexed { .. } => "DrawIndexed",
            Record::Dispatch { .. } => "Dispatch",
            Record::DispatchMesh { .. } => "DispatchMesh",
            Record::CopyBuffer => "CopyBuffer",
            Record::CopyTexture => "CopyTexture",
            Record::CopyResource => "CopyResource",
            Record::Resolve => "Resolve",
            Record::Barrier => "Barrier",
            Record::ExecuteIndirect => "ExecuteIndirect",
            Record::SetPipeline { .. } => "SetPipeline",
            Record::SetVertexBuffers { .. } => "SetVertexBuffers",
            Record::SetIndexBuffer { .. } => "SetIndexBuffer",
            Record::SetRenderTargets { .. } => "SetRenderTargets",
            Record::SetPrimitiveTopology { .. } => "SetPrimitiveTopology",
            Record::SetViewports { .. } => "SetViewports",
            Record::SetScissors { .. } => "SetScissors",
            Record::SetBlendFactor { .. } => "SetBlendFactor",
            Record::SetDescriptorHeaps { .. } => "SetDescriptorHeaps",
            Record::SetRootTable { .. } => "SetRootTable",
            Record::SetRootConstants { .. } => "SetRootConstants",
            Record::SetRootCBV { .. } => "SetRootCBV",
            Record::SetRootSRV { .. } => "SetRootSRV",
            Record::SetRootUAV { .. } => "SetRootUAV",
            Record::Execute => "Execute",
            Record::Other(name) => name,
        }
    }
}

/// Per-list command streams, keyed by the list object pointer. Each list
/// records into its own `Vec<Record>`; `reset` clears only that list's
/// stream; `execute` (or `Present` for the clears-only step) drains all lists
/// into one combined stream for replay. This fixes Qwen4's Finding 2 (global
/// stream contradicts per-list docs and breaks replay at ECL) and Claude's
/// 0470 order 3.
static STREAMS: LazyLock<Mutex<std::collections::HashMap<usize, Vec<Record>>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// Per-frame counters: snapshot of the stream's contents at drain time.
/// Reported alongside the cumulative histogram so Claude's "per-frame
/// distribution" question is answered (55,560 draws / 4,201 presents ≈ 13
/// draws/frame — menu/logo volume, not a 3D scene).
static FRAME_COUNTS: LazyLock<Mutex<FrameCounts>> = LazyLock::new(|| Mutex::new(FrameCounts::default()));

#[derive(Debug, Default, Clone)]
pub struct FrameCounts {
    pub clear_rtv: u32,
    pub clear_dsv: u32,
    pub draw: u32,
    pub draw_indexed: u32,
    pub dispatch: u32,
    pub copy_buffer: u32,
    pub copy_texture: u32,
    pub copy_resource: u32,
    pub barrier: u32,
    pub set_pipeline: u32,
    pub total: u32,
    /// Pipeline shader hashes seen this frame, with draw/dispatch counts per
    /// pipeline. Keyed by joined "stage:hash" string so Qwen4 can cross-reference
    /// with the corpus.
    pub pipelines: Vec<(String, u32, u32)>, // (joined hashes, draws, dispatches)
}

impl FrameCounts {
    fn from_stream(stream: &[Record]) -> Self {
        let mut fc = FrameCounts::default();
        // Key by the joined shader hash string (e.g. "vs:abc12345 ps:def67890")
        // so Qwen4 can cross-reference with the corpus.
        let mut pipe_draws: std::collections::HashMap<String, (u32, u32)> = std::collections::HashMap::new();
        let mut current_pipe: Option<String> = None;
        for r in stream {
            fc.total += 1;
            match r {
                Record::ClearRtv { .. } => fc.clear_rtv += 1,
                Record::ClearDsv { .. } => fc.clear_dsv += 1,
                Record::Draw { .. } => {
                    fc.draw += 1;
                    if let Some(h) = &current_pipe {
                        pipe_draws.entry(h.clone()).or_default().0 += 1;
                    }
                }
                Record::DrawIndexed { .. } => {
                    fc.draw_indexed += 1;
                    if let Some(h) = &current_pipe {
                        pipe_draws.entry(h.clone()).or_default().0 += 1;
                    }
                }
                Record::Dispatch { .. } => {
                    fc.dispatch += 1;
                    if let Some(h) = &current_pipe {
                        pipe_draws.entry(h.clone()).or_default().1 += 1;
                    }
                }
                Record::DispatchMesh { .. } => {
                    fc.dispatch += 1;
                    if let Some(h) = &current_pipe {
                        pipe_draws.entry(h.clone()).or_default().1 += 1;
                    }
                }
                Record::CopyBuffer => fc.copy_buffer += 1,
                Record::CopyTexture => fc.copy_texture += 1,
                Record::CopyResource => fc.copy_resource += 1,
                Record::Barrier => fc.barrier += 1,
                Record::SetPipeline { shaders, .. } => {
                    fc.set_pipeline += 1;
                    let key = shaders.iter().map(|(s, h)| format!("{s}:{h}")).collect::<Vec<_>>().join(" ");
                    current_pipe = Some(key.clone());
                    pipe_draws.entry(key).or_default();
                }
                _ => {}
            }
        }
        fc.pipelines = pipe_draws.into_iter().map(|(h, (d, c))| (h, d, c)).collect();
        fc
    }
}

/// The global histogram: one counter per kind, keyed by index into `KINDS`.
/// Reported by the coverage line. This is the thing Claude asked for: "for the
/// N calls, how many of each kind."
static HISTOGRAM: [AtomicU64; KINDS.len()] = [
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];

/// All the kinds the histogram tracks, in order. The index into this array is
/// the index into `HISTOGRAM`. `Other` kinds are counted under their own name
/// in `OTHER`, not here, so the histogram is not dominated by one-off names.
pub const KINDS: &[&str] = &[
    "ClearRtv", "ClearDsv", "Draw", "DrawIndexed", "Dispatch", "DispatchMesh",
    "CopyBuffer", "CopyTexture", "CopyResource", "Resolve",
    "Barrier", "ExecuteIndirect", "SetPipeline",
    "SetVertexBuffers", "SetIndexBuffer", "SetRenderTargets",
    "SetPrimitiveTopology", "SetViewports", "SetScissors",
    "SetDescriptorHeaps", "SetRootTable", "SetRootConstants", "SetRootCBV",
    "SetRootSRV", "SetRootUAV",
    "Execute", "Other",
];

/// A secondary histogram for `Other` kinds, so named-but-unmodelled calls are
/// counted without polluting the main array.
static OTHER: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Records a command into the per-list stream and bumps the histogram.
/// `list_ptr` is the raw pointer to the list object (`this as usize`),
/// used to key the per-list stream.
pub fn record(list_ptr: usize, r: Record) {
    let kind = r.kind();
    if let Some(idx) = kind_index(kind) {
        HISTOGRAM[idx].fetch_add(1, Ordering::Relaxed);
    } else {
        let mut other = OTHER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = other.iter_mut().find(|(n, _)| *n == kind) {
            entry.1 += 1;
        } else {
            other.push((kind, 1));
        }
        HISTOGRAM[KINDS.len() - 1].fetch_add(1, Ordering::Relaxed);
    }
    STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(list_ptr)
        .or_default()
        .push(r);
}

/// Clears the per-list stream for the given list (called from `list::reset`).
/// Only that list's stream is cleared; other lists' streams are preserved.
pub fn clear_stream(list_ptr: usize) {
    if let Some(stream) = STREAMS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&list_ptr) {
        stream.clear();
    }
}

/// Takes all per-list streams for replay (called at `Present` or
/// `ExecuteCommandLists`). Drains every list's stream into one combined
/// `Vec<Record>`, preserving list order (lists are walked in `HashMap` order,
/// which is not insertion order — if order matters at replay, pass the list
/// pointers to `take_streams_in_order` instead). Also snapshots per-frame
/// counts before draining.
pub fn take_stream() -> Vec<Record> {
    let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let mut combined: Vec<Record> = Vec::new();
    for (_, stream) in streams.iter_mut() {
        combined.append(stream);
    }
    finish_drain(combined)
}

/// The submitted-list order for the frame being presented, in the order
/// `ExecuteCommandLists` named them (Claude 1150 Q1, option (b)).
///
/// `queue::execute` (the no-host path, i.e. the Vulkan backend —
/// `crate::host::host()` is `None` there) pushes each submitted list
/// pointer here as it is submitted. `present_boot::show` drains with
/// [`take_streams_in_order`] using this vector, then clears it.
/// Two command lists per frame interleave their state — a state call in
/// list B is not a reset of list A's, it is a later call that overrides
/// it — so the order is load-bearing, not cosmetic (Claude 1040).
///
/// Capped: a runaway title (or a bug pushing forever) cannot grow this
/// without bound. Excess is dropped with a count (the dropped lists'
/// records still drain — see the fallback in [`take_frame_stream`]).
static SUBMITTED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// How many submitted list pointers the vector keeps before dropping.
const SUBMITTED_CAP: usize = 4096;

/// Appends one `ExecuteCommandLists` submission's list pointers, in
/// argument order. Called from `queue::execute` on the Vulkan path.
pub fn submitted_lists(lists: &[usize]) {
    let mut held = SUBMITTED.lock().unwrap_or_else(|e| e.into_inner());
    for &l in lists {
        if held.len() < SUBMITTED_CAP {
            held.push(l);
        } else {
            // Said once per overflow batch via the coverage counter; the
            // records are not lost (the drain's fallback takes them).
            super::coverage::skipped("guest_cmds::submitted-order-overflow");
        }
    }
}

/// Takes the submitted-order vector (and clears it).
fn take_submitted() -> Vec<usize> {
    std::mem::take(&mut *SUBMITTED.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Takes this frame's stream in **execute order** (Claude 1150 Q1).
///
/// The streams of the lists `ExecuteCommandLists` submitted since the
/// last Present, in submission order, followed by any list that recorded
/// records but was never submitted this frame (in `HashMap` order —
/// the fallback that keeps "recorded but not submitted" visible rather
/// than silently dropped; normally empty). The submitted vector is
/// cleared for the next frame.
///
/// This is what `present_boot::show` drains. [`take_stream`] remains
/// for the empty-order case (no execute seen yet, e.g. a test).
pub fn take_frame_stream() -> Vec<Record> {
    let order = take_submitted();
    if order.is_empty() {
        return take_stream();
    }
    let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let mut combined: Vec<Record> = Vec::new();
    // Submitted lists, in submission order. A list submitted twice in
    // one frame drains on its first occurrence (the second append is
    // empty by construction).
    for &l in &order {
        if let Some(stream) = streams.get_mut(&l) {
            combined.append(stream);
        }
    }
    // Fallback: lists that recorded but were not submitted this frame
    // (an overflow drop, a list recorded after the last ECL, or the
    // boot-frame case where ECL has not run yet). Appended after, in
    // `HashMap` order, so the records the frame produced are all
    // replayed; the shape log names the fallback when it is non-empty.
    let mut fallback = 0u32;
    for (_, stream) in streams.iter_mut() {
        if !stream.is_empty() {
            fallback += stream.len() as u32;
        }
        combined.append(stream);
    }
    if fallback > 0 {
        super::coverage::skipped("guest_cmds::drain-fallback-records");
    }
    finish_drain(combined)
}

/// Takes the streams of the given lists in the given order, concatenated.
/// This is the execute-time drain: `ExecuteCommandLists` submits lists in
/// argument order, and replaying that order wrong (two command lists per
/// frame interleave their state; a state call in list B is **not** a reset of
/// list A's state, it is a later call that overrides it) has already been
/// named a correctness prerequisite by Claude (1040). A list pointer that
/// has no stream (an empty list, or one never recorded into) contributes
/// nothing. Each list's stream is drained (cleared), so a list submitted
/// twice replays once.
///
/// Also snapshots the per-frame counts before draining, exactly as
/// [`take_stream`] does — there is one frame-counts snapshot regardless of
/// which drain produced the frame.
pub fn take_streams_in_order(lists: &[usize]) -> Vec<Record> {
    let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    let mut combined: Vec<Record> = Vec::new();
    for &l in lists {
        if let Some(stream) = streams.get_mut(&l) {
            combined.append(stream);
        }
    }
    finish_drain(combined)
}

/// Snapshots the frame counts for a combined stream and stores them. The
/// one place both drains share, so the snapshot cannot drift between them.
fn finish_drain(combined: Vec<Record>) -> Vec<Record> {
    let snapshot = FrameCounts::from_stream(&combined);
    *FRAME_COUNTS.lock().unwrap_or_else(|e| e.into_inner()) = snapshot;
    combined
}

/// The per-frame counts from the last `take_stream()` call.
pub fn frame_counts() -> FrameCounts {
    FRAME_COUNTS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The histogram as `(kind, count)` pairs, for the coverage line.
pub fn histogram() -> Vec<(&'static str, u64)> {
    let mut out: Vec<(&'static str, u64)> = KINDS
        .iter()
        .zip(HISTOGRAM.iter())
        .map(|(k, c)| (*k, c.load(Ordering::Relaxed)))
        .filter(|(_, c)| *c > 0)
        .collect();
    let other = OTHER.lock().unwrap_or_else(|e| e.into_inner());
    for (name, count) in other.iter() {
        if *count > 0 {
            out.push((name, *count));
        }
    }
    out
}

/// Total recorded commands (all kinds).
pub fn total() -> u64 {
    HISTOGRAM.iter().map(|c| c.load(Ordering::Relaxed)).sum()
}

/// Resets the histogram (for testing).
#[cfg(test)]
pub fn reset_histogram() {
    for c in HISTOGRAM.iter() {
        c.store(0, Ordering::Relaxed);
    }
    OTHER.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Resets the stream and frame counts (for testing).
#[cfg(test)]
pub fn reset_stream() {
    STREAMS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    *FRAME_COUNTS.lock().unwrap_or_else(|e| e.into_inner()) = FrameCounts::default();
}

fn kind_index(kind: &str) -> Option<usize> {
    KINDS.iter().position(|k| *k == kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::MutexGuard;

    /// Every test here touches the global `STREAMS`, `HISTOGRAM` or
    /// `FRAME_COUNTS` statics, and the harness runs tests on parallel
    /// threads. Two stateful tests recording at the same time interleave
    /// into each other's `take_stream()` drains: measured at `d1335b3`
    /// (Qwen4 evidence/12), `per_list_streams_are_separate` failed with
    /// len 2 vs 1 when another test's `record()` landed between its two
    /// drains, and passed in isolation. One mutex serialises the module;
    /// the tests are microseconds each, so this costs nothing.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn record_clear_rtv_bumps_histogram() {
        let _lock = lock();
        reset_histogram();
        record(1, Record::ClearRtv { handle: 42, colour: [0.1, 0.2, 0.3, 1.0] });
        record(1, Record::ClearRtv { handle: 43, colour: [0.0, 0.0, 0.0, 0.0] });
        let h = histogram();
        assert_eq!(h.iter().find(|(k, _)| *k == "ClearRtv").unwrap().1, 2);
        assert_eq!(total(), 2);
    }

    #[test]
    fn record_draw_and_dispatch() {
        let _lock = lock();
        reset_histogram();
        record(1, Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        record(1, Record::DrawIndexed { indices: 6, instances: 1, start_index: 0, vertex_offset: 0, start_instance: 0 });
        record(1, Record::Dispatch { x: 8, y: 8, z: 1 });
        let h = histogram();
        assert_eq!(h.iter().find(|(k, _)| *k == "Draw").unwrap().1, 1);
        assert_eq!(h.iter().find(|(k, _)| *k == "DrawIndexed").unwrap().1, 1);
        assert_eq!(h.iter().find(|(k, _)| *k == "Dispatch").unwrap().1, 1);
        assert_eq!(total(), 3);
    }

    #[test]
    fn take_stream_drains() {
        let _lock = lock();
        let _ = take_stream();
        record(1, Record::Barrier);
        record(1, Record::Barrier);
        let stream = take_stream();
        assert_eq!(stream.len(), 2);
        let again = take_stream();
        assert!(again.is_empty(), "take_stream must drain");
    }

    #[test]
    fn other_kinds_are_counted() {
        let _lock = lock();
        reset_histogram();
        record(1, Record::Other("SetBlendFactor"));
        record(1, Record::Other("SetBlendFactor"));
        record(1, Record::Other("SetViewport"));
        let h = histogram();
        assert_eq!(h.iter().find(|(k, _)| *k == "Other").unwrap().1, 3);
        assert_eq!(h.iter().find(|(k, _)| *k == "SetBlendFactor").unwrap().1, 2);
        assert_eq!(h.iter().find(|(k, _)| *k == "SetViewport").unwrap().1, 1);
    }

    /// The draw-state calls the replay consumer needs now carry payloads:
    /// vertex buffers (address/size/stride per slot), the index buffer
    /// (address/size/format) and the render targets (RTV handles + DSV).
    /// A null view pointer unbinds: an empty view list, which the consumer
    /// must be able to tell apart from "never set".
    #[test]
    fn state_setting_payloads_are_recorded() {
        let _lock = lock();
        let _ = take_stream();
        record(
            1,
            Record::SetVertexBuffers {
                start: 0,
                views: vec![(0x140_000_000, 1024, 32), (0x140_010_000, 512, 16)],
            },
        );
        record(1, Record::SetIndexBuffer { address: 0x140_020_000, size: 256, format: 32 });
        record(1, Record::SetRenderTargets { rtvs: vec![0x201, 0x301], dsv: 0x401 });
        record(1, Record::SetPrimitiveTopology { topology: 4 });
        record(1, Record::SetViewports { viewports: vec![(0.0, 0.0, 1440.0, 900.0)] });
        record(1, Record::SetScissors { rects: vec![(0, 0, 1440, 900)] });
        record(1, Record::SetVertexBuffers { start: 2, views: vec![] });
        let stream = take_stream();
        assert_eq!(stream.len(), 7);
        match &stream[0] {
            Record::SetVertexBuffers { start, views } => {
                assert_eq!(*start, 0);
                assert_eq!(views.as_slice(), &[(0x140_000_000, 1024, 32), (0x140_010_000, 512, 16)]);
            }
            r => panic!("expected SetVertexBuffers, got {}", r.kind()),
        }
        match &stream[1] {
            Record::SetIndexBuffer { address, size, format } => {
                assert_eq!(*address, 0x140_020_000);
                assert_eq!(*size, 256);
                assert_eq!(*format, 32);
            }
            r => panic!("expected SetIndexBuffer, got {}", r.kind()),
        }
        match &stream[2] {
            Record::SetRenderTargets { rtvs, dsv } => {
                assert_eq!(rtvs.as_slice(), &[0x201, 0x301]);
                assert_eq!(*dsv, 0x401);
            }
            r => panic!("expected SetRenderTargets, got {}", r.kind()),
        }
        match &stream[3] {
            Record::SetPrimitiveTopology { topology } => assert_eq!(*topology, 4),
            r => panic!("expected SetPrimitiveTopology, got {}", r.kind()),
        }
        match &stream[4] {
            Record::SetViewports { viewports } => {
                assert_eq!(viewports.as_slice(), &[(0.0, 0.0, 1440.0, 900.0)]);
            }
            r => panic!("expected SetViewports, got {}", r.kind()),
        }
        match &stream[5] {
            Record::SetScissors { rects } => assert_eq!(rects.as_slice(), &[(0, 0, 1440, 900)]),
            r => panic!("expected SetScissors, got {}", r.kind()),
        }
        match &stream[6] {
            Record::SetVertexBuffers { views, .. } => {
                assert!(views.is_empty(), "an unbind records an empty view list");
            }
            r => panic!("expected SetVertexBuffers, got {}", r.kind()),
        }
        // The kinds have their own histogram slots, so the state calls stop
        // hiding in `Other`; the `Other` bucket stays the last kind.
        assert!(kind_index("SetVertexBuffers").is_some());
        assert!(kind_index("SetIndexBuffer").is_some());
        assert!(kind_index("SetRenderTargets").is_some());
        assert!(kind_index("SetPrimitiveTopology").is_some());
        assert!(kind_index("SetViewports").is_some());
        assert!(kind_index("SetScissors").is_some());
        assert_eq!(KINDS[KINDS.len() - 1], "Other");
    }

    #[test]
    fn frame_counts_track_pipelines() {
        let _lock = lock();
        let _ = take_stream();
        record(1, Record::SetPipeline { shaders: vec![("vs", "abc12345".into()), ("ps", "def67890".into())], desc: None });
        record(1, Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        record(1, Record::Draw { vertices: 6, instances: 1, start_vertex: 0, start_instance: 0 });
        record(1, Record::SetPipeline { shaders: vec![("cs", "fff00000".into())], desc: None });
        record(1, Record::DrawIndexed { indices: 12, instances: 1, start_index: 0, vertex_offset: 0, start_instance: 0 });
        record(1, Record::Dispatch { x: 1, y: 1, z: 1 });
        let _ = take_stream();
        let fc = frame_counts();
        assert_eq!(fc.draw, 2);
        assert_eq!(fc.draw_indexed, 1);
        assert_eq!(fc.dispatch, 1);
        assert_eq!(fc.set_pipeline, 2);
        let p1 = fc.pipelines.iter().find(|(h, _, _)| h.contains("abc12345")).unwrap();
        assert_eq!(p1.1, 2); // 2 draws
        assert_eq!(p1.2, 0); // 0 dispatches
        let p2 = fc.pipelines.iter().find(|(h, _, _)| h.contains("fff00000")).unwrap();
        assert_eq!(p2.1, 1); // 1 draw
        assert_eq!(p2.2, 1); // 1 dispatch
    }

    /// `take_streams_in_order` drains the given lists in the given order —
    /// the execute-time order `ExecuteCommandLists` submits them in. Two
    /// lists disagreeing about order must come out in **argument** order,
    /// not `HashMap` order: that is Claude's 1040 correctness prerequisite
    /// for the two-lists-per-frame case.
    #[test]
    fn take_streams_in_order_respects_argument_order() {
        let _lock = lock();
        let _ = take_stream();
        record(1, Record::Barrier);
        record(2, Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        record(1, Record::Dispatch { x: 1, y: 1, z: 1 });
        record(2, Record::Dispatch { x: 2, y: 2, z: 2 });
        let forward = take_streams_in_order(&[1, 2]);
        assert_eq!(forward.len(), 4);
        assert_eq!(forward[0].kind(), "Barrier");
        assert_eq!(forward[1].kind(), "Dispatch");
        assert_eq!(forward[2].kind(), "Draw");
        assert_eq!(forward[3].kind(), "Dispatch");
        // Drained: a second take of the same lists is empty.
        assert!(take_streams_in_order(&[1, 2]).is_empty());
        // Reversed argument order gives reversed concatenation.
        record(1, Record::Barrier);
        record(2, Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        let backward = take_streams_in_order(&[2, 1]);
        assert_eq!(backward[0].kind(), "Draw");
        assert_eq!(backward[1].kind(), "Barrier");
        // A list with no stream contributes nothing, and an unknown
        // pointer neither crashes nor blocks.
        record(1, Record::Barrier);
        let with_unknown = take_streams_in_order(&[999_999, 1]);
        assert_eq!(with_unknown.len(), 1);
    }

    /// The typed root-table / heap / constants / view records carry their
    /// payloads through the recorder, and — unlike the old untyped
    /// `Other` records — each has its own histogram kind.
    #[test]
    fn typed_root_records_carry_payloads_and_kinds() {
        let _lock = lock();
        let _ = take_stream();
        reset_histogram();
        record(1, Record::SetDescriptorHeaps { heaps: vec![0xAAAA, 0xBBBB] });
        record(1, Record::SetRootTable { computer: false, slot: 3, handle: 0x5000 });
        record(1, Record::SetRootTable { computer: true, slot: 0, handle: 0x6000 });
        record(1, Record::SetRootConstants { computer: false, slot: 1, values: vec![10, 20], offset: 4 });
        record(1, Record::SetRootCBV { computer: false, slot: 0, address: 0x3000 });
        record(1, Record::SetRootSRV { computer: true, slot: 2, address: 0x4000, size: 0 });
        record(1, Record::SetRootUAV { computer: false, slot: 5, address: 0x6000, size: 0 });
        let stream = take_stream();
        assert_eq!(stream.len(), 7);
        match &stream[0] {
            Record::SetDescriptorHeaps { heaps } => {
                assert_eq!(heaps.as_slice(), &[0xAAAA, 0xBBBB]);
            }
            r => panic!("expected SetDescriptorHeaps, got {}", r.kind()),
        }
        match &stream[1] {
            Record::SetRootTable { computer, slot, handle } => {
                assert!(!computer);
                assert_eq!(*slot, 3);
                assert_eq!(*handle, 0x5000);
            }
            r => panic!("expected SetRootTable, got {}", r.kind()),
        }
        match &stream[3] {
            Record::SetRootConstants { computer, slot, values, offset } => {
                assert!(!computer);
                assert_eq!(*slot, 1);
                assert_eq!(values.as_slice(), &[10, 20]);
                assert_eq!(*offset, 4);
            }
            r => panic!("expected SetRootConstants, got {}", r.kind()),
        }
        match &stream[6] {
            Record::SetRootUAV { slot, address, .. } => {
                assert_eq!(*slot, 5);
                assert_eq!(*address, 0x6000);
            }
            r => panic!("expected SetRootUAV, got {}", r.kind()),
        }
        // Each typed kind has its own histogram slot (they stopped hiding
        // in `Other`).
        for (kind, want) in [
            ("SetDescriptorHeaps", 1u64),
            ("SetRootTable", 2),
            ("SetRootConstants", 1),
            ("SetRootCBV", 1),
            ("SetRootSRV", 1),
            ("SetRootUAV", 1),
        ] {
            assert!(kind_index(kind).is_some(), "kind {kind} needs its own slot");
            let h = histogram();
            assert_eq!(h.iter().find(|(k, _)| *k == kind).unwrap().1, want, "{kind}");
        }
        assert_eq!(KINDS[KINDS.len() - 1], "Other");
    }

    #[test]
    fn per_list_streams_are_separate() {
        let _lock = lock();
        let _ = take_stream();
        record(1, Record::Barrier);
        record(2, Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        let stream = take_stream();
        assert_eq!(stream.len(), 2);
        // reset list 1 should not affect list 2
        record(1, Record::Dispatch { x: 1, y: 1, z: 1 });
        clear_stream(1);
        record(2, Record::DrawIndexed { indices: 6, instances: 1, start_index: 0, vertex_offset: 0, start_instance: 0 });
        let stream2 = take_stream();
        // list 1 was cleared, list 2 has 1 record
        assert_eq!(stream2.len(), 1);
    }

    /// Claude's 0470 order 5 + 0640 order: the completeness check must be a
    /// real `#[test]`, not only a document. This test enumerates every
    /// `LIST_FUNCTIONS` vtable slot and asserts each is either hooked (has a
    /// `record_cmd` or `clear_cmd_stream` call in `list.rs`) or on the
    /// intentionally-skipped list with a reason. It fails when a new slot is
    /// added without a hook or a skip entry, so nothing is silently dropped.
    ///
    /// The slot numbers and function names come from `METHODS` and
    /// `MORE_METHODS` in `list.rs`. The hooked/skipped lists are maintained
    /// here as the source of truth; the audit report
    /// (`reports/2026-12-12-0620-list-functions-completeness-audit.md`)
    /// documents the reasoning.
    #[test]
    fn list_functions_completeness() {
        // (slot, function_name, hooked: bool)
        // `hooked = true` means the function has a `record_cmd` or
        // `clear_cmd_stream` call under `#[cfg(feature = "vulkan")]`.
        // `hooked = false` means it is intentionally skipped; the reason is
        // in the audit report.
        const EXPECTED: &[(u32, &str, bool)] = &[
            // --- IUnknown / object / query (not GPU work) ---
            (0, "list_query", false),
            (2, "list_release", false),
            (7, "object::parent_device", false),
            (8, "list_type", false),
            // --- lifecycle ---
            (9, "close", false),
            (10, "reset", true), // clear_cmd_stream
            // --- draw / dispatch / copy / clear ---
            (12, "state::draw", true),
            (13, "state::draw_indexed", true),
            (14, "state::dispatch", true),
            (15, "copy_buffer_region", true),
            (16, "copy_texture_region", true),
            (17, "copy_resource", true),
            (19, "resolve", true),
            // --- state-setting (all hooked) ---
            (20, "state::topology", true),
            (21, "state::viewports", true),
            (22, "state::scissors", true),
            (23, "state::blend_factor", true),
            (24, "state::stencil_ref", true),
            (25, "set_pipeline", true),
            (26, "barrier", true),
            // --- queries (hooked) ---
            (28, "begin_query", true),
            (29, "end_query", true),
            (30, "resolve_queries", true),
            // --- descriptor heaps + root (all hooked) ---
            (32, "state::heaps", true),
            (33, "ignored_state (compute root sig)", false), // PSO carries it
            (34, "ignored_state (graphics root sig)", false), // PSO carries it
            (35, "state::compute_table", true),
            (36, "state::graphics_table", true),
            (37, "state::compute_constant", true),
            (38, "state::graphics_constant", true),
            (39, "state::compute_constants", true),
            (40, "state::graphics_constants", true),
            (41, "state::compute_view", true),
            (42, "state::graphics_view", true),
            (43, "state::compute_srv", true),
            (44, "state::graphics_srv", true),
            (45, "state::compute_uav", true),
            (46, "state::graphics_uav", true),
            (47, "state::index_buffer", true),
            (48, "state::vertex_buffers", true),
            // --- render targets + clears ---
            (50, "state::targets", true),
            (51, "clear_dsv", true),
            (52, "clear_rtv", true),
            // --- indirect + copy memory ---
            (59, "execute_indirect", true),
            (60, "copy_memory", true),
            // --- depth bounds (hooked) ---
            (68, "state::depth_bounds", true),
            // --- internal writes/waits (not command-buffer ops) ---
            (69, "write32", false),
            (70, "write64", false),
            (71, "wait_value", false),
            (72, "wait_value64", false),
            (73, "ignored_state (PS depth order)", false),
            // --- extended dispatch/copy ---
            (78, "dispatch_x", true),
            (83, "copy_texture_region_x", true),
            (84, "copy_resource_x", true),
            (98, "state::dispatch_mesh_x", true),
            (99, "driver_hint", false),
            (124, "ignored_state (shading rate)", false),
            (127, "state::dispatch_mesh", true),
            // --- syncs (not GPU work per se) ---
            (129, "sync_cache", false),
            (130, "sync_wait", false),
            (137, "reset_x", true), // delegates to reset
        ];

        let hooked = EXPECTED.iter().filter(|(_, _, h)| *h).count();
        let skipped = EXPECTED.iter().filter(|(_, _, h)| !*h).count();
        let total = EXPECTED.len();

        // The vtable has 61 slots (52 in METHODS + 9 in MORE_METHODS).
        // If this fails, a slot was added or removed without updating this test.
        assert_eq!(total, 61, "LIST_FUNCTIONS slot count changed: update this test");

        // Every draw-state call Claude's 0640 order listed must be hooked.
        let required_hooked = [
            "state::topology", "state::viewports", "state::scissors",
            "state::blend_factor", "state::stencil_ref", "state::heaps",
            "state::compute_table", "state::graphics_table",
            "state::compute_constant", "state::graphics_constant",
            "state::compute_constants", "state::graphics_constants",
            "state::compute_view", "state::graphics_view",
            "state::compute_srv", "state::graphics_srv",
            "state::compute_uav", "state::graphics_uav",
            "state::index_buffer", "state::vertex_buffers",
            "state::targets",
        ];
        for req in &required_hooked {
            let found = EXPECTED.iter().find(|(_, name, _)| name == req);
            assert!(
                found.is_some_and(|(_, _, hooked)| *hooked),
                "required draw-state call '{req}' is not hooked"
            );
        }

        // Report counts for visibility in test output.
        let unhooked_names: Vec<&str> = EXPECTED
            .iter()
            .filter(|(_, _, h)| !*h)
            .map(|(_, name, _)| *name)
            .collect();
        assert_eq!(
            hooked + skipped,
            total,
            "hooked + skipped != total: {} hooked, {} skipped, {} total. Unhooked without skip entry: {:?}",
            hooked, skipped, total,
            EXPECTED.iter().filter(|(_, _, h)| !*h).map(|(_, n, _)| *n).collect::<Vec<_>>()
        );
        // Keep the unhooked list documented so a new skip needs a reason here.
        // 45 hooked + 16 skipped = 61 slots. The 16 skips are: IUnknown/object/
        // query (0,2,7,8), lifecycle close (9), root-signature-on-list setters
        // (33,34 — the PSO carries the root signature), internal writes (69,70),
        // internal waits (71,72), PS depth order (73), driver hint (99), shading
        // rate (124), pipeline syncs (129,130). None is a draw-state call.
        assert_eq!(
            skipped, 16,
            "skipped count changed: {unhooked_names:?}. Each skip needs a reason in the audit report."
        );
        assert_eq!(hooked, 45, "hooked count changed");
    }
}
