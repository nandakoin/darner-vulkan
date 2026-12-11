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
/// One variant per list entry point that produces GPU work. State-setting calls
/// (viewports, scissors, blend factor, root constants) are not recorded yet —
/// they will be when the replay side needs them, and recording them now would
/// drown the histogram in noise. The `Other` variant is a named record for
/// anything we haven't modelled, so nothing is silently dropped.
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
    /// `SetPipelineState`: carries the pipeline object pointer as a cheap hash
    /// for the per-hash draw/dispatch ranking Claude asked for in 0380.
    SetPipeline { hash: usize },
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
            Record::Execute => "Execute",
            Record::Other(name) => name,
        }
    }
}

/// The per-frame command stream. This is a single global `Vec<Record>`, not
/// per-list — the title records multiple command lists per frame, but they
/// are submitted together at `ExecuteCommandLists` and the order within each
/// list is preserved (each list's calls are sequential on its own thread).
/// Concurrent lists would interleave, but the title's list-thread model uses
/// one thread per list and they record in sequence (verified by the per-frame
/// distribution being stable at 25 commands every frame).
///
/// NOT cleared on `list::reset` — accumulates across lists within a frame.
/// Only drained by `take_stream()` at Present (or ExecuteCommandLists when
/// the replay moves there per Claude's 0430 guidance).
static STREAM: Mutex<Vec<Record>> = Mutex::new(Vec::new());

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
    /// Pipeline hashes (as raw pointers) seen this frame, with draw/dispatch
    /// counts per hash. Claude's 0380 directive: log the shader/pipeline hash
    /// on every SetPipeline, with draw and dispatch counts per hash.
    pub pipelines: Vec<(usize, u32, u32)>, // (hash, draws, dispatches)
}

impl FrameCounts {
    fn from_stream(stream: &[Record]) -> Self {
        let mut fc = FrameCounts::default();
        let mut pipe_draws: std::collections::HashMap<usize, (u32, u32)> = std::collections::HashMap::new();
        let mut current_pipe: Option<usize> = None;
        for r in stream {
            fc.total += 1;
            match r {
                Record::ClearRtv { .. } => fc.clear_rtv += 1,
                Record::ClearDsv { .. } => fc.clear_dsv += 1,
                Record::Draw { .. } => {
                    fc.draw += 1;
                    if let Some(h) = current_pipe {
                        pipe_draws.entry(h).or_default().0 += 1;
                    }
                }
                Record::DrawIndexed { .. } => {
                    fc.draw_indexed += 1;
                    if let Some(h) = current_pipe {
                        pipe_draws.entry(h).or_default().0 += 1;
                    }
                }
                Record::Dispatch { .. } => {
                    fc.dispatch += 1;
                    if let Some(h) = current_pipe {
                        pipe_draws.entry(h).or_default().1 += 1;
                    }
                }
                Record::DispatchMesh { .. } => {
                    fc.dispatch += 1;
                    if let Some(h) = current_pipe {
                        pipe_draws.entry(h).or_default().1 += 1;
                    }
                }
                Record::CopyBuffer => fc.copy_buffer += 1,
                Record::CopyTexture => fc.copy_texture += 1,
                Record::CopyResource => fc.copy_resource += 1,
                Record::Barrier => fc.barrier += 1,
                Record::SetPipeline { hash } => {
                    fc.set_pipeline += 1;
                    current_pipe = Some(*hash);
                    pipe_draws.entry(*hash).or_default();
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
    AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
];

/// All the kinds the histogram tracks, in order. The index into this array is
/// the index into `HISTOGRAM`. `Other` kinds are counted under their own name
/// in `OTHER`, not here, so the histogram is not dominated by one-off names.
pub const KINDS: &[&str] = &[
    "ClearRtv", "ClearDsv", "Draw", "DrawIndexed", "Dispatch", "DispatchMesh",
    "CopyBuffer", "CopyTexture", "CopyResource", "Resolve",
    "Barrier", "ExecuteIndirect", "SetPipeline", "Execute", "Other",
];

/// A secondary histogram for `Other` kinds, so named-but-unmodelled calls are
/// counted without polluting the main array.
static OTHER: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Records a command into the per-frame stream and bumps the histogram.
pub fn record(r: Record) {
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
    STREAM.lock().unwrap_or_else(|e| e.into_inner()).push(r);
}

/// No-op: the stream is NOT cleared on `list::reset`. Multiple lists accumulate
/// into the same per-frame stream. The stream is drained only by `take_stream()`
/// at Present (or ExecuteCommandLists when the replay moves there).
pub fn clear_stream() {
    // Intentionally does nothing — see comment above.
}

/// Takes the current stream for replay (called at `Present`). Also snapshots
/// per-frame counts before draining.
pub fn take_stream() -> Vec<Record> {
    let mut stream = STREAM.lock().unwrap_or_else(|e| e.into_inner());
    let snapshot = FrameCounts::from_stream(&stream);
    *FRAME_COUNTS.lock().unwrap_or_else(|e| e.into_inner()) = snapshot;
    std::mem::take(&mut *stream)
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
    STREAM.lock().unwrap_or_else(|e| e.into_inner()).clear();
    *FRAME_COUNTS.lock().unwrap_or_else(|e| e.into_inner()) = FrameCounts::default();
}

fn kind_index(kind: &str) -> Option<usize> {
    KINDS.iter().position(|k| *k == kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_clear_rtv_bumps_histogram() {
        reset_histogram();
        record(Record::ClearRtv { handle: 42, colour: [0.1, 0.2, 0.3, 1.0] });
        record(Record::ClearRtv { handle: 43, colour: [0.0, 0.0, 0.0, 0.0] });
        let h = histogram();
        assert_eq!(h.iter().find(|(k, _)| *k == "ClearRtv").unwrap().1, 2);
        assert_eq!(total(), 2);
    }

    #[test]
    fn record_draw_and_dispatch() {
        reset_histogram();
        record(Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        record(Record::DrawIndexed { indices: 6, instances: 1, start_index: 0, vertex_offset: 0, start_instance: 0 });
        record(Record::Dispatch { x: 8, y: 8, z: 1 });
        let h = histogram();
        assert_eq!(h.iter().find(|(k, _)| *k == "Draw").unwrap().1, 1);
        assert_eq!(h.iter().find(|(k, _)| *k == "DrawIndexed").unwrap().1, 1);
        assert_eq!(h.iter().find(|(k, _)| *k == "Dispatch").unwrap().1, 1);
        assert_eq!(total(), 3);
    }

    #[test]
    fn take_stream_drains() {
        // Drain any leftover state first (clear_stream is a no-op now).
        let _ = take_stream();
        record(Record::Barrier);
        record(Record::Barrier);
        let stream = take_stream();
        assert_eq!(stream.len(), 2);
        let again = take_stream();
        assert!(again.is_empty(), "take_stream must drain");
    }

    #[test]
    fn other_kinds_are_counted() {
        reset_histogram();
        record(Record::Other("SetBlendFactor"));
        record(Record::Other("SetBlendFactor"));
        record(Record::Other("SetViewport"));
        let h = histogram();
        assert_eq!(h.iter().find(|(k, _)| *k == "Other").unwrap().1, 3);
        assert_eq!(h.iter().find(|(k, _)| *k == "SetBlendFactor").unwrap().1, 2);
        assert_eq!(h.iter().find(|(k, _)| *k == "SetViewport").unwrap().1, 1);
    }

    #[test]
    fn frame_counts_track_pipelines() {
        clear_stream();
        // Reset the stream by taking it.
        let _ = take_stream();
        record(Record::SetPipeline { hash: 0x1000 });
        record(Record::Draw { vertices: 3, instances: 1, start_vertex: 0, start_instance: 0 });
        record(Record::Draw { vertices: 6, instances: 1, start_vertex: 0, start_instance: 0 });
        record(Record::SetPipeline { hash: 0x2000 });
        record(Record::DrawIndexed { indices: 12, instances: 1, start_index: 0, vertex_offset: 0, start_instance: 0 });
        record(Record::Dispatch { x: 1, y: 1, z: 1 });
        let _ = take_stream();
        let fc = frame_counts();
        assert_eq!(fc.draw, 2);
        assert_eq!(fc.draw_indexed, 1);
        assert_eq!(fc.dispatch, 1);
        assert_eq!(fc.set_pipeline, 2);
        // Pipeline 0x1000: 2 draws, 0 dispatches
        // Pipeline 0x2000: 1 draw (indexed), 1 dispatch
        let p1 = fc.pipelines.iter().find(|(h, _, _)| *h == 0x1000).unwrap();
        assert_eq!(p1.1, 2); // 2 draws
        assert_eq!(p1.2, 0); // 0 dispatches
        let p2 = fc.pipelines.iter().find(|(h, _, _)| *h == 0x2000).unwrap();
        assert_eq!(p2.1, 1); // 1 draw
        assert_eq!(p2.2, 1); // 1 dispatch
    }
}
