//! Replay consumer scaffold: walks a drained command stream and says, per
//! frame, what the guest asked for and what the Vulkan host could execute.
//!
//! # What this is
//!
//! The recording side ([`super::guest_cmds`]) captures what the guest's
//! command lists called. This module is the first step of the replay side:
//! a pure walker that takes one drained frame's records, carries the state
//! a draw needs (pipeline, vertex/index buffer, render targets, topology,
//! viewport, scissor), and reports for every draw either that the state was
//! complete ("resolvable" — the rung below *drawn by Vulkan*, which needs
//! a consumer that submits) or exactly which state was missing.
//!
//! Missing-state reports go to [`super::coverage::skipped`] under stable
//! names (`replay::draw::no-pipeline` etc.), so the status line and the
//! work list carry them, and Claude's proof 4 ("how many records were
//! skipped, and why") is answered by the log instead of by hand.
//!
//! # What this is not
//!
//! It does not touch Vulkan and does not submit anything: at this rung
//! nothing is *drawn by Vulkan*, let alone *on screen via Vulkan*. A
//! "resolvable" draw is a draw the consumer could execute once it exists
//! (pipelines created on the device, vertex/index buffers bound through
//! [`super::addresses`], render targets matched to swapchain images).
//! Those rungs are the consumer's job; this scaffold says what is standing
//! in the way, frame after frame, with counts.
//!
//! # The frame dump
//!
//! With `DARNER_VULKAN_DUMP_FRAMES=<dir>` set, the first frame and every
//! frame whose shape changes (draws / dispatches / clears / pipelines) are
//! written to `<dir>` as ordered record lists — full payloads, including
//! the untyped `Other(...)` names, which is how the root-table / heap /
//! constant calls behind the histogram's unaccounted bulk get named.
//! Capped by `DARNER_VULKAN_DUMP_MAX` (default 12 dumps) so boot-time
//! shape flutter cannot fill the disk.
//!
//! Known gap: `take_stream()` merges the per-list streams in `HashMap`
//! order, so the dump is ordered but its list provenance is not. The
//! wiring commit adds a with-lists variant for per-list dumps.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::coverage;
use super::guest_cmds::Record;

/// Coverage names for the blocked reasons. Stable strings: they show up in
/// the status line and the work list, and Claude's proof table quotes them.
pub const NO_PIPELINE: &str = "replay::draw::no-pipeline";
pub const NO_RENDER_TARGET: &str = "replay::draw::no-render-target";
pub const NO_INDEX_BUFFER: &str = "replay::draw::no-index-buffer";
pub const NO_VERTEX_BUFFER: &str = "replay::draw::no-vertex-buffer";
pub const DISPATCH_NO_PIPELINE: &str = "replay::dispatch::no-pipeline";

/// The state a draw needs, accumulated from the state-setting records.
///
/// `#[allow(dead_code)]`: the scaffold carries fields the walker only
/// writes (topology, viewports, scissors) because the dump and the future
/// consumer read them; until then the lint would fire on writes-only.
#[derive(Debug, Default, Clone)]
#[allow(dead_code)]
pub struct ReplayState {
    /// The last `SetPipeline`, as the joined "stage:hash" key the frame
    /// counts use, so a blocked draw can be attributed to a pipeline hash.
    pub pipeline: Option<String>,
    /// Vertex buffers by slot: (guest address, size, stride). Slots are
    /// sparse — `SetVertexBuffers` sets a range starting at `start`.
    pub vertex_buffers: Vec<Option<(u64, u32, u32)>>,
    /// The index buffer: (guest address, size, DXGI format).
    pub index_buffer: Option<(u64, u32, u32)>,
    /// Render target views in attachment order, and the depth-stencil view.
    pub rtvs: Vec<u64>,
    pub dsv: u64,
    /// The D3D12 primitive topology enum (0..=12).
    pub topology: u32,
    pub viewports: Vec<(f32, f32, f32, f32)>,
    pub scissors: Vec<(i32, i32, u32, u32)>,
}

impl ReplayState {
    /// Why a draw cannot be replayed with this state, or `None` if the
    /// state is complete. `indexed` is whether the draw is indexed.
    ///
    /// Priority: pipeline first (nothing draws without one), then render
    /// targets (nothing rasterises without them), then the buffers the
    /// draw itself needs. A non-indexed draw with no vertex buffer is NOT
    /// blocked: Claude's 0860 note says the loading draw may read its
    /// data from a heap instead; those are counted apart
    /// ([`WalkReport::draws_without_vb`]) so the dump shows the path taken.
    fn draw_block_reason(&self, indexed: bool) -> Option<&'static str> {
        if self.pipeline.is_none() {
            return Some(NO_PIPELINE);
        }
        if self.rtvs.is_empty() {
            return Some(NO_RENDER_TARGET);
        }
        if indexed {
            if self.index_buffer.is_none() {
                return Some(NO_INDEX_BUFFER);
            }
            if !self.vertex_buffers.iter().any(|v| v.is_some()) {
                return Some(NO_VERTEX_BUFFER);
            }
        }
        None
    }
}

/// One frame's walk result.
#[derive(Debug, Default)]
pub struct WalkReport {
    pub frame: u64,
    pub stream_len: usize,
    /// The shape tuple the dump policy compares: (draws, dispatches,
    /// clears, pipelines) — the same numbers the frame-shape log line
    /// uses, so a dump and its log line agree by construction.
    pub shape: (u32, u32, u32, u32),
    /// Every draw (indexed and not).
    pub draws: u32,
    /// The indexed subset of [`WalkReport::draws`].
    pub draw_indexed: u32,
    pub dispatches: u32,
    pub clears: u32,
    pub set_pipelines: u32,
    /// Draws whose state was complete: the rung below "drawn by Vulkan".
    pub resolvable_draws: u32,
    /// Non-indexed draws with no vertex buffer bound (the loading-draw
    /// path Claude's 0860 note predicts). Not blocked; counted apart so
    /// the dump shows how often that path is taken.
    pub draws_without_vb: u32,
    /// Blocked draws, aggregated: (pipeline key or `<none>`, reason,
    /// count). Claude's proof 4: "if any draw was skipped, list which
    /// pipeline hashes" — this is that list.
    pub blocked_draws: Vec<(String, &'static str, u32)>,
    /// The `Other(...)` names in this frame, aggregated. These are the
    /// untyped calls (root tables, heaps, constants, ...) behind the
    /// histogram's unaccounted bulk; the dump shows where they sit.
    pub other: Vec<(&'static str, u32)>,
}

fn bump_blocked(rep: &mut WalkReport, pipe: &str, reason: &'static str) {
    if let Some(entry) = rep
        .blocked_draws
        .iter_mut()
        .find(|(p, r, _)| p == pipe && *r == reason)
    {
        entry.2 += 1;
    } else {
        rep.blocked_draws.push((pipe.to_string(), reason, 1));
    }
}

fn bump_other(rep: &mut WalkReport, name: &'static str) {
    if let Some(entry) = rep.other.iter_mut().find(|(n, _)| *n == name) {
        entry.1 += 1;
    } else {
        rep.other.push((name, 1));
    }
}

/// The pipeline key, in the same "stage:hash ..." form the frame counts
/// use, so a blocked draw and a frame-count pipeline line up.
fn pipeline_key(shaders: &[(&'static str, String)]) -> String {
    shaders
        .iter()
        .map(|(s, h)| format!("{s}:{h}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn classify_draw(rep: &mut WalkReport, state: &ReplayState, indexed: bool) {
    match state.draw_block_reason(indexed) {
        None => {
            rep.resolvable_draws += 1;
            if !indexed && !state.vertex_buffers.iter().any(|v| v.is_some()) {
                rep.draws_without_vb += 1;
            }
        }
        Some(reason) => {
            let pipe = state
                .pipeline
                .clone()
                .unwrap_or_else(|| "<none>".to_string());
            bump_blocked(rep, &pipe, reason);
            coverage::skipped(reason);
        }
    }
}

/// Walks one drained frame's records, carrying a [`ReplayState`] through
/// them. Pure on its inputs: the only side effect is the
/// `coverage::skipped` counts for blocked draws (so the status line
/// carries them) — nothing is submitted, nothing is drawn.
pub fn walk(frame: u64, stream: &[Record]) -> WalkReport {
    let mut state = ReplayState::default();
    let mut rep = WalkReport {
        frame,
        stream_len: stream.len(),
        ..Default::default()
    };
    for r in stream {
        match r {
            Record::SetPipeline { shaders } => {
                state.pipeline = Some(pipeline_key(shaders));
                rep.set_pipelines += 1;
            }
            Record::SetVertexBuffers { start, views } => {
                for (i, v) in views.iter().enumerate() {
                    let slot = *start as usize + i;
                    if slot >= state.vertex_buffers.len() {
                        state.vertex_buffers.resize(slot + 1, None);
                    }
                    state.vertex_buffers[slot] = Some(*v);
                }
            }
            Record::SetIndexBuffer {
                address,
                size,
                format,
            } => {
                state.index_buffer = Some((*address, *size, *format));
            }
            Record::SetRenderTargets { rtvs, dsv } => {
                state.rtvs = rtvs.clone();
                state.dsv = *dsv;
            }
            Record::SetPrimitiveTopology { topology } => state.topology = *topology,
            Record::SetViewports { viewports } => state.viewports = viewports.clone(),
            Record::SetScissors { rects } => state.scissors = rects.clone(),
            Record::Draw { .. } => {
                rep.draws += 1;
                classify_draw(&mut rep, &state, false);
            }
            Record::DrawIndexed { .. } => {
                rep.draws += 1;
                rep.draw_indexed += 1;
                classify_draw(&mut rep, &state, true);
            }
            Record::Dispatch { .. } | Record::DispatchMesh { .. } => {
                rep.dispatches += 1;
                // Compute needs the pipeline and nothing else: no render
                // targets, no buffers of its own at this rung.
                if state.pipeline.is_none() {
                    bump_blocked(&mut rep, "<none>", DISPATCH_NO_PIPELINE);
                    coverage::skipped(DISPATCH_NO_PIPELINE);
                }
            }
            Record::ClearRtv { .. } | Record::ClearDsv { .. } => rep.clears += 1,
            Record::Other(name) => bump_other(&mut rep, *name),
            // Copies, barriers, Execute: no state of their own to check
            // at this rung; the consumer decides what to do with them.
            _ => {}
        }
    }
    rep.shape = (rep.draws, rep.dispatches, rep.clears, rep.set_pipelines);
    rep
}

/// The dump policy, read from the environment once.
struct DumpCfg {
    dir: String,
    max: usize,
}

static DUMP_CFG: OnceLock<DumpCfg> = OnceLock::new();

/// Frames dumped so far, and the shape of the last dumped frame.
static DUMP_STATE: LazyLock<Mutex<(usize, Option<(u32, u32, u32, u32)>)>> =
    LazyLock::new(|| Mutex::new((0, None)));

/// Reads the environment once and memoises. Unset env => `None` forever
/// after the first frame, so the steady-state cost is one relaxed load.
fn dump_cfg() -> Option<&'static DumpCfg> {
    static INIT: AtomicBool = AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        if let Ok(dir) = std::env::var("DARNER_VULKAN_DUMP_FRAMES") {
            let max = std::env::var("DARNER_VULKAN_DUMP_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(12);
            let _ = DUMP_CFG.set(DumpCfg { dir, max });
        }
        INIT.store(true, Ordering::Relaxed);
    }
    DUMP_CFG.get()
}

/// Dumps this frame if the policy says so. Called from the present path
/// right after the stream is taken; a no-op when
/// `DARNER_VULKAN_DUMP_FRAMES` is unset.
///
/// Policy: dump the first frame seen, then every frame whose shape differs
/// from the last dumped frame — the loading-to-menu transition IS a shape
/// change, so both phases land in the dump — capped at
/// `DARNER_VULKAN_DUMP_MAX` files (default 12).
pub fn maybe_dump(frame: u64, stream: &[Record], rep: &WalkReport) {
    let Some(cfg) = dump_cfg() else { return };
    let mut held = DUMP_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (dumped, last_shape) = &mut *held;
    if *dumped >= cfg.max {
        return;
    }
    let shape_changed = match last_shape {
        None => true,
        Some(prev) => *prev != rep.shape,
    };
    if !shape_changed {
        return;
    }
    let path = std::path::Path::new(&cfg.dir).join(format!("frame-{frame:06}.txt"));
    match write_dump(&path, frame, stream, rep) {
        Ok(()) => tracing::info!(
            path = %path.display(),
            stream_len = stream.len(),
            "vulkan: replay dump wrote a frame"
        ),
        Err(e) => {
            tracing::warn!(error = %e, "vulkan: replay dump could not write (continuing)");
        }
    }
    *last_shape = Some(rep.shape);
    *dumped += 1;
}

/// One dump file: the walker's summary first (so a reader sees the verdict
/// before the raw records), then the ordered record list with full
/// payloads.
fn write_dump(
    path: &std::path::Path,
    frame: u64,
    stream: &[Record],
    rep: &WalkReport,
) -> std::io::Result<()> {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== frame {frame} | shape draws={} dispatches={} clears={} pipelines={} | stream_len={} ===",
        rep.shape.0, rep.shape.1, rep.shape.2, rep.shape.3, rep.stream_len
    );
    let _ = writeln!(
        out,
        "walker: resolvable_draws={} draws_without_vb={}",
        rep.resolvable_draws, rep.draws_without_vb
    );
    if rep.blocked_draws.is_empty() {
        let _ = writeln!(out, "walker: no blocked draws");
    }
    for (pipe, reason, n) in &rep.blocked_draws {
        let _ = writeln!(out, "  blocked: {pipe} | {reason} x{n}");
    }
    if rep.other.is_empty() {
        let _ = writeln!(out, "walker: no untyped Other records this frame");
    } else {
        let mut others = rep.other.clone();
        others.sort_by(|a, b| b.1.cmp(&a.1));
        for (name, n) in others {
            let _ = writeln!(out, "  Other({name}) x{n}");
        }
    }
    let _ = writeln!(out);
    for (i, r) in stream.iter().enumerate() {
        let _ = writeln!(out, "[{i:03}] {}", dump_record(r));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out)
}

/// One record as one dump line. The `Other` variant prints its name and
/// marks it untyped — that IS the finding: the call is not modelled yet,
/// and the dump shows where in the frame order it sits.
pub fn dump_record(r: &Record) -> String {
    match r {
        Record::ClearRtv { handle, colour } => format!(
            "ClearRtv handle={handle:#x} colour=[{:.4},{:.4},{:.4},{:.4}]",
            colour[0], colour[1], colour[2], colour[3]
        ),
        Record::ClearDsv { handle } => format!("ClearDsv handle={handle:#x}"),
        Record::Draw {
            vertices,
            instances,
            start_vertex,
            start_instance,
        } => format!(
            "Draw vertices={vertices} instances={instances} start_vertex={start_vertex} start_instance={start_instance}"
        ),
        Record::DrawIndexed {
            indices,
            instances,
            start_index,
            vertex_offset,
            start_instance,
        } => format!(
            "DrawIndexed indices={indices} instances={instances} start_index={start_index} vertex_offset={vertex_offset} start_instance={start_instance}"
        ),
        Record::Dispatch { x, y, z } => format!("Dispatch {x},{y},{z}"),
        Record::DispatchMesh { x, y, z } => format!("DispatchMesh {x},{y},{z}"),
        Record::CopyBuffer => "CopyBuffer".into(),
        Record::CopyTexture => "CopyTexture".into(),
        Record::CopyResource => "CopyResource".into(),
        Record::Resolve => "Resolve".into(),
        Record::Barrier => "Barrier".into(),
        Record::ExecuteIndirect => "ExecuteIndirect".into(),
        Record::SetPipeline { shaders } => format!(
            "SetPipeline [{}]",
            shaders
                .iter()
                .map(|(s, h)| format!("{s}:{h}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::SetVertexBuffers { start, views } => format!(
            "SetVertexBuffers start={start} views=[{}]",
            views
                .iter()
                .map(|(a, s, st)| format!("({a:#x}, size={s}, stride={st})"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::SetIndexBuffer {
            address,
            size,
            format,
        } => format!("SetIndexBuffer address={address:#x} size={size} format={format}"),
        Record::SetRenderTargets { rtvs, dsv } => format!(
            "SetRenderTargets rtvs=[{}] dsv={dsv:#x}",
            rtvs.iter()
                .map(|h| format!("{h:#x}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::SetPrimitiveTopology { topology } => {
            format!("SetPrimitiveTopology {topology}")
        }
        Record::SetViewports { viewports } => format!(
            "SetViewports [{}]",
            viewports
                .iter()
                .map(|(x, y, w, h)| format!("({x},{y},{w},{h})"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::SetScissors { rects } => format!(
            "SetScissors [{}]",
            rects
                .iter()
                .map(|(x, y, w, h)| format!("({x},{y},{w},{h})"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::Execute => "Execute".into(),
        Record::Other(name) => format!("Other({name})  <- untyped"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame shaped like the steady menu frame Claude described: one
    /// pipeline, targets bound, VB+IB set, then indexed draws with an
    /// untyped root-table call in between.
    fn menu_like_frame() -> Vec<Record> {
        vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa111".into()), ("ps", "bbb222".into())],
            },
            Record::SetRenderTargets {
                rtvs: vec![0x1000],
                dsv: 0x2000,
            },
            Record::SetPrimitiveTopology { topology: 3 },
            Record::SetVertexBuffers {
                start: 0,
                views: vec![(0x3000, 4096, 32)],
            },
            Record::SetIndexBuffer {
                address: 0x4000,
                size: 1024,
                format: 2,
            },
            Record::DrawIndexed {
                indices: 3,
                instances: 1,
                start_index: 0,
                vertex_offset: 0,
                start_instance: 0,
            },
            Record::Other("SetGraphicsRootTable"),
            Record::DrawIndexed {
                indices: 6,
                instances: 1,
                start_index: 0,
                vertex_offset: 0,
                start_instance: 0,
            },
        ]
    }

    #[test]
    fn a_complete_state_makes_draws_resolvable() {
        let stream = menu_like_frame();
        let rep = walk(321, &stream);
        assert_eq!(rep.draws, 2);
        assert_eq!(rep.draw_indexed, 2);
        assert_eq!(rep.resolvable_draws, 2);
        assert!(rep.blocked_draws.is_empty());
        assert_eq!(rep.shape, (2, 0, 0, 1));
        // The untyped call is counted, not lost.
        assert_eq!(rep.other, vec![("SetGraphicsRootTable", 1)]);
    }

    #[test]
    fn a_draw_without_a_pipeline_is_blocked_and_attributed_to_none() {
        let stream = vec![
            Record::SetRenderTargets {
                rtvs: vec![0x1000],
                dsv: 0,
            },
            Record::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        ];
        let rep = walk(0, &stream);
        assert_eq!(rep.resolvable_draws, 0);
        assert_eq!(rep.blocked_draws.len(), 1);
        let (pipe, reason, n) = &rep.blocked_draws[0];
        assert_eq!(pipe, "<none>");
        assert_eq!(*reason, NO_PIPELINE);
        assert_eq!(*n, 1);
    }

    #[test]
    fn a_blocked_draw_is_attributed_to_its_pipeline_hash() {
        // Claude's proof 4: "if any draw was skipped, list which pipeline
        // hashes." The key must be the same joined form frame counts use.
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "d166c341".into()), ("ps", "e370f602".into())],
            },
            Record::SetRenderTargets {
                rtvs: vec![0x1000],
                dsv: 0,
            },
            Record::DrawIndexed {
                indices: 3,
                instances: 1,
                start_index: 0,
                vertex_offset: 0,
                start_instance: 0,
            },
        ];
        let rep = walk(1, &stream);
        assert_eq!(rep.blocked_draws.len(), 1);
        let (pipe, reason, _) = &rep.blocked_draws[0];
        assert_eq!(pipe, "vs:d166c341 ps:e370f602");
        assert_eq!(*reason, NO_INDEX_BUFFER);
    }

    #[test]
    fn an_indexed_draw_without_an_index_buffer_is_blocked() {
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa".into())],
            },
            Record::SetRenderTargets {
                rtvs: vec![0x1000],
                dsv: 0,
            },
            Record::SetVertexBuffers {
                start: 0,
                views: vec![(0x3000, 4096, 32)],
            },
            Record::DrawIndexed {
                indices: 3,
                instances: 1,
                start_index: 0,
                vertex_offset: 0,
                start_instance: 0,
            },
        ];
        let rep = walk(1, &stream);
        assert_eq!(rep.blocked_draws[0].1, NO_INDEX_BUFFER);
    }

    #[test]
    fn a_non_indexed_draw_without_a_vertex_buffer_is_allowed() {
        // Claude's 0860: the loading draw may need no VB/IB — it reads
        // through a heap. The walker must not block it, but must count it
        // apart so the dump shows the path taken.
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa".into())],
            },
            Record::SetRenderTargets {
                rtvs: vec![0x1000],
                dsv: 0,
            },
            Record::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        ];
        let rep = walk(2, &stream);
        assert_eq!(rep.resolvable_draws, 1);
        assert_eq!(rep.draws_without_vb, 1);
        assert!(rep.blocked_draws.is_empty());
    }

    #[test]
    fn a_draw_without_render_targets_is_blocked() {
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa".into())],
            },
            Record::SetVertexBuffers {
                start: 0,
                views: vec![(0x3000, 4096, 32)],
            },
            Record::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        ];
        let rep = walk(3, &stream);
        assert_eq!(rep.blocked_draws[0].1, NO_RENDER_TARGET);
    }

    #[test]
    fn a_dispatch_without_a_pipeline_is_blocked() {
        let stream = vec![Record::Dispatch { x: 1, y: 1, z: 1 }];
        let rep = walk(4, &stream);
        assert_eq!(rep.dispatches, 1);
        assert_eq!(rep.blocked_draws[0].1, DISPATCH_NO_PIPELINE);
    }

    #[test]
    fn blocked_draws_aggregate_per_pipeline_and_reason() {
        let mut stream = vec![Record::SetRenderTargets {
            rtvs: vec![0x1000],
            dsv: 0,
        }];
        for _ in 0..5 {
            stream.push(Record::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            });
        }
        let rep = walk(5, &stream);
        assert_eq!(rep.blocked_draws.len(), 1);
        assert_eq!(rep.blocked_draws[0].2, 5);
    }

    #[test]
    fn vertex_buffer_slots_track_their_start_offset() {
        let stream = vec![
            Record::SetVertexBuffers {
                start: 2,
                views: vec![(0x3000, 64, 16), (0x3100, 64, 16)],
            },
        ];
        let rep = walk(6, &stream);
        assert_eq!(rep.stream_len, 1);
        // The state itself is internal to walk; the observable proof is
        // that a later indexed draw is NOT blocked for lack of a VB.
        let mut stream2 = stream.clone();
        stream2.push(Record::SetPipeline {
            shaders: vec![("vs", "aaa".into())],
        });
        stream2.push(Record::SetRenderTargets {
            rtvs: vec![0x1000],
            dsv: 0,
        });
        stream2.push(Record::SetIndexBuffer {
            address: 0x4000,
            size: 64,
            format: 0,
        });
        stream2.push(Record::DrawIndexed {
            indices: 3,
            instances: 1,
            start_index: 0,
            vertex_offset: 0,
            start_instance: 0,
        });
        let rep2 = walk(7, &stream2);
        assert_eq!(rep2.resolvable_draws, 1, "{:?}", rep2.blocked_draws);
    }

    #[test]
    fn the_dump_line_for_every_variant_formats() {
        // Every variant formats without panicking, and the untyped one
        // says so — the dump's whole point.
        let all = vec![
            Record::ClearRtv {
                handle: 1,
                colour: [0.0, 0.0, 0.0, 1.0],
            },
            Record::ClearDsv { handle: 1 },
            Record::Draw {
                vertices: 1,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
            Record::DrawIndexed {
                indices: 1,
                instances: 1,
                start_index: 0,
                vertex_offset: 0,
                start_instance: 0,
            },
            Record::Dispatch { x: 1, y: 2, z: 3 },
            Record::DispatchMesh { x: 1, y: 2, z: 3 },
            Record::CopyBuffer,
            Record::CopyTexture,
            Record::CopyResource,
            Record::Resolve,
            Record::Barrier,
            Record::ExecuteIndirect,
            Record::Execute,
            Record::SetPipeline {
                shaders: vec![("vs", "h".into())],
            },
            Record::SetVertexBuffers {
                start: 0,
                views: vec![(0x10, 64, 16)],
            },
            Record::SetIndexBuffer {
                address: 0x10,
                size: 64,
                format: 0,
            },
            Record::SetRenderTargets {
                rtvs: vec![0x10],
                dsv: 0,
            },
            Record::SetPrimitiveTopology { topology: 0 },
            Record::SetViewports {
                viewports: vec![(0.0, 0.0, 8.0, 8.0)],
            },
            Record::SetScissors {
                rects: vec![(0, 0, 8, 8)],
            },
            Record::Other("SetGraphicsRootConstants"),
        ];
        for r in &all {
            let line = dump_record(r);
            assert!(!line.is_empty(), "{r:?}");
        }
        assert!(dump_record(&Record::Other("X")).contains("untyped"));
    }
}
