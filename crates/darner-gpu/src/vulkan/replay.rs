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
//! complete ("resolvable" â€” the rung below *drawn by Vulkan*, which needs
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
//! written to `<dir>` as ordered record lists â€” full payloads, including
//! the untyped `Other(...)` names, which is how the root-table / heap /
//! constant calls behind the histogram's unaccounted bulk get named.
//! Capped by `DARNER_VULKAN_DUMP_MAX` (default 12 dumps) so boot-time
//! shape flutter cannot fill the disk.
//!
//! Known gap: `take_stream()` merges the per-list streams in `HashMap`
//! order, so the dump is ordered but its list provenance is not. The
//! wiring commit adds a with-lists variant for per-list dumps.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use ash::vk;

use super::coverage;
use super::device::Runtime;
use super::guest_cmds::Record;

/// Coverage names for the blocked reasons. Stable strings: they show up in
/// the status line and the work list, and Claude's proof table quotes them.
pub const NO_PIPELINE: &str = "replay::draw::no-pipeline";
pub const NO_RENDER_TARGET: &str = "replay::draw::no-render-target";
pub const NO_INDEX_BUFFER: &str = "replay::draw::no-index-buffer";
pub const NO_VERTEX_BUFFER: &str = "replay::draw::no-vertex-buffer";
pub const DISPATCH_NO_PIPELINE: &str = "replay::dispatch::no-pipeline";
/// A dispatch the consumer will not run because its shader is the refused
/// compute `052a` (Claude 1040 Q2: skip it, count it every frame, label the
/// picture approximate). Stable name; the log carries it per frame.
pub const DISPATCH_SKIPPED_REFUSED: &str = "replay::dispatch::skipped-refused-shader";
/// A draw the consumer ran with the solid pair in place of the guest's
/// shaders (the kill-switch ON state). Counted so a proof run can name how
/// many guest draws were replaced, and per pipeline hash in the log.
pub const DRAW_SOLID_REPLACED: &str = "replay::draw::solid-replaced";
/// A draw the consumer refused because a needed shader had no SPIR-V words
/// (the emitter's named refusal, e.g. `052a`'s `SharedMerge 68` â€” for draws
/// the same seam: `shader.rs`'s `Refused` reason is logged once per hash).
pub const DRAW_REFUSED_SHADER: &str = "replay::draw::refused-shader";

/// Resolvable draws not recorded because `DARNER_VULKAN_SUPPRESS_DRAWS`
/// is on (the negative control; the clear is what presents).
pub const DRAW_SUPPRESSED: &str = "replay::draw::suppressed";

/// Root constants replayed as push constants (counted on replay).
pub const PUSH_REPLAYED: &str = "replay::push::replayed";
/// Root constants whose recorded range does not fit the layout's
/// declared push range (named skip; the draw still records).
pub const PUSH_OUT_OF_RANGE: &str = "replay::push::out-of-range";
/// A vertex/index view whose guest bytes could not be mirrored
/// (no readable guest memory at the recorded address/size).
pub const BIND_VB_UNRESOLVED: &str = "replay::bind::vb-unresolved";
pub const BIND_IB_UNRESOLVED: &str = "replay::bind::ib-unresolved";
/// An index-buffer format with no confirmed VkIndexType mapping.
pub const BIND_IB_FORMAT: &str = "replay::bind::ib-format";
/// Set 1 (root descriptors) not yet written/bound at draw time —
/// shadow-store writes are binding rung B3; counted per guest draw.
pub const BIND_SET1_NOT_WRITTEN: &str = "replay::bind::set1-not-written";
/// An indexed rectangle draw (topology 17 indexed): rect expansion
/// covers non-indexed draws only for now.
pub const BIND_RECT_INDEXED: &str = "replay::bind::rect-indexed";
/// A rectangle draw whose vertex bytes/elements could not be expanded.
pub const BIND_RECT_UNRESOLVED: &str = "replay::bind::rect-unresolved";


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
    /// The bound pipeline's recorded fixed-function descriptor
    /// (input layout, formats, blend/depth/rasterizer) — the pso
    /// consumer's input, carried beside the pipeline key.
    pub pipeline_desc: Option<crate::pipeline::RecordedPipeline>,
    /// Vertex buffers by slot: (guest address, size, stride). Slots are
    /// sparse â€” `SetVertexBuffers` sets a range starting at `start`.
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
    /// `OMSetBlendFactor` values (D3D12 default all-zero); applied
    /// per draw as blend constants.
    pub blend_factor: [f32; 4],
    /// The descriptor heap handles from the last `SetDescriptorHeaps`, in
    /// argument order. The loading draw (`edc1`) reads a buffer through a
    /// heap handle, so this is draw state, not decoration; the consumer
    /// maps the address space to descriptor sets from it.
    pub heaps: Vec<u64>,
    /// Root constants by (computer, slot): the values as recorded.
    pub root_constants: Vec<(bool, u32, Vec<u32>, u32)>,
    /// Root descriptor tables by (computer, slot): the opaque handle.
    pub root_tables: Vec<(bool, u32, u64)>,
    /// Root 32-bit views by (computer, slot, kind): CBV/SRV/UAV addresses.
    pub root_views: Vec<(bool, u32, &'static str, u64)>,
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
    /// clears, pipelines) â€” the same numbers the frame-shape log line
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
    /// pipeline hashes" â€” this is that list.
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
/// carries them) â€” nothing is submitted, nothing is drawn.
pub fn walk(frame: u64, stream: &[Record]) -> WalkReport {
    let mut state = ReplayState::default();
    let mut rep = WalkReport {
        frame,
        stream_len: stream.len(),
        ..Default::default()
    };
    for r in stream {
        match r {
            Record::SetPipeline { shaders, desc } => {
                state.pipeline = Some(pipeline_key(shaders));
                state.pipeline_desc = desc.clone().map(|b| *b);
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
            Record::SetBlendFactor { factor } => state.blend_factor = *factor,
            Record::SetDescriptorHeaps { heaps } => state.heaps = heaps.clone(),
            Record::SetRootTable {
                computer,
                slot,
                handle,
            } => {
                state.root_tables.retain(|(c, s, _)| c != computer || s != slot);
                state.root_tables.push((*computer, *slot, *handle));
            }
            Record::SetRootConstants {
                computer,
                slot,
                values,
                offset,
            } => {
                state
                    .root_constants
                    .retain(|(c, s, _, _)| c != computer || s != slot);
                state
                    .root_constants
                    .push((*computer, *slot, values.clone(), *offset));
            }
            Record::SetRootCBV {
                computer,
                slot,
                address,
            } => {
                state.root_views.retain(|(c, s, k, _)| {
                    c != computer || *s != *slot || *k != "CBV"
                });
                state
                    .root_views
                    .push((*computer, *slot, "CBV", *address));
            }
            Record::SetRootSRV {
                computer,
                slot,
                address,
                ..
            } => {
                state.root_views.retain(|(c, s, k, _)| {
                    c != computer || *s != *slot || *k != "SRV"
                });
                state
                    .root_views
                    .push((*computer, *slot, "SRV", *address));
            }
            Record::SetRootUAV {
                computer,
                slot,
                address,
                ..
            } => {
                state.root_views.retain(|(c, s, k, _)| {
                    c != computer || *s != *slot || *k != "UAV"
                });
                state
                    .root_views
                    .push((*computer, *slot, "UAV", *address));
            }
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

/// Drains the recorded stream and dumps it when the dump policy is
/// on — the D3D12-backend twin of `present_boot`'s walk+dump
/// (Claude MSG-2300: record the D3D12 stream for a record-for-record
/// compare with the Vulkan frame). No-op (and no drain) when dumps
/// are off, so the D3D12 path is unchanged by default.
pub(crate) fn dump_recorded_frame(frame: u64) {
    if dump_cfg().is_none() {
        return;
    }
    let stream = super::guest_cmds::take_frame_stream();
    let rep = walk(frame, &stream);
    maybe_dump(frame, &stream, &rep);
}

/// Dumps this frame if the policy says so. Called from the present path
/// right after the stream is taken; a no-op when
/// `DARNER_VULKAN_DUMP_FRAMES` is unset.
///
/// Policy: dump the first frame seen, then every frame whose shape differs
/// from the last dumped frame â€” the loading-to-menu transition IS a shape
/// change, so both phases land in the dump â€” capped at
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
/// marks it untyped â€” that IS the finding: the call is not modelled yet,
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
        Record::SetPipeline { shaders, desc } => format!(
            "SetPipeline [{}]{}",
            shaders
                .iter()
                .map(|(s, h)| format!("{s}:{h}"))
                .collect::<Vec<_>>()
                .join(", "),
            match desc {
                Some(d) => format!(
                    " desc(elements={}, rtv={:?}, dsv={}, blend={}, depth={}, cull={}, ccw={})",
                    d.elements.len(),
                    d.rtv_formats,
                    d.dsv_format,
                    d.blend_enable,
                    d.depth_enable,
                    d.cull_mode,
                    d.front_ccw
                ),
                None => " desc=none".to_string(),
            }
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
        Record::SetBlendFactor { factor } => format!("SetBlendFactor {factor:?}"),
        Record::SetDescriptorHeaps { heaps } => format!(
            "SetDescriptorHeaps [{}]",
            heaps
                .iter()
                .map(|h| format!("{h:#x}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::SetRootTable {
            computer,
            slot,
            handle,
        } => format!(
            "Set{}RootTable slot={slot} handle={handle:#x}",
            if *computer { "Compute" } else { "Graphics" }
        ),
        Record::SetRootConstants {
            computer,
            slot,
            values,
            offset,
        } => format!(
            "Set{}RootConstants slot={slot} offset={offset} values=[{}]",
            if *computer { "Compute" } else { "Graphics" },
            values
                .iter()
                .map(|v| format!("{v:#x}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Record::SetRootCBV {
            computer,
            slot,
            address,
        } => format!(
            "Set{}RootCBV slot={slot} address={address:#x}",
            if *computer { "Compute" } else { "Graphics" }
        ),
        Record::SetRootSRV {
            computer,
            slot,
            address,
            size,
        } => format!(
            "Set{}RootSRV slot={slot} address={address:#x} size={size}",
            if *computer { "Compute" } else { "Graphics" }
        ),
        Record::SetRootUAV {
            computer,
            slot,
            address,
            size,
        } => format!(
            "Set{}RootUAV slot={slot} address={address:#x} size={size}",
            if *computer { "Compute" } else { "Graphics" }
        ),
        Record::Execute => "Execute".into(),
        Record::Other(name) => format!("Other({name})  <- untyped"),
    }
}

// ===========================================================================
// The executing consumer (proof 2's rung: *drawn by Vulkan*).
//
// [`walk`] above *classifies* draws; [`execute`] below *records* them into a
// command buffer for the present path to submit. One pass per frame
// (Claude 1040), but **ordered** (ChatGPT Answer2, verified against the
// tree): a last-clear collapse plus a first-draw cap made a blank match
// meaningless â€” the first draw alone could paint the reference colour
// while the rest were silently dropped. So:
//
// * the **fill colour** is decided by the caller (the guest's own last
//   clear as the pass load, or magenta when the kill-switch clear toggle
//   is on â€” proof 2a); in-stream clears then land in order on top;
// * **diagnostic path** (`DARNER_VULKAN_KILLSWITCH_DRAW` on): the first
//   resolvable draw is recorded with the hand-written solid pair in place
//   of the guest's shaders, its vertex count taken from the guest record
//   (any count still rasterises the same fullscreen triangle â€” exactly
//   what a kill-switch wants to show); later resolvable draws count as
//   `not_recorded`, in the open;
// * **real path** (toggle off): *every* resolvable draw is attempted with
//   the guest's own translated shaders (`shader.rs`'s seam: a refusal is
//   a named reason, counted [`DRAW_REFUSED_SHADER`], never a silent
//   black) in stream order, and `not_recorded` stays 0 by construction;
// * guest clears are replayed in stream order with
//   `vkCmdClearAttachments` between draws (the pass opened with
//   `LOAD_OP_LOAD`, so nothing is erased by the pass itself);
// * the refused compute `052a` is counted every frame as
//   [`DISPATCH_SKIPPED_REFUSED`] (Claude 1040 Q2), and the picture must be
//   labelled approximate while any such dispatch exists.
//
// Heap descriptors, root tables pushed into the pipeline layout,
// vertex/index buffers resolved through `addresses.rs`, multiple passes â€”
// later rungs, named in the walker's blocked reasons. What this rung
// proves: a guest draw record, replayed
// through the ordered drain, reaches `vkCmdDraw` on the real device and
// (toggle on) paints the solid colour over the guest's own clear. Toggle
// off runs the real translated shaders â€” the diff between the two runs is
// the shader, not the consumer.
// ===========================================================================

/// The kill-switch clear toggle (proof 2a): when set, the presented frame
/// is cleared to magenta regardless of the guest's clear. Claude 1040 Q1:
/// the magenta clear is proof 2a only; the draw version (proof 2) is
/// [`solid_draw_asked`].
static MAGENTA_CLEAR: AtomicBool = AtomicBool::new(false);

/// The kill-switch draw toggle (proof 2): when set, the first resolvable
/// draw of the frame is recorded with the solid pair in place of the
/// guest's shaders. Toggle off runs the real translated shaders, so the
/// on/off pair isolates the shader as the only difference.
static SOLID_DRAW: AtomicBool = AtomicBool::new(false);

/// Whether the magenta clear toggle is on. Read once per process from
/// `DARNER_VULKAN_KILLSWITCH_CLEAR` (any of 1/true/on/yes, same spelling
/// family as the validation toggle).
pub fn magenta_clear_on() -> bool {
    static INIT: AtomicBool = AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_KILLSWITCH_CLEAR").as_deref(),
            Ok("1" | "true" | "on" | "yes")
        ) {
            MAGENTA_CLEAR.store(true, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    MAGENTA_CLEAR.load(Ordering::Relaxed)
}

/// Whether the solid-draw kill-switch is on. Read once from
/// `DARNER_VULKAN_KILLSWITCH_DRAW`.
pub fn solid_draw_asked() -> bool {
    static INIT: AtomicBool = AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_KILLSWITCH_DRAW").as_deref(),
            Ok("1" | "true" | "on" | "yes")
        ) {
            SOLID_DRAW.store(true, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    SOLID_DRAW.load(Ordering::Relaxed)
}

/// The suppress-draws toggle (negative control): when set, `execute`
/// walks the stream but records no draws, so the presented frame is the
/// guest clear alone. The proof script's suppress pair uses it to show a
/// colour match came from the draws, not the clear. Read once from
/// `DARNER_VULKAN_SUPPRESS_DRAWS` (same spelling family).
static SUPPRESS_DRAWS: AtomicBool = AtomicBool::new(false);

pub fn draws_suppressed() -> bool {
    static INIT: AtomicBool = AtomicBool::new(false);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_SUPPRESS_DRAWS").as_deref(),
            Ok("1" | "true" | "on" | "yes")
        ) {
            SUPPRESS_DRAWS.store(true, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    SUPPRESS_DRAWS.load(Ordering::Relaxed)
}

/// The magenta proof-2a colour, linear RGBA.
pub const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

/// The loading pair's shader hashes (first 16 hex of BLAKE3), the pipeline
/// whose draw the solid pair replaces when the kill-switch is on.
/// `58d926085fca4999` VS + `edc1cad8ffb79bc9` PS (corpus evidence/18).
const LOADING_VS: &str = "58d926085fca4999";
const LOADING_PS: &str = "edc1cad8ffb79bc9";
/// The refused compute shader (`052a2316a03b9ba1`): dispatched once per
/// steady frame, never translated (`Unstructured(SharedMerge { merge: 68 })`
/// at clean HEAD, evidence/18). Claude 1040 Q2: skip, count, approximate.
const REFUSED_COMPUTE: &str = "052a2316a03b9ba1";

/// Is this pipeline key the loading pair?
fn is_loading_pair(key: &str) -> bool {
    key.contains(LOADING_VS) && key.contains(LOADING_PS)
}

/// Is this pipeline key the refused compute?
fn is_refused_compute(key: &str) -> bool {
    key.contains(REFUSED_COMPUTE)
}

/// The solid-pair pipeline, made once per format and kept for the process.
/// `None` after a logged refusal (the driver refused the hand-written pair
/// this run â€” that is a consumer bug, named, not a silent skip).
struct SolidPipe {
    pipeline: super::pipeline::Graphics,
    layout: super::descriptor::Layout,
}

static SOLID_PIPE: LazyLock<Mutex<Option<SolidPipe>>> = LazyLock::new(|| Mutex::new(None));

/// Gets (making on first use) the solid-pair pipeline for `format`. The
/// layout is the empty one the pair needs â€” no descriptors, no vertex
/// input â€” exactly as the solid-pair test builds it.
///
/// Returns the pipeline **handle** only (a `Copy` Vulkan handle, like
/// [`super::pipeline::Graphics::pipeline`]), never a reference into the
/// cache: the cache lock is held only across creation, and every caller
/// binds the handle straight into its command buffer. A reference out of
/// a `MutexGuard` cannot escape the function, and holding the guard
/// across the caller's `vkCmdDraw` would serialise every replay frame
/// behind pipeline creation. The pipeline is never destroyed until
/// process exit (the device outlives it).
fn solid_pipeline(runtime: &Runtime, format: vk::Format) -> Option<vk::Pipeline> {
    let mut held = SOLID_PIPE.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_none() {
        let Some(mut layout) =
            super::descriptor::Layout::new(runtime, &[], &[], &[], &[], 0, 0)
        else {
            tracing::error!(
                "vulkan: replay: the solid pair's layout could not be made; the kill-switch \
                 draw cannot run this frame"
            );
            return None;
        };
        let info = super::pipeline::Info {
            stages: [
                super::pipeline::Stage {
                    stage: vk::ShaderStageFlags::VERTEX,
                    words: super::solid_pair::SOLID_VERT,
                    entry: "main",
                },
                super::pipeline::Stage {
                    stage: vk::ShaderStageFlags::FRAGMENT,
                    words: super::solid_pair::SOLID_FRAG,
                    entry: "main",
                },
            ],
            bindings: &[],
            attributes: &[],
            colour_formats: &[format],
            depth_format: vk::Format::UNDEFINED,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            blend: None,
            depth: None,
            samples: vk::SampleCountFlags::TYPE_1,
        };
        let Some(pipeline) = super::pipeline::create(runtime, &layout, &info) else {
            tracing::error!(
                "vulkan: replay: the solid pair's pipeline could not be made; the kill-switch \
                 draw cannot run (the refusal is logged above by pipeline creation)"
            );
            // SAFETY: nothing uses the layout.
            unsafe { layout.destroy(runtime) };
            return None;
        };
        *held = Some(SolidPipe { pipeline, layout });
    }
    held.as_ref().map(|p| p.pipeline.pipeline())
}

/// A host-visible mirror of one guest buffer range (binding rung
/// B2): created once per (address, size), contents refreshed from
/// guest memory on every bind — the guest may rewrite between
/// frames, and option-(b) replay reads at Present by design.
/// Process-lifetime like the pipelines; never destroyed.
/// B3 bisect toggles (device-lost discriminator, ff89702): the list
/// buffer and the push synthesis each gate independently via
/// `DARNER_VULKAN_B3_LIST` / `DARNER_VULKAN_B3_PUSH` (0/false/off/no
/// disables). Default both on (production behaviour unchanged).
fn b3_list_on() -> bool {
    static INIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_B3_LIST").as_deref(),
            Ok("0" | "false" | "off" | "no")
        ) {
            ON.store(false, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// Stage-3b texture-fill bisect toggle (`DARNER_VULKAN_B3_IMAGES=0`
/// disables the mirrored-image fills; late device-lost attribution).
fn b3_images_on() -> bool {
    static INIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_B3_IMAGES").as_deref(),
            Ok("0" | "false" | "off" | "no")
        ) {
            ON.store(false, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// Heap-buffer-fill bisect toggle (`DARNER_VULKAN_B3_BUFFERS=0`
/// disables the HEAP_VIEWS fills; paired with `B3_IMAGES`/`B3_LIST`
/// to isolate the early device-lost at purple transition).
fn b3_buffers_on() -> bool {
    static INIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_B3_BUFFERS").as_deref(),
            Ok("0" | "false" | "off" | "no")
        ) {
            ON.store(false, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// `DARNER_VULKAN_TRACE_IMAGES=1`: one log line per mirrored texture
/// (dims/format/detiled nonzero bytes/upload result) — the
/// black-screen data-side discriminator for the heap image fills.
fn trace_images_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("DARNER_VULKAN_TRACE_IMAGES").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    })
}

fn b3_push_on() -> bool {
    static INIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    if !INIT.load(Ordering::Relaxed) {
        if matches!(
            std::env::var("DARNER_VULKAN_B3_PUSH").as_deref(),
            Ok("0" | "false" | "off" | "no")
        ) {
            ON.store(false, Ordering::Relaxed);
        }
        INIT.store(true, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// Reads one 32-byte guest descriptor record (the host's view records
/// in guest heap slots, 8 dwords) at `at`. `None` when unreadable.
fn guest_desc_words(at: u64) -> Option<[u32; 8]> {
    let ptr = crate::pieces::readable(at, 32, crate::pieces::Reader::Map);
    if ptr == 0 {
        return None;
    }
    let mut words = [0u32; 8];
    // SAFETY: `ptr` is the readable guest pointer for [at, at+32).
    unsafe {
        std::ptr::copy_nonoverlapping(ptr as *const u8, words.as_mut_ptr() as *mut u8, 32)
    };
    Some(words)
}

/// Descriptor count of one table range: distance to the next range's
/// offset over this range's descriptor size; the last range counts 1
/// (its true count needs the bound table's size, guest-known only —
/// conservative stage-2 rule, per DS2 export docs).
fn range_count(ranges: &[darner_shader::emit::TableBinding], idx: usize) -> u32 {
    let tb = &ranges[idx];
    if tb.dwords == 0 {
        return 0;
    }
    match ranges.get(idx + 1) {
        Some(next) => {
            next.table_offset_dwords
                .saturating_sub(tb.table_offset_dwords)
                / u32::from(tb.dwords)
        }
        None => 1,
    }
}

/// Set-1 binding for table descriptor `i` of a range: kind base +
/// first register + index. Sampler/other kinds have no set-1 buffer
/// binding (stage 3) and return `None`.
fn table_binding(kind: darner_shader::native::ResourceType, first: u32, i: u32) -> Option<u32> {
    use darner_shader::native::ResourceType;
    let base = match kind {
        ResourceType::Cbv => 0,
        ResourceType::Srv => super::descriptor::ROOT_SRV_BASE,
        ResourceType::Uav => super::descriptor::ROOT_UAV_BASE,
        _ => return None,
    };
    Some(base + first + i)
}

struct GuestBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

static GUEST_BUFFERS: LazyLock<Mutex<std::collections::HashMap<(u64, u32), Option<GuestBuf>>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// A view's buffer range: the host's `buffer_range` (view window into
/// the resource), falling back to the whole resource for views with
/// no description (`buffer_range` answers None for those, which used
/// to misclassify every descriptor-less buffer view as a texture).
fn view_buffer_range(view: &crate::descriptor::View) -> Option<(u64, u64)> {
    // Constant views carry their range directly (the referenced far
    // slots are CBVs: Constant(addr, size) — ensure traces at
    // 7ef0886 named exactly this class).
    if let crate::descriptor::View::Constant(addr, size) = view {
        return (*size > 0).then_some((*addr, u64::from(*size)));
    }
    crate::descriptor::host::buffer_range(view).or_else(|| match view {
        crate::descriptor::View::Shader(r, _)
        | crate::descriptor::View::Unordered(r, _, _) => {
            crate::resource::buffer_bytes(*r as crate::object::This)
                .map(|(p, l)| (p as u64, l))
        }
        _ => None,
    })
}

/// The mirrored buffer for guest range `[addr, addr+size)`, refreshed
/// from guest memory now. `None` (named upstream) when the guest
/// address is unreadable or creation fails.
fn guest_buffer(runtime: &Runtime, addr: u64, size: u32) -> Option<vk::Buffer> {
    if size == 0 {
        return None;
    }
    let ptr = crate::pieces::readable(addr, size as u64, crate::pieces::Reader::Map);
    if ptr == 0 {
        return None;
    }
    let device = runtime.device();
    let mut held = GUEST_BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = held.entry((addr, size)).or_insert_with(|| {
        let info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(
                vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
            );
        // SAFETY: plain creation; requirements queried before binding.
        let buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory = super::memory::allocate(
            runtime,
            &req,
            super::memory::Kind::Upload,
            false,
            false,
            "guest replay buffer",
        )?;
        // SAFETY: fresh buffer, fits its requirements.
        unsafe { device.bind_buffer_memory(buffer, memory.0, 0) }.ok()?;
        Some(GuestBuf {
            buffer,
            memory: memory.0,
        })
    });
    let buf = entry.as_ref()?;
    // Refresh from current guest bytes (host-visible mirror).
    // SAFETY: `ptr` is the readable guest pointer for this range;
    // `size` bytes were just validated by `readable`.
    let mapped = unsafe {
        device.map_memory(buf.memory, 0, size as u64, vk::MemoryMapFlags::empty())
    }
    .ok()?;
    unsafe {
        std::ptr::copy_nonoverlapping(ptr as *const u8, mapped as *mut u8, size as usize)
    };
    // SAFETY: the mapping above is live.
    unsafe { device.unmap_memory(buf.memory) };
    Some(buf.buffer)
}

/// Vertex-position trace switch (`DARNER_VULKAN_TRACE_VB=1`): logs
/// slot 0's first vertices from guest memory on the first draw of
/// each execute — the VS-input sanity probe for the output-path
/// bisect (positions zero vs sane separates VB/CBV data from
/// fragment data).
fn trace_vb_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("DARNER_VULKAN_TRACE_VB").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    })
}

fn trace_first_vertices(state: &ReplayState) {
    let Some((addr, size, stride)) = state.vertex_buffers.first().and_then(|v| *v) else {
        tracing::info!("vulkan: vb-trace slot0 none");
        return;
    };
    if stride == 0 || size == 0 {
        tracing::info!("vulkan: vb-trace slot0 addr={addr:#x} size={size} stride={stride} (empty)");
        return;
    }
    let n = (size as usize).min(stride as usize * 3);
    let ptr = crate::pieces::readable(addr, n as u64, crate::pieces::Reader::Map);
    if ptr == 0 {
        tracing::info!("vulkan: vb-trace slot0 addr={addr:#x} unreadable");
        return;
    }
    // SAFETY: `readable` returned the host-readable copy for this range.
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
    let floats: Vec<f32> = bytes
        .chunks_exact(4)
        .take(12)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    tracing::info!(
        "vulkan: vb-trace slot0 addr={addr:#x} size={size} stride={stride} first_floats={floats:?}"
    );
}

/// First direct-root CBV's opening floats from guest memory (the
/// VS transform suspect: sane VB positions × zero/wrong matrix =
/// degenerate clip positions). Same env gate as the VB trace.
fn trace_first_cbv(state: &ReplayState) {
    let Some((_, slot, _, addr)) = state
        .root_views
        .iter()
        .find(|(c, s, k, _)| !*c && *k == "CBV" && *s == 0)
        .or_else(|| state.root_views.iter().find(|(c, _, k, _)| !*c && *k == "CBV"))
    else {
        tracing::info!("vulkan: cbv-trace no direct CBV bound");
        return;
    };
    let size = crate::rootsize::bound(false, false, *slot, *addr).unwrap_or(64);
    let n = (size as usize).min(64);
    let ptr = crate::pieces::readable(*addr, n as u64, crate::pieces::Reader::Map);
    if ptr == 0 {
        tracing::info!("vulkan: cbv-trace addr={addr:#x} unreadable");
        return;
    }
    // SAFETY: `readable` returned the host-readable copy for this range.
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
    let floats: Vec<f32> = bytes
        .chunks_exact(4)
        .take(16)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    tracing::info!(
        "vulkan: cbv-trace slot={slot} addr={addr:#x} size={size} first_floats={floats:?}"
    );
}

// Command buffers return to the recording pool only after their fence
// signals. Every draw keeps its own upload bytes until then. Separate
// namespaces prevent a rectangle upload from replacing its own list.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum UploadKind {
    List,
    Rect,
}

type ScratchKey = (vk::CommandBuffer, u32, UploadKind);
type Scratch = (vk::Buffer, vk::DeviceMemory, u64);

fn scratch_buffer(
    runtime: &Runtime,
    key: ScratchKey,
    bytes: &[u8],
) -> Option<vk::Buffer> {
    static UPLOADS: LazyLock<Mutex<std::collections::HashMap<ScratchKey, Scratch>>> =
        LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
    let device = runtime.device();
    let mut uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    let held = uploads.get(&key).copied();
    let (buffer, memory, capacity) = match held {
        Some((b, m, cap)) if cap >= bytes.len() as u64 => (b, m, cap),
        _ => {
            let info = vk::BufferCreateInfo::default()
                .size(bytes.len() as u64)
                .usage(
                    vk::BufferUsageFlags::VERTEX_BUFFER
                        | vk::BufferUsageFlags::STORAGE_BUFFER,
                );
            // SAFETY: plain creation.
            let buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let memory = super::memory::allocate(
                runtime,
                &req,
                super::memory::Kind::Upload,
                false,
                false,
                "replay draw scratch",
            );
            let Some(memory) = memory else {
                unsafe { device.destroy_buffer(buffer, None) };
                return None;
            };
            // SAFETY: fresh buffer, fits its requirements.
            if unsafe { device.bind_buffer_memory(buffer, memory.0, 0) }.is_err() {
                unsafe { device.destroy_buffer(buffer, None) };
                super::memory::free(runtime, memory.0);
                return None;
            }
            let cap = bytes.len() as u64;
            if let Some((old, mem, _)) = uploads.insert(key, (buffer, memory.0, cap)) {
                // SAFETY: this precise command buffer has been recycled.
                unsafe { device.destroy_buffer(old, None) };
                super::memory::free(runtime, mem);
            }
            (buffer, memory.0, cap)
        }
    };
    let mapped = unsafe {
        device.map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
    }
    .ok()?;
    // SAFETY: mapped range is exactly the scratch allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped as *mut u8, bytes.len())
    };
    // SAFETY: the mapping above is live.
    unsafe { device.unmap_memory(memory) };
    let _ = capacity;
    Some(buffer)
}

/// Expands the slot-0 rect list (topology 17, non-indexed) from guest
/// memory into the scratch buffer via the host's own
/// `primitive::expand_rects`. `None` = named refusal upstream (no
/// view/elements/unreadable guest bytes).
fn expand_rects_guest(runtime: &Runtime, state: &ReplayState, key: ScratchKey) -> Option<vk::Buffer> {
    let (addr, size, stride) = state.vertex_buffers.first().and_then(|v| *v)?;
    if stride == 0 || size < stride * 3 {
        return None;
    }
    let desc = state.pipeline_desc.as_ref()?;
    let elements: Vec<(u32, u32)> = desc
        .elements
        .iter()
        .filter(|e| e.slot == 0)
        .map(|e| (e.offset, e.format))
        .collect();
    if elements.is_empty() {
        return None;
    }
    let rects = (size as usize) / (3 * stride as usize);
    if rects == 0 {
        return None;
    }
    let ptr = crate::pieces::readable(addr, size as u64, crate::pieces::Reader::Rects);
    if ptr == 0 {
        return None;
    }
    // SAFETY: `rects * 3 * stride <= size` and `ptr` is the readable
    // guest pointer for exactly that range (pieces::readable).
    let src: Vec<u8> = unsafe {
        std::slice::from_raw_parts(ptr as *const u8, rects * 3 * stride as usize)
    }
    .to_vec();
    let mut dst = vec![0u8; rects * 6 * stride as usize];
    crate::primitive::expand_rects(&src, &mut dst, stride as usize, &elements);
    scratch_buffer(runtime, key, &dst)
}

/// Fills set-2 HEAP_VIEWS slots from one guest descriptor heap
/// (B3 stage 3a): buffer-view records become mirrored storage-buffer
/// descriptors in contiguous runs via one batched write each.
/// Texture views go through [`fill_heap_images`], samplers through
/// [`fill_sampler_heap`] (both stage 3b). Scans rotate 8192-slot
/// windows over the descriptor array cap across calls (tables and
/// direct heap indexing reference slots far past any prefix), and
/// stop after 1024 consecutive misses within a window.
/// Slots one execute's heap fills actually wrote, per set-2 binding
/// kind. The list fill gates on these: a guest slot whose descriptor
/// was never written must read as the null slot, never as a wild
/// index into unwritten (partially-bound) descriptor memory — the
/// b1e3635 purple-transition hang with live list contents.
#[derive(Default)]
struct HeapWritten {
    buffers: std::collections::HashSet<u32>,
    sampled: std::collections::HashSet<u32>,
    storage: std::collections::HashSet<u32>,
    /// Guest slot → dense host slot for slots past the descriptor
    /// array cap (guest slots reach 552703; arrays hold 65536).
    /// Host slot 0 stays the null slot; remaps start at 1.
    remap: std::collections::HashMap<u32, u32>,
    next_host: u32,
    dense_hosts: std::collections::HashSet<u32>,
    index: usize,
}

impl HeapWritten {
    fn dense_slot(&mut self, guest: u32, cap: u32) -> Option<u32> {
        if let Some(&host) = self.remap.get(&guest) {
            return (host < cap).then_some(host);
        }
        let mut host = self.next_host.max(1);
        while host < cap && (self.buffers.contains(&host)
            || self.sampled.contains(&host) || self.storage.contains(&host))
        {
            host += 1;
        }
        if host >= cap {
            return None;
        }
        self.next_host = host + 1;
        self.remap.insert(guest, host);
        self.dense_hosts.insert(host);
        Some(host)
    }
}

type SetBatch = (super::descriptor::Pool, Vec<vk::DescriptorSet>);

#[derive(Default)]
struct Snapshots {
    roots: std::collections::HashMap<(vk::DescriptorSetLayout, u32), SetBatch>,
    heaps: Vec<SetBatch>,
}

const ROOT_BATCH: u32 = 16;

fn root_position(draw: u32) -> (u32, usize) {
    (draw / ROOT_BATCH, (draw % ROOT_BATCH) as usize)
}

/// Set 1 is unique per draw. Set 2's layout is identical for every
/// pipeline on this runtime, so one set per guest heap pair per command
/// suffices. The ordinal bounds memory even if guest handles churn.
fn snapshot_sets(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    draw: u32,
    heap_index: usize,
    made: &super::pso::Made,
) -> Option<[vk::DescriptorSet; 3]> {
    use std::collections::hash_map::Entry;
    use super::descriptor::Pool;
    static CACHE: LazyLock<Mutex<std::collections::HashMap<vk::CommandBuffer, Snapshots>>> =
        LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let snapshots = cache.entry(cmd).or_default();
    let root = if made.roots.any() {
        let (batch, slot) = root_position(draw);
        let sets = match snapshots.roots.entry((made.root_layout, batch)) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let images = made.roots.uav_images.len() as u32;
                e.insert(Pool::batch(runtime, made.root_layout, ROOT_BATCH, &[
                    (vk::DescriptorType::STORAGE_BUFFER, made.roots.count() - images),
                    (vk::DescriptorType::STORAGE_IMAGE, images),
                ])?)
            }
        };
        sets.1[slot]
    } else {
        vk::DescriptorSet::null()
    };
    while snapshots.heaps.len() <= heap_index {
        let f = &runtime.features;
        snapshots.heaps.push(Pool::batch(runtime, made.heap_layout, 1, &[
            (vk::DescriptorType::STORAGE_BUFFER, f.max_sampled_images.max(1)),
            (vk::DescriptorType::SAMPLER, f.max_sampler_descriptors.max(1)),
            (vk::DescriptorType::SAMPLED_IMAGE, f.max_sampled_images.max(1)),
            (vk::DescriptorType::STORAGE_IMAGE, f.max_storage_images.max(1)),
        ])?);
    }
    Some([made.sampler_set, root, snapshots.heaps[heap_index].1[0]])
}

/// Rotating scan window for the prefix fills: successive calls
/// sweep successive 8192-slot windows over `[0, cap)`, so every
/// guest-indexed slot is visited every `cap/8192` fill calls
/// instead of only the heap prefix.
static FILL_SEQ: AtomicU64 = AtomicU64::new(0);

fn fill_window(cap: u32) -> (u32, u32) {
    let cap = cap.max(1);
    let base = ((FILL_SEQ.fetch_add(1, Ordering::Relaxed) * 8192) % u64::from(cap)) as u32;
    (base, (base + 8192).min(cap))
}

fn fill_heap_buffers(runtime: &Runtime, set: vk::DescriptorSet, heap: u64) -> Vec<u32> {
    // Recorded heaps are heap OBJECT pointers; fills scan memory.
    let Some(heap) = crate::descriptor::start_of(heap) else {
        return Vec::new();
    };
    fn flush(runtime: &Runtime, set: vk::DescriptorSet, start: u32, run: &[(vk::Buffer, u64, u64)]) {
        if !run.is_empty() {
            super::descriptor::write_buffers(
                runtime,
                set,
                super::descriptor::HEAP_VIEWS,
                start,
                vk::DescriptorType::STORAGE_BUFFER,
                run,
            );
        }
    }
    let mut run: Vec<(vk::Buffer, u64, u64)> = Vec::new();
    let mut run_start = 0u32;
    let mut consecutive_none = 0u32;
    let mut written = 0u32;
    let mut skipped = 0u32;
    let mut slots: Vec<u32> = Vec::new();
    let (lo, hi) = fill_window(runtime.features.max_sampled_images.max(1));
    for i in lo..hi {
        let resolved = guest_desc_words(heap + i as u64 * 32)
            .and_then(crate::descriptor::view_from)
            .and_then(|v| view_buffer_range(&v))
            .filter(|(_, len)| *len > 0 && *len <= u32::MAX as u64)
            .and_then(|(addr, len)| guest_buffer(runtime, addr, len as u32).map(|b| (b, len)));
        match resolved {
            Some((buf, len)) => {
                consecutive_none = 0;
                written += 1;
                slots.push(i);
                if run.is_empty() {
                    run_start = i;
                } else if i != run_start + run.len() as u32 {
                    flush(runtime, set, run_start, &run);
                    run.clear();
                    run_start = i;
                }
                run.push((buf, 0, len));
            }
            None => {
                skipped += 1;
                if !run.is_empty() {
                    flush(runtime, set, run_start, &run);
                    run.clear();
                }
                consecutive_none += 1;
                if consecutive_none > 1024 {
                    break;
                }
            }
        }
    }
    flush(runtime, set, run_start, &run);
    if trace_images_on() {
        tracing::info!(
            "vulkan: heap buffer fill heap={heap:#x} written={written} skipped={skipped}"
        );
    }
    slots
}

/// VkSampler cache keyed by the guest sampler description words
/// (13 PC / 27 console, kind-tagged). Process-lifetime like pipelines.
static SAMPLER_CACHE: LazyLock<
    Mutex<std::collections::HashMap<Vec<u32>, vk::Sampler>>,
> = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// The VkSampler for a guest sampler description (PC 13-word form as
/// a D3D12_SAMPLER_DESC, or console 27-word form via sampler::console).
fn vk_sampler_for(
    runtime: &Runtime,
    key: &[u32],
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_SAMPLER_DESC,
) -> Option<vk::Sampler> {
    {
        let held = SAMPLER_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = held.get(key) {
            return Some(*s);
        }
    }
    use windows::Win32::Graphics::Direct3D12::*;
    let filter = desc.Filter.0 as u32;
    let aniso = filter & 0x55 == 0x55 && desc.MaxAnisotropy > 1;
    let lin = |bit: u32| {
        if filter & bit != 0 {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        }
    };
    let addr = |m: D3D12_TEXTURE_ADDRESS_MODE| match m {
        x if x == D3D12_TEXTURE_ADDRESS_MODE_WRAP => vk::SamplerAddressMode::REPEAT,
        x if x == D3D12_TEXTURE_ADDRESS_MODE_CLAMP => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        x if x == D3D12_TEXTURE_ADDRESS_MODE_MIRROR => vk::SamplerAddressMode::MIRRORED_REPEAT,
        x if x == D3D12_TEXTURE_ADDRESS_MODE_BORDER => {
            vk::SamplerAddressMode::CLAMP_TO_BORDER
        }
        _ => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
    };
    let reduction = (filter >> 7) & 0x3;
    let (compare_on, compare_op) = if reduction == 1 {
        let op = match desc.ComparisonFunc {
            x if x == D3D12_COMPARISON_FUNC_NEVER => vk::CompareOp::NEVER,
            x if x == D3D12_COMPARISON_FUNC_LESS => vk::CompareOp::LESS,
            x if x == D3D12_COMPARISON_FUNC_EQUAL => vk::CompareOp::EQUAL,
            x if x == D3D12_COMPARISON_FUNC_LESS_EQUAL => vk::CompareOp::LESS_OR_EQUAL,
            x if x == D3D12_COMPARISON_FUNC_GREATER => vk::CompareOp::GREATER,
            x if x == D3D12_COMPARISON_FUNC_NOT_EQUAL => vk::CompareOp::NOT_EQUAL,
            x if x == D3D12_COMPARISON_FUNC_GREATER_EQUAL => {
                vk::CompareOp::GREATER_OR_EQUAL
            }
            _ => vk::CompareOp::ALWAYS,
        };
        (true, op)
    } else {
        (false, vk::CompareOp::ALWAYS)
    };
    let border = match desc.BorderColor {
        [0.0, 0.0, 0.0, 0.0] => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        [0.0, 0.0, 0.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        [1.0, 1.0, 1.0, 1.0] => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_OPAQUE_BLACK,
    };
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(lin(0x4))
        .min_filter(lin(0x10))
        .mipmap_mode(if filter & 0x1 != 0 {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        })
        .address_mode_u(addr(desc.AddressU))
        .address_mode_v(addr(desc.AddressV))
        .address_mode_w(addr(desc.AddressW))
        .mip_lod_bias(desc.MipLODBias)
        .anisotropy_enable(aniso && runtime.features.sampler_anisotropy)
        .max_anisotropy(desc.MaxAnisotropy.clamp(1, 16) as f32)
        .compare_enable(compare_on)
        .compare_op(compare_op)
        .min_lod(desc.MinLOD)
        .max_lod(desc.MaxLOD)
        .border_color(border)
        .unnormalized_coordinates(false);
    // SAFETY: plain creation.
    let sampler = unsafe { runtime.device().create_sampler(&info, None) }.ok()?;
    let mut held = SAMPLER_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    Some(*held.entry(key.to_vec()).or_insert(sampler))
}

/// Fills set-2 HEAP_SAMPLERS slots from one guest sampler heap
/// (B3 stage 3b): records resolve via view_from to Sampler /
/// ConsoleSampler views, each becomes a cached VkSampler.
fn fill_sampler_heap(runtime: &Runtime, set: vk::DescriptorSet, heap: u64) {
    let Some(heap) = crate::descriptor::start_of(heap) else {
        return;
    };
    use windows::Win32::Graphics::Direct3D12::D3D12_SAMPLER_DESC;
    let mut consecutive_none = 0u32;
    for i in 0..8192u32 {
        // Sampler heap increment is 16 bytes (descriptor.rs increment()).
        let Some(words) = guest_desc_words(heap + i as u64 * 16) else {
            break;
        };
        let resolved = crate::descriptor::view_from(words).and_then(|view| match view {
            crate::descriptor::View::Sampler(w) => {
                // SAFETY: 13 words = the 52-byte PC sampler desc.
                let desc: D3D12_SAMPLER_DESC =
                    unsafe { std::ptr::read_unaligned(w.as_ptr() as *const D3D12_SAMPLER_DESC) };
                let mut key = vec![0u32];
                key.extend_from_slice(&w);
                vk_sampler_for(runtime, &key, &desc).map(|s| (s, w.to_vec()))
            }
            crate::descriptor::View::ConsoleSampler(w) => {
                let desc = crate::sampler::console(&w);
                let mut key = vec![1u32];
                key.extend_from_slice(&w);
                vk_sampler_for(runtime, &key, &desc).map(|s| (s, w.to_vec()))
            }
            _ => None,
        });
        match resolved {
            Some((sampler, _)) => {
                consecutive_none = 0;
                super::descriptor::write_sampler(runtime, set, i, sampler);
            }
            None => {
                consecutive_none += 1;
                if consecutive_none > 64 {
                    break;
                }
            }
        }
    }
}

/// A mirrored guest texture: its VkImage (via the resource bridge,
/// process-lifetime — never destroyed, in-flight frames may still
/// read it) and the sampled/storage views shaders index by heap slot.
/// Only mip 0 is uploaded (v1): views are single-level, so higher mips
/// read whatever the image was created with, never sampled here.
struct GuestImage {
    _resource: super::resource::Resource,
    _slot: super::suballoc::Slot,
    sampled: vk::ImageView,
    storage: Option<vk::ImageView>,
}

/// Mirror cache keyed by (guest resource, view DXGI format).
static GUEST_IMAGES: LazyLock<
    Mutex<std::collections::HashMap<(usize, u32), Option<GuestImage>>>,
> = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// One-shot barrier of `image` (every mip/layer) into `GENERAL`, the
/// layout both heap image descriptors carry. The upload submit has
/// already completed when this runs, so no in-flight use exists.
fn transition_general(
    runtime: &Runtime,
    image: vk::Image,
    mip_levels: u32,
    array_layers: u32,
    aspect: vk::ImageAspectFlags,
) {
    let device = runtime.device();
    let Some(mut pool) = super::cmd::Pool::new(runtime, super::device::Family::Graphics) else {
        return;
    };
    let Some(cmd) = pool.begin(runtime) else {
        // SAFETY: the pool recorded nothing; it is ours alone.
        unsafe { pool.destroy(runtime) };
        return;
    };
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .src_access_mask(vk::AccessFlags2::SHADER_READ)
        .dst_stage_mask(
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: mip_levels.max(1),
            base_array_layer: 0,
            layer_count: array_layers.max(1),
        });
    let barriers = [barrier];
    let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    // SAFETY: `cmd` is recording and `image` is live and idle.
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dependency);
        if !pool.end(runtime, cmd) {
            // SAFETY: nothing was submitted from this pool.
            unsafe { pool.destroy(runtime) };
            return;
        }
    }
    let Some(mut timeline) = super::sync::Timeline::new(runtime, "heap image to GENERAL") else {
        // SAFETY: nothing was submitted from this pool.
        unsafe { pool.destroy(runtime) };
        return;
    };
    let batch = super::sync::Batch {
        buffer: cmd,
        waits: &[],
    };
    let submitted = super::sync::submit(
        runtime,
        super::device::Family::Graphics,
        &[batch],
        Some((&mut timeline, 1)),
    );
    if submitted {
        let _ = timeline.wait_for(runtime, 1, 10_000_000_000);
    }
    // SAFETY: the submit completed (or never happened); handles are ours.
    unsafe {
        timeline.destroy(runtime);
        pool.destroy(runtime);
    }
}

/// The view words use the native D3D12 layout (descriptor::host::srv_desc
/// and uav_desc). Resource dimension 3 is Texture2D, but *view* dimension
/// 3 is Texture1DArray. The SRV's component mapping also moves its union
/// past a padding word, unlike the UAV.
fn mirror_view_type(
    dimension: u32,
    desc: Option<&[u32]>,
    unordered: bool,
) -> Option<vk::ImageViewType> {
    use windows::Win32::Graphics::Direct3D12::*;
    let (kind, srv, uav) = match dimension {
        2 => (vk::ImageViewType::TYPE_1D, D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1D),
        3 => (vk::ImageViewType::TYPE_2D, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2D),
        _ => return None,
    };
    if let Some(words) = desc {
        let (expected, offset) = if unordered {
            (uav.0, std::mem::offset_of!(D3D12_UNORDERED_ACCESS_VIEW_DESC, Anonymous))
        } else {
            (srv.0, std::mem::offset_of!(D3D12_SHADER_RESOURCE_VIEW_DESC, Anonymous))
        };
        // Only mip zero is uploaded. Check before looking up a cached view.
        if *words.get(1)? != expected as u32 || *words.get(offset / 4)? != 0 {
            return None;
        }
    }
    Some(kind)
}

#[test]
fn mirror_uses_view_dimensions_and_the_native_mip_offsets() {
    let mut words = [77, 4, 5768, 252, 0, 1, 0, 0, 0, 0];
    assert!(mirror_view_type(3, Some(&words), false) == Some(vk::ImageViewType::TYPE_2D));
    words[4] = 1;
    assert!(mirror_view_type(3, Some(&words), false).is_none());
    words[2] = 0;
    assert!(mirror_view_type(3, Some(&words), true) == Some(vk::ImageViewType::TYPE_2D));
    words[2] = 1;
    assert!(mirror_view_type(3, Some(&words), true).is_none());
    words[4] = 0;
    words[1] = 3;
    assert!(mirror_view_type(3, Some(&words), false).is_none());
}

/// Builds (or fetches) the mirrored image for one guest texture view.
/// `None` — the slot stays unwritten, counted by the caller's
/// unwritten accounting — for buffers, non-1D/2D-single-layer shapes,
/// mip-tail views, unreadable guest memory,
/// and every creation failure (each logged at its step upstream).
/// v1 limits, all deliberate: mip 0 only, one layer, no MSAA.
#[allow(clippy::too_many_arguments)]
fn make_mirrored_image(
    runtime: &Runtime,
    ptr: *const u8,
    rdesc: &crate::resource::ResourceDesc,
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    res_format: u32,
    samples: u32,
    flags: u32,
    view_format: u32,
    view_dim: vk::ImageViewType,
    desc_layout: u32,
) -> Option<GuestImage> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    const TEX1D: u32 = 2;
    const TEX2D: u32 = 3;
    if dimension != TEX1D && dimension != TEX2D {
        if trace_images_on() {
            tracing::info!("vulkan: image skip dimension={dimension} dxgi={view_format}");
        }
        return None;
    }
    if depth_or_array != 1 || samples > 1 || width == 0 {
        if trace_images_on() {
            tracing::info!(
                "vulkan: image skip shape depth_or_array={depth_or_array} samples={samples} width={width} dxgi={view_format}"
            );
        }
        return None;
    }
    let Some((texel_bytes, texels_per)) = crate::resource::element(view_format) else {
        if trace_images_on() {
            tracing::info!("vulkan: image skip element-unknown dxgi={view_format}");
        }
        return None;
    };
    if texel_bytes == 0 {
        return None;
    }
    // Block-compressed formats (`texels_per` == 4): the element is a
    // 4x4 block, so the packed pitch/rows count blocks, not texels —
    // the same arithmetic the console layout library detiles in and
    // the host path's footprints describe. Uncompressed: plain texels.
    let block_compressed = texels_per == 4;
    let rows = if dimension == TEX1D {
        1
    } else if block_compressed {
        height.max(1).div_ceil(4)
    } else {
        height.max(1)
    };
    let pitch = if block_compressed {
        (width as usize).div_ceil(4).checked_mul(texel_bytes as usize)?
    } else {
        (width as usize).checked_mul(texel_bytes as usize)?
    };
    let linear_len = pitch.checked_mul(rows as usize)?;
    // Detile mip 0 from the title's console layout into packed rows.
    let Some(layout) = crate::resource::texture_layout(rdesc) else {
        if trace_images_on() {
            tracing::info!("vulkan: image skip no-console-layout dxgi={view_format} {width}x{height}");
        }
        return None;
    };
    let plane = layout.planes.first()?;
    let tiled_len = plane.layout.size as usize;
    // Placed textures may carry guest GPU VAs (0x4000… space):
    // translate through the piece map to the host-readable system
    // copy (identity for host pointers). NOTE: host::read_title
    // alone regressed host-VA successes (3910e03: 246 -> 3
    // trace-class), so it is only the fallback for ranges the
    // raw committed read cannot see.
    let translated = crate::pieces::readable(ptr as u64, tiled_len as u64, crate::pieces::Reader::Map)
        as *const u8;
    if tiled_len == 0 {
        return None;
    }
    let mut tiled = vec![0u8; tiled_len];
    let read_ok = if crate::texture::committed(translated, tiled_len) {
        // SAFETY: `committed` said this range is readable title memory.
        unsafe {
            std::ptr::copy_nonoverlapping(translated, tiled.as_mut_ptr(), tiled_len);
        }
        true
    } else {
        crate::host::read_title(ptr, &mut tiled)
    };
    if !read_ok {
        if trace_images_on() {
            tracing::info!(
                "vulkan: image skip uncommitted ptr={ptr:p} len={tiled_len} dxgi={view_format}"
            );
        }
        return None;
    }
    let mut linear = vec![0u8; linear_len];
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    footprint.Offset = 0;
    let mut inner = D3D12_SUBRESOURCE_FOOTPRINT::default();
    inner.Format = DXGI_FORMAT(view_format as i32);
    inner.RowPitch = u32::try_from(pitch).ok()?;
    inner.Width = width as u32;
    inner.Height = rows;
    inner.Depth = 1;
    footprint.Footprint = inner;
    let part = crate::texture::Part {
        mip: 0,
        slice: 0,
        footprint,
        rows,
    };
    if !crate::texture::detile_into(&plane.layout, &tiled, linear.as_mut_ptr(), &[part]) {
        if trace_images_on() {
            // Layout word splits explicit (0x100|mode, title-chosen)
            // from suggested (0) XOR picks for the detile project.
            tracing::info!(
                "vulkan: image skip detile-failed dxgi={view_format} {width}x{height} layout={desc_layout:#x} swizzle={:?}",
                plane.layout.desc.swizzle
            );
        }
        return None;
    }
    let nonzero = if trace_images_on() {
        linear.iter().filter(|b| **b != 0).count()
    } else {
        0
    };
    // View-side checks BEFORE allocating anything: a failure after
    // create (upload/view) leaks the image+slot, and the retry
    // loop then recreates it every frame until the suballocator
    // exhausts (the 7f4b18e OOM spam, 19,726 lines).
    let is_depth = super::format::is_depth(view_format as i32);
    let aspect = if is_depth {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    };
    let view_format_vk = super::format::vk_format_exact(view_format as i32);
    if view_format_vk == vk::Format::UNDEFINED {
        return None;
    }
    // The image: typeless resources take the view's format (the one
    // format actually read); typed resources keep their own.
    let image_format = if super::format::is_typeless(res_format as i32) {
        view_format
    } else {
        res_format
    };
    let desc = super::resource::Desc {
        dimension,
        alignment,
        width,
        height: if dimension == TEX1D { 1 } else { height },
        depth_or_array_size: depth_or_array,
        mip_levels,
        format: image_format,
        sample_count: samples.max(1),
        flags,
    };
    let allocator = super::suballoc::Allocator::new(runtime);
    let (resource, slot) = super::resource::create(
        runtime,
        &allocator,
        &desc,
        super::memory::Kind::Default,
        false,
    )?;
    let image = match resource {
        super::resource::Resource::Image { image, .. } => image,
        other => {
            // SAFETY: never submitted; nothing references it.
            unsafe { super::resource::destroy(runtime, &allocator, other, slot) };
            return None;
        }
    };
    // SAFETY: fresh image with TRANSFER_DST|SAMPLED (create over-declares),
    // no other submission using it; `linear` is the packed mip 0.
    // Block-compressed formats go through the packed upload (their
    // packed size is blocks, not texels × texel size).
    let upload_height = if dimension == TEX1D { 1 } else { height.max(1) };
    let uploaded = unsafe {
        if block_compressed {
            super::resource::upload_image_packed(
                runtime,
                &allocator,
                image,
                width as u32,
                upload_height,
                &linear,
            )
        } else {
            super::resource::upload_image(
                runtime,
                &allocator,
                image,
                width as u32,
                upload_height,
                texel_bytes,
                &linear,
            )
        }
    };
    if trace_images_on() {
        tracing::info!(
            "vulkan: mirrored image ptr={ptr:p} {width}x{rows} dxgi={view_format} texel={texel_bytes} nonzero={nonzero}/{} uploaded={uploaded}",
            linear.len()
        );
    }
    if !uploaded {
        // SAFETY: the upload's own timeline wait completed (or the
        // copy never ran); the image is this call's alone.
        unsafe {
            super::resource::destroy(
                runtime,
                &allocator,
                super::resource::Resource::Image {
                    image,
                    format: vk::Format::UNDEFINED,
                },
                slot,
            )
        };
        return None;
    }
    transition_general(runtime, image, u32::from(mip_levels), 1, aspect);
    let device = runtime.device();
    let make_view = |view_type: vk::ImageViewType| {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(view_format_vk)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: plain creation on a live image.
        unsafe { device.create_image_view(&info, None) }.ok()
    };
    let Some(sampled) = make_view(view_dim) else {
        // SAFETY: upload completed (timeline waited); idle image.
        unsafe {
            super::resource::destroy(
                runtime,
                &allocator,
                super::resource::Resource::Image {
                    image,
                    format: vk::Format::UNDEFINED,
                },
                slot,
            )
        };
        return None;
    };
    let storage = if is_depth || block_compressed {
        None
    } else {
        make_view(view_dim)
    };
    Some(GuestImage {
        _resource: resource,
        _slot: slot,
        sampled,
        storage,
    })
}

/// Mirror cache for placed-memory textures, keyed by
/// (guest memory address, view DXGI format).
static PLACED_IMAGES: LazyLock<
    Mutex<std::collections::HashMap<(u64, u32), Option<GuestImage>>>,
> = LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));

/// Mirrors a texture the title placed in its own memory: the view
/// words carry the resource description and the memory address
/// (desc[10..11]), so no registry object is needed — the dominant
/// heap view kind in-game (placed=32 of the first 65 slots).
fn mirrored_placed(
    runtime: &Runtime,
    unordered: bool,
    res_words: &[u32; 14],
    desc_words: &[u32; 16],
) -> Option<(vk::ImageView, Option<vk::ImageView>)> {
    // Placed buffers belong to the buffer fills (view_buffer_range
    // has their arm); routing them here only burned detile
    // attempts on dimension=1 skips (95,951 lines at 2e88bdc).
    if res_words[0] == 1 {
        return None;
    }
    let addr = u64::from(desc_words[10]) | u64::from(desc_words[11]) << 32;
    if addr == 0 {
        return None;
    }
    // Mip-streamed textures carry a HANDLE in desc[10..11] where a
    // placed view has its address (crate::mips view_of): the
    // 0x4000… population in every tally since b1e3635. Their
    // texels live in mips transient buffers / D3D12 host copies,
    // neither readable from here yet — named skip, not an
    // uncommitted address.
    if crate::mips::is_handle(addr) {
        if trace_images_on() {
            tracing::info!("vulkan: image skip handle-backed addr={addr:#x}");
        }
        return None;
    }
    // SAFETY: 14 words = the 56-byte ResourceDesc layout.
    let rdesc: crate::resource::ResourceDesc = unsafe {
        std::ptr::read_unaligned(res_words.as_ptr() as *const crate::resource::ResourceDesc)
    };
    let (dimension, alignment, width, height, depth_or_array, mip_levels, res_format, samples, flags, desc_layout) =
        rdesc.bridge_fields();
    let view_format = if desc_words[0] != 0 {
        desc_words[0]
    } else {
        res_format
    };
    let view_dim = mirror_view_type(dimension, Some(desc_words), unordered)?;
    let key = (addr, view_format);
    {
        let held = PLACED_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = held.get(&key) {
            return entry.as_ref().map(|g| (g.sampled, g.storage));
        }
    }
    let made = make_mirrored_image(
        runtime,
        addr as *const u8,
        &rdesc,
        dimension,
        alignment,
        width,
        height,
        depth_or_array,
        mip_levels,
        res_format,
        samples,
        flags,
        view_format,
        view_dim,
        desc_layout,
    );
    // Only successes are cached: a texture whose pages have not
    // streamed in yet (uncommitted) or whose detile failed this
    // frame must retry on a later frame, not stay gated forever.
    if made.is_none() {
        return None;
    }
    let mut held = PLACED_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    held.entry(key)
        .or_insert(made)
        .as_ref()
        .map(|g| (g.sampled, g.storage))
}

/// The mirrored views for one guest heap record's view, if it is a
/// texture this bridge covers: `(sampled, storage)`. Registry
/// objects first; placed-memory views fall back to mirroring from
/// the placed memory itself.
fn mirrored_image(
    runtime: &Runtime,
    view: &crate::descriptor::View,
) -> Option<(vk::ImageView, Option<vk::ImageView>)> {
    if let Some(out) = mirrored_image_registry(runtime, view) {
        return Some(out);
    }
    if let crate::descriptor::View::Placed(unordered, res_words, desc_words) = view {
        return mirrored_placed(runtime, *unordered, res_words, desc_words);
    }
    None
}

fn mirrored_image_registry(
    runtime: &Runtime,
    view: &crate::descriptor::View,
) -> Option<(vk::ImageView, Option<vk::ImageView>)> {
    use crate::descriptor::View;
    // `placed_texture` only, deliberately not `texture_use`: the
    // latter's TextureSide lazily makes D3D12 host copies, which is
    // the D3D12 path's business, not this back end's. Buffers fall
    // out below (`texture_memory` answers None for them).
    let shown = crate::descriptor::host::placed_texture(view).unwrap_or_else(|| view.clone());
    let (res, desc_words) = match &shown {
        View::Shader(r, d) => (*r, *d),
        View::Unordered(r, _, d) => (*r, *d),
        _ => return None,
    };
    let Some((ptr, rdesc)) = crate::resource::texture_memory(res as crate::object::This) else {
        if trace_images_on() {
            if crate::resource::is_handle_backed(res as crate::object::This) {
                tracing::info!("vulkan: image skip handle-backed res={res:#x} view={shown:?}");
            } else {
                tracing::info!("vulkan: image skip no-texture-memory res={res:#x} view={shown:?}");
            }
        }
        return None;
    };
    let (dimension, alignment, width, height, depth_or_array, mip_levels, res_format, samples, flags, desc_layout) =
        rdesc.bridge_fields();
    let view_format = desc_words
        .map(|d| d[0])
        .filter(|f| *f != 0)
        .unwrap_or(res_format);
    let view_dim = mirror_view_type(
        dimension,
        desc_words.as_ref().map(|d| d.as_slice()),
        matches!(shown, View::Unordered(..)),
    )?;
    let key = (res, view_format);
    {
        let held = GUEST_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = held.get(&key) {
            return entry.as_ref().map(|g| (g.sampled, g.storage));
        }
    }
    let made = make_mirrored_image(
        runtime,
        ptr,
        &rdesc,
        dimension,
        alignment,
        width,
        height,
        depth_or_array,
        mip_levels,
        res_format,
        samples,
        flags,
        view_format,
        view_dim,
        desc_layout,
    );
    // Only successes are cached (see mirrored_placed): failures
    // retry on later frames once pages stream in.
    if made.is_none() {
        return None;
    }
    let mut held = GUEST_IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    held.entry(key)
        .or_insert(made)
        .as_ref()
        .map(|g| (g.sampled, g.storage))
}

/// Fills set-2 HEAP_IMAGES (sampled, binding 2) and HEAP_UAV_IMAGES
/// (storage, binding 3) slots from one guest descriptor heap (B3
/// stage 3b, textures): records resolve via `texture_use` to guest
/// textures, each mirrored once (mip 0, see [`GuestImage`]).
fn fill_heap_images(
    runtime: &Runtime,
    set: vk::DescriptorSet,
    heap: u64,
) -> (Vec<u32>, Vec<u32>) {
    let Some(heap) = crate::descriptor::start_of(heap) else {
        return (Vec::new(), Vec::new());
    };
    let mut consecutive_none = 0u32;
    let mut written = 0u32;
    let mut skipped = 0u32;
    let mut sampled_slots: Vec<u32> = Vec::new();
    let mut storage_slots: Vec<u32> = Vec::new();
    // View-kind histogram over scanned slots (trace only): names
    // what the first slots of a guest heap actually are.
    let (mut k_const, mut k_shader, mut k_unord, mut k_placed, mut k_sampler, mut k_none) =
        (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    let (lo, hi) = fill_window(runtime.features.max_sampled_images.max(1));
    let storage_cap = runtime.features.max_storage_images.max(1);
    for i in lo..hi {
        let view = guest_desc_words(heap + i as u64 * 32).and_then(crate::descriptor::view_from);
        match &view {
            Some(crate::descriptor::View::Constant(..)) => k_const += 1,
            Some(crate::descriptor::View::Shader(..)) => k_shader += 1,
            Some(crate::descriptor::View::Unordered(..)) => k_unord += 1,
            Some(crate::descriptor::View::Placed(..)) => k_placed += 1,
            Some(crate::descriptor::View::Sampler(..) | crate::descriptor::View::ConsoleSampler(..)) => {
                k_sampler += 1
            }
            None => k_none += 1,
        }
        let resolved = view.and_then(|v| mirrored_image(runtime, &v).map(|views| (v, views)));
        match resolved {
            Some((view, (sampled, storage))) => {
                consecutive_none = 0;
                match view {
                    crate::descriptor::View::Shader(..) | crate::descriptor::View::Placed(false, ..) => {
                        written += 1;
                        sampled_slots.push(i);
                        super::descriptor::write_sampled_image(
                            runtime,
                            set,
                            i,
                            sampled,
                            vk::ImageLayout::GENERAL,
                        );
                    }
                    crate::descriptor::View::Unordered(..) | crate::descriptor::View::Placed(true, ..) => {
                        if let Some(storage) = storage.filter(|_| i < storage_cap) {
                            written += 1;
                            storage_slots.push(i);
                            super::descriptor::write_image(
                                runtime,
                                set,
                                super::descriptor::HEAP_UAV_IMAGES,
                                i,
                                vk::DescriptorType::STORAGE_IMAGE,
                                storage,
                                vk::ImageLayout::GENERAL,
                            );
                        }
                    }
                    _ => {}
                }
            }
            None => {
                skipped += 1;
                consecutive_none += 1;
                if consecutive_none > 1024 {
                    break;
                }
            }
        }
    }
    if trace_images_on() {
        tracing::info!(
            "vulkan: heap image fill heap={heap:#x} written={written} skipped={skipped} kinds const={k_const} shader={k_shader} unord={k_unord} placed={k_placed} sampler={k_sampler} none={k_none}"
        );
    }
    (sampled_slots, storage_slots)
}

/// What one [`execute`] call did, for the log line. Counted into coverage
/// as it goes, so the status line carries the same numbers.
#[derive(Debug, Default, Clone)]
pub struct ExecReport {
    /// Draws recorded into the command buffer.
    pub drawn: u32,
    /// Draws replaced by the solid pair (kill-switch on).
    pub solid_replaced: u32,
    /// Draws attempted with the guest's own shaders and refused by the
    /// emitter seam (named reason, counted [`DRAW_REFUSED_SHADER`]).
    pub refused: u32,
    /// Resolvable draws not recorded this frame. Non-zero ONLY on the
    /// diagnostic path (the solid kill-switch keeps its first-draw cap
    /// by design); the real path records or refuses every resolvable
    /// draw in stream order, so this stays 0 there.
    pub not_recorded: u32,
    /// Guest clears replayed into the pass in stream order
    /// (`vkCmdClearAttachments`, between draws â€” never collapsed).
    pub clears_replayed: u32,
    /// Root constants replayed as push constants in stream order.
    pub pushes_replayed: u32,
    /// Set-1 root descriptors shadow-written at draw time (B3 stage 1:
    /// direct roots with engine-known sizes).
    pub roots_written: u32,
    /// Dispatches of the refused compute, counted [`DISPATCH_SKIPPED_REFUSED`].
    /// Non-zero makes the picture approximate.
    pub skipped_refused_dispatches: u32,
    /// The pipeline key of the first (recorded) draw, for the log.
    pub first_draw_pipeline: Option<String>,
    /// Resolvable draws suppressed by `DARNER_VULKAN_SUPPRESS_DRAWS`
    /// (negative control; the guest clear presents alone).
    pub suppressed: u32,
    /// Whether the picture is approximate (any skipped refused dispatch).
    pub approximate: bool,
}

/// Records one frame's clears and draws into `cmd`, in stream order,
/// inside the open rendering pass the caller began over the swapchain
/// image.
///
/// `cmd` is recording **inside** a begun pass whose colour attachment is
/// the acquired swapchain image (`LOAD_OP_LOAD`, so the pass itself
/// erases nothing); the caller ends the pass and transitions out. This
/// walks the drained stream once, carrying the same state the walker
/// carries:
///
/// * `ClearRtv` records replay `vkCmdClearAttachments` *where they sit*
///   in the stream, between draws (never collapsed to the last clear);
/// * diagnostic path (solid kill-switch on): the **first** resolvable
///   draw records the solid pair with the guest record's counts; later
///   resolvable draws count as `not_recorded`;
/// * real path (toggle off): **every** resolvable draw is attempted with
///   the guest's own translated shaders through `shader.rs`'s seam â€”
///   recorded, or refused by name. `not_recorded` stays 0 here by
///   construction: an unrecorded draw can never hide behind a match.
///
/// Returns the counts for the log; the picture's honesty (approximate or
/// not) is in [`ExecReport::approximate`].
pub fn execute(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    extent: vk::Extent2D,
    stream: &[Record],
    draw_window: Option<(u32, u32)>,
) -> ExecReport {
    let mut rep = ExecReport::default();
    let mut state = ReplayState::default();
    // The diagnostic path's cap (solid kill-switch on): only the first
    // resolvable draw records, the rest count as `not_recorded`. The real
    // path ignores this flag entirely â€” every resolvable draw records or
    // refuses by name (Answer2: an unrecorded draw must never hide).
    let mut recorded_first = false;
    // Accumulated graphics root constants (256 B push block, zero-
    // initialised — D3D12 root constants start zeroed), carried like
    // other draw state and pushed at draw time with the drawing
    // pipeline's own layout (see `record_draw`).
    let mut push_scratch = [0u32; 64];
    // All draws binding the same guest heap pair share the same dense
    // remap and descriptor set for this recording.
    let mut heap_written = std::collections::HashMap::new();
    // Per-execute draw index for the segmented debug path
    // (DARNER_VULKAN_DRAW_READBACK): draws outside the window are
    // counted suppressed, never recorded.
    let mut draw_idx = 0u32;

    let solid_on = solid_draw_asked();
    let suppressed = draws_suppressed();
    // The real path is capped nowhere; the diagnostic path keeps its cap.
    let cap_first_only = solid_on;

    for r in stream {
        match r {
            Record::SetPipeline { shaders, desc } => {
                state.pipeline = Some(pipeline_key(shaders));
                state.pipeline_desc = desc.clone().map(|b| *b);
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
            Record::SetBlendFactor { factor } => state.blend_factor = *factor,
            Record::SetDescriptorHeaps { heaps } => state.heaps = heaps.clone(),
            // Root state carried like the walker's (B3): direct views and
            // tables are draw state for shadow writes in record_draw.
            // Root tables parse at draw time (stage 2); direct roots
            // write now when the engine stored a size (rootsize).
            Record::SetRootTable {
                computer,
                slot,
                handle,
            } => {
                state.root_tables.retain(|(c, s, _)| c != computer || s != slot);
                state.root_tables.push((*computer, *slot, *handle));
            }
            Record::SetRootCBV {
                computer,
                slot,
                address,
            } => {
                state.root_views.retain(|(c, s, k, _)| {
                    c != computer || *s != *slot || *k != "CBV"
                });
                state
                    .root_views
                    .push((*computer, *slot, "CBV", *address));
            }
            Record::SetRootSRV {
                computer,
                slot,
                address,
                ..
            } => {
                state.root_views.retain(|(c, s, k, _)| {
                    c != computer || *s != *slot || *k != "SRV"
                });
                state
                    .root_views
                    .push((*computer, *slot, "SRV", *address));
            }
            Record::SetRootUAV {
                computer,
                slot,
                address,
                ..
            } => {
                state.root_views.retain(|(c, s, k, _)| {
                    c != computer || *s != *slot || *k != "UAV"
                });
                state
                    .root_views
                    .push((*computer, *slot, "UAV", *address));
            }
            Record::SetRootConstants {
                computer,
                slot,
                values,
                offset,
                ..
            } => {
                state.root_constants.retain(|(c, s, _, _)| c != computer || s != slot);
                state
                    .root_constants
                    .push((*computer, *slot, values.clone(), *offset));
                // Accumulate into the push scratch as draw state; the
                // push itself happens in `record_draw` with the drawing
                // pipeline's layout, after the bind. Validation tracks
                // push state per layout object, and one frame draws
                // under two pipelines (loading + purple) with two
                // layouts — a stream-position push only ever satisfies
                // one (observed at e2228b6: pushes_replayed=1/frame yet
                // CmdDraw still reported push-not-called), and draws
                // before the set in stream order got none at all
                // (18/19 pushes at bb2b9f9). D3D12 semantics are
                // state-based: set once, applies to every later draw
                // until changed; unwritten dwords read zero. Interim
                // mapping: one 256 B block at offset 0 (per-parameter
                // signature offsets are not recorded yet).
                if !computer {
                    let start = *offset as usize;
                    if start + values.len() > push_scratch.len() {
                        coverage::skipped(PUSH_OUT_OF_RANGE);
                    }
                    for (i, v) in values.iter().enumerate() {
                        if let Some(slot) = push_scratch.get_mut(start + i) {
                            *slot = *v;
                        }
                    }
                }
            }
            Record::ClearRtv { colour, .. } => {
                // In-stream order: the guest's clear lands where the guest
                // issued it, between draws. The pass opened with a CLEAR
                // fill (the caller's colour choice); these attachment
                // clears then land in order on top. The handle is the
                // guest backbuffer handle; the acquired swapchain image
                // is the only attachment this rung has. Proof 2a
                // (magenta kill-switch) is "magenta regardless", so it
                // suppresses in-stream clears entirely.
                if !magenta_clear_on() {
                    super::record::clear_colour_attachment(runtime, cmd, *colour, extent);
                    rep.clears_replayed += 1;
                }
            }
            Record::ClearDsv { .. } => {
                // No depth attachment on the swapchain-bound pass; the
                // walker's clears count stands. Named, not silent.
                coverage::skipped("replay::clear::dsv-not-replayed");
            }
            Record::Draw {
                vertices,
                instances,
                ..
            } if suppressed => {
                draw_idx += 1;
                // Negative control: count the resolvable draw, record
                // nothing; the guest clear presents alone.
                if state.draw_block_reason(false).is_none() {
                    rep.suppressed += 1;
                    coverage::skipped(DRAW_SUPPRESSED);
                }
            }
            Record::Draw {
                vertices,
                instances,
                start_vertex,
                start_instance,
                ..
            } => {
                let this_draw = draw_idx;
                draw_idx += 1;
                if draw_window.is_some_and(|(lo, hi)| !(lo..hi).contains(&this_draw)) {
                    rep.suppressed += 1;
                } else {
                record_draw(
                    runtime,
                    cmd,
                    extent,
                    &state,
                    *vertices,
                    *instances,
                    0,
                    0,
                    *start_vertex,
                    *start_instance,
                    false,
                    solid_on,
                    cap_first_only,
                    &push_scratch,
                    this_draw,
                    &mut heap_written,
                    &mut recorded_first,
                    &mut rep,
                );
                }
            }
            Record::DrawIndexed {
                indices,
                instances,
                ..
            } if suppressed => {
                draw_idx += 1;
                if state.draw_block_reason(true).is_none() {
                    rep.suppressed += 1;
                    coverage::skipped(DRAW_SUPPRESSED);
                }
            }
            Record::DrawIndexed {
                indices,
                instances,
                start_index,
                vertex_offset,
                start_instance,
                ..
            } => {
                let this_draw = draw_idx;
                draw_idx += 1;
                if draw_window.is_some_and(|(lo, hi)| !(lo..hi).contains(&this_draw)) {
                    rep.suppressed += 1;
                } else {
                // The solid pair reads no buffers, so an indexed draw's
                // index count is the vertex count to record: the triangle
                // is drawn either way, which is the kill-switch's point.
                record_draw(
                    runtime,
                    cmd,
                    extent,
                    &state,
                    *indices,
                    *instances,
                    *start_index,
                    *vertex_offset,
                    0,
                    *start_instance,
                    true,
                    solid_on,
                    cap_first_only,
                    &push_scratch,
                    this_draw,
                    &mut heap_written,
                    &mut recorded_first,
                    &mut rep,
                );
                }
            }
            Record::Dispatch { .. } | Record::DispatchMesh { .. } => {
                if let Some(key) = &state.pipeline
                    && is_refused_compute(key)
                {
                    rep.skipped_refused_dispatches += 1;
                    coverage::skipped(DISPATCH_SKIPPED_REFUSED);
                }
            }
            _ => {}
        }
    }
    rep.approximate = rep.skipped_refused_dispatches > 0;
    rep
}

/// Records one guest draw (or counts why it was not), per the module docs.
#[allow(clippy::too_many_arguments)]
/// Env-gated push/list dump range over the recorded-draw sequence
/// (`DARNER_VULKAN_DUMP_PUSHLIST=N` or `A-B`): the discriminator
/// instrument for "draws execute but the screen stays black" —
/// compare pushed dwords + list head against the surviving
/// single-mechanism streams. Off (no range) = zero behaviour change.
static DUMP_PUSHLIST: OnceLock<Option<(u64, u64)>> = OnceLock::new();
static DRAW_SEQ: AtomicU64 = AtomicU64::new(0);

fn dump_pushlist_range() -> Option<(u64, u64)> {
    *DUMP_PUSHLIST.get_or_init(|| {
        let v = std::env::var("DARNER_VULKAN_DUMP_PUSHLIST").ok()?;
        let v = v.trim();
        if let Some((a, b)) = v.split_once('-') {
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        } else {
            Some((0, v.parse().ok()?))
        }
    })
}

fn record_draw(
    runtime: &Runtime,
    cmd: vk::CommandBuffer,
    extent: vk::Extent2D,
    state: &ReplayState,
    vertices: u32,
    instances: u32,
    start_index: u32,
    vertex_offset: i32,
    first_vertex: u32,
    first_instance: u32,
    indexed: bool,
    solid_on: bool,
    cap_first_only: bool,
    push_scratch: &[u32; 64],
    this_draw: u32,
    heap_written: &mut std::collections::HashMap<(Option<u64>, Option<u64>), HeapWritten>,
    recorded_first: &mut bool,
    rep: &mut ExecReport,
) {
    // Only resolvable draws are candidates (the same test the walker
    // uses); a blocked draw is the walker's count, not this one's.
    if state.draw_block_reason(indexed).is_some() {
        return;
    }
    // The diagnostic cap: after the first recorded draw, later resolvable
    // draws count as `not_recorded` (in the open, never silent). The real
    // path passes `cap_first_only = false` and records or refuses every
    // one, so `not_recorded` stays 0 there by construction.
    if cap_first_only && *recorded_first {
        rep.not_recorded += 1;
        return;
    }
    let Some(key) = &state.pipeline else { return };

    if solid_on {
        // Proof 2: the solid pair in place of the guest's shaders, counts
        // from the guest record. The pair is made for the swapchain's
        // format â€” but `execute` does not know it; the caller passes the
        // extent only. The pipeline is made for the format the present
        // path selected, read back through the one place that knows it.
        let format = current_present_format(runtime);
        let Some(pipe) = solid_pipeline(runtime, format) else {
            coverage::skipped(DRAW_REFUSED_SHADER);
            rep.refused += 1;
            return;
        };
        super::record::bind_pipeline(runtime, cmd, pipe);
        super::record::set_viewport(
            runtime,
            cmd,
            0.0,
            0.0,
            extent.width as f32,
            extent.height as f32,
            0.0,
            1.0,
        );
        super::record::set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
        super::record::draw(runtime, cmd, vertices.max(3), instances.max(1), 0, 0);
        coverage::did(DRAW_SOLID_REPLACED);
        rep.solid_replaced += 1;
        rep.drawn += 1;
        if rep.first_draw_pipeline.is_none() {
            rep.first_draw_pipeline = Some(key.clone());
        }
        *recorded_first = true;
        return;
    }

    // Kill-switch off: the guest's own translated shaders through the
    // pso factory (DS2 draft MSG-2157): recorded descriptor + strides
    // in, created pipeline (or named refusal) out. A refusal is
    // counted, never drawn black in silence, never a solid fallback.
    let Some((vs_hash, ps_hash)) = parse_vs_ps(key) else {
        tracing::error!(
            pipeline = %key,
            "vulkan: replay: refusing to build a guest pipeline for a key that is not \
             exactly one vertex: and one pixel: shader"
        );
        coverage::skipped(DRAW_REFUSED_SHADER);
        rep.refused += 1;
        return;
    };
    let strides: Vec<(u32, u32)> = state
        .vertex_buffers
        .iter()
        .enumerate()
        .filter_map(|(slot, v)| v.map(|(_, _, stride)| (slot as u32, stride)))
        .collect();
    match super::pso::guest_pipeline(
        runtime,
        &vs_hash,
        &ps_hash,
        state.pipeline_desc.as_ref(),
        state.topology,
        &strides,
        current_present_format(runtime),
    ) {
        Ok(made) => {
            let heaps = (state.heaps.first().copied(), state.heaps.get(1).copied());
            let index = heap_written.get(&heaps).map_or(heap_written.len(), |w| w.index);
            let Some(sets) = snapshot_sets(runtime, cmd, this_draw, index, &made) else {
                coverage::skipped("replay::bind::snapshot-allocation-failed");
                rep.refused += 1;
                return;
            };
            let (
                pipe,
                layout,
                range,
                bind_mask,
                synth,
                roots,
                tables,
                user_data,
                structures,
            ) = (
                made.pipeline,
                made.layout,
                made.push_range,
                made.bind_mask,
                made.synth,
                made.roots,
                made.tables,
                made.user_data,
                made.structures,
            );
            super::record::bind_pipeline(runtime, cmd, pipe);
            // Factory-allocated sets: immutable samplers (set 0, only
            // when declared) + heaps (set 2). Set 1 binds with shadow
            // writes (B3); counted interim per draw.
            if bind_mask & 1 != 0 {
                super::record::bind_descriptor_set(runtime, cmd, layout, 0, &sets[0..1]);
            }
            if bind_mask & 4 != 0 {
                super::record::bind_descriptor_set(runtime, cmd, layout, 2, &sets[2..3]);
            }
            let written_ref = heap_written.entry(heaps).or_insert_with(|| {
                let mut slots = HeapWritten { index, ..Default::default() };
                if let Some(h) = heaps.0 {
                    if b3_buffers_on() {
                        slots.buffers.extend(fill_heap_buffers(runtime, sets[2], h));
                    }
                    if b3_images_on() {
                        let (sampled, storage) = fill_heap_images(runtime, sets[2], h);
                        slots.sampled.extend(sampled);
                        slots.storage.extend(storage);
                    }
                }
                if let Some(h) = heaps.1 {
                    fill_sampler_heap(runtime, sets[2], h);
                }
                slots
            });
            // Set-1 shadow writes: direct roots (stage 1, engine-known
            // sizes via rootsize::bound, consumed per bind) + root
            // tables (stage 2 below, guest heap records parsed at draw).
            // Typed texture UAVs/sampler ranges count as unwritten until
            // image/sampler writes land (stage 3).
            let mut declared_total = 0u32;
            let mut written_total = 0u32;
            if roots.any() {
                let mut written = 0u32;
                for &slot in &roots.cbvs {
                    if let Some((_, _, _, addr)) = state
                        .root_views
                        .iter()
                        .find(|(c, s, k, _)| !*c && *s == slot as u32 && *k == "CBV")
                        && let Some(size) = crate::rootsize::bound(false, false, slot as u32, *addr)
                            .filter(|s| *s > 0 && *s <= u32::MAX as u64)
                        && let Some(buf) = guest_buffer(runtime, *addr, size as u32)
                    {
                        super::descriptor::write_buffer(
                            runtime,
                            sets[1],
                            slot as u32,
                            0,
                            vk::DescriptorType::STORAGE_BUFFER,
                            buf,
                            0,
                            size,
                        );
                        written += 1;
                    }
                }
                for &slot in &roots.srvs {
                    if let Some((_, _, _, addr)) = state
                        .root_views
                        .iter()
                        .find(|(c, s, k, _)| !*c && *s == slot as u32 && *k == "SRV")
                        && let Some(size) = crate::rootsize::bound(false, false, slot as u32, *addr)
                            .filter(|s| *s > 0 && *s <= u32::MAX as u64)
                        && let Some(buf) = guest_buffer(runtime, *addr, size as u32)
                    {
                        super::descriptor::write_buffer(
                            runtime,
                            sets[1],
                            super::descriptor::ROOT_SRV_BASE + slot as u32,
                            0,
                            vk::DescriptorType::STORAGE_BUFFER,
                            buf,
                            0,
                            size,
                        );
                        written += 1;
                    }
                }
                for &slot in &roots.uavs {
                    if let Some((_, _, _, addr)) = state
                        .root_views
                        .iter()
                        .find(|(c, s, k, _)| !*c && *s == slot as u32 && *k == "UAV")
                        && let Some(size) = crate::rootsize::bound(false, true, slot as u32, *addr)
                            .filter(|s| *s > 0 && *s <= u32::MAX as u64)
                        && let Some(buf) = guest_buffer(runtime, *addr, size as u32)
                    {
                        super::descriptor::write_buffer(
                            runtime,
                            sets[1],
                            super::descriptor::ROOT_UAV_BASE + slot as u32,
                            0,
                            vk::DescriptorType::STORAGE_BUFFER,
                            buf,
                            0,
                            size,
                        );
                        written += 1;
                    }
                }
                written_total += written;
                declared_total += roots.count();
            }
            // Root-table list buffer (B3 stage 2, corrected model per
            // DS2 MSG-2300): table reads lower to ONE list buffer at
            // set-1 binding 1276 (t252 SLOT_TABLES) — per-range
            // descriptor writes to 1026+ do not exist in the SPIR-V.
            // Contents: guest table descriptor k (byte b) -> host view
            // slot index in list dword b/32. Structures-mode CBV
            // ranges take the plain-slot encoding too (decoder
            // accepts both; targeted ensures below land them).
            let mut list_bases: std::collections::HashMap<u8, u32> =
                std::collections::HashMap::new();
            // Sampler-table first-descriptor byte offsets (index * 16),
            // recorded in the list loop for the push synth below.
            let mut sampler_bases: std::collections::HashMap<u8, u64> =
                std::collections::HashMap::new();
            // Only populated when the push/list dump instrument is on.
            let mut list_head: Vec<u32> = Vec::new();
            // (bound-missing, words-missing, view-missing, written,
            // gated-to-null) for the dump line: names which resolution
            // step starves the list fill, and how many slot indices
            // were held back because no fill wrote that descriptor.
            let mut list_stats = (0u32, 0u32, 0u32, 0u32, 0u32);
            if b3_list_on() && roots.srvs.contains(&252) && !tables.is_empty() {
                // Fixed-size zeroed list buffer: shader reads past the
                // filled span land on zeros (null slot), never past the
                // allocation (device-lost suspect at ff89702 was the
                // span-sized buffer; see b3_toggle bisect).
                let mut list: Vec<u32> = vec![0; 65536];
                let mut bases: Vec<(u8, u32)> = Vec::new();
                for (slot, ranges) in &tables {
                    let mut span_dwords = 1u32;
                    for (idx, tb) in ranges.iter().enumerate() {
                        let end = tb.table_offset_dwords
                            + range_count(ranges, idx) * u32::from(tb.dwords);
                        span_dwords = span_dwords.max(end);
                    }
                    let base_dwords = ((list.len() + 63) / 64 * 64) as u32;
                    let need = base_dwords as usize + span_dwords as usize;
                    if list.len() < need {
                        list.resize(need, 0);
                    }
                    bases.push((*slot, base_dwords * 4));
                    let heap_base = state
                        .heaps
                        .first()
                        .copied()
                        .and_then(crate::descriptor::start_of)
                        .unwrap_or(0);
                    let bound = state
                        .root_tables
                        .iter()
                        .find(|(c, s, _)| !*c && *s == *slot as u32)
                        .map(|(_, _, h)| *h);
                    // Sampler tables never enter `list_bases` (no t252
                    // list for them): record the first descriptor's byte
                    // offset in the sampler heap for the push synth
                    // (emitter contract: descriptor index * 16).
                    if ranges
                        .iter()
                        .any(|tb| tb.kind == darner_shader::native::ResourceType::Sampler)
                    {
                        let sampler_base = state
                            .heaps
                            .get(1)
                            .copied()
                            .and_then(crate::descriptor::start_of)
                            .unwrap_or(0);
                        if let (Some(h), true) = (bound, sampler_base != 0)
                            && h >= sampler_base
                        {
                            sampler_bases.insert(*slot, h - sampler_base);
                        }
                    }
                    for (idx, tb) in ranges.iter().enumerate() {
                        let count = range_count(ranges, idx);
                        declared_total += count;
                        // Structures-mode CBV ranges used to skip here
                        // ("need in-heap offset encoding, stage 3"):
                        // their constants read as zeros, collapsing
                        // VS transforms. The decoder accepts BOTH
                        // encodings (top bit = in-heap offset, clear =
                        // plain slot at byte 0 — lower.rs in_heap), so
                        // the targeted plain-slot ensure below is a
                        // valid encoding for them too. No skip.
                        let Some(handle) = bound else {
                            list_stats.0 += 1;
                            continue;
                        };
                        for i in 0..count {
                            let byte_off = tb.table_offset_dwords as u64 * 4
                                + i as u64 * tb.dwords as u64 * 4;
                            let Some(words) = guest_desc_words(handle + byte_off)
                            else {
                                list_stats.1 += 1;
                                continue;
                            };
                            let Some(view) = crate::descriptor::view_from(words)
                            else {
                                list_stats.2 += 1;
                                continue;
                            };
                            // `view` is classified below for gating.
                            let li = (base_dwords + (byte_off / 32) as u32) as usize;
                            if li < list.len() {
                                // List dwords are GUEST HEAP SLOT indices
                                // (shader.rs: "descriptor at byte b is the
                                // view at heap slot in dword b/32"), NOT
                                // host registry indices (words[1]) — the
                                // fa2585f device-lost: registry indices
                                // sent shaders to unrelated HEAP_VIEWS
                                // slots. Absolute guest slot = table's
                                // heap offset + descriptor ordinal.
                                let guest_slot = if handle >= heap_base && heap_base != 0 {
                                    ((handle - heap_base) / 32 + byte_off / 32) as u32
                                } else {
                                    (byte_off / 32) as u32
                                };
                                if trace_vb_on()
                                    && let Some((caddr, clen)) = view_buffer_range(&view)
                                {
                                    let cn = (clen as usize).min(64);
                                    let cptr = crate::pieces::readable(
                                        caddr,
                                        cn as u64,
                                        crate::pieces::Reader::Map,
                                    );
                                    if cptr != 0 {
                                        // SAFETY: readable-range copy from guest memory.
                                        let cbytes = unsafe {
                                            std::slice::from_raw_parts(cptr as *const u8, cn)
                                        };
                                        let cfloats: Vec<f32> = cbytes
                                            .chunks_exact(4)
                                            .take(16)
                                            .map(|c| {
                                                f32::from_le_bytes(c.try_into().unwrap())
                                            })
                                            .collect();
                                        tracing::info!(
                                            "vulkan: cbv-trace list guest_slot={guest_slot} addr={caddr:#x} len={clen} first_floats={cfloats:?}"
                                        );
                                    }
                                }
                                // Emit decision: direct guest slot when
                                // the prefix fills wrote it (low slots),
                                // else a dense host remap (guest slots
                                // reach 552703 vs the 65536-entry arrays)
                                // with a targeted descriptor write at the
                                // host slot. Anything not ensured gates
                                // to the null slot (0), which reads zero
                                // safely — an emitted-but-unwritten index
                                // dereferences garbage descriptor memory
                                // (the b1e3635 purple-transition hang).
                                let emit: Option<u32> = {
                                    use crate::descriptor::View;
                                    #[derive(Clone, Copy, Debug, PartialEq)]
                                    enum Kind {
                                        Buffer,
                                        Sampled,
                                        Storage,
                                    }
                                    let kind = if matches!(&view, View::Placed(true, resource, _) if resource[0] != 1) {
                                        Some(Kind::Storage)
                                    } else if view.is_buffer() {
                                        Some(Kind::Buffer)
                                    } else {
                                        match &view {
                                            View::Shader(..) => Some(Kind::Sampled),
                                            View::Unordered(..) => Some(Kind::Storage),
                                            View::Placed(false, ..) => Some(Kind::Sampled),
                                            View::Placed(true, ..) => Some(Kind::Storage),
                                            _ => None,
                                        }
                                    };
                                    let cap = if kind == Some(Kind::Storage) {
                                        runtime.features.max_storage_images.max(1)
                                    } else {
                                        runtime.features.max_sampled_images.max(1)
                                    };
                                    let direct_ok = kind.is_some_and(|k| {
                                        guest_slot < cap
                                            && !written_ref.dense_hosts.contains(&guest_slot)
                                            && match k {
                                                Kind::Buffer => {
                                                    written_ref.buffers.contains(&guest_slot)
                                                }
                                                Kind::Sampled => {
                                                    written_ref.sampled.contains(&guest_slot)
                                                }
                                                Kind::Storage => {
                                                    written_ref.storage.contains(&guest_slot)
                                                }
                                            }
                                    });
                                    match kind {
                                        None => None,
                                        Some(_) if direct_ok => Some(guest_slot),
                                        Some(k) => {
                                            let host = written_ref.dense_slot(guest_slot, cap).unwrap_or(cap);
                                            if host >= cap {
                                                None
                                            } else {
                                                let already = match k {
                                                    Kind::Buffer => {
                                                        written_ref.buffers.contains(&host)
                                                    }
                                                    Kind::Sampled => {
                                                        written_ref.sampled.contains(&host)
                                                    }
                                                    Kind::Storage => {
                                                        written_ref.storage.contains(&host)
                                                    }
                                                };
                                                if already {
                                                    Some(host)
                                                } else {
                                                    let ensured = match k {
                                                        Kind::Buffer => {
                                                            view_buffer_range(&view)
                                                                .filter(|(_, len)| {
                                                                    *len > 0
                                                                        && *len <= u32::MAX as u64
                                                                })
                                                                .and_then(|(addr, len)| {
                                                                    guest_buffer(
                                                                        runtime,
                                                                        addr,
                                                                        len as u32,
                                                                    )
                                                                    .map(|b| (b, len))
                                                                })
                                                                .map(|(buf, len)| {
                                                                    super::descriptor::write_buffer(
                                                                        runtime,
                                                                        sets[2],
                                                                        super::descriptor::HEAP_VIEWS,
                                                                        host,
                                                                        vk::DescriptorType::STORAGE_BUFFER,
                                                                        buf,
                                                                        0,
                                                                        len,
                                                                    );
                                                                    true
                                                                })
                                                                .unwrap_or(false)
                                                        }
                                                        Kind::Sampled => mirrored_image(
                                                            runtime,
                                                            &view,
                                                        )
                                                        .map(|(sampled, _)| {
                                                            super::descriptor::write_sampled_image(
                                                                runtime,
                                                                sets[2],
                                                                host,
                                                                sampled,
                                                                vk::ImageLayout::GENERAL,
                                                            );
                                                            true
                                                        })
                                                        .unwrap_or(false),
                                                        Kind::Storage => mirrored_image(
                                                            runtime,
                                                            &view,
                                                        )
                                                        .and_then(|(_, s)| s)
                                                        .map(|storage| {
                                                            super::descriptor::write_image(
                                                                runtime,
                                                                sets[2],
                                                                super::descriptor::HEAP_UAV_IMAGES,
                                                                host,
                                                                vk::DescriptorType::STORAGE_IMAGE,
                                                                storage,
                                                                vk::ImageLayout::GENERAL,
                                                            );
                                                            true
                                                        })
                                                        .unwrap_or(false),
                                                    };
                                                    if ensured {
                                                        match k {
                                                            Kind::Buffer => {
                                                                written_ref.buffers.insert(host);
                                                            }
                                                            Kind::Sampled => {
                                                                written_ref.sampled.insert(host);
                                                            }
                                                            Kind::Storage => {
                                                                written_ref.storage.insert(host);
                                                            }
                                                        }
                                                        Some(host)
                                                    } else {
                                                        if trace_images_on() {
                                                            tracing::info!(
                                                                "vulkan: list ensure failed guest_slot={guest_slot} host={host} kind={k:?} view={view:?}"
                                                            );
                                                        }
                                                        None
                                                    }
                                                }
                                            }
                                        }
                                    }
                                };
                                match emit {
                                    Some(slot) => {
                                        list[li] = slot;
                                        list_stats.3 += 1;
                                        written_total += 1;
                                    }
                                    None => {
                                        list_stats.4 += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                if dump_pushlist_range().is_some() {
                    // Head at the first table's real base (fills land
                    // at base_dwords, not at vec offset 0 — the f7b2e51
                    // dump read offset 0 and reported zeros).
                    let start = bases
                        .first()
                        .map(|(_, b)| (*b / 4) as usize)
                        .unwrap_or(0)
                        .min(list.len());
                    list_head = list[start..(start + 16).min(list.len())].to_vec();
                }
                if !bases.is_empty() {
                    let mut bytes = Vec::with_capacity(list.len() * 4);
                    for d in &list {
                        bytes.extend_from_slice(&d.to_le_bytes());
                    }
                    if let Some(buf) = scratch_buffer(runtime, (cmd, this_draw, UploadKind::List), &bytes) {
                        super::descriptor::write_buffer(
                            runtime,
                            sets[1],
                            1276,
                            0,
                            vk::DescriptorType::STORAGE_BUFFER,
                            buf,
                            0,
                            bytes.len() as u64,
                        );
                        list_bases = bases.into_iter().collect();
                    }
                }
            }
            if written_total > 0 {
                super::record::bind_descriptor_set(runtime, cmd, layout, 1, &sets[1..2]);
                rep.roots_written += written_total;
            }
            if declared_total > 0 && written_total < declared_total {
                coverage::skipped(BIND_SET1_NOT_WRITTEN);
            }
            // Push after bind (per-layout tracking), full declared
            // range from the accumulated scratch, zero where unwritten.
            if range > 0 {
                let mut scratch = vec![0u8; range as usize];
                if b3_push_on() {
                    // Hybrid push (bisect verdict 16ce178): legacy
                    // recorded-constants scratch is the base (proven
                    // safe in run3); ONLY Table user-data dwords are
                    // synthesized (list_base*8). Full synthesis
                    // remapped PS constants through the VS-first union
                    // and lost the device combined with the list buffer.
                    let mut synth = *push_scratch;
                    for e in &user_data {
                        if (e.index as usize) >= 64 {
                            continue;
                        }
                        if e.root == darner_shader::native::RootType::Table {
                            synth[e.index as usize] = match list_bases.get(&e.slot) {
                                Some(b) => b * 8,
                                // Sampler table: byte offset of its first
                                // descriptor (index * 16) in the sampler
                                // heap; absent -> 0 (previous behaviour).
                                None => sampler_bases
                                    .get(&e.slot)
                                    .map(|o| *o as u32)
                                    .unwrap_or(0),
                            };
                        }
                    }
                    if let Some((lo, hi)) = dump_pushlist_range() {
                        let seq = DRAW_SEQ.fetch_add(1, Ordering::Relaxed);
                        if (lo..=hi).contains(&seq) {
                            let ud_tables: Vec<(u32, u8)> = user_data
                                .iter()
                                .filter(|e| e.root == darner_shader::native::RootType::Table)
                                .map(|e| (e.index, e.slot))
                                .collect();
                            tracing::info!(
                                "vulkan: pushlist seq={seq} key={key} pushall={:x?} listbase0={:x?} list_bases={list_bases:?} list_stats(bound,words,view,written,gated)={list_stats:?} ud_tables(idx,slot)={ud_tables:?}",
                                &synth[..],
                                &list_head[..],
                            );
                        }
                    }
                    let n = (synth.len() * 4).min(scratch.len());
                    // SAFETY: synth is a local [u32; 64] alive for the call.
                    let src = unsafe {
                        std::slice::from_raw_parts(synth.as_ptr() as *const u8, n)
                    };
                    scratch[..n].copy_from_slice(src);
                } else {
                    // Bisect fallback (DARNER_VULKAN_B3_PUSH=0): legacy
                    // accumulated recorded-constants scratch.
                    let n = (push_scratch.len() * 4).min(scratch.len());
                    // SAFETY: `push_scratch` is owned by the caller for
                    // the whole execute; u8 reads of u32 words need no
                    // alignment.
                    let src = unsafe {
                        std::slice::from_raw_parts(push_scratch.as_ptr() as *const u8, n)
                    };
                    scratch[..n].copy_from_slice(src);
                }
                super::record::push_constants(runtime, cmd, layout, 0, &scratch);
                rep.pushes_replayed += 1;
                coverage::did(PUSH_REPLAYED);
            }
            super::record::set_viewport(
                runtime,
                cmd,
                0.0,
                0.0,
                extent.width as f32,
                extent.height as f32,
                0.0,
                1.0,
            );
            super::record::set_scissor(runtime, cmd, 0, 0, extent.width, extent.height);
            // Rectangles (topology 17): CPU-expand non-indexed rects
            // into scratch (factory maps 17 to TRIANGLE_LIST on exactly
            // this contract); indexed rects refuse named for now.
            if state.topology == 17 && indexed {
                coverage::skipped(BIND_RECT_INDEXED);
                rep.refused += 1;
                return;
            }
            let rect_scratch = if state.topology == 17 && !indexed {
                match expand_rects_guest(runtime, state, (cmd, this_draw, UploadKind::Rect)) {
                    Some(b) => Some(b),
                    None => {
                        coverage::skipped(BIND_RECT_UNRESOLVED);
                        rep.refused += 1;
                        return;
                    }
                }
            } else {
                None
            };
            // Vertex buffers from recorded views (mirrored guest bytes,
            // refreshed per bind). Unresolvable view = named refusal of
            // this draw, never an invalid bind.
            for (slot, view) in state.vertex_buffers.iter().enumerate() {
                if slot == 0 && rect_scratch.is_some() {
                    continue;
                }
                let Some((addr, size, _stride)) = view else { continue };
                match guest_buffer(runtime, *addr, *size) {
                    Some(buf) => {
                        super::record::bind_vertex_buffer(runtime, cmd, slot as u32, buf, 0)
                    }
                    None => {
                        coverage::skipped(BIND_VB_UNRESOLVED);
                        rep.refused += 1;
                        return;
                    }
                }
            }
            // Synthetic zero-fill binding for VS locations the recorded
            // layout lacks (factory-declared; dummy buffer from pso).
            if let Some((slot, buf)) = synth {
                super::record::bind_vertex_buffer(runtime, cmd, slot, buf, 0);
            }
            if let Some(buf) = rect_scratch {
                super::record::bind_vertex_buffer(runtime, cmd, 0, buf, 0);
            }
            // Blend constants from OMSetBlendFactor state (dynamic
            // state the factory declares; D3D12 default zeros).
            super::record::set_blend_constants(runtime, cmd, state.blend_factor);
            if trace_vb_on() && rep.drawn == 0 {
                trace_first_vertices(state);
                trace_first_cbv(state);
            }
            let draw_vertices = if rect_scratch.is_some() {
                (vertices / 3).max(1) * 6
            } else {
                vertices.max(3)
            };
            if indexed {
                let Some((addr, size, format)) = state.index_buffer else {
                    coverage::skipped(BIND_IB_UNRESOLVED);
                    rep.refused += 1;
                    return;
                };
                // DXGI index formats (format.rs table): 57=R16_UINT, 42=R32_UINT.
                let itype = match format {
                    57 => vk::IndexType::UINT16,
                    42 => vk::IndexType::UINT32,
                    _ => {
                        coverage::skipped(BIND_IB_FORMAT);
                        rep.refused += 1;
                        return;
                    }
                };
                let Some(buf) = guest_buffer(runtime, addr, size) else {
                    coverage::skipped(BIND_IB_UNRESOLVED);
                    rep.refused += 1;
                    return;
                };
                super::record::bind_index_buffer(runtime, cmd, buf, 0, itype);
                super::record::draw_indexed(
                    runtime,
                    cmd,
                    vertices,
                    instances.max(1),
                    start_index,
                    vertex_offset,
                    first_instance,
                );
            } else {
                super::record::draw(
                    runtime,
                    cmd,
                    draw_vertices,
                    instances.max(1),
                    first_vertex,
                    first_instance,
                );
            }
            rep.drawn += 1;
            if rep.first_draw_pipeline.is_none() {
                rep.first_draw_pipeline = Some(key.clone());
            }
            *recorded_first = true;
        }
        Err(_) => {
            // Named refusal already logged once by the factory.
            coverage::skipped(DRAW_REFUSED_SHADER);
            rep.refused += 1;
        }
    }
}

/// The swapchain format the present path selected, for the solid pair's
/// pipeline. `present_boot` records it when the driver is made; until
/// then (no driver yet) there is no frame to draw into anyway.
static PRESENT_FORMAT: LazyLock<Mutex<Option<vk::Format>>> = LazyLock::new(|| Mutex::new(None));

/// Records the present path's swapchain format. Called by `present_boot`
/// when the driver is made (and on rebuild).
pub fn set_present_format(format: vk::Format) {
    *PRESENT_FORMAT.lock().unwrap_or_else(|e| e.into_inner()) = Some(format);
}

fn current_present_format(_runtime: &Runtime) -> vk::Format {
    PRESENT_FORMAT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .unwrap_or(vk::Format::B8G8R8A8_UNORM)
}

/// Parses a `stage:hash` key into its (vertex, pixel) hashes. `None` for
/// anything that is not exactly one `vertex:` and one `pixel:` entry.
fn parse_vs_ps(key: &str) -> Option<(String, String)> {
    let (mut vs, mut ps) = (None, None);
    for part in key.split_whitespace() {
        let (stage, hash) = part.split_once(':')?;
        match stage {
            "vertex" => vs = Some(hash.to_string()),
            "pixel" => ps = Some(hash.to_string()),
            _ => return None,
        }
    }
    Some((vs?, ps?))
}

/// Whether `key` is the loading pair (the first picture's pair).
pub fn is_loading(key: &str) -> bool {
    is_loading_pair(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_slots_skip_prefix_descriptors_and_keep_guest_identity() {
        let mut w = HeapWritten::default();
        w.buffers.insert(1);
        w.sampled.insert(2);
        w.storage.insert(3);
        assert_eq!(w.dense_slot(999_999, 6), Some(4));
        w.sampled.insert(4);
        assert_eq!(w.dense_slot(999_999, 6), Some(4));
        assert!(w.dense_hosts.contains(&4));
        assert_eq!(w.dense_slot(4, 6), Some(5));
        assert_eq!(w.dense_slot(888_888, 6), None);
    }

    #[test]
    fn root_snapshots_are_distinct_across_draws_and_batches() {
        let positions: std::collections::HashSet<_> =
            (0..ROOT_BATCH * 3).map(root_position).collect();
        assert_eq!(positions.len(), ROOT_BATCH as usize * 3);
        assert_eq!(root_position(ROOT_BATCH), (1, 0));
    }

    /// A frame shaped like the steady menu frame Claude described: one
    /// pipeline, targets bound, VB+IB set, then indexed draws with an
    /// untyped root-table call in between.
    fn menu_like_frame() -> Vec<Record> {
        vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa111".into()), ("ps", "bbb222".into())],
                desc: None,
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
            Record::SetRootTable { computer: false, slot: 3, handle: 0x5000 },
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
        let _device_guard = super::super::device::device_test_guard();
        let stream = menu_like_frame();
        let rep = walk(321, &stream);
        assert_eq!(rep.draws, 2);
        assert_eq!(rep.draw_indexed, 2);
        assert_eq!(rep.resolvable_draws, 2);
        assert!(rep.blocked_draws.is_empty());
        assert_eq!(rep.shape, (2, 0, 0, 1));
        // The root-table call is typed now: it is state, not an `Other`, so
        // nothing untyped is left behind in this fixture.
        assert!(rep.other.is_empty(), "{:?}", rep.other);
    }

    #[test]
    fn a_draw_without_a_pipeline_is_blocked_and_attributed_to_none() {
        let _device_guard = super::super::device::device_test_guard();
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
        let _device_guard = super::super::device::device_test_guard();
        // Claude's proof 4: "if any draw was skipped, list which pipeline
        // hashes." The key must be the same joined form frame counts use.
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "d166c341".into()), ("ps", "e370f602".into())],
                desc: None,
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
        let _device_guard = super::super::device::device_test_guard();
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa".into())],
                desc: None,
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
        let _device_guard = super::super::device::device_test_guard();
        // Claude's 0860: the loading draw may need no VB/IB â€” it reads
        // through a heap. The walker must not block it, but must count it
        // apart so the dump shows the path taken.
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa".into())],
                desc: None,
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
        let _device_guard = super::super::device::device_test_guard();
        let stream = vec![
            Record::SetPipeline {
                shaders: vec![("vs", "aaa".into())],
                desc: None,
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
        let _device_guard = super::super::device::device_test_guard();
        let stream = vec![Record::Dispatch { x: 1, y: 1, z: 1 }];
        let rep = walk(4, &stream);
        assert_eq!(rep.dispatches, 1);
        assert_eq!(rep.blocked_draws[0].1, DISPATCH_NO_PIPELINE);
    }

    #[test]
    fn blocked_draws_aggregate_per_pipeline_and_reason() {
        let _device_guard = super::super::device::device_test_guard();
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
        let _device_guard = super::super::device::device_test_guard();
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
            desc: None,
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
        let _device_guard = super::super::device::device_test_guard();
        // Every variant formats without panicking, and the untyped one
        // says so â€” the dump's whole point.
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
                desc: None,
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
            Record::SetDescriptorHeaps {
                heaps: vec![0x10, 0x20],
            },
            Record::SetRootTable {
                computer: false,
                slot: 1,
                handle: 0x10,
            },
            Record::SetRootConstants {
                computer: false,
                slot: 2,
                values: vec![1, 2, 3],
                offset: 0,
            },
            Record::SetRootCBV {
                computer: true,
                slot: 0,
                address: 0x30,
            },
            Record::SetRootSRV {
                computer: false,
                slot: 0,
                address: 0x40,
                size: 0,
            },
            Record::SetRootUAV {
                computer: false,
                slot: 0,
                address: 0x50,
                size: 0,
            },
            Record::Other("SetGraphicsRootConstants"),
        ];
        for r in &all {
            let line = dump_record(r);
            assert!(!line.is_empty(), "{r:?}");
        }
        assert!(dump_record(&Record::Other("X")).contains("untyped"));
    }

    /// The typed root/heap records print their payloads (how one proves the
    /// dump is naming them, per Claude's 1040 order 3) and a frame that uses
    /// only typed records leaves nothing in the `Other` bucket.
    /// A solid-colour `HostShader` whose SPIR-V is the hand-written pair's
    /// given stage words (already `u32` words): `words()` round-trips
    /// byte-for-word. `spirv_error: None` + non-empty `spirv` is the
    /// translated shape the guest path accepts.
    fn solid_words_host(words: &[u32], stage: darner_shader::HwStage) -> darner_shader::emit::HostShader {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        darner_shader::emit::HostShader {
                stage,
                dxil: Vec::new(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                table_bindings: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
                spirv: bytes,
                spirv_error: None,
        }
    }

    /// Registers the solid pair's translated words under the purple
    /// transition hashes so `execute`'s real path finds them by prefix.
/// Returns the (vertex, pixel) prefixes the fixture streams use.
    fn register_purple_pair() -> (&'static str, &'static str) {
        use darner_shader::HwStage;
        crate::pipeline::insert_test_translation(
            "vertex",
            "d166c341988178de".into(),
            solid_words_host(super::super::solid_pair::SOLID_VERT, HwStage::Vs),
        );
        crate::pipeline::insert_test_translation(
            "pixel",
            "e370f602fa0db9b2".into(),
            solid_words_host(super::super::solid_pair::SOLID_FRAG, HwStage::Ps),
        );
        ("d166c341988178de", "e370f602fa0db9b2")
    }

    /// The frame for the mutation tests: a resolvable pair draw, an
    /// in-stream clear (white) landing *after* it, then a second draw of
    /// the same pair. If the consumer caps at the first draw, collapses
    /// to the last clear, or reorders, the readback is the wrong colour
    /// and the test fails â€” that is the point (Answer2 mutation rule).
    fn ordered_pair_frame(vs: &str, ps: &str) -> Vec<Record> {
        vec![
            Record::SetPipeline {
                shaders: vec![("vertex", vs.into()), ("pixel", ps.into())],
                desc: None,
            },
            Record::SetRenderTargets {
                rtvs: vec![0x1000],
                dsv: 0,
            },
            // Real streams always set topology before drawing (census:
            // 4 for the indexed block); the factory refuses the
            // UNDEFINED(0) default by name, so the fixture does too.
            Record::SetPrimitiveTopology { topology: 4 },
            Record::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
            // In-stream clear BETWEEN the two draws: white must land
            // over the first draw's orange, then the second draw must
            // repaint orange over it. Any reordering or collapsing reads
            // white or blue instead of orange.
            Record::ClearRtv {
                handle: 0x1000,
                colour: [1.0, 1.0, 1.0, 1.0],
            },
            Record::Draw {
                vertices: 3,
                instances: 1,
                start_vertex: 0,
                start_instance: 0,
            },
        ]
    }

    /// Runs `execute` over `stream` into a 4x4 offscreen image on the real
    /// device and reads every texel back. Mirrors the solid-pair test's
    /// fixture; the pass opens `LOAD_OP_LOAD` with a blue fill so a
    /// never-cleared, never-drawn texel reads blue.
    fn execute_and_readback(stream: &[Record]) -> (ExecReport, Vec<[u8; 4]>) {
        let runtime = Runtime::get().expect("a device");
        let extent = vk::Extent2D { width: 4, height: 4 };
        let size = (extent.width * extent.height * 4) as u64;
        let device = runtime.device();

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { device.create_image(&image_info, None) }.expect("colour image");
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let memory = super::super::memory::allocate(
            runtime,
            &requirements,
            super::super::memory::Kind::Default,
            false,
            false,
            "execute fixture image",
        )
        .expect("image memory");
        unsafe { device.bind_image_memory(image, memory.0, 0) }.expect("bind image");
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None) }.expect("view");

        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        let readback = unsafe { device.create_buffer(&buffer_info, None) }.expect("readback buffer");
        let rb_req = unsafe { device.get_buffer_memory_requirements(readback) };
        let rb_memory = super::super::memory::allocate(
            runtime,
            &rb_req,
            super::super::memory::Kind::Upload,
            false,
            false,
            "execute fixture readback",
        )
        .expect("readback memory");
        unsafe { device.bind_buffer_memory(readback, rb_memory.0, 0) }.expect("bind readback");

        let mut pool =
            super::super::cmd::Pool::new(runtime, super::super::device::Family::Graphics)
                .expect("a pool");
        let cmd = pool.begin(runtime).expect("a command buffer");

        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_colour = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_colour));
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };

        // Blue fill at load: a texel nothing touches reads blue.
        let colour = super::super::record::Colour {
            view,
            resolve: vk::ImageView::null(),
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            clear: vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] },
            },
        };
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent };
        super::super::record::begin_rendering(runtime, cmd, area, &[colour], None);

        let rep = execute(runtime, cmd, extent, stream, None);

        super::super::record::end_rendering(runtime, cmd);

        let from_colour = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range);
        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&from_colour));
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 });
        unsafe {
            device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback,
                std::slice::from_ref(&region),
            )
        };

        assert!(pool.end(runtime, cmd), "the pass must close cleanly");

        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        let semaphore = unsafe { device.create_semaphore(&sem_info, None) }.expect("semaphore");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore)
            .value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal));
        let submitted = unsafe {
            device.queue_submit2(
                runtime.queue(super::super::device::Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        };
        if submitted.is_err() {
            eprintln!("vulkan: submit failed ({submitted:?}); skipping the execute readback");
            unsafe {
                device.destroy_semaphore(semaphore, None);
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory.0, None);
                device.destroy_buffer(readback, None);
                device.free_memory(rb_memory.0, None);
                pool.destroy(runtime);
            }
            return (rep, Vec::new());
        }
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&semaphore))
            .values(&[1u64]);
        let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
        assert_eq!(waited, Ok(()), "the submission should finish within 5 s");

        let mut pixels = vec![0u8; size as usize];
        unsafe {
            let ptr = device
                .map_memory(rb_memory.0, 0, size, vk::MemoryMapFlags::empty())
                .expect("map readback");
            std::ptr::copy_nonoverlapping(ptr as *const u8, pixels.as_mut_ptr(), size as usize);
            device.unmap_memory(rb_memory.0);
        }
        unsafe {
            device.destroy_semaphore(semaphore, None);
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory.0, None);
            device.destroy_buffer(readback, None);
            device.free_memory(rb_memory.0, None);
            pool.destroy(runtime);
        }
        let texels: Vec<[u8; 4]> = pixels
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]])
            .collect();
        (rep, texels)
    }

    /// Answer2 mutation rule, part 1: reintroducing the first-draw cap on
    /// the real path MUST fail this test. Stream: draw, white clear, draw.
    /// Correct order paints orange last; the cap leaves white (clear over
    /// draw 1, no draw 2) â€” asserted orange, so the cap cannot return.
    #[test]
    fn a_later_draw_is_recorded_after_an_in_stream_clear() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else { return };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let _ = runtime;
        let (vs, ps) = register_purple_pair();
        set_present_format(vk::Format::R8G8B8A8_UNORM);
        assert!(!solid_draw_asked(), "the real path needs the kill-switch off");
        assert!(!draws_suppressed(), "the real path needs suppress off");

        let stream = ordered_pair_frame(vs, ps);
        let (rep, texels) = execute_and_readback(&stream);
        assert_eq!(rep.drawn, 2, "both resolvable draws record: {:?}", rep);
        assert_eq!(rep.not_recorded, 0, "the real path never caps: {:?}", rep);
        assert_eq!(rep.clears_replayed, 1, "the in-stream clear lands: {:?}", rep);
        assert_eq!(rep.refused, 0, "the guest pair translates: {:?}", rep);
        assert!(!texels.is_empty(), "the device readback must have run");
        let (er, _eg, eb, ea) = super::super::solid_pair::SOLID_COLOUR;
        for (i, px) in texels.iter().enumerate() {
            assert_eq!(
                [px[0], px[2], px[3]],
                [er, eb, ea],
                "texel {i}: the SECOND draw must repaint over the white clear: {px:?}"
            );
        }
    }

    /// Answer2 mutation rule, part 2 (the negative direction): the same
    /// stream WITHOUT the final draw must read white â€” proving the clear
    /// is in-stream and the test above actually discriminates order.
    /// If clear-collapsing returned, both frames would agree and the
    /// pair of assertions could not both hold.
    #[test]
    fn a_clear_between_draws_is_not_collapsed() {
        let _device_guard = super::super::device::device_test_guard();
        let Some(runtime) = Runtime::get() else { return };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let _ = runtime;
        let (vs, ps) = register_purple_pair();
        set_present_format(vk::Format::R8G8B8A8_UNORM);
        assert!(!solid_draw_asked());
        assert!(!draws_suppressed());

        // Draw, white clear â€” and STOP. Correct: white everywhere.
        let mut stream = ordered_pair_frame(vs, ps);
        stream.pop(); // drop the second draw
        let (rep, texels) = execute_and_readback(&stream);
        assert_eq!(rep.drawn, 1, "{:?}", rep);
        assert_eq!(rep.clears_replayed, 1, "{:?}", rep);
        assert!(!texels.is_empty());
        for (i, px) in texels.iter().enumerate() {
            assert_eq!(
                *px,
                [255, 255, 255, 255],
                "texel {i}: the in-stream white clear must erase the first draw: {px:?}"
            );
        }
    }

    #[test]
    fn typed_root_records_dump_their_payloads() {
        let _device_guard = super::super::device::device_test_guard();
        let cases: Vec<(Record, &str)> = vec![
            (
                Record::SetDescriptorHeaps { heaps: vec![0x101, 0x202] },
                "SetDescriptorHeaps [0x101, 0x202]",
            ),
            (
                Record::SetRootTable { computer: false, slot: 3, handle: 0x5000 },
                "SetGraphicsRootTable slot=3 handle=0x5000",
            ),
            (
                Record::SetRootConstants {
                    computer: true,
                    slot: 1,
                    values: vec![0x10, 0x20],
                    offset: 4,
                },
                "SetComputeRootConstants slot=1 offset=4 values=[0x10, 0x20]",
            ),
            (
                Record::SetRootCBV { computer: false, slot: 0, address: 0x3000 },
                "SetGraphicsRootCBV slot=0 address=0x3000",
            ),
            (
                Record::SetRootSRV { computer: false, slot: 2, address: 0x4000, size: 0 },
                "SetGraphicsRootSRV slot=2 address=0x4000 size=0",
            ),
            (
                Record::SetRootUAV { computer: true, slot: 5, address: 0x6000, size: 0 },
                "SetComputeRootUAV slot=5 address=0x6000 size=0",
            ),
        ];
        for (r, want) in &cases {
            assert_eq!(&dump_record(r), want);
        }
        let stream: Vec<Record> = cases.into_iter().map(|(r, _)| r).collect();
        let rep = walk(9, &stream);
        assert!(rep.other.is_empty(), "typed records must not fall into Other: {:?}", rep.other);
    }
}
