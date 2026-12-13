//! Guest pipeline factory: recorded pipeline descriptor + translated
//! shader words -> `VkPipeline` (DS2 draft `MSG-2157`, sign-off
//! `MSG-1635`).
//!
//! The contract in one paragraph: numbering is the emitter's (set 1
//! root bindings by slot base, set 2 bindless heaps, set 0 immutable
//! samplers — see `descriptor.rs`); the push block is a fixed 256 B
//! when either stage declares user data; vertex input comes from the
//! **recorded** input layout (`RecordedPipeline`, Option A), never
//! inferred from SPIR-V; blend-enabled pipelines refuse named in v1;
//! every refusal is a named [`PsoRefusal`], logged once per
//! (pipeline, reason) and counted by the caller — never a silent
//! default, never a fallback to the solid pair. Successful pipelines
//! live for the process; the cache is keyed by the resolved key
//! (hashes, resolved formats, topology, vertex fingerprint) plus the
//! creation strides, which the caller re-presents per draw.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

use ash::vk;
use darner_shader::emit::StaticSampler;

use super::descriptor;
use super::device::Runtime;
use super::pipeline::{self, Graphics};
use crate::pipeline::RecordedPipeline;

/// Why a guest pipeline could not be made. Every variant is named in
/// the log (once per pipeline+reason) and counted by the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PsoRefusal {
    ShaderRefused { stage: &'static str, reason: String },
    VertexInputUnrecorded,
    VertexBufferUnbound { slot: u32 },
    VertexInputCountMismatch { recorded: u32, declared: u32 },
    VertexFormatUnsupported(u32),
    FormatUnsupported(u32),
    TopologyUnsupported(u32),
    BlendUnsupported,
    LogicOpUnsupported,
    CullUnsupported(u32),
    FillUnsupported,
    SampleCountUnsupported(u32),
    ColourOutputCountMismatch { written: u32, targets: u32 },
    PushRangeUnavailable,
    LayoutFailed(String),
    CreationRefused,
}

impl PsoRefusal {
    /// Stable short name for log-once keys and counters.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            PsoRefusal::ShaderRefused { .. } => "shader-refused",
            PsoRefusal::VertexInputUnrecorded => "vertex-input-unrecorded",
            PsoRefusal::VertexBufferUnbound { .. } => "vertex-buffer-unbound",
            PsoRefusal::VertexInputCountMismatch { .. } => "vertex-input-count-mismatch",
            PsoRefusal::VertexFormatUnsupported(_) => "vertex-format-unsupported",
            PsoRefusal::FormatUnsupported(_) => "format-unsupported",
            PsoRefusal::TopologyUnsupported(_) => "topology-unsupported",
            PsoRefusal::BlendUnsupported => "blend-unsupported",
            PsoRefusal::LogicOpUnsupported => "logic-op-unsupported",
            PsoRefusal::CullUnsupported(_) => "cull-unsupported",
            PsoRefusal::FillUnsupported => "fill-unsupported",
            PsoRefusal::SampleCountUnsupported(_) => "sample-count-unsupported",
            PsoRefusal::ColourOutputCountMismatch { .. } => "colour-output-count-mismatch",
            PsoRefusal::PushRangeUnavailable => "push-range-unavailable",
            PsoRefusal::LayoutFailed(_) => "layout-failed",
            PsoRefusal::CreationRefused => "creation-refused",
        }
    }
}

impl std::fmt::Display for PsoRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PsoRefusal::ShaderRefused { stage, reason } => {
                write!(f, "the {stage} shader refused: {reason}")
            }
            PsoRefusal::VertexInputUnrecorded => {
                write!(f, "no recorded input layout for this pipeline")
            }
            PsoRefusal::VertexBufferUnbound { slot } => {
                write!(f, "input slot {slot} was never bound to a vertex buffer")
            }
            PsoRefusal::VertexInputCountMismatch { recorded, declared } => write!(
                f,
                "recorded input layout has {recorded} elements, the VS declares {declared} inputs"
            ),
            PsoRefusal::VertexFormatUnsupported(fmt) => {
                write!(f, "no Vulkan vertex format for DXGI_FORMAT {fmt}")
            }
            PsoRefusal::FormatUnsupported(fmt) => {
                write!(f, "no Vulkan format for DXGI_FORMAT {fmt}")
            }
            PsoRefusal::TopologyUnsupported(t) => {
                write!(f, "guest topology value {t} has no confirmed Vulkan mapping")
            }
            PsoRefusal::BlendUnsupported => {
                write!(f, "blend-enabled pipelines refuse in pso v1 (desc mapping is later work)")
            }
            PsoRefusal::LogicOpUnsupported => {
                write!(f, "logic-op other than NOOP refuses in pso v1")
            }
            PsoRefusal::CullUnsupported(m) => write!(f, "guest cull mode {m} is not mapped"),
            PsoRefusal::FillUnsupported => write!(f, "wireframe fill refuses in pso v1"),
            PsoRefusal::SampleCountUnsupported(n) => {
                write!(f, "sample count {n} refuses in pso v1 (1 only)")
            }
            PsoRefusal::ColourOutputCountMismatch { written, targets } => write!(
                f,
                "PS writes {written} colour outputs to {targets} render targets"
            ),
            PsoRefusal::PushRangeUnavailable => {
                write!(f, "the 256 B push block exceeds this device's push-constant limit")
            }
            PsoRefusal::LayoutFailed(why) => write!(f, "pipeline layout could not be made: {why}"),
            PsoRefusal::CreationRefused => {
                write!(f, "vkCreateGraphicsPipelines refused (reason logged at creation)")
            }
        }
    }
}

/// The set-1 root bindings this pipeline's layout declares, by kind
/// (root-parameter indices). Returned with every created pipeline so
/// the replay consumer can shadow-write direct roots (B3) without
/// re-deriving the union.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RootBindings {
    pub cbvs: Vec<u8>,
    pub srvs: Vec<u8>,
    pub uavs: Vec<u8>,
    pub uav_images: Vec<u8>,
}

impl RootBindings {
    pub(crate) fn any(&self) -> bool {
        !self.cbvs.is_empty()
            || !self.srvs.is_empty()
            || !self.uavs.is_empty()
            || !self.uav_images.is_empty()
    }
    pub(crate) fn count(&self) -> u32 {
        (self.cbvs.len() + self.srvs.len() + self.uavs.len() + self.uav_images.len()) as u32
    }
}

/// Cache key: everything that changes the created pipeline. Formats
/// are the **resolved** Vulkan raws; `vertex_fingerprint` hashes the
/// recorded elements (slot/format/offset/per-instance sequence).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PsoKey {
    vs_hash: String,
    ps_hash: String,
    colour_formats: Vec<i32>,
    depth_format: i32,
    topology: u32,
    vertex_fingerprint: u64,
    /// Creation strides per slot: a VB stride is pipeline state in
    /// Vulkan but per-view state in D3D12, and the carousel census
    /// shows one pipeline drawn with four different strides — so
    /// stride sets are distinct pipelines, not a mismatch refusal.
    strides: Vec<(u32, u32)>,
}

/// Everything a created guest pipeline hands the replay consumer.
pub(crate) struct Made {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub push_range: u32,
    pub sampler_set: vk::DescriptorSet,
    pub root_layout: vk::DescriptorSetLayout,
    pub heap_layout: vk::DescriptorSetLayout,
    pub bind_mask: u32,
    pub synth: Option<(u32, vk::Buffer)>,
    pub roots: RootBindings,
    /// Declared root-table ranges by root parameter (B3 stage 2
    /// shadow writes), guest range order per parameter.
    pub tables: Vec<(u8, Vec<darner_shader::emit::TableBinding>)>,
    /// Unioned user-data entries (push-block synthesis at draw time).
    pub user_data: Vec<darner_shader::emit::UserData>,
    /// Host plan structures mode (either stage): CBV table ranges use
    /// in-heap offset encoding instead of slot indices (stage 3).
    pub structures: bool,
}

struct CachedPipe {
    pipeline: Graphics,
    layout: descriptor::Layout,
    /// Synthetic zero-fill binding (slot, dummy buffer) when the VS
    /// uses locations the recorded layout lacks.
    synth: Option<(u32, vk::Buffer)>,
    // Only set 0 is immutable across command buffers.
    _sampler_pool: Option<descriptor::Pool>,
    _samplers: Vec<vk::Sampler>,
    sampler_set: vk::DescriptorSet,
    /// Sets the consumer binds per draw: bit0 = set 0 (only when the
    /// layout declares immutable samplers), bit2 = heap set 2.
    /// Set 1 joins when shadow writes land (binding rung B3).
    bind_mask: u32,
    /// Declared set-1 root bindings (for shadow writes at draw time).
    roots: RootBindings,
    /// Declared root-table ranges by root parameter.
    tables: Vec<(u8, Vec<darner_shader::emit::TableBinding>)>,
    user_data: Vec<darner_shader::emit::UserData>,
    structures: bool,
}

static PIPES: LazyLock<Mutex<HashMap<PsoKey, CachedPipe>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Refusals already logged (once per pipeline+reason pair).
static REFUSED_ONCE: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn log_refusal_once(key_label: &str, refusal: &PsoRefusal) {
    let once_key = format!("{key_label}|{}", refusal.name());
    let mut held = REFUSED_ONCE.lock().unwrap_or_else(|e| e.into_inner());
    if held.insert(once_key) {
        tracing::warn!(
            pipeline = %key_label,
            refusal = refusal.name(),
            "{refusal}"
        );
    }
}

/// The vertex fingerprint of a recorded pipeline descriptor (0 when
/// unrecorded): a stable hash of the element sequence the factory
/// derives attributes from.
pub(crate) fn vertex_fingerprint(desc: Option<&RecordedPipeline>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    if let Some(d) = desc {
        for e in &d.elements {
            (e.slot, e.format, e.offset, e.per_instance).hash(&mut h);
        }
    }
    h.finish()
}

/// Makes (or returns the cached) guest pipeline for a VS+PS key under
/// the recorded descriptor, the guest topology value currently in
/// effect, and the caller's bound vertex strides. Returns the
/// pipeline handle, its layout (for push constants), and the declared
/// push range in bytes (0 = none). Process-lifetime handles; the
/// cache lock is never held across creation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn guest_pipeline(
    runtime: &Runtime,
    vs_hash: &str,
    ps_hash: &str,
    desc: Option<&RecordedPipeline>,
    topology: u32,
    strides: &[(u32, u32)],
    present_format: vk::Format,
) -> Result<Made, PsoRefusal> {
    let key_label = format!("vertex:{vs_hash} pixel:{ps_hash}");
    match make(
        runtime,
        vs_hash,
        ps_hash,
        desc,
        topology,
        strides,
        present_format,
    ) {
        Ok(out) => Ok(out),
        Err(refusal) => {
            log_refusal_once(&key_label, &refusal);
            Err(refusal)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make(
    runtime: &Runtime,
    vs_hash: &str,
    ps_hash: &str,
    desc: Option<&RecordedPipeline>,
    topology: u32,
    strides: &[(u32, u32)],
    present_format: vk::Format,
) -> Result<Made, PsoRefusal> {
    // 4 = Xbox TRIANGLELIST; 17 = Xbox RECTANGLES (draw.rs:7372) mapped to
    // TRIANGLE_LIST because replay expands rects CPU-side before drawing
    // (primitive::expand_rects; DS2 MSG-2130 recommendation, correcting
    // MSG-1830). Indexed rect draws refuse at the consumer.
    let vk_topology = match topology {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        4 | 17 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        other => return Err(PsoRefusal::TopologyUnsupported(other)),
    };

    // ---- formats (desc raw DXGI -> resolved Vk; fallback present) ----
    let (colour_raws, depth_raw): (Vec<i32>, i32) = match desc {
        Some(d) => (
            d.rtv_formats.iter().map(|f| *f as i32).collect(),
            d.dsv_format as i32,
        ),
        None => (vec![present_format.as_raw()], 0),
    };
    let mut colour_formats: Vec<vk::Format> = Vec::with_capacity(colour_raws.len());
    for (raw, is_fallback) in colour_raws
        .iter()
        .zip(std::iter::repeat(desc.is_none()))
    {
        if is_fallback {
            // Already a resolved Vk raw (present fallback).
            colour_formats.push(vk::Format::from_raw(*raw));
            continue;
        }
        let f = super::format::vk_format_exact(*raw as i32);
        if f == vk::Format::UNDEFINED {
            return Err(PsoRefusal::FormatUnsupported(*raw as u32));
        }
        colour_formats.push(f);
    }
    // Single-target pipelines render into the swapchain image this
    // rung (no offscreen RTV bridge yet): a lone recorded format
    // differing from the swapchain's only mismatches at draw
    // (measured: R8G8B8A8 pipe vs B8G8R8A8 swapchain x11). Float
    // outputs convert identically — force the present format.
    if colour_formats.len() == 1 {
        colour_formats[0] = present_format;
    }
    let depth_format = if depth_raw == 0 {
        vk::Format::UNDEFINED
    } else {
        let f = super::format::vk_format_exact(depth_raw as i32);
        if f == vk::Format::UNDEFINED {
            return Err(PsoRefusal::FormatUnsupported(depth_raw as u32));
        }
        f
    };

    let key = PsoKey {
        vs_hash: vs_hash.to_string(),
        ps_hash: ps_hash.to_string(),
        colour_formats: colour_formats.iter().map(|f| f.as_raw()).collect(),
        depth_format: depth_format.as_raw(),
        topology,
        vertex_fingerprint: vertex_fingerprint(desc),
        strides: strides.to_vec(),
    };
    {
        let held = PIPES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = held.get(&key) {
            let range = push_range_of(&cached.layout);
            return Ok(Made {
                pipeline: cached.pipeline.pipeline(),
                layout: cached.layout.pipeline_layout(),
                push_range: range,
                sampler_set: cached.sampler_set,
                root_layout: cached.layout.set_layout(descriptor::SET_ROOTS),
                heap_layout: cached.layout.set_layout(descriptor::SET_HEAPS),
                bind_mask: cached.bind_mask,
                synth: cached.synth,
                roots: cached.roots.clone(),
                tables: cached.tables.clone(),
                user_data: cached.user_data.clone(),
                structures: cached.structures,
            });
        }
    }

    // ---- shaders: lookup, words, capability check (named refusals) ----
    let vs_t = stage_translated(runtime, vs_hash, "vertex")?;
    let ps_t = stage_translated(runtime, ps_hash, "pixel")?;
    let vs_words = stage_words(&vs_t, "vertex", vs_hash)?;
    // Debug ladder (Claude MSG-0650 item 5): DARNER_VULKAN_PS_SOLID=1
    // substitutes the solid-pair fragment shader (no inputs, constant
    // colour out) for the guest pixel shader. Guest VS, state and
    // descriptors stay; if the picture appears, geometry/state are
    // fine and guest PS data (textures/CBV) is the zero source.
    let ps_words = if ps_solid_on() {
        super::solid_pair::SOLID_FRAG.to_vec()
    } else {
        stage_words(&ps_t, "pixel", ps_hash)?
    };
    for (words, stage) in [(&vs_words, "vertex"), (&ps_words, "pixel")] {
        if let Some(cap) = unbacked_capability(runtime, words) {
            return Err(PsoRefusal::ShaderRefused {
                stage,
                reason: format!(
                    "its SPIR-V declares {cap}, which no enabled device feature backs"
                ),
            });
        }
    }
    let vs_meta = darner_shader::emit::spirv::shader_meta(&vs_t.host.spirv);
    let ps_meta = if ps_solid_on() {
        let bytes: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        darner_shader::emit::spirv::shader_meta(&bytes)
    } else {
        darner_shader::emit::spirv::shader_meta(&ps_t.host.spirv)
    };

    // ---- fixed-function v1 rules (refuse named, never guess) ----
    // Blend is mapped (not refused): refusing it blocks every purple
    // draw (census: blend-enabled), which is worse than a bounded
    // enum mapping with named refusal on unmapped values. Logic-op
    // still refuses (no Info field for it).
    // Debug control (Claude MSG-0650 ladder): DARNER_VULKAN_NO_BLEND=1
    // forces blend off on guest pipelines. Null-texture fragments
    // (alpha 0) under SRC_ALPHA blending over an alpha-0 clear stay
    // invisible; with blend off their RGB (if any) would show. One
    // run with it on separates erase-by-blend from zero-output.
    let blend = match desc {
        Some(d) if d.blend_enable && !no_blend_forced() => Some(map_blend(d)?),
        _ => None,
    };
    if let Some(d) = desc {
        // D3D12_LOGIC_OP_NOOP is the only pass-through value; anything
        // else refuses named (no Info field for logic ops in v1).
        if d.logic_op
            != windows::Win32::Graphics::Direct3D12::D3D12_LOGIC_OP_NOOP.0 as u32
        {
            return Err(PsoRefusal::LogicOpUnsupported);
        }
        if d.sample_count != 1 {
            return Err(PsoRefusal::SampleCountUnsupported(d.sample_count));
        }
        if !d.fill_solid {
            return Err(PsoRefusal::FillUnsupported);
        }
    }
    // Colour outputs beyond bound targets are NOT refused: D3D12
    // discards them, Vulkan does too, and the purple PS declares more
    // outputs than the single bound RTV on the working backend
    // (measured: 17 of 20 carousel draws refused on this check).
    // `ps_meta.colour_outputs` stays available for diagnostics.

    // ---- vertex input from the recorded layout (Option A) ----
    let mut synth: Option<(u32, vk::Buffer)> = None;
    let (bindings, attributes) = match desc {
        None => {
            if vs_meta.vertex_input_count > 0 {
                return Err(PsoRefusal::VertexInputUnrecorded);
            }
            (Vec::new(), Vec::new())
        }
        Some(d) => {
            if d.elements.len() as u32 != vs_meta.vertex_input_count {
                // Tolerated, not refused: D3D12 feeds zero to VS inputs
                // beyond the layout, and the driver creates the pipeline
                // with per-location validation errors for the missing
                // ones. Measured reality (purple pair: 3 recorded vs 12
                // declared, working on D3D12 today) beats a blanket
                // refusal that blocks every draw. Synthetic zero-fill
                // attributes for the missing locations are the follow-up
                // (needs per-location meta from DS2).
                tracing::warn!(
                    recorded = d.elements.len(),
                    declared = vs_meta.vertex_input_count,
                    "vulkan: pso: input count mismatch tolerated (missing locations are validation errors, not refusals)"
                );
            }
            let mut bindings: Vec<pipeline::Binding> = Vec::new();
            let mut attributes: Vec<pipeline::Attribute> = Vec::new();
            for (i, e) in d.elements.iter().enumerate() {
                let format = super::format::vk_format_exact(e.format as i32);
                if format == vk::Format::UNDEFINED {
                    return Err(PsoRefusal::VertexFormatUnsupported(e.format));
                }
                attributes.push(pipeline::Attribute {
                    location: i as u32,
                    binding: e.slot,
                    format,
                    offset: e.offset,
                });
                if !bindings.iter().any(|b| b.binding == e.slot) {
                    let stride = strides
                        .iter()
                        .find(|(slot, _)| *slot == e.slot)
                        .map(|(_, stride)| *stride)
                        .ok_or(PsoRefusal::VertexBufferUnbound { slot: e.slot })?;
                    bindings.push(pipeline::Binding {
                        binding: e.slot,
                        stride,
                        instance: e.per_instance,
                    });
                }
            }
            // Synthetic zero-fill for statically-used locations the
            // recorded layout lacks (D3D12 feeds zero there): declare
            // them over a dummy zero binding the caller binds per draw.
            {
                let recorded_locs: std::collections::HashSet<u32> =
                    (0..d.elements.len() as u32).collect();
                let mut by_loc: std::collections::HashMap<
                    u32,
                    (u32, darner_shader::emit::spirv::ScalarKind),
                > = std::collections::HashMap::new();
                for vi in &vs_meta.vertex_inputs {
                    let e = by_loc.entry(vi.location).or_insert((0, vi.kind));
                    e.0 = e.0.max(vi.component + 1);
                }
                let missing: Vec<u32> = by_loc
                    .keys()
                    .copied()
                    .filter(|l| !recorded_locs.contains(l))
                    .collect();
                if !missing.is_empty() {
                    let slot = d
                        .elements
                        .iter()
                        .map(|e| e.slot)
                        .max()
                        .map(|s| s + 1)
                        .unwrap_or(0);
                    if slot <= 31
                        && let Some(buf) = zero_vertex_buffer(runtime)
                    {
                        for loc in &missing {
                            let (width, kind) = by_loc[loc];
                            attributes.push(pipeline::Attribute {
                                location: *loc,
                                binding: slot,
                                format: synth_format(kind, width),
                                offset: 0,
                            });
                        }
                        bindings.push(pipeline::Binding {
                            binding: slot,
                            stride: 0,
                            instance: false,
                        });
                        synth = Some((slot, buf));
                    }
                }
                refine_synthetic_formats(&mut attributes, d.elements.len(), &vs_words);
            }
            (bindings, attributes)
        }
    };

    // ---- layout inputs, unioned over both stages ----
    let union = |a: &[u8], b: &[u8]| {
        let mut v: Vec<u8> = a.iter().chain(b).copied().collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let root_cbvs = union(&vs_t.host.root_cbvs, &ps_t.host.root_cbvs);
    let root_srvs = union(&vs_t.host.root_srvs, &ps_t.host.root_srvs);
    let root_uavs = union(&vs_t.host.root_uavs, &ps_t.host.root_uavs);
    let mut root_uav_images: Vec<u8> = Vec::new();
    for slot in vs_meta
        .texture_uav_slots
        .iter()
        .chain(&ps_meta.texture_uav_slots)
    {
        if *slot > u8::MAX as u32 {
            return Err(PsoRefusal::LayoutFailed(format!(
                "texture UAV slot {slot} exceeds the root-parameter index range"
            )));
        }
        root_uav_images.push(*slot as u8);
    }
    root_uav_images.sort_unstable();
    root_uav_images.dedup();
    let roots = RootBindings {
        cbvs: root_cbvs.clone(),
        srvs: root_srvs.clone(),
        uavs: root_uavs.clone(),
        uav_images: root_uav_images.clone(),
    };
    // Root-table ranges merged over both stages by root parameter,
    // deduplicated, sorted by table offset (range counts derive from
    // consecutive offsets at draw time, B3 stage 2).
    let mut tables: Vec<(u8, Vec<darner_shader::emit::TableBinding>)> = Vec::new();
    for (slot, ranges) in vs_t
        .host
        .table_bindings
        .iter()
        .chain(&ps_t.host.table_bindings)
    {
        let group = match tables.iter_mut().find(|(s, _)| s == slot) {
            Some((_, g)) => g,
            None => {
                tables.push((*slot, Vec::new()));
                &mut tables.last_mut().unwrap().1
            }
        };
        for r in ranges {
            if !group.contains(r) {
                group.push(*r);
            }
        }
    }
    for (_, group) in &mut tables {
        group.sort_by_key(|r| r.table_offset_dwords);
    }
    // User-data union by dword index (VS first on conflict — the
    // emitter lays both stages into one shared push block).
    let mut user_data: Vec<darner_shader::emit::UserData> = Vec::new();
    for u in vs_t.host.user_data.iter().chain(&ps_t.host.user_data) {
        if !user_data.iter().any(|x| x.index == u.index) {
            user_data.push(*u);
        }
    }
    let structures = vs_t.plan().structures || ps_t.plan().structures;
    let static_samplers = merge_samplers(
        &vs_t.host.static_samplers,
        if ps_solid_on() { &[] } else { &ps_t.host.static_samplers },
    )?;
    let samplers = static_samplers.len() as u32;
    // Fixed 256 B block whenever either stage declares user data
    // (emitter guarantee, draft §2); refused named on <256 B devices.
    let constants = if vs_t.host.user_data.is_empty() && ps_t.host.user_data.is_empty() {
        0
    } else if runtime.features.max_push_constants >= 256 {
        256
    } else {
        return Err(PsoRefusal::PushRangeUnavailable);
    };
    let Some(mut layout) = descriptor::Layout::new(
        runtime,
        &root_cbvs,
        &root_srvs,
        &root_uavs,
        &root_uav_images,
        samplers,
        constants,
    ) else {
        return Err(PsoRefusal::LayoutFailed(
            "descriptor::Layout::new refused (logged at creation)".into(),
        ));
    };

    // ---- fixed-function state (mapped, or refused above) ----
    let (cull, front_face) = match desc {
        Some(d) => {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_CULL_MODE_BACK, D3D12_CULL_MODE_FRONT, D3D12_CULL_MODE_NONE,
            };
            let cull = if d.cull_mode == D3D12_CULL_MODE_NONE.0 as u32 {
                vk::CullModeFlags::NONE
            } else if d.cull_mode == D3D12_CULL_MODE_FRONT.0 as u32 {
                vk::CullModeFlags::FRONT
            } else if d.cull_mode == D3D12_CULL_MODE_BACK.0 as u32 {
                vk::CullModeFlags::BACK
            } else {
                return Err(PsoRefusal::CullUnsupported(d.cull_mode));
            };
            // Verbatim mapping: the Y flip lives in the viewport
            // (record::set_viewport negative height, porting guide
            // §5 exactly-once), so framebuffer winding matches
            // D3D12 NDC and front_ccw maps directly. (a077ec8 flipped
            // front-face under positive viewports instead — visible
            // but upside-down; superseded.)
            let front = if d.front_ccw {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            };
            (cull, front)
        }
        None => (vk::CullModeFlags::NONE, vk::FrontFace::COUNTER_CLOCKWISE),
    };
    let depth = if depth_format == vk::Format::UNDEFINED {
        None
    } else {
        match desc {
            Some(d) => Some(pipeline::Depth {
                test: d.depth_enable,
                write: d.depth_write,
                compare: compare_op(d.depth_func)?,
            }),
            None => Some(pipeline::Depth {
                test: true,
                write: true,
                compare: vk::CompareOp::LESS,
            }),
        }
    };

    let info = pipeline::Info {
        stages: [
            pipeline::Stage {
                stage: vk::ShaderStageFlags::VERTEX,
                words: &vs_words,
                entry: "main",
            },
            pipeline::Stage {
                stage: vk::ShaderStageFlags::FRAGMENT,
                words: &ps_words,
                entry: "main",
            },
        ],
        bindings: &bindings,
        attributes: &attributes,
        colour_formats: &colour_formats,
        depth_format,
        topology: vk_topology,
        cull,
        front_face,
        blend,
        depth,
        samples: vk::SampleCountFlags::TYPE_1,
    };
    let Some(mut pipeline) = pipeline::create(runtime, &layout, &info) else {
        // SAFETY: nothing uses the layout.
        unsafe { layout.destroy(runtime) };
        return Err(PsoRefusal::CreationRefused);
    };
    let (sampler_pool, sampler_set) = if samplers == 0 {
        (None, vk::DescriptorSet::null())
    } else if let Some((pool, sets)) = descriptor::Pool::batch(
        runtime, layout.set_layout(descriptor::SET_SAMPLERS), 1,
        &[(vk::DescriptorType::SAMPLER, samplers)],
    ) {
        (Some(pool), sets[0])
    } else {
        // SAFETY: nothing submitted yet.
        unsafe {
            pipeline.destroy(runtime);
            layout.destroy(runtime);
        }
        return Err(PsoRefusal::LayoutFailed("sampler allocation failed".into()));
    };
    let mut handles = Vec::with_capacity(samplers as usize);
    for sampler in static_samplers {
        let info = static_sampler_info(sampler, runtime.features.sampler_anisotropy);
        // SAFETY: the info owns no borrowed pointers.
        match unsafe { runtime.device().create_sampler(&info, None) } {
            Ok(handle) => handles.push(handle),
            Err(e) => {
                // SAFETY: none of these objects have been submitted.
                unsafe {
                    for handle in handles {
                        runtime.device().destroy_sampler(handle, None);
                    }
                    if let Some(mut pool) = sampler_pool {
                        pool.destroy(runtime);
                    }
                    pipeline.destroy(runtime);
                    layout.destroy(runtime);
                }
                return Err(PsoRefusal::LayoutFailed(format!("static sampler creation failed ({e})")));
            }
        }
    }
    if !handles.is_empty() {
        descriptor::write_static_samplers(runtime, sampler_set, &handles);
    }
    let bind_mask = (if samplers > 0 { 1 } else { 0 }) | 0b100;
    let range = push_range_of(&layout);
    let out = Made {
        pipeline: pipeline.pipeline(),
        layout: layout.pipeline_layout(),
        push_range: range,
        sampler_set,
        root_layout: layout.set_layout(descriptor::SET_ROOTS),
        heap_layout: layout.set_layout(descriptor::SET_HEAPS),
        bind_mask,
        synth,
        roots: roots.clone(),
        tables: tables.clone(),
        user_data: user_data.clone(),
        structures,
    };
    let mut held = PIPES.lock().unwrap_or_else(|e| e.into_inner());
    held.entry(key).or_insert(CachedPipe {
        pipeline,
        layout,
        synth,
        _sampler_pool: sampler_pool,
        _samplers: handles,
        sampler_set,
        bind_mask,
        roots,
        tables,
        user_data,
        structures,
    });
    Ok(out)
}

/// Both stages index the same set 0 array. A conflicting register needs
/// shader-side remapping before that pair can be represented faithfully.
fn merge_samplers<'a>(
    vs: &'a [StaticSampler],
    ps: &'a [StaticSampler],
) -> Result<&'a [StaticSampler], PsoRefusal> {
    if let Some(n) = vs.iter().zip(ps).position(|(v, p)| v != p) {
        return Err(PsoRefusal::LayoutFailed(format!("conflicting static samplers at s{n}")));
    }
    Ok(if vs.len() > ps.len() { vs } else { ps })
}

fn static_sampler_info(s: &StaticSampler, anisotropy: bool) -> vk::SamplerCreateInfo<'static> {
    // emit::StaticSampler has already decoded SQ_IMG_SAMP and marked
    // comparison operations, which cannot be inferred from the raw words.
    let address = |mode| match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        // Mirror-clamp requires an optional feature not enabled by device.rs.
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    let filter = |bit: u32| if s.filter & bit != 0 { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    vk::SamplerCreateInfo::default()
        .address_mode_u(address(s.address[0]))
        .address_mode_v(address(s.address[1]))
        .address_mode_w(address(s.address[2]))
        .mag_filter(filter(4))
        .min_filter(filter(16))
        .mipmap_mode(if s.filter & 1 != 0 { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .mip_lod_bias(s.mip_lod_bias)
        .min_lod(s.min_lod)
        .max_lod(s.max_lod.max(s.min_lod))
        .anisotropy_enable(anisotropy && s.filter & 0x55 == 0x55 && s.max_anisotropy > 1)
        .max_anisotropy(s.max_anisotropy.clamp(1, 16) as f32)
        .compare_enable(s.filter & 0x180 == 0x80)
        .compare_op(compare_op(s.comparison).unwrap_or(vk::CompareOp::ALWAYS))
        .border_color(match s.border {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        })
}

fn ps_solid_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("DARNER_VULKAN_PS_SOLID").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    })
}

fn no_blend_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("DARNER_VULKAN_NO_BLEND").as_deref(),
            Ok(v) if !v.is_empty() && v != "0"
        )
    })
}

/// Attachment-0 blend state from the recorded descriptor, mapped
/// enum-by-enum (windows constants are the authority). Unmapped
/// values refuse named `BlendUnsupported` — never approximated.
/// Write mask has no `Info` field (creation writes ALL; recorded
/// masks narrower than ALL would need an Info extension, v2).
fn map_blend(d: &RecordedPipeline) -> Result<pipeline::Blend, PsoRefusal> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BLEND_BLEND_FACTOR, D3D12_BLEND_DEST_ALPHA, D3D12_BLEND_DEST_COLOR,
        D3D12_BLEND_INV_BLEND_FACTOR, D3D12_BLEND_INV_DEST_ALPHA, D3D12_BLEND_INV_DEST_COLOR,
        D3D12_BLEND_INV_SRC1_ALPHA, D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_INV_SRC_ALPHA,
        D3D12_BLEND_INV_SRC_COLOR, D3D12_BLEND_ONE, D3D12_BLEND_OP_ADD, D3D12_BLEND_OP_MAX,
        D3D12_BLEND_OP_MIN, D3D12_BLEND_OP_SUBTRACT, D3D12_BLEND_SRC1_ALPHA,
        D3D12_BLEND_SRC1_COLOR, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_SRC_ALPHA_SAT,
        D3D12_BLEND_SRC_COLOR, D3D12_BLEND_ZERO,
    };
    fn factor(raw: u32) -> Result<vk::BlendFactor, PsoRefusal> {
        let m = |c: windows::Win32::Graphics::Direct3D12::D3D12_BLEND| c.0 as u32;
        match raw {
            x if x == m(D3D12_BLEND_ZERO) => Ok(vk::BlendFactor::ZERO),
            x if x == m(D3D12_BLEND_ONE) => Ok(vk::BlendFactor::ONE),
            x if x == m(D3D12_BLEND_SRC_COLOR) => Ok(vk::BlendFactor::SRC_COLOR),
            x if x == m(D3D12_BLEND_INV_SRC_COLOR) => Ok(vk::BlendFactor::ONE_MINUS_SRC_COLOR),
            x if x == m(D3D12_BLEND_SRC_ALPHA) => Ok(vk::BlendFactor::SRC_ALPHA),
            x if x == m(D3D12_BLEND_INV_SRC_ALPHA) => Ok(vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
            x if x == m(D3D12_BLEND_DEST_ALPHA) => Ok(vk::BlendFactor::DST_ALPHA),
            x if x == m(D3D12_BLEND_INV_DEST_ALPHA) => Ok(vk::BlendFactor::ONE_MINUS_DST_ALPHA),
            x if x == m(D3D12_BLEND_DEST_COLOR) => Ok(vk::BlendFactor::DST_COLOR),
            x if x == m(D3D12_BLEND_INV_DEST_COLOR) => Ok(vk::BlendFactor::ONE_MINUS_DST_COLOR),
            x if x == m(D3D12_BLEND_SRC_ALPHA_SAT) => Ok(vk::BlendFactor::SRC_ALPHA_SATURATE),
            x if x == m(D3D12_BLEND_BLEND_FACTOR) => Ok(vk::BlendFactor::CONSTANT_COLOR),
            x if x == m(D3D12_BLEND_INV_BLEND_FACTOR) => {
                Ok(vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR)
            }
            x if x == m(D3D12_BLEND_SRC1_COLOR) => Ok(vk::BlendFactor::SRC1_COLOR),
            x if x == m(D3D12_BLEND_INV_SRC1_COLOR) => Ok(vk::BlendFactor::ONE_MINUS_SRC1_COLOR),
            x if x == m(D3D12_BLEND_SRC1_ALPHA) => Ok(vk::BlendFactor::SRC1_ALPHA),
            x if x == m(D3D12_BLEND_INV_SRC1_ALPHA) => Ok(vk::BlendFactor::ONE_MINUS_SRC1_ALPHA),
            _ => Err(PsoRefusal::BlendUnsupported),
        }
    }
    fn op(raw: u32) -> Result<vk::BlendOp, PsoRefusal> {
        use windows::Win32::Graphics::Direct3D12::D3D12_BLEND_OP;
        let m = |c: D3D12_BLEND_OP| c.0 as u32;
        match raw {
            x if x == m(D3D12_BLEND_OP_ADD) => Ok(vk::BlendOp::ADD),
            x if x == m(D3D12_BLEND_OP_SUBTRACT) => Ok(vk::BlendOp::SUBTRACT),
            // D3D12_BLEND_OP_MULTIPLY (3) has no core VkBlendOp here
            // (MULTIPLY_EXT needs advanced blend ops): falls through to
            // the named BlendUnsupported refusal below.
            x if x == m(D3D12_BLEND_OP_MIN) => Ok(vk::BlendOp::MIN),
            x if x == m(D3D12_BLEND_OP_MAX) => Ok(vk::BlendOp::MAX),
            _ => Err(PsoRefusal::BlendUnsupported),
        }
    }
    Ok(pipeline::Blend {
        src: factor(d.blend[0])?,
        dst: factor(d.blend[1])?,
        op: op(d.blend[2])?,
        src_alpha: factor(d.blend[3])?,
        dst_alpha: factor(d.blend[4])?,
        op_alpha: op(d.blend[5])?,
    })
}

/// Format for a synthetic zero-fill attribute: component width from
/// the meta scan, family from the scalar kind. Zeros read identically
/// in every format; the family matters only for validation's
/// shader-type match. Bool/Unknown read as unsigned payloads.
fn synth_format(kind: darner_shader::emit::spirv::ScalarKind, width: u32) -> vk::Format {
    use darner_shader::emit::spirv::ScalarKind;
    match kind {
        ScalarKind::Int(64, _) | ScalarKind::Float(64) => vk::Format::R32G32B32A32_SFLOAT,
        ScalarKind::Int(_, true) => match width {
            1 => vk::Format::R32_SINT,
            2 => vk::Format::R32G32_SINT,
            3 => vk::Format::R32G32B32_SINT,
            _ => vk::Format::R32G32B32A32_SINT,
        },
        ScalarKind::Int(_, false) => match width {
            1 => vk::Format::R32_UINT,
            2 => vk::Format::R32G32_UINT,
            3 => vk::Format::R32G32B32_UINT,
            _ => vk::Format::R32G32B32A32_UINT,
        },
        _ => match width {
            1 => vk::Format::R32_SFLOAT,
            2 => vk::Format::R32G32_SFLOAT,
            3 => vk::Format::R32G32B32_SFLOAT,
            _ => vk::Format::R32G32B32A32_SFLOAT,
        },
    }
}

/// The process-lifetime 16-byte zero vertex buffer synthetic
/// attributes read from (made once, zero-filled at creation).
fn zero_vertex_buffer(runtime: &Runtime) -> Option<vk::Buffer> {
    static ZERO: LazyLock<Mutex<Option<(vk::Buffer, vk::DeviceMemory)>>> =
        LazyLock::new(|| Mutex::new(None));
    let mut held = ZERO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((b, _)) = *held {
        return Some(b);
    }
    let device = runtime.device();
    let info = vk::BufferCreateInfo::default()
        .size(16)
        .usage(vk::BufferUsageFlags::VERTEX_BUFFER);
    // SAFETY: plain creation.
    let buffer = unsafe { device.create_buffer(&info, None) }.ok()?;
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let memory = super::memory::allocate(
        runtime,
        &req,
        super::memory::Kind::Upload,
        false,
        false,
        "pso zero vertex buffer",
    )?;
    // SAFETY: fresh buffer, fits its requirements.
    unsafe { device.bind_buffer_memory(buffer, memory.0, 0) }.ok()?;
    // SAFETY: freshly allocated host-visible memory, 16 bytes.
    let mapped = unsafe {
        device.map_memory(memory.0, 0, 16, vk::MemoryMapFlags::empty())
    }
    .ok()?;
    unsafe { std::ptr::write_bytes(mapped as *mut u8, 0, 16) };
    // SAFETY: the mapping above is live.
    unsafe { device.unmap_memory(memory.0) };
    *held = Some((buffer, memory.0));
    Some(buffer)
}

/// Only the appended dummy attributes can be inferred from shader types.
/// A scalar Input at Component 1 still reads Y from a multichannel vertex,
/// and e.g. normalized RGBA8 is delivered to the shader as four floats.
fn refine_synthetic_formats(
    attributes: &mut [pipeline::Attribute],
    recorded_count: usize,
    words: &[u32],
) {
    if attributes.len() <= recorded_count {
        return;
    }
    let scanned = vs_input_formats(words);
    for attr in &mut attributes[recorded_count..] {
        if let Some(f) = scanned.get(&attr.location) {
            attr.format = *f;
        }
    }
}

/// Location -> VkFormat read straight off the VS words: Input
/// variables' pointee scalar type + width (the exact comparison the
/// validation layer performs). Only 16/32-bit scalar families map;
/// anything else is absent here and the meta-kind fallback applies.
fn vs_input_formats(words: &[u32]) -> std::collections::HashMap<u32, vk::Format> {
    // SPIR-V numbers (spirv.hpp; writer.rs TYPE_INT=21/TYPE_FLOAT=22 —
    // swapped here once, caught by the Loc3/4 uint32 mismatch):
    // OpTypeInt=21 OpTypeFloat=22 OpTypeVector=23 OpTypePointer=32
    // OpVariable=59 OpDecorate=71; Location=30; Input storage class=1.
    #[derive(Clone, Copy)]
    enum Ty {
        Float(u32),        // bits
        Int(u32, bool),    // bits, signed
        Vector(u32, u32),  // element type id, count
        Pointer(u32),      // pointee type id
    }
    let mut types: std::collections::HashMap<u32, Ty> = std::collections::HashMap::new();
    let mut loc_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut component_of = HashMap::new();
    let mut inputs: Vec<(u32, u32)> = Vec::new(); // (variable id, pointee type id)
    let mut i = 5usize;
    while i < words.len() {
        let word = words[i];
        let wc = (word >> 16) as usize;
        let op = word & 0xffff;
        if wc == 0 {
            break;
        }
        let ops = &words[i + 1..(i + wc).min(words.len())];
        match op {
            22 if ops.len() >= 2 => {
                types.insert(ops[0], Ty::Float(ops[1]));
            }
            21 if ops.len() >= 3 => {
                types.insert(ops[0], Ty::Int(ops[1], ops[2] == 1));
            }
            23 if ops.len() >= 3 => {
                types.insert(ops[0], Ty::Vector(ops[1], ops[2]));
            }
            32 if ops.len() >= 3 => {
                types.insert(ops[0], Ty::Pointer(ops[2]));
            }
            71 if ops.len() >= 3 && ops[1] == 30 => {
                loc_of.insert(ops[0], ops[2]);
            }
            71 if ops.len() >= 3 && ops[1] == 31 => {
                component_of.insert(ops[0], ops[2]);
            }
            59 if ops.len() >= 3 && ops[2] == 1 => {
                if let Some(Ty::Pointer(pointee)) = types.get(&ops[0]).copied() {
                    inputs.push((ops[1], pointee));
                }
            }
            _ => {}
        }
        i += wc;
    }
    let mut out = std::collections::HashMap::new();
    let mut widths = HashMap::new();
    for (id, pointee) in inputs {
        let Some(&loc) = loc_of.get(&id) else { continue };
        // (is_float, bits, count); integer signedness split below.
        let (class, bits, count) = match types.get(&pointee) {
            Some(Ty::Float(b)) => (0u8, *b, 1),
            Some(Ty::Int(b, s)) => (if *s { 1 } else { 2 }, *b, 1),
            Some(Ty::Vector(elem, n)) => match types.get(elem) {
                Some(Ty::Float(b)) => (0, *b, *n),
                Some(Ty::Int(b, s)) => (if *s { 1 } else { 2 }, *b, *n),
                _ => continue,
            },
            _ => continue,
        };
        // A single location can be split over several scalar inputs.
        let width = component_of.get(&id).copied().unwrap_or(0) + count;
        let count = *widths.entry(loc).and_modify(|n: &mut u32| *n = (*n).max(width)).or_insert(width);
        let fmt = match (class, bits, count) {
            (0, 32, 1) => vk::Format::R32_SFLOAT,
            (0, 32, 2) => vk::Format::R32G32_SFLOAT,
            (0, 32, 3) => vk::Format::R32G32B32_SFLOAT,
            (0, 32, _) => vk::Format::R32G32B32A32_SFLOAT,
            (0, 16, 1) => vk::Format::R16_SFLOAT,
            (0, 16, 2) => vk::Format::R16G16_SFLOAT,
            (0, 16, 3) => vk::Format::R16G16B16_SFLOAT,
            (0, 16, _) => vk::Format::R16G16B16A16_SFLOAT,
            (1, 32, 1) => vk::Format::R32_SINT,
            (1, 32, 2) => vk::Format::R32G32_SINT,
            (1, 32, 3) => vk::Format::R32G32B32_SINT,
            (1, 32, _) => vk::Format::R32G32B32A32_SINT,
            (1, 16, 1) => vk::Format::R16_SINT,
            (1, 16, 2) => vk::Format::R16G16_SINT,
            (1, 16, 3) => vk::Format::R16G16B16_SINT,
            (1, 16, _) => vk::Format::R16G16B16A16_SINT,
            (2, 32, 1) => vk::Format::R32_UINT,
            (2, 32, 2) => vk::Format::R32G32_UINT,
            (2, 32, 3) => vk::Format::R32G32B32_UINT,
            (2, 32, _) => vk::Format::R32G32B32A32_UINT,
            (2, 16, 1) => vk::Format::R16_UINT,
            (2, 16, 2) => vk::Format::R16G16_UINT,
            (2, 16, 3) => vk::Format::R16G16B16_UINT,
            (2, 16, _) => vk::Format::R16G16B16A16_UINT,
            _ => continue,
        };
        out.insert(loc, fmt);
    }
    out
}

fn push_range_of(layout: &descriptor::Layout) -> u32 {
    match layout.constants {
        descriptor::Constants::Push(n) => n,
        descriptor::Constants::Buffer(_) => 0,
    }
}

/// The translated shader for a recorded key hash prefix, or the named
/// refusal (lookup ambiguity / unknown hash / emitter refusal).
fn stage_translated(
    _runtime: &Runtime,
    hash: &str,
    stage: &'static str,
) -> Result<&'static crate::pipeline::Translated, PsoRefusal> {
    crate::pipeline::translated_with_reason(hash, stage).map_err(|reason| {
        PsoRefusal::ShaderRefused {
            stage,
            reason,
        }
    })
}

/// The SPIR-V words of a translated shader, or the named seam refusal
/// (empty refused, odd length — `shader::words`'s arms, unchanged).
/// No per-call log here: the factory logs each refusal once per
/// pipeline+reason (`log_refusal_once`); a per-draw ERROR here was
/// part of the input-test refusal loop (106 lines in ~2 s).
fn stage_words(
    t: &crate::pipeline::Translated,
    stage: &'static str,
    _hash: &str,
) -> Result<Vec<u32>, PsoRefusal> {
    if let Some(dir) = std::env::var_os("DARNER_VULKAN_DUMP_SPIRV") {
        let file = std::path::PathBuf::from(dir).join(format!("{_hash}.{stage}.spv"));
        if let Err(e) = std::fs::write(&file, &t.host.spirv) {
            tracing::warn!(?file, %e, "vulkan: could not write translated shader");
        }
    }
    crate::vulkan::shader::words(&t.host).map_err(|r| PsoRefusal::ShaderRefused {
        stage,
        reason: r.reason(),
    })
}

/// D3D12 comparison func (raw value) -> `VkCompareOp`. Unknown values
/// refuse named via the caller-visible error path: a raw value with
/// no arm maps to `ALWAYS` only through the explicit match below —
/// anything else is `TopologyUnsupported`-style misuse, surfaced as
/// `FormatUnsupported`-free named refusal by the caller mapping.
/// (Kept total here: unmapped values return Err rendered by caller.)
fn compare_op(raw: u32) -> Result<vk::CompareOp, PsoRefusal> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPARISON_FUNC_ALWAYS, D3D12_COMPARISON_FUNC_EQUAL,
        D3D12_COMPARISON_FUNC_GREATER, D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        D3D12_COMPARISON_FUNC_LESS, D3D12_COMPARISON_FUNC_LESS_EQUAL,
        D3D12_COMPARISON_FUNC_NEVER, D3D12_COMPARISON_FUNC_NOT_EQUAL,
    };
    let m = |c: windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC| c.0 as u32;
    match raw {
        x if x == m(D3D12_COMPARISON_FUNC_NEVER) => Ok(vk::CompareOp::NEVER),
        x if x == m(D3D12_COMPARISON_FUNC_LESS) => Ok(vk::CompareOp::LESS),
        x if x == m(D3D12_COMPARISON_FUNC_EQUAL) => Ok(vk::CompareOp::EQUAL),
        x if x == m(D3D12_COMPARISON_FUNC_LESS_EQUAL) => Ok(vk::CompareOp::LESS_OR_EQUAL),
        x if x == m(D3D12_COMPARISON_FUNC_GREATER) => Ok(vk::CompareOp::GREATER),
        x if x == m(D3D12_COMPARISON_FUNC_NOT_EQUAL) => Ok(vk::CompareOp::NOT_EQUAL),
        x if x == m(D3D12_COMPARISON_FUNC_GREATER_EQUAL) => Ok(vk::CompareOp::GREATER_OR_EQUAL),
        x if x == m(D3D12_COMPARISON_FUNC_ALWAYS) => Ok(vk::CompareOp::ALWAYS),
        other => Err(PsoRefusal::LayoutFailed(format!(
            "depth comparison func {other} is not mapped"
        ))),
    }
}

/// Scans a module's `OpCapability` operands (opcode 17, operand 1) and
/// returns the first capability the device does not back, by name.
/// (Moved from `replay.rs` with the factory; numbers are SPIR-V's:
/// Float16=9, Float64=10, Int64=11, Int64Atomics=12, Int16=22,
/// Int8=39, StorageBuffer16BitAccess=4433.)
fn unbacked_capability(runtime: &Runtime, words: &[u32]) -> Option<&'static str> {
    let f = &runtime.features;
    let backed = |cap: u32| -> Option<&'static str> {
        match cap {
            9 => (!f.shader_float16).then_some("Float16"),
            10 => (!f.shader_float64).then_some("Float64"),
            11 => (!f.shader_int64).then_some("Int64"),
            12 => (!f.shader_int64_atomics).then_some("Int64Atomics"),
            22 => (!f.shader_int16).then_some("Int16"),
            39 => (!f.shader_int8).then_some("Int8"),
            4433 => (!f.storage_buffer16).then_some("StorageBuffer16BitAccess"),
            _ => None,
        }
    };
    let mut i = 5;
    while i < words.len() {
        let word = words[i];
        let wc = (word >> 16) as usize;
        let op = word & 0xffff;
        if wc == 0 {
            break;
        }
        if op == 17 && wc >= 3 {
            if let Some(name) = backed(words[i + 1]) {
                return Some(name);
            }
        }
        i += wc;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorded_vertex_formats_survive_scalar_spirv_inputs() {
        // All three locations are seen as scalars by the shader. Location
        // 2's dummy inputs deliberately appear in descending component order.
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 12, 0];
        words.extend([(3 << 16) | 22, 1, 32, (4 << 16) | 32, 2, 1, 1]);
        for (id, loc, component) in [(3, 0, 0), (4, 1, 0), (5, 2, 2), (6, 2, 0)] {
            words.extend([(4 << 16) | 71, id, 30, loc, (4 << 16) | 71, id, 31, component]);
            words.extend([(4 << 16) | 59, 2, id, 1]);
        }
        let mut attrs = [
            vk::Format::R32G32B32_SFLOAT,
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R32_UINT,
        ].into_iter().enumerate().map(|(i, format)| pipeline::Attribute {
            location: i as u32, binding: 0, format, offset: 0,
        }).collect::<Vec<_>>();
        refine_synthetic_formats(&mut attrs, 2, &words);
        assert!(attrs[0].format == vk::Format::R32G32B32_SFLOAT);
        assert!(attrs[1].format == vk::Format::R8G8B8A8_UNORM);
        assert!(attrs[2].format == vk::Format::R32G32B32_SFLOAT);
    }

    #[test]
    fn static_sampler_slots_keep_stage_indices_and_comparison_state() {
        let point = StaticSampler::from_words([0; 4]);
        let mut linear = StaticSampler::from_words([2 | (3 << 12), 0, 0x0850_0000, 0]);
        linear.filter |= 0x80;
        let ps = [point, linear];
        let slots = merge_samplers(&ps[..1], &ps).unwrap();
        assert_eq!(slots, &ps);
        assert!(merge_samplers(&[linear], &ps).is_err());
        let info = static_sampler_info(&slots[1], false);
        assert!(info.address_mode_u == vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert!(info.mag_filter == vk::Filter::LINEAR);
        assert!(info.min_filter == vk::Filter::LINEAR);
        assert!(info.mipmap_mode == vk::SamplerMipmapMode::LINEAR);
        assert_eq!(info.compare_enable, vk::TRUE);
        assert!(info.compare_op == vk::CompareOp::LESS_OR_EQUAL);
    }

    /// The word scan must read OpTypeInt=21 / OpTypeFloat=22 (spirv.hpp;
    /// writer.rs TYPE_INT/TYPE_FLOAT). Swapped once in DS1's scan —
    /// uint32 inputs at Loc3/4 came back R32_SFLOAT in-game across
    /// three reruns. This hand-built module pins the assignment:
    /// Loc3 = uint32 scalar, Loc4 = float32 scalar.
    #[test]
    fn input_formats_read_pointee_types_from_the_words() {
        let inst = |op: u32, ops: &[u32]| {
            let mut v = vec![((ops.len() as u32 + 1) << 16) | op];
            v.extend_from_slice(ops);
            v
        };
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 0, 0];
        words.extend(inst(21, &[4, 32, 0])); // OpTypeInt %4 = 32-bit unsigned
        words.extend(inst(22, &[5, 32])); // OpTypeFloat %5 = 32-bit
        words.extend(inst(32, &[9, 1, 4])); // OpTypePointer Input %4
        words.extend(inst(32, &[10, 1, 5])); // OpTypePointer Input %5
        words.extend(inst(71, &[11, 30, 3])); // OpDecorate %11 Location 3
        words.extend(inst(71, &[12, 30, 4])); // OpDecorate %12 Location 4
        words.extend(inst(59, &[9, 11, 1])); // OpVariable Input %11
        words.extend(inst(59, &[10, 12, 1])); // OpVariable Input %12
        let got = vs_input_formats(&words);
        assert_eq!(
            got.get(&3).map(|f| f.as_raw()),
            Some(vk::Format::R32_UINT.as_raw()),
            "Loc3 is uint32"
        );
        assert_eq!(
            got.get(&4).map(|f| f.as_raw()),
            Some(vk::Format::R32_SFLOAT.as_raw()),
            "Loc4 is float32"
        );
    }
}
