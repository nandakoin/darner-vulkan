//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! Here the window's back buffer is the screen: every plane is drawn over
//! all of it, stretched if it is of another size, in the order the title
//! gives them, the first as it is and each later one blended over what is
//! there by its alpha. The blend takes the plane's colours as already
//! weighted by its alpha (one, one minus alpha): that is what blending
//! interface elements into a cleared target leaves in it.
//!
//! Not read in the title: the blend its own one-plane path uses for the
//! same picture. Under an HDR output mode (`crate::hdr`, `DARNER_HDR=1`)
//! `frame_end` gives the interface first; the present puts the scene
//! first, and an 8-bit SDR plane drawn into a ten-bit back buffer while the
//! swap chain shows HDR10 is brought into PQ first ([`PQ_SOURCE`]).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r#"
cbuffer Lift : register(b0) { float shadow_lift; };
Texture2D<float4> plane : register(t0);
SamplerState stretch : register(s0);
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float4 texel(Corner c) : SV_Target {
    float4 s = plane.Sample(stretch, c.uv);
    if (shadow_lift > 0.0) {
        float dark = saturate(1.0 - 2.0 * max(s.r, max(s.g, s.b)));
        s.rgb += shadow_lift * dark * dark;
    }
    return s;
}
"#;

/// [`SOURCE`] for an SDR plane (gamma 2.2, BT.709, its colours weighted by
/// its alpha) drawn into an HDR10 back buffer: BT.2020 in PQ, its white at
/// the paper white (`PAPER_WHITE` is replaced by `crate::hdr::paper_white`'s
/// nits), still weighted by its alpha. Ported from Darner's compose shader.
pub(crate) const PQ_SOURCE: &str = r#"
Texture2D<float4> plane : register(t0);
SamplerState stretch : register(s0);
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
static const float3x3 P709_TO_P2020 = float3x3(
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953);
static const float PQ_M1 = 0.1593017578125;
static const float PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375;
static const float PQ_C2 = 18.8515625;
static const float PQ_C3 = 18.6875;
static const float WHITE = PAPER_WHITE;
float3 pq(float3 nits) {
    float3 p = pow(saturate(nits / 10000.0), PQ_M1);
    return pow((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p), PQ_M2);
}
float4 texel(Corner c) : SV_Target {
    float4 s = plane.Sample(stretch, c.uv);
    float3 straight = s.a > 0.0 ? s.rgb / s.a : float3(0.0, 0.0, 0.0);
    float3 wide = mul(P709_TO_P2020, pow(saturate(straight), 2.2));
    return float4(pq(wide * WHITE) * s.a, s.a);
}
"#;

/// Views of planes, in a heap of ours used as a ring: a view lasts until
/// its list has run, and a present records one for each plane it draws.
const VIEWS: u32 = 64;

/// Live display-space shadow lift (`DARNER_SHADOW_LIFT` / F1 menu), stored
/// as `f32::to_bits`, clamped to `0.0..=0.8`.
static SHADOW_LIFT: AtomicU32 = AtomicU32::new(0);

/// Sets the display-space lift for dark scene pixels (0.0 off, up to 0.8).
pub fn ask_shadow_lift(value: f64) {
    let clamped = if value.is_finite() { (value as f32).clamp(0.0, 0.8) } else { 0.0 };
    SHADOW_LIFT.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Current display-space shadow lift (`0.0` when off).
pub(crate) fn shadow_lift() -> f32 {
    f32::from_bits(SHADOW_LIFT.load(Ordering::Relaxed)).clamp(0.0, 0.8)
}

/// Status string for the F1 settings menu.
pub fn shadow_lift_status() -> String {
    let lift = shadow_lift();
    if lift == 0.0 {
        "Off (0).".to_owned()
    } else {
        format!("Shadow lift active: {lift:.2}.")
    }
}

/// What the planes are drawn with: the heap of their views, the root
/// signature, and a pipeline for each back buffer format, blending or not
/// (`None`: the host refused).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    made: Mutex<Vec<(i32, bool, bool, Option<ID3D12PipelineState>)>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "present planes: nothing to draw them with, only the first is shown, if it has the window's size");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 1 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameter, range and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                made: Mutex::default(),
            })
        }
    }

    /// The pipeline that draws into a target of `format`, blending over it
    /// (`blend`) or not, an SDR plane into PQ (`pq`) or as it is.
    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT, blend: bool, pq: bool) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, _, pipeline)) = made.iter().find(|m| (m.0, m.1, m.2) == (format.0, blend, pq)) {
            return pipeline.clone();
        }
        let pipeline = match self.make(device, format, blend, pq) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, blend, pq, "present planes: no pipeline to draw one, it is not shown");
                None
            }
        };
        made.push((format.0, blend, pq, pipeline.clone()));
        pipeline
    }

    fn make(&self, device: &ID3D12Device, format: DXGI_FORMAT, blend: bool, pq: bool) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let source = if pq {
            PQ_SOURCE.replace("PAPER_WHITE", &format!("{:.1}", crate::hdr::paper_white()))
        } else {
            SOURCE.to_owned()
        };
        let vs = crate::host::compile(&source, s!("corner"), s!("vs_5_1"))?;
        let ps = crate::host::compile(&source, s!("texel"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: blend.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live data through the call.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// Records into `list`, a list of the layer's own, the draw of `plane`
/// over all of `back`: `back` a render target of `size` and `format`,
/// `plane` readable by pixel shaders and viewed as `viewed`; blended over
/// what `back` holds (`blend`) or in place of it. The draw sets the list's
/// descriptor heap, root signature, pipeline, target, viewport, scissor
/// and topology and puts none of them back. False if nothing was drawn.
pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
) -> bool {
    let Some(pass) = pass(&host.device) else { return false };
    // An SDR plane over an HDR10 picture (`crate::hdr`): into PQ.
    let pq = crate::hdr::active()
        && format == DXGI_FORMAT_R10G10B10A2_UNORM
        && matches!(viewed, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM);
    let Some(pipeline) = pass.pipeline(&host.device, format, blend, pq) else { return false };
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % VIEWS;
    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: viewed,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + (slot * pass.step) as usize };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
    let target = host.rtv(0, Some(back), None);
    // SAFETY: a live resource.
    let of = unsafe { plane.GetDesc() };
    let (x, y, w, h) = if blend { legacy_band((of.Width, of.Height), size) } else { (0, 0, size[0], size[1]) };
    let lift: f32 = if blend { 0.0 } else { shadow_lift() };
    // SAFETY: an open list; a slot of our heap; live resources and objects
    // (the pass's own live as long as the process).
    unsafe {
        host.device.CreateShaderResourceView(plane, Some(&view), cpu);
        crate::shows::wrote(cpu, Some(plane), "as a pass's view of a plane");
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRoot32BitConstants(0, 1, (&raw const lift).cast(), 0);
        list.SetGraphicsRootDescriptorTable(1, gpu);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: x as f32,
            TopLeftY: y as f32,
            Width: w as f32,
            Height: h as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    true
}

/// Where an interface plane of `plane`'s size goes on a picture of
/// `picture`'s size, as `(x, y, width, height)`: all of it, unless the plane
/// is 16:9 (the title's legacy interface, 3840x2160) and the picture of
/// another shape (`DARNER_ASPECT` 21:9, 16:10 ...): then a centred 16:9 band,
/// the full height on a wider picture, the full width on a narrower one, so
/// the interface keeps its shape. Ported from Darner's compose.rs
/// (`center_legacy_ui`).
fn legacy_band((width, height): (u64, u32), picture: [u32; 2]) -> (u32, u32, u32, u32) {
    let all = (0, 0, picture[0], picture[1]);
    let [pw, ph] = picture;
    if height == 0 || width * 9 != u64::from(height) * 16 || pw == 0 || ph == 0 {
        return all;
    }
    let band = ((u64::from(ph) * 16 + 4) / 9) as u32;
    if band < pw {
        return ((pw - band) / 2, 0, band, ph);
    }
    let band = ((u64::from(pw) * 9 + 8) / 16) as u32;
    if band < ph {
        return (0, (ph - band) / 2, pw, band);
    }
    all
}

#[cfg(test)]
mod tests {
    use super::{ask_shadow_lift, legacy_band, shadow_lift};

    #[test]
    fn a_16_9_interface_keeps_its_shape() {
        assert_eq!(legacy_band((3840, 2160), [2560, 1440]), (0, 0, 2560, 1440));
        assert_eq!(legacy_band((3840, 2160), [3440, 1440]), (440, 0, 2560, 1440));
        assert_eq!(legacy_band((3840, 2160), [2304, 1440]), (0, 72, 2304, 1296));
        assert_eq!(legacy_band((2560, 1600), [3440, 1440]), (0, 0, 3440, 1440));
    }

    #[test]
    fn shadow_lift_clamps_range() {
        ask_shadow_lift(0.12);
        assert!((shadow_lift() - 0.12).abs() < 1e-6);
        ask_shadow_lift(1.5);
        assert!((shadow_lift() - 0.8).abs() < 1e-6);
        ask_shadow_lift(-0.5);
        assert_eq!(shadow_lift(), 0.0);
    }
}