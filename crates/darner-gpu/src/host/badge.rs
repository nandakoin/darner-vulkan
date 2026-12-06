//! Lightweight top-right shader compilation badge (`DARNER_SHADER_BADGE`, on
//! by default; `0` disables): renders white text over a 40% opacity black bar
//! while host pipelines are compiling (`host_counts()[2..4]`), and
//! performs zero GPU work once warmed up / idle.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{PCSTR, s};

use super::{Host, HostList, transition};
use crate::hostmem::Pool;

const MAX_CHARS: u32 = 28;
const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 7);
const PAD_X: u32 = 5;
const PAD_Y: u32 = 3;
const MARGIN: u32 = 10;
const UPLOADS: usize = 4;

const SHADER_SRC: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
Texture2D<float4> tex : register(t0);
SamplerState pt : register(s0);
struct V { float4 at : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id >> 1) & 1, id & 1);
    v.at = float4(v.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return v;
}
[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    return tex.SampleLevel(pt, v.uv, 0);
}
"#;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DARNER_SHADER_BADGE").is_none_or(|v| v != "0"))
}

fn making_count() -> u64 {
    let [_, _, making_now, waiting] = crate::pipeline::host_counts();
    waiting.max(making_now)
}

fn scale(height: u32) -> u32 {
    (height / 540).max(1)
}

const fn tex_size(scale: u32) -> (u32, u32) {
    ((MAX_CHARS * CELL.0 + 2 * PAD_X) * scale, (GLYPH.1 + 2 * PAD_Y) * scale)
}

#[rustfmt::skip]
const fn glyph(c: u8) -> [u8; 7] {
    match c {
        b'0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        b'1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        b'3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        b'4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        b'5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        b'6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        b'7' => [0b11111, 0b00001, 0b00010, 0b00010, 0b00100, 0b00100, 0b00100],
        b'8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        b'9' => [0b01110, 0b10001, 0b10001, 0b10011, 0b00001, 0b00010, 0b01100],
        b'A' => [0b00100, 0b01010, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001],
        b'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        b'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        b'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        b'G' => [0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01111],
        b'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        b'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        b'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        b'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        b'N' => [0b10001, 0b11001, 0b11001, 0b10101, 0b10011, 0b10011, 0b10001],
        b'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        b'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        b'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        b'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        b'(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        b')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        _ => [0; 7],
    }
}

fn label(making: u64) -> String {
    if making == 1 {
        "COMPILING SHADER (1)".to_owned()
    } else {
        format!("COMPILING SHADERS ({making})")
    }
}

/// Paints `text` right-aligned into `tex_w x tex_h` RGBA8 (`pitch` bytes/row):
/// transparent outside the pill, 40% black `[0, 0, 0, 102]` behind the text,
/// and 100% opaque white `[255, 255, 255, 255]` for glyphs.
fn paint(text: &str, scale: u32, pitch: usize) -> Vec<u8> {
    let (tw, th) = tex_size(scale);
    let chars = (text.len() as u32).min(MAX_CHARS);
    let pill_w = ((chars * CELL.0).saturating_sub(1) + 2 * PAD_X) * scale;
    let x0 = tw.saturating_sub(pill_w);
    let mut out = vec![0u8; pitch * th as usize];
    for y in 0..th {
        let dy = y / scale;
        let row = &mut out[y as usize * pitch..];
        for x in x0..tw {
            let lx = (x - x0) / scale;
            let mut px = [0, 0, 0, 102];
            if dy >= PAD_Y && dy < PAD_Y + GLYPH.1 && lx >= PAD_X {
                let cx = lx - PAD_X;
                let ci = (cx / CELL.0) as usize;
                let gx = cx % CELL.0;
                if ci < chars as usize && gx < GLYPH.0 {
                    let bits = glyph(text.as_bytes()[ci])[(dy - PAD_Y) as usize];
                    if (bits >> (GLYPH.0 - 1 - gx)) & 1 != 0 {
                        px = [255, 255, 255, 255];
                    }
                }
            }
            let o = x as usize * 4;
            row[o..o + 4].copy_from_slice(&px);
        }
    }
    out
}

fn compile(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut blob = None;
    let mut err = None;
    // SAFETY: static ASCII HLSL source and NUL-terminated entry/target strings.
    let hr = unsafe {
        D3DCompile(
            SHADER_SRC.as_ptr().cast(),
            SHADER_SRC.len(),
            PCSTR::null(),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut blob,
            Some(&mut err),
        )
    };
    hr.map(|()| blob.expect("D3DCompile returned S_OK without a blob"))
}

struct Gpu {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    srv_heap: ID3D12DescriptorHeap,
    rtv_heap: ID3D12DescriptorHeap,
    tex: ID3D12Resource,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    turn: usize,
    last_making: u64,
    dirty: bool,
}

// SAFETY: D3D12 COM objects and mapped upload pointers are only touched under the presenter lock.
unsafe impl Send for Gpu {}

impl Gpu {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Self> {
        let (vs, ps) = (
            compile(s!("vs"), s!("vs_5_1")).ok()?,
            compile(s!("ps"), s!("ps_5_1")).ok()?,
        );
        let (w, h) = tex_size(scale);
        let pitch = (w * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let upload_bytes = u64::from(pitch) * u64::from(h);
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(Pool::Upload, upload_bytes))
            .collect::<Option<Vec<_>>>()?;

        // SAFETY: creating self-contained root signature, alpha-blend PSO, small RGBA8 texture and heaps.
        unsafe {
            let bytes = |b: &ID3DBlob| {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            let device = &host.device;
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs)).ok()?;
            let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes(&vs).as_ptr().cast(),
                    BytecodeLength: bytes(&vs).len(),
                },
                PS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes(&ps).as_ptr().cast(),
                    BytecodeLength: bytes(&ps).len(),
                },
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            pso_desc.RTVFormats[0] = format;
            pso_desc.RasterizerState = D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                ..Default::default()
            };
            pso_desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D12_BLEND_SRC_ALPHA,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                ..Default::default()
            };
            let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).ok()?;
            let srv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .ok()?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut tex,
                )
                .ok()?;
            let tex = tex?;
            device.CreateShaderResourceView(
                &tex,
                None,
                srv_heap.GetCPUDescriptorHandleForHeapStart(),
            );
            Some(Self {
                format,
                scale,
                pitch,
                root,
                pso,
                srv_heap,
                rtv_heap,
                tex,
                uploads,
                turn: 0,
                last_making: 0,
                dirty: false,
            })
        }
    }

    fn update(&mut self, making: u64) {
        if making == self.last_making {
            return;
        }
        self.last_making = making;
        let pixels = paint(&label(making), self.scale, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: `uploads[turn]` is a mapped upload buffer of size `pitch * h`.
        unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), self.uploads[self.turn].1, pixels.len()) };
        self.dirty = true;
    }
}

pub(super) struct Badge {
    gpu: Option<Gpu>,
    failed: bool,
}

impl Badge {
    pub(super) fn new() -> Self {
        Self { gpu: None, failed: false }
    }

    /// Draws the top-right translucent badge onto `back` (assumed in `COPY_DEST`)
    /// when host pipelines are compiling, leaving `back` in `COPY_DEST`.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if self.failed || !enabled() {
            return;
        }
        let making = making_count();
        if making == 0 {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();

        let scale = scale(height);
        if self.gpu.as_ref().is_none_or(|g| (g.format, g.scale) != (format, scale)) {
            std::mem::forget(self.gpu.take());
            self.gpu = Gpu::new(host, format, scale);
            self.failed = self.gpu.is_none();
        }
        let Some(gpu) = &mut self.gpu else { return };
        gpu.update(making);

        let (tw, th) = tex_size(scale);
        let margin = MARGIN * scale;
        if width <= tw + margin || height <= th + margin {
            return;
        }
        let x = (width - tw - margin) as i32;
        let y = margin as i32;
        let cmd = &list.list;

        // SAFETY: `cmd` is an open list; `back` is in `COPY_DEST`; `tex` and heaps belong to `gpu`.
        unsafe {
            if std::mem::take(&mut gpu.dirty) {
                cmd.ResourceBarrier(&[transition(
                    &gpu.tex,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.uploads[gpu.turn].0),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: tw,
                                Height: th,
                                Depth: 1,
                                RowPitch: gpu.pitch,
                            },
                        },
                    },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                cmd.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                cmd.ResourceBarrier(&[transition(
                    &gpu.tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
            }

            let rtv = gpu.rtv_heap.GetCPUDescriptorHandleForHeapStart();
            host.device.CreateRenderTargetView(back, None, rtv);
            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            cmd.OMSetRenderTargets(1, Some(&rtv), false, None);
            cmd.SetPipelineState(&gpu.pso);
            cmd.SetGraphicsRootSignature(&gpu.root);
            cmd.SetDescriptorHeaps(&[Some(gpu.srv_heap.clone())]);
            cmd.SetGraphicsRootDescriptorTable(0, gpu.srv_heap.GetGPUDescriptorHandleForHeapStart());
            cmd.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: x as f32,
                TopLeftY: y as f32,
                Width: tw as f32,
                Height: th as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            cmd.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                left: x,
                top: y,
                right: x + tw as i32,
                bottom: y + th as i32,
            }]);
            cmd.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            cmd.DrawInstanced(4, 1, 0, 0);
            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn badge_pixels_use_40_percent_black_and_white_text() {
        let scale = 1;
        let (tw, th) = tex_size(scale);
        let pitch = (tw as usize * 4).next_multiple_of(256);
        let text = label(42);
        assert_eq!(text, "COMPILING SHADERS (42)");
        let px = paint(&text, scale, pitch);
        assert_eq!(px.len(), pitch * th as usize);
        // Leftmost padding outside the right-aligned pill is fully transparent.
        assert_eq!(&px[0..4], &[0, 0, 0, 0]);
        // Top-right corner inside the pill background is 40% black (alpha = 102).
        let at = (tw as usize - 1) * 4;
        assert_eq!(&px[at..at + 4], &[0, 0, 0, 102]);
        // At least one white text pixel exists.
        assert!(px.chunks_exact(4).any(|c| c == [255, 255, 255, 255]));
    }
}
