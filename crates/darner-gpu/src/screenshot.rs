//! Screenshots the title asks for (`XAppCaptureTakeScreenshot`, in
//! `darner_hle`'s display module): the next frame the host presents is read
//! back from the window's back buffer on its present list (which then runs
//! at once, not sent ahead), before the layer's own panel is drawn over
//! it, and saved as a full-size PNG at the path asked for, on a thread of
//! its own. Ported from Darner's darner-gpu/src/screenshot.rs.
//!
//! shortcut: the frame after the call, not the one on screen at the call
//! (a flip-model back buffer holds nothing once presented); the title's
//! next frame is what it drew for the photo.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

static PENDING: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
/// Whether a screenshot waits: what the present asks every frame without
/// the lock.
static WAITING: AtomicBool = AtomicBool::new(false);

/// Asks for the next presented frame to be saved as a PNG at `path`.
pub fn request(path: PathBuf) {
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(path);
    WAITING.store(true, Ordering::Release);
}

/// Where the frame being presented now is to be saved, if a screenshot is
/// asked for (one a frame).
pub(crate) fn take() -> Option<PathBuf> {
    if !WAITING.load(Ordering::Acquire) {
        return None;
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let path = (!pending.is_empty()).then(|| pending.remove(0));
    WAITING.store(!pending.is_empty(), Ordering::Release);
    path
}

/// Records the copy of `texture` (in the copy-source state) into a new
/// read-back buffer on `list`: the buffer and its rows' footprint.
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    crate::capture::read_back(device, list, texture)
}

/// The pixel layouts [`save`] reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Rgba8,
    Bgra8,
    Rgb10A2,
}

impl Kind {
    fn of(format: DXGI_FORMAT) -> Option<Kind> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => Kind::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => Kind::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Kind::Rgb10A2,
            _ => return None,
        })
    }
}

/// Saves the frame read back into `buffer` (its copy has run) as an RGB PNG
/// at `path`: the rows are copied out here, encoded and written on a thread
/// of their own. 8-bit RGBA and BGRA, and 10-bit RGB, frames; others are
/// logged and not saved.
pub(crate) fn save(path: PathBuf, buffer: &ID3D12Resource, footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT) {
    let f = footprint.Footprint;
    let (width, height, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let Some(kind) = Kind::of(f.Format) else {
        tracing::warn!(format = f.Format.0, "screenshot not saved: the frame is not 8- or 10-bit colour");
        return;
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy has run (the present list was waited for); the
    // mapping spans the footprint's rows.
    let rows = unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
            tracing::warn!("screenshot not saved: the read-back buffer did not map");
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * height).to_vec();
        buffer.Unmap(0, None);
        rows
    };
    let write = move || {
        let png = encode_png(width as u32, height as u32, &filtered_rgb(kind, width, height, pitch, &rows));
        let written = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&path, png));
        match written {
            Ok(()) => tracing::info!(path = %path.display(), width, height, "screenshot saved"),
            Err(e) => tracing::warn!(error = %e, path = %path.display(), "screenshot not saved"),
        }
    };
    if let Err(e) = std::thread::Builder::new().name("screenshot".into()).spawn(write) {
        tracing::warn!(error = %e, "screenshot not saved: no thread for it");
    }
}

/// Encode a tightly packed 8-bit swapchain readback before it is unmapped.
#[cfg(feature = "vulkan")]
pub(crate) fn swapchain_png(width: u32, height: u32, bgra: bool, rows: &[u8]) -> Vec<u8> {
    let kind = if bgra { Kind::Bgra8 } else { Kind::Rgba8 };
    let raw = filtered_rgb(kind, width as usize, height as usize, width as usize * 4, rows);
    encode_png(width, height, &raw)
}

/// PNG scanlines of 8-bit RGB (filter byte 0, then the pixels) from rows of
/// four-byte pixels `pitch` bytes apart.
fn filtered_rgb(kind: Kind, width: usize, height: usize, pitch: usize, rows: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width * 3 + 1) * height);
    for y in 0..height {
        raw.push(0);
        for p in rows[y * pitch..][..width * 4].chunks_exact(4) {
            match kind {
                Kind::Rgba8 => raw.extend_from_slice(&p[..3]),
                Kind::Bgra8 => raw.extend([p[2], p[1], p[0]]),
                Kind::Rgb10A2 => {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    raw.extend([0, 10, 20].map(|shift| ((v >> shift & 0x3ff) >> 2) as u8));
                }
            }
        }
    }
    raw
}

/// A PNG of `w * h` pixels of 8-bit RGB from its scanlines `raw` (each row
/// behind its filter byte).
fn encode_png(w: u32, h: u32, raw: &[u8]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixels_become_rgb_scanlines() {
        let pitch = 12;
        let mut rows = vec![0xee; pitch * 2];
        rows[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        rows[pitch..pitch + 8].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(filtered_rgb(Kind::Rgba8, 2, 2, pitch, &rows), [0, 1, 2, 3, 5, 6, 7, 0, 9, 10, 11, 13, 14, 15]);
        assert_eq!(filtered_rgb(Kind::Bgra8, 2, 1, pitch, &rows), [0, 3, 2, 1, 7, 6, 5]);
        let v: u32 = 0x3ff | 0x200 << 10;
        assert_eq!(filtered_rgb(Kind::Rgb10A2, 1, 1, 4, &v.to_le_bytes()), [0, 255, 128, 0]);
        assert_eq!(Kind::of(DXGI_FORMAT_R16G16B16A16_FLOAT), None);
    }

    #[test]
    fn png_files_have_their_structure() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let png = encode_png(2, 1, &[0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }
}
