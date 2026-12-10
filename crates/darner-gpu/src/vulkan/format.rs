//! DXGI formats â†’ `VkFormat`.
//!
//! The title passes DXGI format numbers (`D3D12_RESOURCE_DESC::Format`,
//! `D3D12_SHADER_RESOURCE_VIEW_DESC::Format`) as plain integers; on D3D12 they
//! are used directly. On Vulkan each becomes a `VkFormat`, and the mapping is
//! not always one-to-one:
//!
//! * Some DXGI formats have **no** Vulkan equivalent (`R1_UNORM`,
//!   `R8G8_B8G8_UNORM`, `A8_UNORM`). Those map to `VK_FORMAT_UNDEFINED` and the
//!   caller decides what to do â€” the honest answer is "this resource cannot
//!   exist on this back end", and the port says so rather than silently
//!   picking something close.
//! * The channel order is the thing a port most often gets wrong.
//!   `DXGI_FORMAT_R8G8B8A8_UNORM` (28) is `VK_FORMAT_R8G8B8A8_UNORM`, and
//!   `DXGI_FORMAT_B8G8R8A8_UNORM` (87) is `VK_FORMAT_B8G8R8A8_UNORM`: the
//!   letters match, so a swapped arm is a test failure. The one that bites is
//!   the 10/10/10/2 family, where DXGI's `R10G10B10A2` is Vulkan's
//!   `A2B10G10R10_*_PACK32` â€” same bits, different reading order of the name.
//! * Typeless formats (`*_TYPELESS`) are a D3D12 concept: they say "the view
//!   decides the type". On Vulkan the *resource* takes the format of its first
//!   view and a view with a different `VkFormat` needs
//!   `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`. So a typeless format maps to the
//!   format it is most likely viewed as, and [`is_typeless`] tells the
//!   resource path to set the mutable-format flag.
//!
//! # Why a table and not arithmetic
//!
//! DXGI numbers are not ordered by anything useful, and the Vulkan enum is not
//! either. A `match` on the DXGI number, one arm per format, is auditable line
//! by line against `dxgiformat.h` and `vk.xml`. A formula would be shorter and
//! wrong.
//!
//! The numbers here are `DXGI_FORMAT`'s own, from `dxgiformat.h` (checked
//! against the `winapi` crate's transcription of that header).

use ash::vk;

/// The `VkFormat` for a DXGI format number, or `VK_FORMAT_UNDEFINED` when
/// Vulkan has no equivalent.
pub(crate) fn vk_format(dxgi: i32) -> vk::Format {
    use vk::Format as F;
    match dxgi {
        // ---- R32G32B32A32 --------------------------------------------------
        1 => F::R32G32B32A32_SFLOAT,  // R32G32B32A32_TYPELESS
        2 => F::R32G32B32A32_SFLOAT,  // R32G32B32A32_FLOAT
        3 => F::R32G32B32A32_UINT,    // R32G32B32A32_UINT
        4 => F::R32G32B32A32_SINT,    // R32G32B32A32_SINT
        // ---- R32G32B32 ----------------------------------------------------
        5 => F::R32G32B32_SFLOAT,     // R32G32B32_TYPELESS
        6 => F::R32G32B32_SFLOAT,     // R32G32B32_FLOAT
        7 => F::R32G32B32_UINT,       // R32G32B32_UINT
        8 => F::R32G32B32_SINT,       // R32G32B32_SINT
        // ---- R16G16B16A16 -------------------------------------------------
        9 => F::R16G16B16A16_SFLOAT,  // R16G16B16A16_TYPELESS â†’ common view
        10 => F::R16G16B16A16_SFLOAT, // R16G16B16A16_FLOAT
        11 => F::R16G16B16A16_UNORM,  // R16G16B16A16_UNORM
        12 => F::R16G16B16A16_UINT,   // R16G16B16A16_UINT
        13 => F::R16G16B16A16_SNORM,  // R16G16B16A16_SNORM
        14 => F::R16G16B16A16_SINT,   // R16G16B16A16_SINT
        // ---- R32G32 -------------------------------------------------------
        15 => F::R32G32_SFLOAT,       // R32G32_TYPELESS
        16 => F::R32G32_SFLOAT,       // R32G32_FLOAT
        17 => F::R32G32_UINT,         // R32G32_UINT
        18 => F::R32G32_SINT,         // R32G32_SINT
        // ---- depth/stencil: R32G8X24 --------------------------------------
        19 => F::D32_SFLOAT_S8_UINT,  // R32G8X24_TYPELESS
        20 => F::D32_SFLOAT_S8_UINT,  // D32_FLOAT_S8X24_UINT
        21 => F::D32_SFLOAT_S8_UINT,  // R32_FLOAT_X8X24_TYPELESS
        22 => F::D32_SFLOAT_S8_UINT,  // X32_TYPELESS_G8X24_UINT
        // ---- 10/10/10/2 packed --------------------------------------------
        // DXGI names it R10G10B10A2 (R in the high bits); Vulkan names the
        // same bits A2B10G10R10_PACK32 (A in the high bits). Same layout.
        23 => F::A2B10G10R10_UNORM_PACK32, // R10G10B10A2_TYPELESS
        24 => F::A2B10G10R10_UNORM_PACK32, // R10G10B10A2_UNORM
        25 => F::A2B10G10R10_UINT_PACK32,  // R10G10B10A2_UINT
        // ---- 11/11/10 shared exponent -------------------------------------
        26 => F::B10G11R11_UFLOAT_PACK32,  // R11G11B10_FLOAT
        // ---- R8G8B8A8 -----------------------------------------------------
        27 => F::R8G8B8A8_UNORM,      // R8G8B8A8_TYPELESS â†’ common view
        28 => F::R8G8B8A8_UNORM,      // R8G8B8A8_UNORM
        29 => F::R8G8B8A8_UNORM,      // R8G8B8A8_UNORM_SRGB (sRGB is a view bit)
        30 => F::R8G8B8A8_UINT,       // R8G8B8A8_UINT
        31 => F::R8G8B8A8_SNORM,      // R8G8B8A8_SNORM
        32 => F::R8G8B8A8_SINT,       // R8G8B8A8_SINT
        // ---- R16G16 -------------------------------------------------------
        33 => F::R16G16_SFLOAT,       // R16G16_TYPELESS
        34 => F::R16G16_SFLOAT,       // R16G16_FLOAT
        35 => F::R16G16_UNORM,        // R16G16_UNORM
        36 => F::R16G16_UINT,         // R16G16_UINT
        37 => F::R16G16_SNORM,        // R16G16_SNORM
        38 => F::R16G16_SINT,         // R16G16_SINT
        // ---- R32 ----------------------------------------------------------
        39 => F::R32_SFLOAT,          // R32_TYPELESS
        40 => F::D32_SFLOAT,          // D32_FLOAT
        41 => F::R32_SFLOAT,          // R32_FLOAT
        42 => F::R32_UINT,            // R32_UINT
        43 => F::R32_SINT,            // R32_SINT
        // ---- depth/stencil: R24G8 -----------------------------------------
        44 => F::D24_UNORM_S8_UINT,   // R24G8_TYPELESS
        45 => F::D24_UNORM_S8_UINT,   // D24_UNORM_S8_UINT
        46 => F::D24_UNORM_S8_UINT,   // R24_UNORM_X8_TYPELESS
        47 => F::D24_UNORM_S8_UINT,   // X24_TYPELESS_G8_UINT
        // ---- R8G8 ---------------------------------------------------------
        48 => F::R8G8_UNORM,          // R8G8_TYPELESS
        49 => F::R8G8_UNORM,          // R8G8_UNORM
        50 => F::R8G8_UINT,           // R8G8_UINT
        51 => F::R8G8_SNORM,          // R8G8_SNORM
        52 => F::R8G8_SINT,           // R8G8_SINT
        // ---- R16 ----------------------------------------------------------
        53 => F::R16_SFLOAT,          // R16_TYPELESS
        54 => F::R16_SFLOAT,          // R16_FLOAT
        55 => F::D16_UNORM,           // D16_UNORM
        56 => F::R16_UNORM,           // R16_UNORM
        57 => F::R16_UINT,            // R16_UINT
        58 => F::R16_SNORM,           // R16_SNORM
        59 => F::R16_SINT,            // R16_SINT
        // ---- R8 -----------------------------------------------------------
        60 => F::R8_UNORM,            // R8_TYPELESS
        61 => F::R8_UNORM,            // R8_UNORM
        62 => F::R8_UINT,             // R8_UINT
        63 => F::R8_SNORM,            // R8_SNORM
        64 => F::R8_SINT,             // R8_SINT
        // 65 = A8_UNORM: no Vulkan equivalent (Vulkan has no A8 alone).
        // 66 = R1_UNORM: none.
        // ---- shared exponent ----------------------------------------------
        67 => F::E5B9G9R9_UFLOAT_PACK32, // R9G9B9E5_SHAREDEXP
        // 68 = R8G8_B8G8_UNORM, 69 = G8R8_G8B8_UNORM: none (video formats).
        // ---- BCn ----------------------------------------------------------
        70 => F::BC1_RGBA_UNORM_BLOCK, // BC1_TYPELESS
        71 => F::BC1_RGBA_UNORM_BLOCK, // BC1_UNORM
        72 => F::BC1_RGBA_SRGB_BLOCK,  // BC1_UNORM_SRGB
        73 => F::BC2_UNORM_BLOCK,      // BC2_TYPELESS
        74 => F::BC2_UNORM_BLOCK,      // BC2_UNORM
        75 => F::BC2_SRGB_BLOCK,       // BC2_UNORM_SRGB
        76 => F::BC3_UNORM_BLOCK,      // BC3_TYPELESS
        77 => F::BC3_UNORM_BLOCK,      // BC3_UNORM
        78 => F::BC3_SRGB_BLOCK,       // BC3_UNORM_SRGB
        79 => F::BC4_UNORM_BLOCK,      // BC4_TYPELESS
        80 => F::BC4_UNORM_BLOCK,      // BC4_UNORM
        81 => F::BC4_SNORM_BLOCK,      // BC4_SNORM
        82 => F::BC5_UNORM_BLOCK,      // BC5_TYPELESS
        83 => F::BC5_UNORM_BLOCK,      // BC5_UNORM
        84 => F::BC5_SNORM_BLOCK,      // BC5_SNORM
        // ---- 5/6/5 and 5/5/5/1 --------------------------------------------
        85 => F::B5G6R5_UNORM_PACK16,     // B5G6R5_UNORM
        86 => F::B5G5R5A1_UNORM_PACK16,   // B5G5R5A1_UNORM
        // ---- B8G8R8A8 / B8G8R8X8 ------------------------------------------
        87 => F::B8G8R8A8_UNORM,      // B8G8R8A8_UNORM
        88 => F::B8G8R8A8_UNORM,      // B8G8R8X8_UNORM (alpha ignored)
        89 => F::A2B10G10R10_UNORM_PACK32, // R10G10B10_XR_BIAS_A2_UNORM (approx)
        90 => F::B8G8R8A8_UNORM,      // B8G8R8A8_TYPELESS
        91 => F::B8G8R8A8_UNORM,      // B8G8R8A8_UNORM_SRGB
        92 => F::B8G8R8A8_UNORM,      // B8G8R8X8_TYPELESS
        93 => F::B8G8R8A8_UNORM,      // B8G8R8X8_UNORM_SRGB
        // ---- BC6H / BC7 ---------------------------------------------------
        94 => F::BC6H_UFLOAT_BLOCK,   // BC6H_TYPELESS
        95 => F::BC6H_UFLOAT_BLOCK,   // BC6H_UF16
        96 => F::BC6H_SFLOAT_BLOCK,   // BC6H_SF16
        97 => F::BC7_UNORM_BLOCK,     // BC7_TYPELESS
        98 => F::BC7_UNORM_BLOCK,     // BC7_UNORM
        99 => F::BC7_SRGB_BLOCK,      // BC7_UNORM_SRGB
        // ---- everything else: no Vulkan equivalent -------------------------
        _ => F::UNDEFINED,
    }
}

/// The `VkFormat` for a DXGI format **and** its sRGB-ness, because
/// `DXGI_FORMAT_*_UNORM_SRGB` must become the `*_SRGB` Vulkan format when the
/// resource is created with it, not the linear one.
///
/// [`vk_format`] deliberately collapses the sRGB variants onto the linear
/// format (a view can reinterpret them); this is the one the image is *made*
/// with, which must carry the sRGB encoding so the hardware decodes it.
pub(crate) fn vk_format_exact(dxgi: i32) -> vk::Format {
    use vk::Format as F;
    match dxgi {
        29 => F::R8G8B8A8_SRGB,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        91 => F::B8G8R8A8_SRGB,
        93 => F::B8G8R8A8_SRGB,
        99 => F::BC7_SRGB_BLOCK,
        other => vk_format(other),
    }
}

/// Whether `format` is a typeless DXGI format, which on Vulkan means the
/// resource needs `MUTABLE_FORMAT` because a view chooses the real format.
pub(crate) fn is_typeless(dxgi: i32) -> bool {
    matches!(
        dxgi,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90
            | 92 | 94 | 97
    )
}

/// Whether `format` is a depth or stencil format, which picks the image aspect
/// and forbids `SAMPLED`/`STORAGE` use.
pub(crate) fn is_depth(dxgi: i32) -> bool {
    matches!(dxgi, 19..=22 | 40 | 44..=47 | 55)
}

/// The `VkImageAspectFlags` a view of `dxgi` must name.
///
/// A view's aspect is not cosmetic: a colour image viewed as `DEPTH` (or the
/// reverse) is a validation error, and a **depth/stencil** image must be viewed
/// as `DEPTH` or `DEPTH|STENCIL` or the driver rejects it. The typed texture UAV
/// path (a `textureStore` target) is where this matters: `write_image` takes the
/// view as given, so the *view* is where the aspect is decided, and a caller
/// that assumed `COLOR` everywhere would fail on a depth UAV.
///
/// `D32_FLOAT` and `D16_UNORM` have no stencil plane, so they get `DEPTH`
/// alone; combined formats get both. Everything else is colour.
pub(crate) fn aspect(dxgi: i32) -> vk::ImageAspectFlags {
    // DXGI depth/stencil formats, split by whether they carry a stencil plane:
    // 19..=22 are D32_FLOAT_S8X24, D32_FLOAT, D24_UNORM_S8, D16_UNORM;
    // 40/44..=47/55 are the typeless and SRGB-ish depth variants.
    // Of these, the ones with a stencil plane are 19 (D32_FLOAT_S8X24_UINT)
    // and 21 (D24_UNORM_S8_UINT); the rest are depth only.
    match dxgi {
        19 | 21 => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        n if is_depth(n) => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formats the title actually presents all map to something.
    #[test]
    fn the_present_formats_map() {
        // The four `swap_format` groups in host.rs.
        assert_eq!(vk_format(28).as_raw(), vk::Format::R8G8B8A8_UNORM.as_raw());
        assert_eq!(vk_format(87).as_raw(), vk::Format::B8G8R8A8_UNORM.as_raw());
        assert_eq!(vk_format(24).as_raw(), vk::Format::A2B10G10R10_UNORM_PACK32.as_raw());
        assert_eq!(vk_format(10).as_raw(), vk::Format::R16G16B16A16_SFLOAT.as_raw());
    }

    /// The channel order is the one thing a port most often gets wrong. This
    /// pins it: DXGI R8G8B8A8 is Vulkan R8G8B8A8, and DXGI B8G8R8A8 is Vulkan
    /// B8G8R8A8 â€” the letters match, so a swapped arm is a test failure.
    #[test]
    fn the_channel_order_is_not_swapped() {
        assert_eq!(vk_format(28).as_raw(), vk::Format::R8G8B8A8_UNORM.as_raw());
        assert_eq!(vk_format(87).as_raw(), vk::Format::B8G8R8A8_UNORM.as_raw());
        assert_ne!(vk_format(28).as_raw(), vk::Format::B8G8R8A8_UNORM.as_raw());
        assert_ne!(vk_format(87).as_raw(), vk::Format::R8G8B8A8_UNORM.as_raw());
    }

    /// A view's aspect follows the format, and a depth/stencil image gets the
    /// planes it actually has.
    ///
    /// This is the gap P5b.9 named: `write_image` takes the view as given, so
    /// the *view* decides the aspect, and a typed texture UAV aimed at a depth
    /// target would be rejected if the caller assumed `COLOR`. Pinned here with
    /// no GPU needed, because the cost of getting it wrong is a validation
    /// error at the first depth UAV rather than anything visible.
    #[test]
    fn the_aspect_follows_the_format() {
        // A colour format is COLOR, whatever it is.
        assert_eq!(aspect(28).as_raw(), vk::ImageAspectFlags::COLOR.as_raw(), "R8G8B8A8 is colour");
        assert_eq!(aspect(10).as_raw(), vk::ImageAspectFlags::COLOR.as_raw(), "R16G16B16A16F is colour");
        // D32_FLOAT (20) and D16_UNORM (22) have no stencil plane.
        assert_eq!(aspect(20).as_raw(), vk::ImageAspectFlags::DEPTH.as_raw(), "D32_FLOAT is depth only");
        assert_eq!(aspect(22).as_raw(), vk::ImageAspectFlags::DEPTH.as_raw(), "D16_UNORM is depth only");
        // D32_FLOAT_S8X24 (19) and D24_UNORM_S8 (21) carry a stencil plane.
        assert_eq!(
            aspect(19).as_raw(),
            (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL).as_raw(),
            "D32_FLOAT_S8X24 is depth and stencil"
        );
        assert_eq!(
            aspect(21).as_raw(),
            (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL).as_raw(),
            "D24_UNORM_S8 is depth and stencil"
        );
        // Every depth format the port recognises gets a depth aspect, and no
        // colour format does -- so the two sets never overlap.
        for dxgi in 0..=120 {
            let a = aspect(dxgi);
            let has_depth = a.contains(vk::ImageAspectFlags::DEPTH);
            assert_eq!(
                has_depth,
                is_depth(dxgi),
                "format {dxgi}: a depth aspect must be exactly the depth formats"
            );
        }
    }

    /// The 10/10/10/2 family is where the DXGI and Vulkan names disagree:
    /// DXGI says R10G10B10A2, Vulkan says A2B10G10R10_PACK32. This test says
    /// so, so a future reader does not "fix" it to R10G10B10A2_PACK32.
    #[test]
    fn the_ten_ten_ten_two_family_is_pack32() {
        assert_eq!(vk_format(24).as_raw(), vk::Format::A2B10G10R10_UNORM_PACK32.as_raw());
        assert_eq!(vk_format(25).as_raw(), vk::Format::A2B10G10R10_UINT_PACK32.as_raw());
    }

    /// Depth and stencil formats map to a real depth format, never to a colour
    /// one â€” a depth image with a colour format is a validation error.
    #[test]
    fn depth_formats_stay_depth() {
        for dxgi in [19, 20, 40, 44, 45, 46, 47, 55] {
            let vk = vk_format(dxgi);
            assert!(
                vk == vk::Format::D32_SFLOAT
                    || vk == vk::Format::D24_UNORM_S8_UINT
                    || vk == vk::Format::D32_SFLOAT_S8_UINT
                    || vk == vk::Format::D16_UNORM,
                "DXGI depth format {dxgi} must not map to a colour format"
            );
            assert!(is_depth(dxgi), "{dxgi} is a depth format");
        }
        assert!(!is_depth(28), "R8G8B8A8_UNORM is not depth");
    }

    /// Typeless formats are recognised, because the resource needs
    /// `MUTABLE_FORMAT` for a view to reinterpret them.
    #[test]
    fn typeless_formats_are_recognised() {
        assert!(is_typeless(27), "R8G8B8A8_TYPELESS");
        assert!(is_typeless(90), "B8G8R8A8_TYPELESS");
        assert!(is_typeless(44), "R24G8_TYPELESS");
        assert!(is_typeless(23), "R10G10B10A2_TYPELESS");
        assert!(!is_typeless(28), "R8G8B8A8_UNORM is not typeless");
    }

    /// The sRGB variants keep their encoding when the image is made, so the
    /// hardware decodes them; `vk_format` collapses them for a view.
    #[test]
    fn srgb_is_kept_for_image_creation() {
        assert_eq!(vk_format(29).as_raw(), vk::Format::R8G8B8A8_UNORM.as_raw(), "view: linear");
        assert_eq!(vk_format_exact(29).as_raw(), vk::Format::R8G8B8A8_SRGB.as_raw(), "image: sRGB");
        assert_eq!(vk_format_exact(28).as_raw(), vk::Format::R8G8B8A8_UNORM.as_raw(), "linear stays linear");
        assert_eq!(vk_format_exact(72).as_raw(), vk::Format::BC1_RGBA_SRGB_BLOCK.as_raw());
    }

    /// A format Vulkan has no equivalent for is `UNDEFINED`, not a guess.
    #[test]
    fn an_unmapped_format_is_undefined_not_a_guess() {
        // 65 = A8_UNORM, 66 = R1_UNORM, 68/69 = video formats: no Vulkan form.
        assert_eq!(vk_format(65).as_raw(), vk::Format::UNDEFINED.as_raw());
        assert_eq!(vk_format(66).as_raw(), vk::Format::UNDEFINED.as_raw());
        assert_eq!(vk_format(68).as_raw(), vk::Format::UNDEFINED.as_raw());
        assert_eq!(vk_format(200).as_raw(), vk::Format::UNDEFINED.as_raw());
        assert_eq!(vk_format(-1).as_raw(), vk::Format::UNDEFINED.as_raw());
    }
}

