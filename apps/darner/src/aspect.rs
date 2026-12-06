//! The output's shape (aspect ratio, ultrawide) and the title's interface
//! laid out for an output of other than 3840x2160 on Series X. Ported from
//! Darner's apps/darner/src/native_1440p.rs (its UI layout part; the scene's
//! scale and the renderer are left as CNF has them).
//!
//! What the title does (the retail build, image offsets): Series X's preset
//! has the legacy UI flag at 0 and no legacy UI size, so with an output of
//! 2560x1440 its menus and HUD are laid out on a 2560x1440 stage with their
//! 4K-sized content, 1.5 times too large. Series S's preset sets three video
//! settings: the legacy UI flag (1), the legacy UI size (3840x2160) and the
//! output size; every reader (the UI layout, the title's screen size, the
//! pause map's target size) takes what it needs from them. Here those three
//! are written into the title's settings each time they are stored (the
//! settings collection's copy, through a cave of ours), the UI memory pool is
//! sized for two 3840x2160 legacy surfaces and two output-sized targets, and
//! an output of a shape the title does not list (21:9, 32:9, 16:10, 4:3)
//! is listed in place of its SDR mode, so the title's window, UI targets and
//! upscaler all follow it.
//!
//! - `DARNER_ASPECT=16:9|16:10|21:9|32:9|4:3`: the output at that shape with
//!   1440 lines (2560x1440, 2304x1440, 3440x1440, 5120x1440, 1920x1440).
//!   `DARNER_ASPECT=auto`: the main monitor's shape, 1440 lines (16:9 on a
//!   monitor of another shape than those that start). Series X only.
//! - Without it, the `resolution` option (`DARNER_RESOLUTION` or the settings
//!   file) when it is 2560x1440: the interface is laid out right for it.
//! - `DARNER_UI_LAYOUT=0`: nothing here is done.
//!
//! The title stops at start (its assert, `int3` at `0x247AF2D`) with fewer
//! than 1440 lines or a shape taller than 16:9 from `DARNER_ASPECT`. The
//! title's own smaller 16:9 sizes from the `resolution` option (1920x1080,
//! 1664x936, 1280x720) get the same layout as Series S has at its 1080p: left
//! as CNF had them, the pool stayed sized for 3840x2160 targets and the title
//! stopped at that assert at start.
//!
//! On Series S nothing above is done (its preset lays the interface out
//! itself), but its UI memory pool is sized for its stock 1920x1080 output:
//! two 3840x2160 legacy surfaces and two 1920x1080 targets, 82 MiB. With
//! another `resolution` the targets are another size, and the title stops at
//! start: 2560x1440 or 3840x2160 do not fit, 1280x720 or 1664x936 leave more
//! than 0x1FFFFF over (`int3` at `0x247AF2D`). So on Series S the pool is
//! sized for the output's targets ([`install_series_s`]).
//!
//! Every place is compared with the stock bytes (by length and BLAKE3 hash,
//! no bytes of the title kept here) before anything is written; another
//! build, or one place that differs, and nothing is changed.

/// The retail build these offsets are for.
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The output that keeps the stock layout's proportions at 1440 lines.
const DEFAULT: (u32, u32) = (2560, 1440);

/// The SDR mode: the last of the five display modes the title lists for its
/// output (16 bytes: width, height, refresh rate; the list is made at
/// `0x5A38910`, and nothing else reads this entry).
const SDR_MODE: usize = 0x0615_c100;
const STOCK_SDR_MODE: &str = "abfb5438d8153b6a0b8d08f33f4f0066e5383925b55aacc5f669131f3f51d4cf";
/// The sizes of the title's mode list: four 16:9 sizes, then the SDR mode.
const LISTED_MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];
const LEGACY_UI_WIDTH: u32 = 3840;
const LEGACY_UI_HEIGHT: u32 = 2160;
/// The title's listed 16:9 sizes below 1440 lines: from the `resolution`
/// option they get Series S's layout with that output, as Series S has at
/// 1920x1080.
const SMALLER: [(u32, u32); 3] = [(1280, 720), (1664, 936), (1920, 1080)];
/// The UI memory pool's size in the UI setup at `0x247AD10`: `mov ecx,
/// 0x4000000`, the Series X value.
const UI_POOL: usize = 0x0247_ad4a;
const STOCK_UI_POOL: [u8; 5] = [0xb9, 0, 0, 0, 4];
/// The same pool's Series S size, five bytes before: `mov eax, 0x5200000`
/// (82 MiB), which a `cmovne` on the title's Series S check takes.
const UI_POOL_S: usize = 0x0247_ad45;
const STOCK_UI_POOL_S: [u8; 5] = [0xb8, 0, 0, 0x20, 5];
/// The settings collection's copy (`0x1D70750`), which every settings store
/// goes through: its last store of the video block and the `vzeroupper`
/// after it (11 bytes). The video settings start at collection `+0x450`, so
/// the legacy UI flag is at `+0x638` (byte), the legacy UI size at
/// `+0x63C/+0x640` and the output size at `+0x654/+0x658`.
const SETTINGS_COPY: usize = 0x01d7_0b98;
const STOCK_SETTINGS_COPY: &str = "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";
const SETTINGS_COPY_LEN: usize = 11;
/// Padding (`int3`) between two functions, inside the mapped code.
const SETTINGS_CAVE: usize = 0x055f_f285;
const SETTINGS_CAVE_LEN: usize = 59;

/// The output size for a `DARNER_ASPECT` value: the shape at 1440 lines.
/// 21:9 is 3440x1440, the size of nearly every 21:9 monitor.
fn for_aspect(value: &str) -> Option<(u32, u32)> {
    match value.trim() {
        "16:9" => Some(DEFAULT),
        "16:10" => Some((2304, 1440)),
        "21:9" => Some((3440, 1440)),
        "32:9" => Some((5120, 1440)),
        "4:3" => Some((1920, 1440)),
        "auto" => Some(darner_hle::modules::lifecycle::main_monitor().map_or(DEFAULT, for_monitor)),
        _ => None,
    }
}

fn usable((w, h): (u32, u32)) -> bool {
    (1280..=7680).contains(&w) && (720..=4320).contains(&h) && w % 8 == 0 && h % 8 == 0
}

/// Whether the title starts with an output of this size and the layout
/// patched: 1440 lines and no taller than 16:9, or 16:9 exactly with more
/// lines (3840x2160 needs nothing).
fn starts((w, h): (u32, u32)) -> bool {
    let wide = u64::from(w) * 9 >= u64::from(h) * 16;
    let sixteen_nine = u64::from(w) * 9 == u64::from(h) * 16;
    usable((w, h)) && wide && (h == DEFAULT.1 || (h > DEFAULT.1 && sixteen_nine))
}

/// The output for a monitor of `w` by `h` pixels: its shape at 1440 lines
/// when it is wider than 16:9, else 2560x1440.
fn for_monitor((w, h): (u32, u32)) -> (u32, u32) {
    if w == 0 || h == 0 {
        return DEFAULT;
    }
    // 16:9 within 1%, or taller: 2560x1440.
    if (u64::from(w) * 9).abs_diff(u64::from(h) * 16) * 100 <= u64::from(h) * 16 || u64::from(w) * 9 < u64::from(h) * 16 {
        return DEFAULT;
    }
    let width = (u64::from(DEFAULT.1) * u64::from(w) / u64::from(h)) as u32 / 8 * 8;
    let size = (width.min(7680), DEFAULT.1);
    if starts(size) { size } else { DEFAULT }
}

/// The mode listed in place of the SDR mode for `output`, if one is needed:
/// the title takes its display size from the listed mode that matches its
/// output setting, else the nearest by width plus height difference, and an
/// output of a shape it does not list would leave its window, UI targets
/// and upscaler at another size than its scene.
fn display_mode(output: (u32, u32)) -> Option<(u32, u32)> {
    (!LISTED_MODES.contains(&output)).then_some(output)
}

/// Bytes of one 64 KiB-tiled RGBA8 UI surface: 128x128-pixel tiles of
/// 64 KiB.
fn ui_surface_bytes(width: u32, height: u32) -> u64 {
    u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128)) * (64 << 10)
}

/// The UI memory pool: two legacy UI surfaces and two UI targets of
/// `targets`' size, rounded to 2 MiB (the title asserts that no more than
/// 0x1FFFFF of it is left over).
fn ui_pool_bytes(targets: (u32, u32)) -> u32 {
    let bytes = ui_surface_bytes(LEGACY_UI_WIDTH, LEGACY_UI_HEIGHT) * 2 + ui_surface_bytes(targets.0, targets.1) * 2;
    u32::try_from(bytes.next_multiple_of(2 << 20)).unwrap_or(u32::MAX)
}

/// Our code for the cave: the copy's store, then the three settings as
/// Series S has them with `output` as the output, and the jump back after
/// the patched site; `int3` after it, as the padding was.
fn settings_cave_bytes(output: (u32, u32)) -> Option<[u8; SETTINGS_CAVE_LEN]> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]); // vmovdqu [rsi+0x638], ymm0
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, legacy size
    cave.extend_from_slice(&pair(LEGACY_UI_WIDTH, LEGACY_UI_HEIGHT));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, output size
    cave.extend_from_slice(&pair(output.0, output.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]); // mov [rsi+0x654], rax
    cave.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
    let back = (SETTINGS_COPY + SETTINGS_COPY_LEN) as i64 - (SETTINGS_CAVE + cave.len() + 5) as i64;
    cave.push(0xe9); // jmp back
    cave.extend_from_slice(&i32::try_from(back).ok()?.to_le_bytes());
    if cave.len() > SETTINGS_CAVE_LEN {
        return None;
    }
    cave.resize(SETTINGS_CAVE_LEN, 0xcc);
    cave.try_into().ok()
}

/// `jmp cave` and `nop`s over the copy's last store.
fn settings_copy_bytes() -> [u8; SETTINGS_COPY_LEN] {
    let mut site = [0x90; SETTINGS_COPY_LEN];
    site[0] = 0xe9;
    let to = SETTINGS_CAVE as i64 - (SETTINGS_COPY + 5) as i64;
    site[1..5].copy_from_slice(&(to as i32).to_le_bytes());
    site
}

/// The bytes of the mapped image at `rva`.
///
/// # Safety
/// `base + rva .. + len` is mapped and readable.
unsafe fn at(base: usize, rva: usize, len: usize) -> Vec<u8> {
    // SAFETY: the caller's.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len).to_vec() }
}

fn same(bytes: &[u8], hash: &str) -> bool {
    blake3::hash(bytes).to_hex().as_str() == hash
}

/// The output this run lays the title's interface out for, if any: from
/// `DARNER_ASPECT`, else the `resolution` option. Says why not, where that
/// is worth a line.
fn wanted() -> Option<(u32, u32)> {
    if std::env::var("DARNER_UI_LAYOUT").as_deref() == Ok("0") {
        if std::env::var_os("DARNER_ASPECT").is_some() {
            println!("display        DARNER_ASPECT left out: DARNER_UI_LAYOUT=0");
        }
        return None;
    }
    let aspect = std::env::var("DARNER_ASPECT").ok().filter(|v| !v.trim().is_empty());
    let output = match aspect.as_deref() {
        Some(v) => match for_aspect(v) {
            Some(size) => size,
            None => {
                println!("display        DARNER_ASPECT={v}: not a shape this takes (16:9, 16:10, 21:9, 32:9, 4:3, auto); left out");
                return None;
            }
        },
        None => darner_hle::settings::output_size()?,
    };
    if darner_hle::console::current() == darner_hle::console::Console::SeriesS {
        if aspect.is_some() {
            println!("display        DARNER_ASPECT is left out on Series S (a Series X choice; Series S lays its interface out itself)");
        }
        return None;
    }
    if output == (3840, 2160) {
        return None;
    }
    if !starts(output) && !(aspect.is_none() && SMALLER.contains(&output)) {
        if aspect.is_some() {
            println!("display        DARNER_ASPECT: {}x{} does not start; left out", output.0, output.1);
        }
        return None;
    }
    if aspect.is_some() && darner_hle::settings::output_size().is_some_and(|s| s != output) {
        println!(
            "display        DARNER_ASPECT gives the output size {}x{}; it takes the place of the resolution option's",
            output.0, output.1
        );
    }
    Some(output)
}

/// Lays the title's interface out for this run's output ([`wanted`]) in the
/// image mapped at `base`, if it is the retail build. Call after the
/// settings are loaded (`darner_hle::settings::load`) and before the title
/// runs.
pub fn install(blake3_hex: &str, base: usize) {
    install_series_s(blake3_hex, base);
    let Some(output) = wanted() else { return };
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        println!("display        the interface layout for {}x{} is only known for the retail build; left out", output.0, output.1);
        return;
    }
    // SAFETY: the image is mapped at `base` (the retail build, whose places
    // these are); no title code runs yet.
    let (mode, pool, copy, cave) = unsafe {
        (at(base, SDR_MODE, 16), at(base, UI_POOL, 5), at(base, SETTINGS_COPY, SETTINGS_COPY_LEN), at(base, SETTINGS_CAVE, SETTINGS_CAVE_LEN))
    };
    let stock = same(&mode, STOCK_SDR_MODE)
        && pool[..] == STOCK_UI_POOL
        && same(&copy, STOCK_SETTINGS_COPY)
        && cave.iter().all(|&b| b == 0xcc);
    let Some(code) = settings_cave_bytes(output) else {
        tracing::warn!("display: the settings cave's code does not fit; the interface layout is left out");
        return;
    };
    if !stock {
        println!("display        the image's places for the interface layout are not the stock ones; left out");
        return;
    }
    let mut new_mode = mode.clone();
    if let Some((w, h)) = display_mode(output) {
        new_mode[..4].copy_from_slice(&w.to_le_bytes());
        new_mode[4..8].copy_from_slice(&h.to_le_bytes());
    }
    let mut new_pool = pool.clone();
    new_pool[1..].copy_from_slice(&ui_pool_bytes(output).to_le_bytes());
    // The cave before the jump to it; the jump last.
    let places: [(usize, &[u8], &[u8], &str); 4] = [
        (SETTINGS_CAVE, &cave, &code, "settings cave"),
        (SDR_MODE, &mode, &new_mode, "SDR mode"),
        (UI_POOL, &pool, &new_pool, "UI pool"),
        (SETTINGS_COPY, &copy, &settings_copy_bytes(), "settings copy"),
    ];
    for (rva, old, new, what) in places {
        if old == new {
            continue;
        }
        // SAFETY: as above; each place's bytes were compared with the stock
        // ones, and nothing jumps to the cave before the last one is written.
        if let Err(e) = unsafe { darner_loader::patch(base + rva, old, new) } {
            tracing::warn!("display: {what} at title+{rva:#x} not patched: {e}");
            println!("display        the interface layout could not be written ({what}); the title may start with it half done");
            return;
        }
    }
    println!(
        "display        output {}x{}: the interface laid out for it (legacy UI 3840x2160, UI pool {} MiB{})",
        output.0,
        output.1,
        ui_pool_bytes(output) >> 20,
        if display_mode(output).is_some() { ", listed as the display mode" } else { "" }
    );
}

/// The Series S UI pool for an output of `output`'s size, if it is not the
/// stock one (1920x1080) and is one of the title's listed sizes.
fn series_s_pool(output: (u32, u32)) -> Option<u32> {
    (output != (1920, 1080) && LISTED_MODES[..4].iter().chain([&(3840, 2160)]).any(|&m| m == output))
        .then(|| ui_pool_bytes(output))
}

/// On Series S, the UI memory pool sized for the `resolution` option's
/// output (two 3840x2160 legacy surfaces and two output-sized targets, as
/// [`ui_pool_bytes`]), in the image mapped at `base`, if it is the retail
/// build and the output is not the stock 1920x1080.
fn install_series_s(blake3_hex: &str, base: usize) {
    if darner_hle::console::current() != darner_hle::console::Console::SeriesS
        || std::env::var("DARNER_UI_LAYOUT").as_deref() == Ok("0")
    {
        return;
    }
    let Some(output) = darner_hle::settings::output_size() else { return };
    let Some(size) = series_s_pool(output) else { return };
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        println!("display        the Series S UI pool for {}x{} is only known for the retail build; left out", output.0, output.1);
        return;
    }
    // SAFETY: the image is mapped at `base` (the retail build); no title
    // code runs yet.
    let pool = unsafe { at(base, UI_POOL_S, 5) };
    if pool[..] != STOCK_UI_POOL_S {
        println!("display        the image's Series S UI pool is not the stock one; left out");
        return;
    }
    let mut new = pool.clone();
    new[1..].copy_from_slice(&size.to_le_bytes());
    // SAFETY: as above; the place's bytes were compared with the stock ones.
    if let Err(e) = unsafe { darner_loader::patch(base + UI_POOL_S, &pool, &new) } {
        tracing::warn!("display: Series S UI pool at title+{UI_POOL_S:#x} not patched: {e}");
        return;
    }
    println!("display        Series S output {}x{}: UI pool {} MiB (stock 82 MiB is for 1920x1080)", output.0, output.1, size >> 20);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_series_s_pool_fits_the_output() {
        assert_eq!(series_s_pool((1920, 1080)), None);
        assert_eq!(series_s_pool((2560, 1440)), Some(0x5e0_0000));
        assert_eq!(series_s_pool((3840, 2160)), Some(0x800_0000));
        assert_eq!(series_s_pool((1280, 720)), Some(72 << 20));
        assert_eq!(series_s_pool((1664, 936)), Some(ui_pool_bytes((1664, 936))));
        assert_eq!(series_s_pool((3440, 1440)), None);
    }

    #[test]
    fn each_aspect_is_its_shape_at_1440_lines() {
        for (value, size) in [("16:9", (2560, 1440)), ("16:10", (2304, 1440)), ("21:9", (3440, 1440)), ("32:9", (5120, 1440)), ("4:3", (1920, 1440))] {
            assert_eq!(for_aspect(value), Some(size));
            assert!(usable(size), "{value}");
        }
        assert_eq!(for_aspect("16x9"), None);
        assert!(!starts((1920, 1080)) && !starts((2560, 1600)) && starts((3840, 2160)) && starts((3440, 1440)));
    }

    #[test]
    fn the_output_follows_the_monitor_shape() {
        assert_eq!(for_monitor((3440, 1440)), (3440, 1440));
        assert_eq!(for_monitor((5120, 1440)), (5120, 1440));
        assert_eq!(for_monitor((2560, 1440)), DEFAULT);
        assert_eq!(for_monitor((1920, 1200)), DEFAULT);
        assert_eq!(for_monitor((2560, 1080)), (3408, 1440));
    }

    #[test]
    fn ui_pool_sizes() {
        assert_eq!(ui_pool_bytes((1920, 1080)), 0x520_0000);
        assert_eq!(ui_pool_bytes(DEFAULT), 0x5e0_0000);
        assert_eq!(ui_pool_bytes((3440, 1440)), 106 << 20);
        assert_eq!(ui_pool_bytes((5120, 1440)), 124 << 20);
    }

    #[test]
    fn the_cave_jumps_back_after_the_site() {
        let code = settings_cave_bytes((3440, 1440)).unwrap();
        let end = code.iter().rposition(|&b| b != 0xcc).unwrap() + 1;
        let back = i32::from_le_bytes(code[end - 4..end].try_into().unwrap());
        assert_eq!((SETTINGS_CAVE + end) as i64 + i64::from(back), (SETTINGS_COPY + SETTINGS_COPY_LEN) as i64);
        let site = settings_copy_bytes();
        let to = i32::from_le_bytes(site[1..5].try_into().unwrap());
        assert_eq!((SETTINGS_COPY + 5) as i64 + i64::from(to), SETTINGS_CAVE as i64);
    }
}
