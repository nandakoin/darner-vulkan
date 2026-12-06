//! MFG Unlocker, someone else's mod (github.com/dashdogy/MFG-Unlocker, MIT
//! licence), on a GeForce RTX 20 or 30: NVIDIA's driver offers DLSS frame
//! generation from RTX 40 on, and the mod makes it offer it on these cards
//! too. The layer's frame generation (`crate::dlssfg`) asks NGX what it
//! offers (`FrameGeneration.Available`, `DLSSG.MultiFrameCountMax`), so with
//! the mod loaded DLSS frame generation is offered as on a newer card; what
//! the card does with it is the mod's affair. NVIDIA does not support it.
//!
//! Off by default (the settings' `mfg_unlocker`, `DARNER_MFG_UNLOCKER=on`).
//! With it on, at the next start the mod's DLL is loaded into this process
//! before the host device is made and NGX is readied ([`before_device`]),
//! only where it unlocks something: a GeForce RTX 20 or 30 card, with frame
//! generation asked for at the start and not FSR's. The DLL is looked for
//! at `DARNER_MFG_UNLOCKER_DLL`, else `%LOCALAPPDATA%\darner\mfg-unlocker\MFGUnlocker.dll`,
//! else `MFGUnlocker.dll` beside the program. It is not fetched here.
//! Ported from Darner's apps/darner/src/play.rs (`load_mfg`, `older_rtx`)
//! and darner-gpu/src/streamline.rs (`load_mod`, `rtx_generation`).
//!
//! `DARNER_FORCE_MFG_RTX40=1` (the F1 menu's FORCE MFG ON RTX 40, read at the
//! start): the mod is loaded on a GeForce RTX 40 too (and asked for even
//! with `mfg_unlocker` off), so NGX may offer 3x and 4x there; the frame
//! count stays what NGX offers (`crate::dlssfg`). Ported from Darner's
//! `DARNER_FORCE_MFG_RTX40` (apps/darner/src/play.rs `force_mfg`).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The settings asked for it ([`ask`]).
static ASKED: AtomicBool = AtomicBool::new(false);
/// [`before_device`] ran: what is asked from here on is taken at the next start.
static DECIDED: AtomicBool = AtomicBool::new(false);
/// What [`before_device`] found, for [`status`].
static OUTCOME: Mutex<String> = Mutex::new(String::new());
/// The mod is loaded.
static LOADED: AtomicBool = AtomicBool::new(false);
/// Native six-times MFG was opted into on a GeForce RTX 50 at this start.
static BLACKWELL_NATIVE: AtomicBool = AtomicBool::new(false);

/// The maximum generated frames to offer for the current GPU and MFG choice.
pub(crate) fn effective_max_generated(native_most: Option<u32>) -> u32 {
    effective_max_generated_with(native_most, BLACKWELL_NATIVE.load(Relaxed))
}

fn effective_max_generated_with(native_most: Option<u32>, blackwell_native: bool) -> u32 {
    if blackwell_native { 5 } else { native_most.unwrap_or(1).clamp(1, 3) }
}

/// The DLL's file name, as the mod's release names it.
const DLL: &str = "MFGUnlocker.dll";

/// Asks for the mod at the start (the settings, before the host device is
/// made); after that, at the next start.
pub fn ask(on: bool) {
    ASKED.store(on, Relaxed);
}

/// The mod is loaded in this process.
pub fn loaded() -> bool {
    LOADED.load(Relaxed)
}

/// For the settings menu: what the start did about the mod.
pub fn status() -> String {
    let outcome = OUTCOME.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match (DECIDED.load(Relaxed), outcome.is_empty()) {
        (false, _) => String::new(),
        (true, true) => "Off at this start.".to_owned(),
        (true, false) => outcome,
    }
}

fn said(text: String) {
    *OUTCOME.lock().unwrap_or_else(|e| e.into_inner()) = text;
}

/// Before the host device is made: loads the mod if it was asked for and
/// unlocks something on this card (module notes).
pub(crate) fn before_device() {
    let forced = forced_rtx40();
    if DECIDED.swap(true, Relaxed) || !(ASKED.load(Relaxed) || forced) {
        return;
    }
    let Some(card) = first_adapter_name() else {
        said("Not loaded: the card's name could not be read.".to_owned());
        return;
    };
    if ASKED.load(Relaxed) && geforce_rtx50(&card) {
        if crate::dlssfg::asked_at_start() == 0 {
            tracing::info!(card, "MFG Unlocker: native Blackwell MFG not enabled; DLSS frame generation was off at this start");
            said("Not enabled: DLSS frame generation was off at this start; start again with DLSS frame generation on.".to_owned());
            return;
        }
        BLACKWELL_NATIVE.store(true, Relaxed);
        tracing::info!(card, "MFG Unlocker: native Blackwell multi-frame generation enabled (up to 6x)");
        said(format!("Native Blackwell MFG enabled on {card}: up to 6x; no external DLL loaded."));
        return;
    }
    if forced && geforce_rtx40(&card) {
        tracing::info!(card, "MFG Unlocker: forced on a GeForce RTX 40 (DARNER_FORCE_MFG_RTX40=1)");
    } else if !older_rtx(&card) {
        tracing::info!(card, "MFG Unlocker: on in the settings, not loaded: not a GeForce RTX 20 or 30 card");
        said(format!("Not loaded: {card} is not a GeForce RTX 20 or 30 card."));
        return;
    }
    if crate::dlssfg::asked_at_start() == 0 {
        tracing::info!("MFG Unlocker: on in the settings, not loaded: frame generation is off at this start");
        said("Not loaded: frame generation (DLSS) is off at this start; a start with it on loads it.".to_owned());
        return;
    }
    let Some(dll) = dll() else {
        tracing::warn!("MFG Unlocker: on in the settings, but {DLL} is not there (DARNER_MFG_UNLOCKER_DLL, %LOCALAPPDATA%\\darner\\mfg-unlocker, beside the program)");
        said(format!("Not loaded: {DLL} not found (put it in %LOCALAPPDATA%\\darner\\mfg-unlocker)."));
        return;
    };
    match load(&dll) {
        Ok(()) => {
            LOADED.store(true, Relaxed);
            tracing::info!(dll = %dll.display(), card, "MFG Unlocker: loaded (a mod; NVIDIA does not support DLSS frame generation on this card)");
            said(format!("Loaded on {card}: DLSS frame generation as NGX offers it with the mod."));
        }
        Err(code) => {
            tracing::warn!(dll = %dll.display(), code, "MFG Unlocker: did not load");
            said(format!("Did not load (Windows error {code})."));
        }
    }
}

/// The mod's DLL: `DARNER_MFG_UNLOCKER_DLL`, else its folder in the user's
/// local application data, else beside the program.
fn dll() -> Option<PathBuf> {
    let named = std::env::var_os("DARNER_MFG_UNLOCKER_DLL").filter(|v| !v.is_empty()).map(PathBuf::from);
    let local = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(|base| PathBuf::from(base).join("darner").join("mfg-unlocker").join(DLL));
    let beside = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|dir| dir.join(DLL)));
    [named, local, beside].into_iter().flatten().find(|p| p.is_file())
}

/// Loads `path` into this process for good. `Err`: Windows' error code.
fn load(path: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let name: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: a NUL-terminated path; the module stays loaded for the life of the process.
    let (module, code) = unsafe {
        let module = LoadLibraryW(name.as_ptr());
        (module, if module.is_null() { GetLastError() } else { 0 })
    };
    if module.is_null() { Err(code) } else { Ok(()) }
}

/// The name of the first adapter, which a device made with none named is
/// made on.
fn first_adapter_name() -> Option<String> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory4};
    // SAFETY: plain DXGI queries.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let desc = factory.EnumAdapters1(0).ok()?.GetDesc1().ok()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some(String::from_utf16_lossy(&desc.Description[..len]))
    }
}

/// `DARNER_FORCE_MFG_RTX40=1`: the mod on a GeForce RTX 40 too.
fn forced_rtx40() -> bool {
    std::env::var("DARNER_FORCE_MFG_RTX40").is_ok_and(|v| matches!(v.trim(), "1" | "on"))
}

/// A GeForce RTX of the 40 series (not a workstation card).
fn geforce_rtx40(name: &str) -> bool {
    rtx_generation(name).is_some_and(|(series, workstation)| !workstation && series == 40)
}

/// A GeForce RTX 50 card (Blackwell), where native MFG supports up to 6x.
fn geforce_rtx50(name: &str) -> bool {
    rtx_generation(name).is_some_and(|(series, workstation)| !workstation && series == 50)
}

/// A GeForce RTX of the 20 or 30 series ("NVIDIA GeForce RTX 3080", "... RTX
/// 2060 SUPER"): DLSS runs, DLSS frame generation only with the mod. Not the
/// workstation cards: an "RTX 2000 Ada Generation" runs it itself.
fn older_rtx(name: &str) -> bool {
    rtx_generation(name).is_some_and(|(series, workstation)| !workstation && matches!(series, 20 | 30))
}

/// An NVIDIA RTX card's generation, read from its name, as the GeForce
/// series of the same architecture (20 Turing, 30 Ampere, 40 Ada, 50
/// Blackwell), and whether it is a workstation card. `None`: no RTX name.
/// The workstation cards' numbers say nothing of the generation: "Quadro
/// RTX 5000" is Turing, "NVIDIA RTX A4500" Ampere, "NVIDIA RTX 2000 Ada
/// Generation" Ada and "NVIDIA RTX PRO 4000 Blackwell" Blackwell.
fn rtx_generation(name: &str) -> Option<(u32, bool)> {
    let name = letters_and_digits(name);
    let words: Vec<&str> = name.split_whitespace().collect();
    let at = words.iter().position(|w| w.starts_with("RTX"))?;
    let has = |w: &str| words.contains(&w);
    if has("BLACKWELL") || words.get(at + 1) == Some(&"PRO") {
        return Some((50, true));
    }
    if has("ADA") {
        return Some((40, true));
    }
    if let Some(next) = words.get(at + 1)
        && let Some(digits) = next.strip_prefix('A')
        && digits.starts_with(|c: char| c.is_ascii_digit())
    {
        return Some((30, true));
    }
    let model = rtx_model(&name)?;
    if has("QUADRO") {
        return Some((20, true));
    }
    Some((model / 100, false))
}

/// A card name's ASCII letters (upper case) and digits, anything else a space.
fn letters_and_digits(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_uppercase() } else { ' ' }).collect()
}

/// The model number of a GeForce RTX card in its name: the four digits after
/// "RTX" (4080 in "NVIDIA GeForce RTX 4080 SUPER"), read past a mark ("RTX(TM)").
fn rtx_model(name: &str) -> Option<u32> {
    let name = letters_and_digits(name);
    let at = name.find("RTX")?;
    let mut rest = name[at + 3..].trim_start();
    for mark in ["TM ", "R "] {
        if let Some(after) = rest.strip_prefix(mark) {
            rest = after.trim_start();
        }
    }
    let model: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if model.len() == 4 { model.parse().ok() } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_geforce_rtx_20_and_30_take_the_mod() {
        assert!(older_rtx("NVIDIA GeForce RTX 3080"));
        assert!(older_rtx("NVIDIA GeForce RTX 2060 SUPER"));
        assert!(older_rtx("NVIDIA GeForce RTX(TM) 3060 Laptop GPU"));
        assert!(!older_rtx("NVIDIA GeForce RTX 4070"));
        assert!(!older_rtx("NVIDIA RTX 2000 Ada Generation"));
        assert!(!older_rtx("NVIDIA RTX A4500"));
        assert!(!older_rtx("Quadro RTX 5000"));
        assert!(!older_rtx("AMD Radeon RX 7900 XTX"));
    }

    #[test]
    fn native_six_times_mfg_is_opt_in_for_blackwell() {
        assert!(geforce_rtx50("NVIDIA GeForce RTX 5070 Ti"));
        assert!(geforce_rtx50("NVIDIA GeForce RTX(TM) 5090"));
        assert!(!geforce_rtx50("NVIDIA RTX PRO 5000 Blackwell"));
        assert!(!geforce_rtx50("NVIDIA GeForce RTX 4080"));

        assert_eq!(effective_max_generated_with(Some(3), false), 3);
        assert_eq!(effective_max_generated_with(Some(5), false), 3);
        assert_eq!(effective_max_generated_with(None, false), 1);
        assert_eq!(effective_max_generated_with(Some(1), true), 5);
        assert_eq!(effective_max_generated_with(Some(3), true), 5);
    }
}
