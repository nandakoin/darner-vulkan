//! `darner play`, and `darner` started with nothing after its name (a double
//! click) or with play's options alone: the title with the player's
//! settings, so that the program put beside the title's files is all there
//! is to start. Ported from Darner's apps/darner/src/play.rs (its options,
//! switches file, restart, one run at a time, double-click start, first-start
//! fetches and update check); Darner's own rendering defaults are not ported:
//! the layer keeps its own.
//!
//! - The options are the environment variables the layer already reads for
//!   the settings of its settings file (F1): `--res` `DARNER_RESOLUTION`,
//!   `--dlss` `DARNER_UPSCALER` and `DARNER_UPSCALER_SCALE`, `--framegen`
//!   `DARNER_FRAME_GENERATION`, `--fg-type` `DARNER_FRAME_GENERATOR`, `--reflex`
//!   `DARNER_REFLEX`, `--fps` `DARNER_FRAME_RATE`, and `--series-s` the console
//!   model (else the switches file's `DARNER_CONSOLE=series-s`, F1's CONSOLE;
//!   `DARNER_CARD_BUDGET_MB` there is `darner run --card-budget`, F1's VIDEO
//!   MEMORY LIMIT). One given wins over the settings file for that run (F1 shows it
//!   as set from outside); one not given leaves it to the settings file.
//! - The switches file, `%LOCALAPPDATA%\darner\darner-settings.txt`: one
//!   `DARNER_NAME=value` a line, put into the environment at every start (an
//!   empty value takes the variable away). The options win over its lines,
//!   and `--set NAME=VALUE` over both.
//! - One run at a time per user ([`one_at_a_time`]); a restart (the
//!   settings menu's, `darner_hle::modules::lifecycle::restart_play`, which
//!   starts the program again with this start's options:
//!   `DARNER_MENU_PLAY`, `DARNER_MENU_ARGS`) or the title starting itself again
//!   waits for the run before it to end.
//! - NVIDIA's DLSS files, AMD's FidelityFX files and Microsoft's Direct3D 12
//!   runtime are theirs and not part of this program: where one is missing,
//!   the start offers to fetch it from its maker (`darner get-dlss`, `darner
//!   get-fsr`, `darner get-d3d12` do it by hand). DLSS's go to
//!   `%LOCALAPPDATA%\darner\nvidia-sdk` (`DARNER_DLSS_PATH`), FSR's to
//!   `%LOCALAPPDATA%\darner\amd-fidelityfx` (`DARNER_FSR_PATH`), Direct3D 12's
//!   into `D3D12` beside this program (`agility.rs`).
//! - The update check: the newest release's name is asked for in the
//!   background, and a newer one than this build is said in the console and
//!   at the top of the picture; nothing is downloaded. `DARNER_UPDATE_CHECK=0`
//!   turns it off.
//! - The pipelines of earlier runs are made before the title starts, in
//!   Darner's preload window with Play now and Quit (`preload.rs`); the
//!   title is not held at its menu for them. `DARNER_PRELOAD=0` leaves the
//!   window out, `DARNER_PRELOAD=1` shows it at every start.
//! - On an NVIDIA card, the shader heap the driver's profile gives this
//!   program is read (never written) and said in one line, with the command
//!   that sets it where it is not set (`nvprofile.rs`).

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result};

/// `scripts\get-nvidia-sdks.ps1`, run by Windows PowerShell.
const FETCH: &str = include_str!("../scripts/get-nvidia-sdks.ps1");
/// `scripts\get-amd-fsr.ps1`, run by Windows PowerShell.
const FETCH_FSR: &str = include_str!("../scripts/get-amd-fsr.ps1");
/// `scripts\get-d3d12.ps1`, run by Windows PowerShell.
const FETCH_D3D12: &str = include_str!("../scripts/get-d3d12.ps1");

/// The switches file in [`home`].
const SWITCHES_FILE: &str = "darner-settings.txt";
/// The names a start put into the environment, for a restart (which
/// inherits them) to take away first: a line taken out of the switches file
/// then goes with it.
const SET_BY_PLAY: &str = "DARNER_PLAY_SET";
const UPDATE_CHECK: &str = "DARNER_UPDATE_CHECK";
/// What the restart needs (`darner_hle::modules::lifecycle::restart_play`).
const MENU_PLAY: &str = "DARNER_MENU_PLAY";
const MENU_EXE: &str = "DARNER_MENU_EXE";
const MENU_ARGS: &str = "DARNER_MENU_ARGS";
const MENU_CWD: &str = "DARNER_MENU_CWD";
/// Set by a title that starts itself again (`darner_hle` `lifecycle::relaunch`).
const RELAUNCHED_FROM: &str = "DARNER_RELAUNCHED_FROM";

/// `--res`: Darner's names (1440, 1080to1440, 4k), 1080 and 720, or one of
/// the sizes the settings file offers (2560x1440 ...).
const RESOLUTIONS: [&str; 5] = ["1440", "1080to1440", "4k", "1080", "720"];
const DLSS_MODES: [&str; 6] = ["off", "dlaa", "quality", "balanced", "performance", "ultraperformance"];
const FG_TYPES: [&str; 4] = ["auto", "dlss", "fsr", "fsr4"];
const REFLEX_MODES: [&str; 3] = ["off", "on", "boost"];

#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Play {
    /// The title's executable. Left out: the one `MicrosoftGame.config`
    /// names, beside this program, in the current folder or in
    /// `DARNER_GAME_DIR`.
    exe: Option<PathBuf>,
    /// The console model the title sees: the Series S (default the Series X).
    #[arg(long)]
    series_s: bool,
    /// Output size: 1440 (2560x1440), 4k (3840x2160), 1080 (1920x1080), 720
    /// (1280x720), 1080to1440 (2560x1440, rendered at 1920x1080 while DLSS or
    /// FSR upscales), or a size as the settings file names it (2560x1440).
    /// Not given: the settings file's.
    #[arg(long, value_parser = resolution)]
    res: Option<String>,
    /// DLSS mode: off (the title's own upscaling), dlaa, quality, balanced,
    /// performance, ultraperformance. On a card that is not NVIDIA's the
    /// mode's render size goes to FSR. Not given: the settings file's.
    #[arg(long, value_parser = DLSS_MODES)]
    dlss: Option<String>,
    /// Frame generation: 2 to 4 frames shown for each one rendered. Not
    /// given: the settings file's.
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=4))]
    framegen: Option<u32>,
    /// What generates the frames: auto (the settings file's), dlss, fsr, fsr4
    /// (FSR: AMD's loader takes FSR 4 where the card has it).
    #[arg(long, value_parser = FG_TYPES)]
    fg_type: Option<String>,
    /// NVIDIA Reflex: off, on, boost. Not given: the settings file's.
    #[arg(long, value_parser = REFLEX_MODES)]
    reflex: Option<String>,
    /// Frame-rate cap, 1 to 1000. Not given: the settings file's.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=1000))]
    fps: Option<u32>,
    /// A switch for this start, over the switches file and the options (an
    /// empty value takes it away). Repeatable.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    more: Vec<String>,
    /// Arguments for the title, after `--`.
    #[arg(last = true)]
    title_args: Vec<String>,
}

/// `--res`'s values: [`RESOLUTIONS`], or a size of the settings file's
/// resolution option.
fn resolution(text: &str) -> Result<String, String> {
    let t = text.trim().to_ascii_lowercase();
    let sizes = || {
        darner_game::settings::SETTINGS
            .iter()
            .filter(|s| s.key == "resolution")
            .flat_map(|s| s.choices.iter().map(|c| c.text))
    };
    if RESOLUTIONS.contains(&t.as_str()) || sizes().any(|size| size == t) {
        return Ok(t);
    }
    let all: Vec<&str> = RESOLUTIONS.iter().copied().chain(sizes()).collect();
    Err(format!("one of {}", all.join(", ")))
}

/// The arguments with `play` put first where none or only options follow the
/// program's name (a double click, a shortcut with options), or a title's
/// executable alone (dropped onto the program); not for a look at the help or
/// the version.
pub(crate) fn with_play(mut args: Vec<std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let first = args.get(1).map(|a| a.to_string_lossy().into_owned());
    let to_play = match first.as_deref() {
        None => true,
        Some("-h" | "--help" | "-V" | "--version") => false,
        Some(a) => a.starts_with('-') || (a.to_ascii_lowercase().ends_with(".exe") && Path::new(a).is_file()),
    };
    if to_play && cfg!(windows) {
        args.insert(1.min(args.len()), "play".into());
    }
    args
}

/// `%LOCALAPPDATA%\darner`, where the cache and the saves already are
/// (`darner_core::Config`): the switches file and the fetched files.
fn home() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .context("no %LOCALAPPDATA% to keep the switches file and the fetched files in")?;
    Ok(PathBuf::from(base).join("darner"))
}

/// `darner play`: one run at a time, the start prepared, the title run. An
/// error of a start by double click stays on screen until Enter.
pub(crate) fn start(o: &Play, bare: bool) -> Result<()> {
    // The run's log in `<data>\logs` as well as on the console (`play_log.rs`).
    crate::play_log::start();
    // The preload window before the title (`preload.rs`), in place of the
    // layer's hold at the title's menu.
    crate::preload::ask();
    let done = one_at_a_time().and_then(|()| prepare(o)).and_then(|ready| {
        crate::run::run(
            &ready.exe,
            crate::Unimplemented::Trap,
            false,
            true,
            ready.console,
            None,
            ready.card_budget,
            &o.title_args,
        )
    });
    if let Err(e) = &done
        && bare
    {
        eprintln!("Error: {e:#}");
        hold_window();
    }
    done
}

/// What a start needs once its settings are in the environment.
struct Ready {
    exe: PathBuf,
    console: crate::Console,
    /// `DARNER_CARD_BUDGET_MB` (the F1 menu's VIDEO MEMORY LIMIT), as
    /// `darner run --card-budget` takes it.
    card_budget: Option<u64>,
}

/// Finds the title, offers what is missing, and puts the switches into the
/// environment. Called before any thread of ours is started.
fn prepare(o: &Play) -> Result<Ready> {
    let program = std::env::current_exe().context("this program's own path")?;
    let here = program.parent().map(Path::to_path_buf).unwrap_or_default();
    let exe = match &o.exe {
        Some(exe) => exe.clone(),
        None => find_title(&here)?,
    };
    anyhow::ensure!(exe.is_file(), "no title executable at {}", exe.display());
    let exe = std::fs::canonicalize(&exe).map_or(exe, |canonical| without_verbatim_prefix(&canonical));

    // A restart inherits what the start before it put into the environment.
    let stale: Vec<String> = std::env::var(SET_BY_PLAY)
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(str::to_owned)
        .collect();
    // SAFETY: before any thread of ours is started.
    unsafe {
        for k in &stale {
            std::env::remove_var(k);
        }
        std::env::remove_var(SET_BY_PLAY);
    }

    check_d3d12(&here)?;

    let home = home()?;
    std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let file = home.join(SWITCHES_FILE);
    // The first start of this build line: the old Darner's switches file
    // (its own engine's switches) is deleted; every switch here is new.
    let marker = home.join("settings-cnf");
    if !marker.exists() {
        if file.exists() {
            match std::fs::remove_file(&file) {
                Ok(()) => println!("Old settings deleted: {}", file.display()),
                Err(e) => println!("Old settings not deleted ({e}): {}", file.display()),
            }
        }
        let _ = std::fs::write(&marker, "the old Darner switches file was deleted at this build's first start\n");
    }
    if !file.exists() {
        let _ = std::fs::write(&file, SWITCHES_TEMPLATE);
    }
    let mut s: BTreeMap<String, String> = parse_switches(&std::fs::read_to_string(&file).unwrap_or_default()).into_iter().collect();
    let (options, notes) = option_switches(o, || card().map(|(nvidia, _)| nvidia));
    for note in notes {
        println!("{note}");
    }
    for (k, v) in options {
        s.insert(k.to_owned(), v);
    }
    for more in &o.more {
        let (k, v) = more.split_once('=').with_context(|| format!("--set {more}: not NAME=VALUE"))?;
        s.insert(k.trim().to_owned(), v.trim().to_owned());
    }

    // The files of NVIDIA and AMD: offered where they would be used, and named to the layer.
    let wanted = |s: &BTreeMap<String, String>, k: &str| match s.get(k) {
        Some(v) => Some(v.clone()).filter(|v| !v.is_empty()),
        None => std::env::var(k).ok().filter(|v| !v.trim().is_empty()),
    };
    let asked = |s: &BTreeMap<String, String>, value: &str| {
        ["DARNER_UPSCALER", "DARNER_FRAME_GENERATOR"].iter().any(|k| wanted(s, k).is_some_and(|v| v.trim().eq_ignore_ascii_case(value)))
    };
    let nvidia = card().map(|(nvidia, _)| nvidia);
    if wanted(&s, "DARNER_DLSS_PATH").is_none() {
        if dlss_dir(&here).is_none() && (nvidia == Some(true) || asked(&s, "dlss")) {
            offer_dlss(asked(&s, "dlss"));
        }
        if let Some(dir) = dlss_dir(&here) {
            s.insert("DARNER_DLSS_PATH".to_owned(), dir.to_string_lossy().into_owned());
        }
    }
    if wanted(&s, "DARNER_FSR_PATH").is_none() {
        if fsr_dir(&here).is_none() && (nvidia == Some(false) || asked(&s, "fsr")) {
            offer_fsr();
        }
        if let Some(dir) = fsr_dir(&here) {
            s.insert("DARNER_FSR_PATH".to_owned(), dir.to_string_lossy().into_owned());
        }
    }

    // SAFETY: before any thread of ours is started.
    unsafe {
        for (k, v) in &s {
            if v.is_empty() {
                std::env::remove_var(k);
            } else {
                std::env::set_var(k, v);
            }
        }
        let names: Vec<&str> = s.keys().map(String::as_str).collect();
        std::env::set_var(SET_BY_PLAY, names.join(","));
        // How the settings menu starts this again: with this start's options.
        std::env::set_var(MENU_PLAY, &program);
        std::env::set_var(MENU_EXE, &exe);
        if let Ok(cwd) = std::env::current_dir() {
            std::env::set_var(MENU_CWD, cwd);
        }
        std::env::set_var(MENU_ARGS, restart_args(o));
    }
    if !s.is_empty() {
        let line: Vec<String> = s.iter().map(|(k, v)| format!("{k}={v}")).collect();
        println!("switches       {}", line.join(" "));
    }
    // NVIDIA's shader heap for this program, read (never written) from the driver's profiles once
    // the environment is set. Not under Wine, whose driver keeps no profiles.
    if nvidia == Some(true) && !on_wine() {
        crate::nvprofile::check_at_start(&program);
    }
    // After the switches file and `--set`: their `DARNER_UPDATE_CHECK=0` counts too.
    check_for_update(std::env::var(UPDATE_CHECK).is_ok_and(|v| v.trim() == "0"));
    // `--series-s`, else the switches file's `DARNER_CONSOLE=series-s` (the F1 menu's CONSOLE).
    let console = if o.series_s || series_s_switch() { crate::Console::SeriesS } else { crate::Console::SeriesX };
    let card_budget = std::env::var(CARD_BUDGET).ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|mb| *mb >= 1024);
    if let Some(mb) = card_budget {
        println!("card memory    budget {mb} MB ({CARD_BUDGET}, the settings menu's VIDEO MEMORY LIMIT)");
    }
    Ok(Ready { exe, console, card_budget })
}

/// The console the switches file names (`DARNER_CONSOLE`): `series-s` (or
/// `s`) for the Series S; anything else the Series X.
const CONSOLE: &str = "DARNER_CONSOLE";
/// The card memory budget in MB, as `darner run --card-budget` (1024 or more).
const CARD_BUDGET: &str = "DARNER_CARD_BUDGET_MB";

fn series_s_switch() -> bool {
    std::env::var(CONSOLE).is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "series-s" | "seriess" | "s"))
}

/// What a new switches file says.
const SWITCHES_TEMPLATE: &str = "\
# Switches for every start of `darner play`: one DARNER_NAME=value a line; an empty value takes the
# variable away. The picture settings are in the settings file beside the saves (F1 in the game).
# Options on the command line win over these lines, --set NAME=VALUE over both.
#
# DARNER_UPDATE_CHECK=0 turns off the check for a newer version at the start.
";

/// The `DARNER_NAME=value` lines of the switches file. Quote marks around a
/// value are not part of it (lines copied from a chat came as `X="1"`).
fn parse_switches(text: &str) -> Vec<(String, String)> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with(['#', ';']))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().trim_matches(['"', '\'', '`']).trim().to_owned()))
        .filter(|(k, _)| k.starts_with("DARNER_") && k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'))
        .collect()
}

/// The switches this start's options stand for, in the layer's own names,
/// and the lines to say about them. `nvidia`: whether the card is NVIDIA's,
/// asked only when it matters.
fn option_switches(o: &Play, nvidia: impl Fn() -> Option<bool>) -> (Vec<(&'static str, String)>, Vec<String>) {
    let (mut s, mut notes) = (Vec::new(), Vec::new());
    if let Some(res) = &o.res {
        let (size, scale) = match res.as_str() {
            "1440" => ("2560x1440", None),
            "4k" => ("3840x2160", None),
            "1080" => ("1920x1080", None),
            "720" => ("1280x720", None),
            "1080to1440" => ("2560x1440", Some("0.75")),
            size => (size, None),
        };
        s.push(("DARNER_RESOLUTION", size.to_owned()));
        if let Some(scale) = scale.filter(|_| o.dlss.is_none()) {
            s.push(("DARNER_UPSCALER_SCALE", scale.to_owned()));
        }
    }
    if let Some(mode) = &o.dlss {
        if mode == "off" {
            s.push(("DARNER_UPSCALER", "off".to_owned()));
        } else {
            // The settings file's upscaler modes, each side of the render size as a part of the output's.
            let scale = match mode.as_str() {
                "dlaa" => "1",
                "quality" => "0.6667",
                "balanced" => "0.58",
                "performance" => "0.5",
                _ => "0.3333",
            };
            if nvidia() == Some(false) {
                notes.push(format!("--dlss {mode}: this card is not NVIDIA's; the render size is used with FSR."));
            } else {
                s.push(("DARNER_UPSCALER", "dlss".to_owned()));
            }
            s.push(("DARNER_UPSCALER_SCALE", scale.to_owned()));
        }
    }
    if let Some(x) = o.framegen {
        s.push(("DARNER_FRAME_GENERATION", format!("{x}x")));
    }
    match o.fg_type.as_deref() {
        Some("dlss") => s.push(("DARNER_FRAME_GENERATOR", "dlss".to_owned())),
        Some("fsr" | "fsr4") => s.push(("DARNER_FRAME_GENERATOR", "fsr".to_owned())),
        _ => {}
    }
    if let Some(reflex) = &o.reflex {
        s.push(("DARNER_REFLEX", reflex.clone()));
    }
    if let Some(fps) = o.fps {
        s.push(("DARNER_FRAME_RATE", fps.to_string()));
    }
    (s, notes)
}

/// A PowerShell word holding `text` as it is.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// The arguments the settings menu's restart starts the program again with
/// (`DARNER_MENU_ARGS`, after `& $env:DARNER_MENU_PLAY` in Windows PowerShell):
/// this start's own options, so those given on the command line are kept.
fn restart_args(o: &Play) -> String {
    let mut args = vec!["play".to_owned(), format!("$env:{MENU_EXE}")];
    if o.series_s {
        args.push("--series-s".to_owned());
    }
    for (flag, value) in [("--res", &o.res), ("--dlss", &o.dlss), ("--fg-type", &o.fg_type), ("--reflex", &o.reflex)] {
        if let Some(value) = value {
            args.extend([flag.to_owned(), quoted(value)]);
        }
    }
    if let Some(x) = o.framegen {
        args.extend(["--framegen".to_owned(), x.to_string()]);
    }
    if let Some(fps) = o.fps {
        args.extend(["--fps".to_owned(), fps.to_string()]);
    }
    for more in &o.more {
        args.extend(["--set".to_owned(), quoted(more)]);
    }
    if !o.title_args.is_empty() {
        // Quoted: Windows PowerShell takes a bare `--` as its own.
        args.push(quoted("--"));
        args.extend(o.title_args.iter().map(|a| quoted(a)));
    }
    args.join(" ")
}

/// The title's executable: the one `MicrosoftGame.config` names, beside this
/// program, in the current folder, or in `DARNER_GAME_DIR`.
fn find_title(here: &Path) -> Result<PathBuf> {
    let mut folders = vec![here.to_path_buf()];
    folders.extend(std::env::current_dir().ok());
    folders.extend(darner_core::Config::load().ok().and_then(|c| c.game_dir));
    for folder in &folders {
        let Ok(manifest) = std::fs::read_to_string(folder.join("MicrosoftGame.config")) else { continue };
        if let Some(exe) = executable_name(&manifest).map(|name| folder.join(name)).filter(|exe| exe.is_file()) {
            return Ok(exe);
        }
    }
    anyhow::bail!(
        "no title here: no MicrosoftGame.config naming an executable beside this program ({}), in the current folder or in \
         DARNER_GAME_DIR. Put the program into your own dump's folder, or name the title's executable (`darner play <its .exe>`)",
        here.display()
    )
}

/// The `Name` of the manifest's first `<Executable>` element.
fn executable_name(manifest: &str) -> Option<String> {
    let mut rest = manifest;
    let element = loop {
        let at = rest.find("<Executable")? + "<Executable".len();
        rest = &rest[at..];
        // Not `<Executables>`, the list around them.
        if rest.starts_with(|c: char| c.is_ascii_whitespace()) {
            break &rest[..rest.find('>')?];
        }
    };
    let mut attributes = element;
    loop {
        let at = attributes.find("Name=\"")?;
        let before = attributes[..at].chars().next_back();
        attributes = &attributes[at + "Name=\"".len()..];
        if before.is_some_and(|c| c.is_ascii_whitespace()) {
            let name = &attributes[..attributes.find('"')?];
            return (!name.is_empty()).then(|| name.to_owned());
        }
    }
}

/// `path` without the verbatim prefix `fs::canonicalize` gives it on Windows:
/// `\\?\C:\x` becomes `C:\x`, and `\\?\UNC\server\share\x` becomes
/// `\\server\share\x`.
fn without_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    match text.strip_prefix(r"\\?\UNC\") {
        Some(rest) => PathBuf::from(format!(r"\\{rest}")),
        None => PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(text)),
    }
}

/// One run at a time for this user's folder: a second start while one runs
/// would run a second title on the same saves, settings and caches. The
/// first start holds a named mutex for the folder; another is refused with a
/// line saying so. A restart (the settings menu's, or the title starting
/// itself again) waits for the run before it to end, a minute at most.
fn one_at_a_time() -> Result<()> {
    let restart = std::env::var_os(MENU_PLAY).is_some() || std::env::var_os(RELAUNCHED_FROM).is_some();
    let held = one_at_a_time_in(&home()?, restart)?;
    // Held for the life of the process.
    std::mem::forget(held);
    Ok(())
}

/// The mutex of `home`'s runs, held (or refused, or waited for with `restart`).
fn one_at_a_time_in(home: &Path, restart: bool) -> Result<Option<OwnedMutex>> {
    use std::hash::{Hash, Hasher};
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError, WAIT_ABANDONED, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateMutexW, WaitForSingleObject};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    home.to_string_lossy().to_lowercase().hash(&mut hasher);
    let name: Vec<u16> = format!("Local\\darner-play-{:016x}", hasher.finish()).encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated name.
    let (mutex, existed) = unsafe {
        let m = CreateMutexW(std::ptr::null(), 1, name.as_ptr());
        (m, GetLastError() == ERROR_ALREADY_EXISTS)
    };
    if mutex.is_null() {
        return Ok(None);
    }
    let mutex = OwnedMutex(mutex);
    if !existed {
        return Ok(Some(mutex));
    }
    if !restart {
        anyhow::bail!(
            "the title is already running from this folder ({}). Close it first; a second one would share its saves and caches",
            home.display()
        );
    }
    // SAFETY: our own handle.
    let waited = unsafe { WaitForSingleObject(mutex.0, 60_000) };
    if waited != WAIT_OBJECT_0 && waited != WAIT_ABANDONED {
        println!("The run before this restart has not ended after a minute; starting anyway.");
    }
    Ok(Some(mutex))
}

/// A mutex handle of ours, closed when dropped (which lets it go).
struct OwnedMutex(windows_sys::Win32::Foundation::HANDLE);

impl Drop for OwnedMutex {
    fn drop(&mut self) {
        // SAFETY: our own handle; releasing one not owned fails harmlessly.
        unsafe {
            windows_sys::Win32::System::Threading::ReleaseMutex(self.0);
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

/// Whether the console window is this start's own: no other process is in
/// it (a double click made it), or the settings menu's restart made it.
pub(crate) fn console_is_ours() -> bool {
    use windows_sys::Win32::System::Console::GetConsoleProcessList;
    let mut ids = [0u32; 4];
    // SAFETY: the list has the room it says.
    let count = unsafe { GetConsoleProcessList(ids.as_mut_ptr(), ids.len() as u32) };
    count == 1 || std::env::var_os(MENU_PLAY).is_some()
}

/// After a start that went wrong in a window of its own (a double click):
/// the text stays until Enter.
fn hold_window() {
    if std::io::stdin().is_terminal() {
        print!("Press Enter to close this window.");
        let _ = std::io::stdout().flush();
        let _ = answer();
    }
}

/// Whether the player can be asked a question here: what they type comes
/// from a console, and what is printed goes straight to one. Not asked, each
/// question's own no-console path runs.
fn can_ask() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

/// The line the player types.
fn answer() -> String {
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    line
}

fn said_no(answer: &str) -> bool {
    answer.trim().to_ascii_lowercase().starts_with('n')
}

/// Under Wine and Proton: Direct3D 12 is vkd3d-proton there, which reads no
/// Agility SDK runtime, and there is no Windows PowerShell to fetch one.
fn on_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: both names end in NUL; ntdll is loaded in every process.
    unsafe {
        let module = GetModuleHandleW(ntdll.as_ptr());
        !module.is_null() && GetProcAddress(module, c"wine_get_version".as_ptr().cast()).is_some()
    }
}

/// The adapter the layer makes its device on (the first, which
/// `D3D12CreateDevice` takes when given none): whether it is NVIDIA's, and
/// its name. `None` when it cannot be told. Asked of DXGI, which does not load
/// Direct3D 12: this process is yet to pick its runtime.
fn card() -> Option<(bool, String)> {
    static CARD: OnceLock<Option<(bool, String)>> = OnceLock::new();
    CARD.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
        // SAFETY: plain calls on objects made here.
        let desc = unsafe { CreateDXGIFactory1::<IDXGIFactory1>().ok()?.EnumAdapters1(0).ok()?.GetDesc1().ok()? };
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((desc.VendorId == 0x10DE, String::from_utf16_lossy(&desc.Description[..len])))
    })
    .clone()
}

/// Windows PowerShell running a fetcher (`text`, written to a file of its
/// own) into `to`. Without the caller's `PSModulePath`: started from
/// PowerShell 7, it names 7's modules first, and Windows PowerShell then
/// lacks `Get-FileHash`.
fn run_fetcher(name: &str, text: &str, to: &Path) -> Result<std::process::ExitStatus> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let script = std::env::temp_dir().join(format!("darner-{name}-{}.ps1", std::process::id()));
    std::fs::write(&script, text).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .env_remove("PSModulePath")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-To")
        .arg(to)
        .status()
        .context("starting Windows PowerShell");
    let _ = std::fs::remove_file(&script);
    status
}

/// Where `darner get-dlss` puts NVIDIA's files.
fn nvidia_home() -> Result<PathBuf> {
    Ok(home()?.join("nvidia-sdk"))
}

/// What the layer reads of NVIDIA's files (`DARNER_DLSS_PATH`): DLSS and its
/// frame generation.
const DLSS_FILES: [&str; 2] = ["nvngx_dlss.dll", "nvngx_dlssg.dll"];

fn has_dlss(dir: &Path) -> bool {
    DLSS_FILES.iter().all(|f| dir.join(f).is_file())
}

/// The folder with NVIDIA's files: where `get-dlss` puts them, or beside
/// this program (a folder `nvidia-sdk`, or the files themselves).
fn dlss_dir(here: &Path) -> Option<PathBuf> {
    let bin = |sdk: PathBuf| sdk.join("Streamline").join("bin").join("x64");
    nvidia_home().ok().map(bin).into_iter().chain([bin(here.join("nvidia-sdk")), here.to_path_buf()]).find(|d| has_dlss(d))
}

/// Runs the fetcher: NVIDIA's files from NVIDIA's GitHub into `to`.
fn fetch_dlss(to: &Path) -> Result<()> {
    let status = run_fetcher("get-nvidia-sdks", FETCH, to)?;
    anyhow::ensure!(
        status.success() && has_dlss(&to.join("Streamline").join("bin").join("x64")),
        "NVIDIA's files did not arrive (see above); the title runs without DLSS"
    );
    Ok(())
}

/// `darner get-dlss`.
pub(crate) fn get_dlss() -> Result<()> {
    let to = nvidia_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_dlss(&to)
}

/// Asks once, at a start without NVIDIA's files, whether to fetch them.
/// `picked`: DLSS was asked for (an option, the switches file), which fetches
/// them without asking, also after an earlier "no".
fn offer_dlss(picked: bool) {
    let Ok(to) = nvidia_home() else { return };
    let declined = to.join("declined");
    if picked {
        println!("DLSS is asked for: fetching NVIDIA's DLSS and frame generation files from");
        println!("github.com/NVIDIA-RTX/Streamline (NVIDIA's own, under NVIDIA's licences; about 70 MB, once).");
        let _ = std::fs::remove_file(&declined);
        if let Err(e) = fetch_dlss(&to) {
            println!("{e:#}");
        }
        return;
    }
    if declined.exists() || !can_ask() {
        println!("No NVIDIA DLSS files: running without DLSS (`darner get-dlss` fetches them).");
        return;
    }
    println!("NVIDIA's DLSS and frame generation files are not on this PC yet. They are NVIDIA's own,");
    println!("under NVIDIA's licences, and come from github.com/NVIDIA-RTX/Streamline (about 70 MB, once).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    if said_no(&answer()) {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `darner get-dlss` fetches them\r\n");
        println!("Not downloaded. `darner get-dlss` does it later; the title runs without DLSS.");
    } else if let Err(e) = fetch_dlss(&to) {
        println!("{e:#}");
    }
}

/// Where `darner get-fsr` puts AMD's files.
fn amd_home() -> Result<PathBuf> {
    Ok(home()?.join("amd-fidelityfx"))
}

/// What the layer loads of AMD's files (`DARNER_FSR_PATH`, `darner_gpu::ffx`):
/// the loader and the two effects beside it.
const FSR_FILES: [&str; 3] =
    ["amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_upscaler_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll"];

fn has_fsr(dir: &Path) -> bool {
    FSR_FILES.iter().all(|f| dir.join(f).is_file())
}

/// The folder with AMD's files: where `get-fsr` puts them, or beside this
/// program (a folder `amd-fidelityfx`, or the files themselves).
fn fsr_dir(here: &Path) -> Option<PathBuf> {
    amd_home().ok().into_iter().chain([here.join("amd-fidelityfx"), here.to_path_buf()]).find(|d| has_fsr(d))
}

/// Runs the fetcher: AMD's FidelityFX files from AMD's GitHub into `to`.
fn fetch_fsr(to: &Path) -> Result<()> {
    let status = run_fetcher("get-amd-fsr", FETCH_FSR, to)?;
    anyhow::ensure!(
        status.success() && has_fsr(to),
        "AMD's files did not arrive (see above); the title runs without FSR upscaling and frame generation"
    );
    Ok(())
}

/// `darner get-fsr`.
pub(crate) fn get_fsr() -> Result<()> {
    let to = amd_home()?;
    let _ = std::fs::remove_file(to.join("declined"));
    fetch_fsr(&to)
}

/// Asks once, at a start that would use FSR without AMD's files, whether to
/// fetch them.
fn offer_fsr() {
    let Ok(to) = amd_home() else { return };
    let declined = to.join("declined");
    if declined.exists() || !can_ask() {
        println!("No AMD FSR files: running without FSR upscaling and frame generation (`darner get-fsr` fetches them).");
        return;
    }
    match card() {
        Some((false, name)) if !name.is_empty() => {
            println!("This card ({name}) has no DLSS; AMD's FSR upscaling and frame generation run on it.")
        }
        _ => println!("FSR is asked for."),
    }
    println!("AMD's files for it are not on this PC yet. They are AMD's own, under AMD's licence, and come from");
    println!("github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK (about 85 MB, once).");
    print!("Download them now? [Y/n] ");
    let _ = std::io::stdout().flush();
    if said_no(&answer()) {
        let _ = std::fs::create_dir_all(&to);
        let _ = std::fs::write(&declined, "asked once; `darner get-fsr` fetches them\r\n");
        println!("Not downloaded. `darner get-fsr` does it later; the title runs without FSR.");
    } else if let Err(e) = fetch_fsr(&to) {
        println!("{e:#}");
    }
}

/// `D3D12` beside this program: where Windows looks for the Direct3D 12
/// runtime `agility.rs` asks for.
fn d3d12_dir() -> Result<PathBuf> {
    let program = std::env::current_exe().context("this program's own path")?;
    Ok(program.parent().map(Path::to_path_buf).unwrap_or_default().join("D3D12"))
}

/// Runs the fetcher: Microsoft's D3D12Core.dll from nuget.org into `to`.
fn fetch_d3d12(to: &Path) -> Result<()> {
    let status = run_fetcher("get-d3d12", FETCH_D3D12, to)?;
    anyhow::ensure!(
        status.success() && to.join("D3D12Core.dll").is_file(),
        "Microsoft's Direct3D 12 runtime did not arrive (see above)"
    );
    Ok(())
}

/// `darner get-d3d12`.
pub(crate) fn get_d3d12() -> Result<()> {
    fetch_d3d12(&d3d12_dir()?)
}

/// Makes sure Microsoft's Direct3D 12 runtime the program asks Windows for
/// (`agility.rs`: version 620 from `D3D12\`) is there before Direct3D 12 is
/// first loaded: fetched after asking (without a console to ask in, fetched).
/// Not fetched, the start goes on and the host's log says what came of it.
fn check_d3d12(here: &Path) -> Result<()> {
    let to = here.join("D3D12");
    if on_wine() || to.join("D3D12Core.dll").is_file() {
        return Ok(());
    }
    println!("Microsoft's Direct3D 12 runtime (the D3D12 Agility SDK) is not beside this program yet: the program");
    println!("asks Windows for it (D3D12 beside darner.exe), and without it no Direct3D 12 device is made.");
    println!("It is Microsoft's own, under Microsoft's licence, from nuget.org (about 22 MB, once),");
    println!("and goes into {}.", to.display());
    let yes = if can_ask() {
        print!("Download it now? [Y/n] ");
        let _ = std::io::stdout().flush();
        !said_no(&answer())
    } else {
        true
    };
    if !yes {
        println!("Not downloaded: `darner get-d3d12` does it later. Starting without it.");
        return Ok(());
    }
    match fetch_d3d12(&to) {
        Ok(()) => println!("Microsoft's Direct3D 12 runtime is in place. Starting the title."),
        Err(e) => println!("{e:#}. Starting without it."),
    }
    Ok(())
}

/// This build's name (`build.rs`: `DARNER_BUILD_NAME`, else the release tag it
/// was built at with the commits since, `v2026.12.05.01-3`).
pub(crate) const BUILD: &str = env!("DARNER_BUILD");
/// Where new builds are posted: the exe is not attached to releases (the
/// repository host's download quota), only announced there.
const DOWNLOAD_AT: &str = "https://fluxer.gg/tvbi7U5D";
/// The newest release's tag, from the repository host's public API (no file is downloaded).
const LATEST_RELEASE_API: &str = "https://git.gtahub.st/api/v1/repos/TrustNo1/Darner/releases/latest";

/// The release tag a build name stands on, and whether it is a test build:
/// `v2026.12.02.01-3` (three commits after the tag) is `v2026.12.02.01`;
/// `v2026.12.05.01-test` (also `-test-3`) is a test build of
/// `v2026.12.05.01`, the release it leads up to. A name that is no release
/// tag (a commit) has none, and is never told to update.
fn release_of(build: &str) -> Option<(&str, bool)> {
    let mut parts = build.split('-');
    let tag = parts.next()?;
    let mut test = false;
    for part in parts {
        match part {
            p if p.eq_ignore_ascii_case("test") && !test => test = true,
            p if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => {}
            _ => return None,
        }
    }
    let digits = tag.strip_prefix('v')?;
    let fields: Vec<&str> = digits.split('.').collect();
    (fields.len() == 4 && fields.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))).then_some((tag, test))
}

/// Whether `latest` (a release tag) is newer than the release `build` stands on.
/// Tags are `vYYYY.MM.DD.NN` with fixed widths, so they compare as text. A
/// test build is older than the release of its own tag and newer than every
/// release before it: v2026.12.05.01-test is told of v2026.12.05.01 and
/// later, never of v2026.12.04.01. Only a real release counts as `latest`.
fn newer_release<'a>(build: &str, latest: &'a str) -> Option<&'a str> {
    let (ours, test) = release_of(build)?;
    let (theirs, theirs_test) = release_of(latest)?;
    if theirs_test || theirs != latest || theirs.len() != ours.len() {
        return None;
    }
    (theirs > ours || (test && theirs == ours)).then_some(theirs)
}

/// The `tag_name` of the API's release JSON.
fn tag_name(json: &str) -> Option<&str> {
    let at = json.find("\"tag_name\"")? + "\"tag_name\"".len();
    let rest = json[at..].trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    Some(&rest[..rest.find('"')?])
}

/// Looks up the newest release in the background while the title starts,
/// and when it is newer than this build says so in the console and at the top
/// of the picture (`darner_hle::start_notice`). One small request for the
/// release's name, with Windows' own curl.exe and a 5 s limit; nothing is
/// downloaded or sent but the request. `DARNER_UPDATE_CHECK=0` turns it off.
fn check_for_update(off: bool) {
    if off || release_of(BUILD).is_none() {
        return;
    }
    std::thread::spawn(|| {
        use std::os::windows::process::CommandExt;
        let mut curl = std::process::Command::new("curl.exe");
        curl.args(["-s", "-f", "--max-time", "5", "-H", "Accept: application/json", LATEST_RELEASE_API]);
        curl.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        let Ok(out) = curl.stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null()).output() else { return };
        let json = String::from_utf8_lossy(&out.stdout);
        let Some(newer) = tag_name(&json).and_then(|latest| newer_release(BUILD, latest)) else { return };
        println!("A newer version is out: {newer} (this is {}). Get it from {DOWNLOAD_AT}", darner_hle::build::label());
        let line = format!("NEW VERSION {newer} IS OUT: {}", DOWNLOAD_AT.trim_start_matches("https://").to_ascii_uppercase());
        darner_hle::start_notice::add(&[&line]);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_names() {
        assert_eq!(release_of("v2026.12.02.01"), Some(("v2026.12.02.01", false)));
        assert_eq!(release_of("v2026.12.02.01-3"), Some(("v2026.12.02.01", false)));
        assert_eq!(release_of("v2026.12.05.01-test"), Some(("v2026.12.05.01", true)));
        assert_eq!(release_of("1a2b3c4d"), None);
        assert_eq!(newer_release("v2026.12.02.01-3", "v2026.12.03.01"), Some("v2026.12.03.01"));
        assert_eq!(newer_release("v2026.12.03.01", "v2026.12.03.01"), None);
        // The test build: not told of the release before it, told of its own and later.
        assert_eq!(newer_release("v2026.12.05.01-test", "v2026.12.04.01"), None);
        assert_eq!(newer_release("v2026.12.05.01-test", "v2026.12.05.01"), Some("v2026.12.05.01"));
        assert_eq!(newer_release("v2026.12.05.01-test", "v2026.12.05.02"), Some("v2026.12.05.02"));
        assert_eq!(newer_release("v2026.12.04.01", "v2026.12.05.01-test"), None);
        assert_eq!(tag_name(r#"{"id":1,"tag_name": "v2026.12.03.01","x":2}"#), Some("v2026.12.03.01"));
    }

    #[test]
    fn manifest_executable() {
        let m = r#"<Game><ExecutableList><Executables>
            <Executable Name="title.exe" Id="Game" /></Executables></ExecutableList></Game>"#;
        assert_eq!(executable_name(m).as_deref(), Some("title.exe"));
        let m = "<Executable\n\tId=\"Game\" OverrideDisplayName=\"x\"\n\tName=\"a b.exe\"/>";
        assert_eq!(executable_name(m).as_deref(), Some("a b.exe"));
    }

    #[test]
    fn switches_file() {
        let s = parse_switches("# DARNER_X=1\nDARNER_A=\"1\"\n  DARNER_B =  \ndarner_c=1\nOTHER=2\n");
        assert_eq!(s, vec![("DARNER_A".to_owned(), "1".to_owned()), ("DARNER_B".to_owned(), String::new())]);
    }

    fn play(args: &[&str]) -> Play {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            play: Play,
        }
        P::parse_from(std::iter::once("play").chain(args.iter().copied())).play
    }

    #[test]
    fn options_to_switches() {
        let (s, _) = option_switches(&play(&["--res", "1080to1440", "--framegen", "3", "--fg-type", "fsr4", "--fps", "90"]), || None);
        assert_eq!(
            s,
            vec![
                ("DARNER_RESOLUTION", "2560x1440".to_owned()),
                ("DARNER_UPSCALER_SCALE", "0.75".to_owned()),
                ("DARNER_FRAME_GENERATION", "3x".to_owned()),
                ("DARNER_FRAME_GENERATOR", "fsr".to_owned()),
                ("DARNER_FRAME_RATE", "90".to_owned()),
            ]
        );
        let (s, notes) = option_switches(&play(&["--dlss", "dlaa"]), || Some(false));
        assert_eq!(s, vec![("DARNER_UPSCALER_SCALE", "1".to_owned())]);
        assert_eq!(notes.len(), 1);
        let (s, _) = option_switches(&play(&["--dlss", "off", "--reflex", "boost"]), || Some(true));
        assert_eq!(s, vec![("DARNER_UPSCALER", "off".to_owned()), ("DARNER_REFLEX", "boost".to_owned())]);
    }

    #[test]
    fn restart_keeps_options() {
        let o = play(&["x.exe", "--series-s", "--dlss", "quality", "--set", "DARNER_A=it's", "--", "-arg"]);
        assert_eq!(
            restart_args(&o),
            "play $env:DARNER_MENU_EXE --series-s --dlss 'quality' --set 'DARNER_A=it''s' '--' '-arg'"
        );
    }
}
