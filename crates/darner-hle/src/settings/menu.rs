//! The F1 menu over the game: Darner's F1 menu on the layer's settings.
//! F1 shows and hides it; the pages are tabs under its title (Q and E, Tab,
//! Page Up and Page Down, a pad's shoulders, or Left and Right with the tabs
//! picked turn them); Up and Down pick a row, Left and Right change its value
//! (written to the settings file at once), Enter runs the button picked; Esc
//! or B closes. An arrow held repeats. The buttons that restart or close the
//! game, clear the shader cache, reset everything or import a save ask for a
//! second Enter first. With `DARNER_MENU_PAD=1` a pad's two stick buttons
//! pressed together also show and hide it (`crate::modules::gameinput`).
//! While it is open, and until everything is let go after it closes, the
//! title is given no pad or keyboard input, and the mouse is let go
//! (`crate::modules::gameinput::mnk::menu_takes`).
//!
//! The mouse works it too, as Darner's (with a pad or with mouse and
//! keyboard; the pointer shows while it is open, [`window_message`]): the
//! row, button or tab under it is picked (a tab, Q or E lit), and a left
//! click changes or runs a target only when released over the same target
//! where it began (a setting's left arrow steps it back, anywhere else on
//! the row steps it on; a button that asks for a second Enter asks for a
//! second click). A right click goes back from the list of saves, else
//! closes. The wheel scrolls the list as a desktop list scrolls (by the
//! system's lines a notch; the list stays put under the mouse otherwise).
//! The title sees none of the clicks or the wheel while it is open.
//!
//! What each row changes:
//! - the settings file's options (`darner_game::settings`, `super`): the
//!   layer's rendering does the work, at once or at the next start as each
//!   option says;
//! - the player's own options (`super::player`);
//! - the switches `darner play` reads at every start from
//!   `%LOCALAPPDATA%\darner\darner-settings.txt` (full screen, HDR, the
//!   output's shape, the console, force MFG on RTX 40, the video memory
//!   limit, the precompile workers): at the next start; the stats panel's
//!   and the advisor's are given at once too (`darner_gpu::overlay::stats`);
//! - the data and shader cache folders (`super::folders`, the file of
//!   `darner folders`): moved at the next start;
//! - KEY BINDINGS opens `bindings.ini` in Notepad.
//!
//! Drawn by `darner_gpu::overlay::f1`. Ported from Darner's
//! darner-gpu/src/host/menu.rs (its pages, rows, buttons, keys, the pad's
//! shortcut from darner-hle's menu_pad.rs); Darner's rendering and lighting
//! switches, presets, auto-detect, shader preload, adapter, sharpener, FPS
//! line, see-through and language rows are not ported, the layer has none
//! of them. The row names, values, descriptions and buttons are Darner's
//! English texts (its locales/en.json) where Darner had the row; the
//! layer's own rows say theirs in the same style.

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use darner_game::settings::{Page, SETTINGS, When};
use darner_gpu::overlay::f1::{self, Rgb, Row, View, theme};

use super::{Pick, QUEUED, State, player, save, state};

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// Not an action: a pad gave some of what is held (the hints then name the
/// pad's buttons).
pub const PAD: u32 = 0x200;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often (Darner's).
const REPEAT_AFTER: Duration = Duration::from_millis(300);
const REPEAT_EVERY: Duration = Duration::from_millis(60);

/// The box's title, and the foot's link to where this comes from.
const TITLE: &str = "DARNER SETTINGS";
const LINK: &str = "GIT.GTAHUB.ST/TRUSTNO1/DARNER";

/// The pages, in the tabs' order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    Picture,
    Effects,
    Memory,
    FrameGen,
    Display,
    Stats,
    Controls,
    Tools,
    Advanced,
}

const TABS: [(Tab, &str); 9] = [
    (Tab::Picture, "PICTURE"),
    (Tab::Effects, "EFFECTS"),
    (Tab::Memory, "MEMORY"),
    (Tab::FrameGen, "FRAME GEN"),
    (Tab::Display, "DISPLAY"),
    (Tab::Stats, "STATS"),
    (Tab::Controls, "CONTROLS"),
    (Tab::Tools, "TOOLS"),
    (Tab::Advanced, "ADVANCED"),
];

/// A switch of the switches file `darner play` reads at every start: its
/// variable, and its values with their names (`""`: not set).
struct Switch {
    var: &'static str,
    values: &'static [(&'static str, &'static str)],
    /// Given at once too, with the variable and the new value (`""`: not
    /// set); the row then shows what this run has ([`Switch::now`]).
    live: Option<fn(&'static str, &str)>,
    /// What this run has, in the values' terms, where the variable's value
    /// at the start does not say it (the console the title runs as, the
    /// panel as F3 left it).
    now: Option<fn() -> String>,
}

const FULLSCREEN: Switch = Switch {
    var: "DARNER_FULLSCREEN",
    values: &[("", "OFF"), ("1", "ON"), ("stretch", "ON, STRETCHED")],
    live: None,
    now: None,
};
const HDR: Switch = Switch { var: "DARNER_HDR", values: &[("", "OFF"), ("1", "ON")], live: None, now: None };
const ASPECT: Switch = Switch {
    var: "DARNER_ASPECT",
    values: &[
        ("", "AS THE RESOLUTION"),
        ("16:9", "16:9"),
        ("16:10", "16:10 (2304X1440)"),
        ("21:9", "21:9 (3440X1440)"),
        ("32:9", "32:9 (5120X1440)"),
        ("4:3", "4:3 (1920X1440)"),
        ("auto", "AUTO (THE MONITOR'S)"),
    ],
    live: None,
    now: None,
};
/// The console the title runs as (`apps/darner` play.rs; `--series-s` wins).
const CONSOLE: Switch = Switch {
    var: "DARNER_CONSOLE",
    values: &[("", "SERIES X"), ("series-s", "SERIES S (FASTER)")],
    live: None,
    now: Some(console_now),
};
/// MFG Unlocker on a GeForce RTX 40 too (`darner_gpu::mfg`).
const FORCE_MFG: Switch =
    Switch { var: "DARNER_FORCE_MFG_RTX40", values: &[("", "OFF"), ("1", "ON")], live: None, now: None };
/// The card memory budget (`darner run --card-budget`, `darner_gpu::cardmem`).
const VRAM: Switch = Switch {
    var: "DARNER_CARD_BUDGET_MB",
    values: &[("", "AUTO"), ("4096", "4 GB"), ("6144", "6 GB"), ("8192", "8 GB"), ("10240", "10 GB"), ("12288", "12 GB")],
    live: None,
    now: None,
};
/// The pipeline workers the preload and the title's creations use
/// (`darner_gpu::pipeline`'s make.rs).
const WORKERS: Switch = Switch {
    var: "DARNER_PIPELINE_WORKERS",
    values: &[("", "AUTO"), ("2", "2"), ("4", "4"), ("6", "6"), ("8", "8"), ("12", "12"), ("16", "16")],
    live: None,
    now: None,
};
/// What limits the frame rate (F2) and the stats panel (F3).
const ADVISOR: Switch =
    Switch { var: "DARNER_ADVISOR", values: &[("", "OFF"), ("1", "ON")], live: Some(advisor_live), now: Some(advisor_now) };
const PANEL: Switch =
    Switch { var: "DARNER_PANEL", values: &[("", "OFF"), ("1", "ON")], live: Some(panel_live), now: Some(panel_now) };
/// A part of the stats panel, shown unless its switch is 0 (cost: hidden
/// unless it is 1).
const SHOWN: &[(&str, &str)] = &[("", "SHOWN"), ("0", "HIDDEN")];
const fn part(var: &'static str) -> Switch {
    Switch { var, values: SHOWN, live: Some(part_live), now: None }
}
const PANEL_FPS: Switch = part("DARNER_PANEL_FPS");
const PANEL_GAME: Switch = part("DARNER_PANEL_GAME");
const PANEL_PICTURE: Switch = part("DARNER_PANEL_PICTURE");
const PANEL_GPU: Switch = part("DARNER_PANEL_GPU");
const PANEL_MEMORY: Switch = part("DARNER_PANEL_MEMORY");
const PANEL_CPU: Switch = part("DARNER_PANEL_CPU");
const PANEL_SPECS: Switch = part("DARNER_PANEL_SPECS");
const PANEL_GRAPHS: Switch = part("DARNER_PANEL_GRAPHS");
const PANEL_COST: Switch =
    Switch { var: "DARNER_PANEL_COST", values: &[("", "HIDDEN"), ("1", "SHOWN")], live: Some(part_live), now: None };
/// Ray tracing (`darner_gpu`'s rt.rs, `DARNER_RT`): OFF, every ray misses and nothing is
/// built; HARDWARE (not set), the card's ray tracing. Ported from Darner's
/// darner-gpu/src/host/menu.rs RT item (its SOFTWARE value has no builder here).
const RAYS: Switch =
    Switch { var: "DARNER_RT", values: &[("off", "OFF"), ("", "HARDWARE")], live: None, now: Some(rays_now) };

const SWITCHES: [&Switch; 19] = [
    &FULLSCREEN,
    &HDR,
    &ASPECT,
    &CONSOLE,
    &FORCE_MFG,
    &VRAM,
    &WORKERS,
    &ADVISOR,
    &PANEL,
    &PANEL_FPS,
    &PANEL_GAME,
    &PANEL_PICTURE,
    &PANEL_GPU,
    &PANEL_MEMORY,
    &PANEL_CPU,
    &PANEL_SPECS,
    &PANEL_GRAPHS,
    &PANEL_COST,
    &RAYS,
];
/// [`SWITCHES`]' places, for the rows.
const SW_FULLSCREEN: usize = 0;
const SW_HDR: usize = 1;
const SW_ASPECT: usize = 2;
const SW_CONSOLE: usize = 3;
const SW_FORCE_MFG: usize = 4;
const SW_VRAM: usize = 5;
const SW_WORKERS: usize = 6;
const SW_ADVISOR: usize = 7;
const SW_PANEL: usize = 8;
/// The panel's parts, from here on in [`SWITCHES`].
const SW_PARTS: usize = 9;
/// After the panel's nine parts.
const SW_RAYS: usize = 18;

fn console_now() -> String {
    if crate::console::current() == crate::console::Console::SeriesS { "series-s" } else { "" }.to_owned()
}

fn rays_now() -> String {
    if darner_gpu::rays_off() { "off" } else { "" }.to_owned()
}

fn advisor_live(_: &'static str, value: &str) {
    darner_gpu::overlay::stats::set_advisor(value == "1");
}

fn advisor_now() -> String {
    if darner_gpu::overlay::stats::advisor_on() { "1" } else { "" }.to_owned()
}

fn panel_live(_: &'static str, value: &str) {
    darner_gpu::overlay::stats::set_shown(value == "1");
}

fn panel_now() -> String {
    if darner_gpu::overlay::stats::is_shown() { "1" } else { "" }.to_owned()
}

fn part_live(var: &'static str, value: &str) {
    let on = match value {
        "0" => false,
        "1" => true,
        _ => var != "DARNER_PANEL_COST",
    };
    darner_gpu::overlay::stats::set_part(var, on);
}

/// What a row changes.
#[derive(Clone, Copy)]
enum What {
    /// One of the settings file's options, by its key.
    Opt(&'static str),
    /// One of the player's own options (`super::player::VALUES`).
    Player(usize),
    /// One of [`SWITCHES`], by its place.
    Switch(usize),
    /// The data folder (false) or the shader cache folder (true) of
    /// `super::folders`.
    Folder(bool),
    /// Opens `bindings.ini` in Notepad.
    Bindings,
}

/// A row of a page: what it changes, its name and what it does (in
/// capitals, as Darner's), and whether its switch shows the opposite of the
/// option (on: the effect is there; the option takes it away).
struct Item {
    what: What,
    tab: Tab,
    label: String,
    about: String,
    invert: bool,
}

/// Darner's rows, on the layer's options. Every option of the settings file
/// not named here is on ADVANCED.
#[rustfmt::skip]
const ROWS: &[(Tab, What, &str, &str, bool)] = &[
    (Tab::Picture, What::Opt("resolution"), "RESOLUTION",
     "THE SIZE THE GAME DRAWS AT (SERIES X SIZES, SERIES S HAS ITS OWN). SMALLER IS FASTER.", false),
    (Tab::Picture, What::Switch(SW_CONSOLE), "CONSOLE",
     "WHICH CONSOLE THE GAME RUNS AS. SERIES X: MORE DETAIL AT A BIGGER SIZE. SERIES S: LESS DETAIL, SMALLER, FASTER ON SMALLER CARDS.", false),
    (Tab::Picture, What::Switch(SW_ASPECT), "ASPECT RATIO",
     "THE SHAPE OF THE PICTURE (SERIES X AT 1440 LINES; NOT AT 3840X2160). PICK YOUR MONITOR'S SHAPE TO FILL IT; ANOTHER SHAPE IS SHOWN WITH BLACK BARS. 16:9 IS 2560X1440.", false),
    (Tab::Picture, What::Opt("upscaler"), "UPSCALER",
     "WHAT UPSCALES THE PICTURE: NVIDIA DLSS (RTX), OR AMD FSR (FSR 4 ON THE CARDS THAT HAVE IT). THE GAME DRAWS A SMALLER PICTURE THAT IS UPSCALED. OFF: THE GAME'S OWN.", false),
    (Tab::Picture, What::Opt("upscaler_mode"), "DLSS/FSR4",
     "DLSS (RTX) OR FSR 4 (AMD): THE GAME DRAWS A SMALLER PICTURE THAT IS UPSCALED. QUALITY LOOKS BEST, PERFORMANCE: FASTER.", false),
    (Tab::Picture, What::Opt("dlss_preset"), "DLSS MODEL",
     "THE DLSS MODEL THAT UPSCALES. AUTO: WHAT NVIDIA ADVISES FOR THE DLSS MODE. OR PICK ONE YOURSELF.", false),
    (Tab::Picture, What::Opt("upscaler_sharpening"), "SHARPEN AMOUNT",
     "SHARPENS THE UPSCALED PICTURE: FSR'S OWN UNDER FSR, NIS UNDER DLSS. HIGHER IS SHARPER. ONLY WITH DLSS OR FSR ON.", false),
    (Tab::Picture, What::Switch(SW_RAYS), "RAY TRACING",
     "THE GAME'S RAY TRACED LIGHT, SHADOWS AND REFLECTIONS. HARDWARE: ON THE CARD'S RAY TRACING CORES (DXR 1.1). OFF: NO RAY IS TRACED: FASTER, FLATTER LIGHT. APPLIES AT NEXT START.", false),
    (Tab::Picture, What::Opt("reflex"), "NVIDIA REFLEX",
     "CUTS INPUT LAG BY PACING CPU SUBMISSION TO THE GPU AND BYPASSING EXTRA FRAME QUEUEING. HELPS GPU-BOUND PLAY, RAY TRACING AND FRAME GEN. BOOST KEEPS GPU CLOCKS UP.", false),
    (Tab::Picture, What::Opt("frame_rate"), "FRAME RATE CAP",
     "THE MOST FRAMES A SECOND SHOWN. 30 IS WHAT THE GAME RUNS AT ON THE CONSOLE. A CAP KEEPS FRAMES EVEN AND THE CARD COOLER. NONE: AS MANY AS THE PC MAKES.", false),
    (Tab::Memory, What::Opt("texture_detail"), "TEXTURE QUALITY",
     "LESS VIDEO MEMORY, BLURRIER UP CLOSE: STREAMED TEXTURES ONE OR TWO LEVELS COARSER. FOR A CARD WHOSE MEMORY FILLS (THE VRAM ROW OF F3).", false),
    (Tab::Memory, What::Switch(SW_VRAM), "VIDEO MEMORY LIMIT",
     "THE MOST VIDEO MEMORY THE GAME AIMS TO USE. LOWER LEAVES ROOM FOR OTHER APPS, BUT TEXTURES MAY LOAD LATER. AUTO: WHAT WINDOWS SAYS THE CARD HAS.", false),
    (Tab::Effects, What::Opt("no_aim_vignette"), "AIM AND SPEED VIGNETTE",
     "OFF: NONE WHEN AIMING OR MOVING FAST; EXPOSURE STAYS TOO.", true),
    (Tab::Effects, What::Opt("no_lens_flare"), "LENS FLARE",
     "OFF: NO LENS FLARE.", true),
    (Tab::Effects, What::Opt("motion_blur"), "MOTION BLUR",
     "THE GAME'S MOTION BLUR.", false),
    (Tab::Effects, What::Opt("motion_blur_scale"), "MOTION BLUR STRENGTH",
     "HOW STRONG THE MOTION BLUR IS, A FACTOR ON ITS LENGTH (THE GAME'S IS 1).", false),
    (Tab::Effects, What::Opt("motion_blur_limit"), "MOTION BLUR LIMIT",
     "THE LONGEST BLUR (THE GAME'S IS 16).", false),
    (Tab::Effects, What::Opt("taa"), "TEMPORAL ANTI-ALIASING",
     "THE GAME'S TAA: 0 TURNS IT OFF, 1 IS THE GAME'S OWN.", false),
    (Tab::Effects, What::Opt("gamma"), "GAMMA",
     "THE PICTURE'S GAMMA: 15 IS THE GAME'S OWN, LOWER IS DARKER.", false),
    (Tab::Effects, What::Opt("shadow_lift"), "GRAY SHADOW LIFT",
     "LIFTS THE DARKEST PIXELS BEFORE THE HUD IS DRAWN (0.12 SUBTLE, UP TO 0.8). CHANGES LIVE.", false),
    (Tab::FrameGen, What::Opt("frame_generation"), "FRAME GENERATION",
     "ADDS FRAMES MADE BETWEEN THE GAME FRAMES: SMOOTHER MOTION, A LITTLE MORE DELAY ON YOUR INPUT. 2X SHOWS TWICE THE FRAMES. 3X AND MORE NEED AN RTX 50 CARD (OR A MOD).", false),
    (Tab::FrameGen, What::Opt("frame_generator"), "FRAME GEN TYPE",
     "WHICH FRAME GENERATION: NVIDIA DLSS (RTX 40 AND LATER) OR AMD FSR. EITHER WORKS WITH EITHER UPSCALER.", false),
    (Tab::FrameGen, What::Opt("movie_frame_generation"), "FRAME GEN PAUSED IN MOVIES",
     "ON: NO FRAMES ARE MADE WHILE A MOVIE PLAYS FULL SCREEN (THEY MAKE ITS BORDERS AND CUTS FLICKER). A VIDEO ON A SCREEN IN THE WORLD DOES NOT PAUSE IT.", false),
    (Tab::FrameGen, What::Opt("mfg_unlocker"), "MFG UNLOCKER (MOD, RTX 20/30)",
     "A MOD, NOT OURS: DLSS FRAME GEN ON RTX 20 AND 30 CARDS, LOADED AT THE START WITH FRAME GEN ON. NVIDIA DOES NOT SUPPORT IT. IF THE GAME FAILS, TURN IT OFF.", false),
    (Tab::FrameGen, What::Switch(SW_FORCE_MFG), "FORCE 3X ON RTX 40 (MOD)",
     "RTX 40: 3X DLSS FRAME GEN THROUGH MFG UNLOCKER (A MOD). NO FLIP METERING ON RTX 40: PACING IS LESS EVEN THAN 2X. IF THE CARD GIVES FEWER, 2X STAYS. APPLIES AT NEXT START.", false),
    (Tab::Display, What::Switch(SW_FULLSCREEN), "FULLSCREEN (NO BORDER)",
     "ON: THE GAME FILLS THE SCREEN IN A WINDOW WITH NO BORDER, BLACK BARS WHERE THE SCREEN IS ANOTHER SHAPE; STRETCHED: NO BARS. OFF: A WINDOW (ALT+ENTER STILL FILLS THE SCREEN).", false),
    (Tab::Display, What::Switch(SW_HDR), "HDR (TURN ON WINDOWS HDR)",
     "ON: THE GAME RENDERS HDR FOR YOUR SCREEN'S BRIGHTNESS. TURN ON HDR IN WINDOWS FIRST. OFF: SDR, AS BEFORE.", false),
    (Tab::Display, What::Opt("skip_intro_movies"), "SKIP INTRO VIDEOS",
     "SKIPS THE LOGOS AND INTRO VIDEOS AT THE START. VIDEOS DURING PLAY STILL PLAY.", false),
    (Tab::Display, What::Switch(SW_ADVISOR), "WHAT LIMITS FPS (F2)",
     "A LINE AT THE TOP SAYS WHAT HOLDS THE FRAME RATE BACK (THE CARD, THE CPU, SHADERS STILL BEING MADE) AND WHAT MAY HELP. F2 TURNS IT ON OR OFF WHILE YOU PLAY.", false),
    (Tab::Stats, What::Switch(SW_PANEL), "STATS PANEL (F3)",
     "A PANEL OF NUMBERS: FRAME TIMES, CARD AND MEMORY USE, WHAT WAS SKIPPED OR IS WAITED FOR. F3 TURNS IT ON OR OFF WHILE YOU PLAY.", false),
    (Tab::Stats, What::Switch(SW_PARTS), "FPS AND FRAME TIME",
     "FRAMES A SECOND, HOW LONG A FRAME TAKES, AND THE LONGEST FRAME LATELY (A STUTTER SHOWS UP THERE).", false),
    (Tab::Stats, What::Switch(SW_PARTS + 1), "CONSOLE AND BUILD",
     "WHICH CONSOLE THE GAME THINKS IT RUNS ON (SERIES X OR S) AND WHICH BUILD OF DARNER THIS IS.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 2), "RESOLUTION, DLSS, RAYS",
     "THE SIZE THE GAME DRAWS AT AND THE SIZE SHOWN, DLSS AND ITS MODEL, FRAME GENERATION, AND WHICH RAY TRACING RUNS.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 3), "GPU TIME AND DRAWS",
     "HOW LONG THE GPU WORKS ON A FRAME AND HOW LONG THE GAME WAITS FOR IT. DRAWS A FRAME, AND DRAWS SKIPPED. A BUSY GPU MEANS THE GPU LIMITS YOUR FPS.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 4), "GAME RAM AND VRAM",
     "THE RAM THE GAME USES, AND THE VIDEO MEMORY IT USES OUT OF WHAT WINDOWS GIVES IT, PLUS SHARED MEMORY.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 5), "CPU USE AND FREE RAM",
     "HOW BUSY THE CPU IS: THE GAME AND THE WHOLE PC. FREE RAM ON THE PC AND HOW MUCH MORE CAN BE COMMITTED.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 6), "PC SPECS (CPU, RAM, GPU)",
     "THE CPU AND ITS CLOCK NOW, THE RAM AND ITS SPEED, THE GPU AND ITS VIDEO MEMORY.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 7), "GRAPHS",
     "THE LAST TWO MINUTES AS GRAPHS: FPS, THE GAME CPU USE, ITS RAM AND ITS VIDEO MEMORY. BARS: SUBMIT THREAD TIME (LINE AT 30 FPS) AND WHAT FILLS VRAM. POINT AT A PART.", false),
    (Tab::Stats, What::Switch(SW_PARTS + 8), "WHAT THE PANEL COSTS",
     "HOW MANY MICROSECONDS THE PANEL ITSELF TAKES A FRAME. FOR TESTING. OFF BY DEFAULT.", false),
    // MOUSE AND KEYBOARD (crate::modules::gameinput::mnk; keys in bindings.ini).
    (Tab::Controls, What::Opt("controls"), "MOUSE AND KEYBOARD",
     "MOUSE AND KEYBOARD: THE KEYS OF BINDINGS.INI (BESIDE THE SETTINGS FILE) PRESS THE PAD, THE MOUSE AIMS 1:1 AND IS HELD IN THE WINDOW. GAMEPAD: CONTROLLERS, AND THE KEYBOARD'S OWN STAND-IN PAD.", false),
    (Tab::Controls, What::Opt("button_prompts"), "BUTTON PROMPTS",
     "THE PICTURES OF THE GAME'S BUTTON PROMPTS: XBOX BUTTONS, A PLAYSTATION PAD'S SYMBOLS, OR THE KEYS BINDINGS.INI BINDS.", false),
    (Tab::Controls, What::Opt("vehicle_auto_centre"), "VEHICLE AUTO-CENTER",
     "ON: THE GAME SWINGS THE CAMERA BACK BEHIND A VEHICLE YOU DRIVE. OFF: THE CAMERA STAYS WHERE YOU TURNED IT.", false),
    (Tab::Controls, What::Opt("mouse_sensitivity"), "MOUSE SENSITIVITY",
     "HOW FAR THE CAMERA TURNS FOR THE MOUSE'S MOVE, AS A MULTIPLE OF THE 1:1 AIM.", false),
    (Tab::Controls, What::Opt("mouse_invert_y"), "INVERT MOUSE UP/DOWN",
     "ON: MOUSE FORWARD LOOKS DOWN.", false),
    (Tab::Controls, What::Player(player::IME), "ENGLISH KEYBOARD",
     "ON: AN ENGLISH KEYBOARD LAYOUT IS USED IN THE GAME WINDOW, SO ANOTHER LANGUAGE INPUT DOES NOT TAKE THE KEYS.", false),
    (Tab::Controls, What::Player(player::KEY_SPEED), "MAP KEY SPEED",
     "HOW FAR THE KEYS PUSH THE STICK IN THE MAP AND MENUS, SO WASD MOVES THE SELECTION SLOWER. 1 IS FULL SPEED, AS THE GAME HAS IT. DEFAULT 0.5. ON FOOT KEYS ARE NOT CHANGED.", false),
    (Tab::Controls, What::Player(player::MOUSE_CAPTURE), "MOUSE CAPTURE",
     "ON: WHILE YOU PLAY WITH A CONTROLLER THE MOUSE STAYS IN THE GAME WINDOW AND ITS POINTER IS HIDDEN. OFF: THE POINTER STAYS FREE. MOUSE AND KEYBOARD ALWAYS HOLDS IT.", false),
    (Tab::Controls, What::Bindings, "KEY BINDINGS",
     "ENTER OPENS BINDINGS.INI IN NOTEPAD: THE KEYS AND MOUSE BUTTONS OF EACH ACTION FOR MOUSE AND KEYBOARD. SAVE IT AND THE GAME READS IT AGAIN AT ONCE.", false),
    (Tab::Tools, What::Switch(SW_WORKERS), "PRECOMPILE WORKERS",
     "THREADS THAT MAKE THE SHADER PIPELINES: THE PRELOAD BEFORE THE GAME AND THOSE IT MAKES WHILE IT RUNS. AUTO: THREE QUARTERS OF THE CPU'S THREADS. FEWER USE LESS MEMORY. AT THE NEXT START.", false),
    (Tab::Tools, What::Folder(false), "DARNER FOLDER",
     "WHERE SAVES, THE SETTINGS FILE AND LOGS ARE KEPT. THE NEXT START COPIES THEM OVER (THE OLD FOLDER IS KEPT). A DARNER_DATA_DIR SET IN WINDOWS WINS OVER THIS.", false),
    (Tab::Tools, What::Folder(true), "SHADER CACHE FOLDER",
     "WHERE TRANSLATED SHADERS AND PIPELINES ARE KEPT (SEVERAL GB). THE NEXT START MOVES THE CACHE THERE. A DARNER_CACHE_DIR SET IN WINDOWS WINS OVER THIS.", false),
];

/// Every row: [`ROWS`], then the settings file's other options on ADVANCED.
fn items() -> &'static [Item] {
    static ITEMS: OnceLock<Vec<Item>> = OnceLock::new();
    ITEMS.get_or_init(|| {
        let mut all: Vec<Item> = ROWS
            .iter()
            .filter(|(_, what, ..)| !matches!(what, What::Opt(key) if !SETTINGS.iter().any(|s| s.key == *key)))
            .map(|&(tab, what, label, about, invert)| Item { what, tab, label: label.to_owned(), about: about.to_owned(), invert })
            .collect();
        for s in SETTINGS {
            if ROWS.iter().any(|(_, what, ..)| matches!(what, What::Opt(key) if *key == s.key)) {
                continue;
            }
            let about = match s.page {
                Page::Untested => format!("UNTESTED: {}", darner_style(s.about)),
                _ => darner_style(s.about),
            };
            all.push(Item { what: What::Opt(s.key), tab: Tab::Advanced, label: darner_style(s.label), about, invert: false });
        }
        all
    })
}

/// A text of the settings file's in Darner's style: in capitals, saying
/// "the game" where the file says "the title".
fn darner_style(text: &str) -> String {
    text.to_ascii_uppercase().replace("(TITLE'S)", "(THE GAME'S)").replace("THE TITLE", "THE GAME")
}

/// The buttons: the TOOLS page's, then those on every page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    ClearShaders,
    Reset,
    Export,
    Import,
    ZipLogs,
    Close,
    SaveQuit,
    SaveRestart,
    Save,
}

const ACTIONS: [(Action, &str, &str, Rgb); 9] = [
    (Action::ClearShaders, "CLEAR SHADER CACHE (RESTARTS THE GAME)",
     "DELETES THE TRANSLATED SHADERS AND PIPELINES MADE SO FAR AND RESTARTS. THEY ARE MADE AGAIN AS THE GAME NEEDS THEM: EXPECT STUTTER FOR A WHILE. SAVES ARE KEPT.", theme::AMBER),
    (Action::Reset, "RESET ALL TO PLAY DEFAULTS",
     "EVERY SETTING OF EVERY PAGE BACK TO ITS DEFAULT, WRITTEN AT ONCE. SOME APPLY AT THE NEXT START. YOUR GAME SAVES ARE KEPT.", theme::AMBER),
    (Action::Export, "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)",
     "MAKES A ZIP OF YOUR SAVE IN SAVES, IN THE FOLDER OF THE GAME'S EXECUTABLE. SEND THAT ZIP TO SHARE IT. YOUR SAVE STAYS AS IT IS; GAME SETTINGS ARE LEFT OUT.", theme::CYAN),
    (Action::Import, "IMPORT SAVE (PICK FROM SAVES)",
     "PUT A SAVE ZIP INTO SAVES, IN THE FOLDER OF THE GAME'S EXECUTABLE, THEN PRESS ENTER HERE AND PICK IT FROM THE LIST. YOUR GAME SETTINGS ARE KEPT.", theme::CYAN),
    (Action::ZipLogs, "ZIP LOGS FOR A BUG REPORT",
     "ZIPS THE NEWEST PLAY LOG AND CRASH LOGS AND SHOWS THE ZIP IN FILE EXPLORER: ATTACH THAT ZIP TO YOUR ISSUE REPORT. NO SAVES, SETTINGS OR GAME FILES GO IN IT.", theme::CYAN),
    (Action::Close, "CLOSE", "CLOSES THIS MENU. CHANGES ARE SAVED AS YOU MAKE THEM.", theme::LABEL),
    (Action::SaveQuit, "SAVE AND CLOSE GAME",
     "SAVES THESE SETTINGS AND CLOSES THE GAME. PROGRESS SINCE YOUR LAST GAME SAVE IS LOST.", theme::PINK),
    (Action::SaveRestart, "SAVE AND RESTART NOW",
     "SAVES THESE SETTINGS AND STARTS THE GAME AGAIN WITH THEM. PROGRESS SINCE YOUR LAST GAME SAVE IS LOST.", theme::PINK),
    (Action::Save, "SAVE FOR NEXT START",
     "SAVES THESE SETTINGS FOR THE NEXT START. EACH CHANGE IS SAVED AS YOU MAKE IT TOO: THIS ONLY MAKES SURE.", theme::CYAN),
];
/// The first button shown on every page (the ones before it are on TOOLS).
const EVERY_PAGE: usize = 5;

/// The second Enter each of these asks for.
fn confirm_text(action: Action) -> Option<&'static str> {
    match action {
        Action::ClearShaders => Some("ENTER AGAIN: SAVE, CLOSE THE GAME AND CLEAR SHADERS"),
        Action::Reset => Some("ENTER AGAIN: EVERY SETTING BACK TO ITS DEFAULT"),
        Action::SaveQuit => Some("ENTER AGAIN: SAVE AND CLOSE THE GAME"),
        Action::SaveRestart => Some("ENTER AGAIN: SAVE AND RESTART THE GAME"),
        _ => None,
    }
}

/// What is picked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Line {
    /// The tabs.
    #[default]
    Tabs,
    /// A row, by its place in [`items`].
    Item(usize),
    /// A button, by its place in [`ACTIONS`].
    Action(usize),
}

/// IMPORT SAVE's list: the saves in `Saves`, then a line back.
struct Picking {
    names: Vec<String>,
    at: usize,
    top: usize,
}

/// What asks for a second Enter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Armed {
    Action(Action),
    Import(usize),
}

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    tab: usize,
    at: Line,
    /// The first of the page's rows shown.
    top: usize,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating and when it repeats next.
    repeat: Option<(u32, Instant)>,
    /// Closed, and the title gets nothing until all is let go.
    swallow: bool,
    /// The foot's line: what was done, or asks.
    note: String,
    armed: Option<Armed>,
    picking: Option<Picking>,
    /// The switches file's values of [`SWITCHES`], read at each opening.
    switches: Vec<String>,
    /// A pad drove the menu last.
    pad: bool,
    /// Where the mouse was at the last poll (the window's client area): a
    /// row is picked under it only when it moves.
    last_cursor: Option<(i32, i32)>,
    /// The tab (or the Q or E box) under the mouse ([`f1::View::hover_tab`]).
    hover_tab: Option<usize>,
    /// What the left button went down on, until it is let go.
    press: Option<Press>,
}

/// A target of the mouse in the list it was in: a click is made only when
/// the button goes up on the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Press {
    picking: bool,
    tab: usize,
    hit: f1::Hit,
}

/// Draws the menu again if it is open (an action that finished on a thread
/// of its own).
pub(super) fn redraw(s: &State) {
    if s.menu.open {
        show(s);
    }
}

/// The menu's share of a poll of the input: `held`, the actions held now
/// (with [`PAD`] if a pad gave some), and whether anything at all is
/// pressed. True if the title is to get no input from this poll.
pub fn input(held: u32, anything: bool) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let pad = held & PAD != 0;
    let held = held & !PAD;
    let pressed = held & !s.menu.held;
    s.menu.held = held;
    if pressed & TOGGLE != 0 {
        if s.menu.open {
            close(s);
        } else {
            open(s);
            s.menu.pad = pad;
            show(s);
        }
        return true;
    }
    if !s.menu.open {
        if s.menu.swallow && anything {
            return true;
        }
        s.menu.swallow = false;
        return false;
    }
    let now = Instant::now();
    let mut act = pressed;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            s.menu.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    let mut redraw = false;
    if act != 0 {
        s.menu.pad = pad;
        act_on(s, act);
        redraw = true;
    }
    if s.menu.open {
        redraw |= mouse(s);
    }
    if redraw && s.menu.open {
        show(s);
    }
    true
}

fn open(s: &mut State) {
    s.menu.open = true;
    s.menu.swallow = false;
    s.menu.note.clear();
    s.menu.armed = None;
    s.menu.picking = None;
    s.menu.press = None;
    s.menu.hover_tab = None;
    // The row under a mouse that has not moved since is not picked.
    s.menu.last_cursor = darner_gpu::overlay::cursor_client().map(|(x, y, ..)| (x, y));
    CLICKS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    WHEEL.store(0, Ordering::Relaxed);
    OPEN.store(true, Ordering::Release);
    refresh_cursor();
    let file = switches_read();
    s.menu.switches = SWITCHES
        .iter()
        .map(|sw| match (sw.live, sw.now, file.iter().rev().find(|(k, _)| k == sw.var)) {
            // Given at once: what this run has (F2 and F3 change it too).
            (Some(_), Some(now), _) => now(),
            (_, _, Some((_, v))) => v.clone(),
            _ => std::env::var(sw.var).unwrap_or_default().trim().to_owned(),
        })
        .collect();
}

fn close(s: &mut State) {
    s.menu.open = false;
    s.menu.repeat = None;
    s.menu.note.clear();
    s.menu.armed = None;
    s.menu.picking = None;
    s.menu.swallow = true;
    s.menu.press = None;
    s.menu.hover_tab = None;
    s.menu.last_cursor = None;
    OPEN.store(false, Ordering::Release);
    CLICKS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    WHEEL.store(0, Ordering::Relaxed);
    f1::hide();
    refresh_cursor();
}

/// The rows of the page shown, by their place in [`items`].
fn page_items(tab: usize) -> Vec<usize> {
    let tab = TABS[tab % TABS.len()].0;
    items().iter().enumerate().filter(|(_, i)| i.tab == tab).map(|(n, _)| n).collect()
}

/// The buttons of the page shown, by their place in [`ACTIONS`].
fn page_actions(tab: usize) -> Vec<usize> {
    let first = if TABS[tab % TABS.len()].0 == Tab::Tools { 0 } else { EVERY_PAGE };
    (first..ACTIONS.len()).collect()
}

/// The page's lines in the order Up and Down go through them: the tabs, the
/// rows, the buttons.
fn page_lines(tab: usize) -> Vec<Line> {
    std::iter::once(Line::Tabs)
        .chain(page_items(tab).into_iter().map(Line::Item))
        .chain(page_actions(tab).into_iter().map(Line::Action))
        .collect()
}

fn act_on(s: &mut State, act: u32) {
    // Only an Enter right after the first one does what asks for it.
    let armed = s.menu.armed.take();
    if s.menu.picking.is_some() {
        pick_act(s, act, armed);
        return;
    }
    if act & (PREV_PAGE | NEXT_PAGE) != 0 {
        turn(s, if act & PREV_PAGE != 0 { -1 } else { 1 });
        return;
    }
    let lines = page_lines(s.menu.tab);
    let at = lines.iter().position(|l| *l == s.menu.at).unwrap_or(0);
    let n = lines.len();
    if act & (UP | DOWN) != 0 {
        s.menu.note.clear();
        s.menu.at = lines[if act & UP != 0 { (at + n - 1) % n } else { (at + 1) % n }];
        follow(s);
        return;
    }
    if act & (LEFT | RIGHT) != 0 {
        let step = if act & LEFT != 0 { -1 } else { 1 };
        match s.menu.at {
            Line::Tabs => turn(s, step),
            Line::Item(i) => change(s, i, step),
            // The buttons lie side by side: Left and Right go from one to the next.
            Line::Action(a) => {
                let buttons = page_actions(s.menu.tab);
                let b = buttons.iter().position(|&x| x == a).unwrap_or(0) as isize;
                let to = (b + step).rem_euclid(buttons.len() as isize) as usize;
                s.menu.at = Line::Action(buttons[to]);
                s.menu.note.clear();
            }
        }
        return;
    }
    if act & CONFIRM != 0 {
        match s.menu.at {
            Line::Tabs => turn(s, 1),
            Line::Item(i) => change(s, i, 1),
            Line::Action(a) => run(s, ACTIONS[a].0, armed),
        }
        return;
    }
    if act & BACK != 0 {
        close(s);
    }
}

/// Turns to the page `step` from the one shown, the tabs picked.
fn turn(s: &mut State, step: isize) {
    s.menu.tab = (s.menu.tab as isize + step).rem_euclid(TABS.len() as isize) as usize;
    s.menu.at = Line::Tabs;
    s.menu.top = 0;
    s.menu.note.clear();
}

/// The list moves only as far as it must to show the row picked.
fn follow(s: &mut State) {
    if let Line::Item(i) = s.menu.at {
        let rows = page_items(s.menu.tab);
        if let Some(at) = rows.iter().position(|&r| r == i) {
            s.menu.top = s.menu.top.clamp((at + 1).saturating_sub(f1::ROWS), at).min(rows.len().saturating_sub(f1::ROWS));
        }
    }
}

// --- The rows' values ---

/// The option of the settings' state with `key`.
fn opt_of(s: &State, key: &str) -> Option<usize> {
    s.opts.iter().position(|o| o.def.key == key)
}

/// The choices of an on/off option: its off and its on, by place, if it
/// has two values 0 and not 0.
fn on_off(choices: &[darner_game::settings::Choice]) -> Option<(usize, usize)> {
    if choices.len() != 2 {
        return None;
    }
    let off = choices.iter().position(|c| c.value == 0.0)?;
    Some((off, 1 - off))
}

/// The values a row steps through (`None`: the default), for an option of
/// the settings file: a switch's off and on, else the default and each choice.
fn opt_picks(s: &State, o: usize) -> Vec<Pick> {
    let def = s.opts[o].def;
    match on_off(def.choices) {
        Some((off, on)) => vec![Some(off), Some(on)],
        // The resolution: the sizes of the console the next start runs as.
        None if def.key == "resolution" => {
            let sizes = if next_series_s(s) { SERIES_S_SIZES } else { SERIES_X_SIZES };
            std::iter::once(None)
                .chain(sizes.iter().filter_map(|size| def.choices.iter().position(|c| c.text == *size)).map(Some))
                .collect()
        }
        // The layer's default is one of the choices: shown as that choice
        // (as Darner's rows show their values), so it is not a value of its own.
        None if default_choice(def).is_some() => (0..def.choices.len()).map(Some).collect(),
        None => std::iter::once(None).chain((0..def.choices.len()).map(Some)).collect(),
    }
}

/// The choice the layer's own default of `def` is, if it is one of them.
fn default_choice(def: &darner_game::settings::Setting) -> Option<usize> {
    let ours = def.target.layer_default()?;
    def.choices.iter().position(|c| c.text.eq_ignore_ascii_case(ours))
}

/// Where option `o` stands among `picks` ([`opt_picks`]): its default as
/// the choice it is; none for a number of the file's that is no choice.
fn opt_at(s: &State, o: usize, picks: &[Pick]) -> Option<usize> {
    let opt = &s.opts[o];
    if opt.custom.is_some() {
        return None;
    }
    let at = opt.wanted.or_else(|| default_choice(opt.def));
    picks.iter().position(|&p| p == at)
}

/// A choice's text as Darner's F1 menu showed it (its locales' value
/// texts), in capitals.
fn choice_shown(key: &str, text: &str) -> String {
    match (key, text) {
        ("upscaler_mode", "dlaa") => "DLAA (NATIVE)".to_owned(),
        ("upscaler_sharpening", "1") => "1.0".to_owned(),
        ("reflex", "boost") => "ON + BOOST".to_owned(),
        ("frame_rate", "unlocked") => "NONE".to_owned(),
        ("dlss_preset", "auto") => "AUTO (BY MODE)".to_owned(),
        _ => text.to_ascii_uppercase(),
    }
}

/// Option `o`'s value `pick` as the row shows it: a choice as Darner's,
/// the layer's default as what it is (no "default (...)" around it), the
/// title's own value as Darner's "(THE GAME)" values were.
fn opt_shown(s: &State, o: usize, pick: Pick) -> String {
    let opt = &s.opts[o];
    let key = opt.def.key;
    match pick {
        Some(i) => choice_shown(key, opt.def.choices[i].text),
        None if let Some(v) = opt.custom => opt.number(v).to_ascii_uppercase(),
        None if let Some(i) = default_choice(opt.def) => choice_shown(key, opt.def.choices[i].text),
        None if let Some(ours) = opt.def.target.layer_default() => ours.to_ascii_uppercase(),
        None => match opt.title {
            Some(v) => format!("{} (THE GAME)", choice_shown(key, &opt.number(v))),
            None => "THE GAME'S".to_owned(),
        },
    }
}

/// Player option `p`'s choice `c` as Darner's F1 menu showed it.
fn player_shown(p: usize, c: usize) -> String {
    let v = &player::VALUES[p];
    match (v.key, v.choices[c]) {
        ("map_key_speed", "0.5") => "0.5 (DEFAULT)".to_owned(),
        ("map_key_speed", "1") => "1 (FULL)".to_owned(),
        (_, text) => text.to_ascii_uppercase(),
    }
}

/// The resolution row's sizes on each console (Darner's Series X and
/// Series S resolutions, as the output sizes the layer offers).
const SERIES_X_SIZES: [&str; 3] = ["3840x2160", "2560x1440", "1920x1080"];
const SERIES_S_SIZES: [&str; 3] = ["1920x1080", "1664x936", "1280x720"];

/// Whether the next start runs as the Series S: the CONSOLE row's, or this
/// run's console where the command line chose it (`--series-s` wins).
fn next_series_s(s: &State) -> bool {
    let picked = s.menu.switches.get(SW_CONSOLE).is_some_and(|v| v.eq_ignore_ascii_case("series-s"));
    let by_line = crate::console::current() == crate::console::Console::SeriesS
        && !std::env::var("DARNER_CONSOLE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("series-s"));
    picked || by_line
}

/// Whether an on/off option is on now (its default is the layer's own: on
/// where that says on or paused).
fn opt_on(s: &State, o: usize) -> bool {
    let opt = &s.opts[o];
    if let Some((_, v)) = &opt.env {
        return *v != 0.0;
    }
    match opt.wanted {
        Some(i) => opt.def.choices[i].value != 0.0,
        None => opt.def.target.layer_default().is_some_and(|t| t == "on" || t == "paused"),
    }
}

/// Changes row `i` by `step` through its values, written at once.
fn change(s: &mut State, i: usize, step: isize) {
    let item = &items()[i];
    let next = |at: Option<usize>, n: usize| match at {
        Some(at) => (at as isize + step).rem_euclid(n as isize) as usize,
        None if step > 0 => 0,
        None => n - 1,
    };
    let note = match item.what {
        What::Opt(key) => {
            let Some(o) = opt_of(s, key) else { return };
            if let (Some(var), Some(_)) = (s.opts[o].def.env, &s.opts[o].env) {
                s.menu.note = format!("FIXED BY {var} IN THE ENVIRONMENT: NOT CHANGED HERE");
                return;
            }
            let picks = opt_picks(s, o);
            let at = match on_off(s.opts[o].def.choices) {
                Some((off, on)) => Some(picks.iter().position(|&p| p == Some(if opt_on(s, o) { on } else { off })).unwrap_or(0)),
                None => opt_at(s, o, &picks),
            };
            let to = picks[next(at, picks.len())];
            let saved = set_opt(s, o, to);
            let live = matches!(s.opts[o].when(s.live), When::Now | When::Reset);
            saved_note(saved, live)
        }
        What::Player(p) => {
            let v = &player::VALUES[p];
            if s.player.env[p].is_some() {
                s.menu.note = format!("FIXED BY {} IN THE ENVIRONMENT: NOT CHANGED HERE", v.env);
                return;
            }
            // The default is one of the choices, shown as it (Darner's rows).
            let picks: Vec<Option<usize>> = (0..v.choices.len()).map(Some).collect();
            let now = s.player.picks[p].unwrap_or(v.default);
            let at = picks.iter().position(|&x| x == Some(now));
            let to = picks[next(at, picks.len())];
            saved_note(player::set(s, p, to), true)
        }
        What::Switch(w) => {
            let sw = SWITCHES[w];
            let at = sw.values.iter().position(|(v, _)| v.eq_ignore_ascii_case(&s.menu.switches[w]));
            let to = sw.values[next(at, sw.values.len())].0;
            s.menu.switches[w] = to.to_owned();
            if let Some(live) = sw.live {
                live(sw.var, to);
            }
            match switches_write(sw.var, to) {
                Ok(file) if sw.live.is_some() => {
                    println!("settings       menu: {}={to} in {}, at once", sw.var, file.display());
                    "SAVED. ON NOW".to_owned()
                }
                Ok(file) => {
                    println!("settings       menu: {}={to} in {}, at the next start", sw.var, file.display());
                    if crate::modules::lifecycle::can_restart() {
                        "SAVED. APPLIES AT THE NEXT START".to_owned()
                    } else {
                        "SAVED. APPLIES WHEN DARNER.EXE STARTS THE GAME".to_owned()
                    }
                }
                Err(e) => {
                    tracing::warn!("settings: the switches file not written ({e})");
                    "COULD NOT SAVE THE SETTINGS FILE".to_owned()
                }
            }
        }
        What::Folder(cache) => super::folders::step(cache, step),
        What::Bindings => open_bindings(),
    };
    s.menu.note = note;
}

/// KEY BINDINGS: `bindings.ini` in Notepad (written with the defaults
/// first if there is none).
fn open_bindings() -> String {
    let path = match crate::modules::gameinput::mnk::bindings_written() {
        Ok(path) => path,
        Err(e) => {
            tracing::warn!("settings: bindings.ini not written ({e})");
            return "COULD NOT WRITE BINDINGS.INI".to_owned();
        }
    };
    match std::process::Command::new("notepad.exe").arg(&path).spawn() {
        Ok(_) => {
            println!("settings       menu: {} opened in Notepad", path.display());
            "OPENED IN NOTEPAD: SAVE IT, THE GAME READS IT AGAIN AT ONCE".to_owned()
        }
        Err(e) => {
            tracing::warn!("settings: Notepad not started for {} ({e})", path.display());
            "COULD NOT START NOTEPAD".to_owned()
        }
    }
}

fn saved_note(saved: Result<(), String>, live: bool) -> String {
    match (saved, live) {
        (Ok(()), true) => "SAVED. ON NOW".to_owned(),
        (Ok(()), false) => "SAVED. APPLIES AT THE NEXT START".to_owned(),
        (Err(_), _) => "COULD NOT SAVE THE SETTINGS FILE".to_owned(),
    }
}

/// The file's value of option `o` becomes `to`: written to the file at
/// once, and given to the title at once or at the next start.
pub(super) fn set_opt(s: &mut State, o: usize, to: Pick) -> Result<(), String> {
    let opt = &mut s.opts[o];
    if opt.wanted == to && opt.custom.is_none() {
        return Ok(());
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    opt.wanted = to;
    // A choice of the menu's in place of a number of the file's.
    opt.custom = None;
    let text = to.map_or("default", |i| def.choices[i].text);
    s.file.set(def.key, text, def.page);
    let saved = save(&s.path, &s.file.text());
    let said = match &saved {
        Ok(()) => format!("written to {}", s.path.display()),
        Err(e) => format!("not written to {} ({e})", s.path.display()),
    };
    let opt = &mut s.opts[o];
    let when = match opt.when(s.live) {
        w @ (When::Now | When::Reset) if !def.target.in_block() => {
            opt.running = to;
            super::ours(def.target, to.map(|i| def.choices[i].value));
            if w == When::Now { "at once, by the layer" } else { "at the title's frame reset, which the layer asks for" }
                .to_owned()
        }
        w @ (When::Now | When::Reset) => {
            opt.queued = Some(to);
            QUEUED.store(true, std::sync::atomic::Ordering::Release);
            if w == When::Now { "at once" } else { "at once, by the title's frame reset" }.to_owned()
        }
        When::Start(why) => format!("at the next start ({why})"),
    };
    println!("settings       menu: {} {} -> {}, {when}; {said}", def.key, was, opt.text(to));
    saved.map_err(|e| e.to_string())
}

// --- The switches file ---

/// `%LOCALAPPDATA%\darner\darner-settings.txt`, which `darner play` reads at every
/// start (`apps/darner` `play.rs`).
fn switches_file() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|b| PathBuf::from(b).join("darner").join("darner-settings.txt"))
}

/// The file's `DARNER_NAME=value` lines.
fn switches_read() -> Vec<(String, String)> {
    let text = switches_file().and_then(|f| std::fs::read_to_string(f).ok()).unwrap_or_default();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with(['#', ';']))
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().trim_matches(['"', '\'', '`']).trim().to_owned()))
        .collect()
}

/// `var=value` in place of the file's line of `var` (each of them), or at
/// its end; an empty value takes the variable away at the next start.
fn switches_write(var: &str, value: &str) -> std::io::Result<PathBuf> {
    let file = switches_file().ok_or_else(|| std::io::Error::other("no %LOCALAPPDATA%"))?;
    let text = std::fs::read_to_string(&file).unwrap_or_default();
    let line = format!("{var}={value}");
    let mut found = false;
    let mut lines: Vec<String> = Vec::new();
    for l in text.lines() {
        let ours = !l.trim_start().starts_with(['#', ';']) && l.split_once('=').is_some_and(|(k, _)| k.trim() == var);
        if !ours {
            lines.push(l.to_owned());
        } else if !found {
            lines.push(line.clone());
            found = true;
        }
    }
    if !found {
        lines.push(line);
    }
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut out = lines.join("\r\n");
    out.push_str("\r\n");
    let new = file.with_extension("txt.new");
    std::fs::write(&new, out)?;
    std::fs::rename(&new, &file)?;
    Ok(file)
}

// --- The buttons ---

fn run(s: &mut State, action: Action, armed: Option<Armed>) {
    if let Some(ask) = confirm_text(action)
        && armed != Some(Armed::Action(action))
    {
        s.menu.armed = Some(Armed::Action(action));
        s.menu.note = ask.to_owned();
        return;
    }
    s.menu.note.clear();
    match action {
        Action::Save => {
            s.menu.note = match save(&s.path, &s.file.text()) {
                Ok(()) => "SAVED. APPLIES AT THE NEXT START".to_owned(),
                Err(_) => "COULD NOT SAVE THE SETTINGS FILE".to_owned(),
            };
        }
        Action::SaveRestart => {
            let _ = save(&s.path, &s.file.text());
            println!("settings       menu: saved, restarting");
            match player::restart("settings menu: save and restart") {
                Ok(()) => close(s),
                Err(e) => s.menu.note = format!("SAVED, BUT THE RESTART FAILED: {}", e.to_ascii_uppercase()),
            }
        }
        Action::SaveQuit => {
            let _ = save(&s.path, &s.file.text());
            println!("settings       menu: saved, closing the game");
            crate::modules::lifecycle::end_title("settings menu: save and quit", Box::new(|| {}));
            close(s);
        }
        Action::ClearShaders => {
            let _ = save(&s.path, &s.file.text());
            if let Err(e) = player::ask_clear() {
                s.menu.note = format!("NOTHING CLEARED: {}", e.to_ascii_uppercase());
                return;
            }
            println!("settings       menu: saved; the shader cache is cleared at the restart");
            match player::restart("settings menu: clear shader cache") {
                Ok(()) => close(s),
                Err(e) => s.menu.note = format!("CLEARED AT THE NEXT START, BUT THE RESTART FAILED: {}", e.to_ascii_uppercase()),
            }
        }
        Action::Reset => reset(s),
        Action::Export => export(s),
        Action::Import => {
            let names = crate::save_share::share().map(|share| crate::save_share::exports(&share)).unwrap_or_default();
            s.menu.picking = Some(Picking { names, at: 0, top: 0 });
        }
        Action::ZipLogs => zip_logs(s),
        Action::Close => close(s),
    }
}

/// Every row of every page back to its default.
fn reset(s: &mut State) {
    let mut failed = false;
    for o in 0..s.opts.len() {
        if s.opts[o].env.is_none() {
            failed |= set_opt(s, o, None).is_err();
        }
    }
    for p in 0..player::VALUES.len() {
        failed |= player::set(s, p, None).is_err();
    }
    for (w, sw) in SWITCHES.iter().enumerate() {
        if !s.menu.switches[w].is_empty() {
            s.menu.switches[w].clear();
            if let Some(live) = sw.live {
                live(sw.var, "");
            }
            failed |= switches_write(sw.var, "").is_err();
        }
    }
    println!("settings       menu: every option back to its default");
    s.menu.note = if failed {
        "COULD NOT SAVE THE SETTINGS FILE".to_owned()
    } else {
        "RESET. EVERY SETTING AT ITS DEFAULT; SOME APPLY AT THE NEXT START".to_owned()
    };
}

fn export(s: &mut State) {
    use crate::save_share;
    let (Some(data), Some(share)) = (save_share::data(), save_share::share()) else {
        s.menu.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
        return;
    };
    let name = format!("save {}", save_share::stamp());
    s.menu.note = match save_share::export(&data, &share, &name) {
        Ok(to) => {
            println!("save export    {}", to.display());
            format!("EXPORTED TO SAVES: {}.ZIP", name.to_ascii_uppercase())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "NOTHING TO EXPORT: THE GAME HAS NOT SAVED YET".to_owned(),
        Err(e) => {
            tracing::warn!("save export: not written to {} ({e})", share.display());
            "EXPORT FAILED: THE GAME FOLDER CANNOT BE WRITTEN".to_owned()
        }
    };
}

/// IMPORT SAVE's list: Up and Down pick, Enter twice imports and restarts,
/// Esc or B goes back.
fn pick_act(s: &mut State, act: u32, armed: Option<Armed>) {
    if act & TOGGLE != 0 {
        return;
    }
    let Some(p) = s.menu.picking.as_mut() else { return };
    let lines = p.names.len() + 1;
    let at = p.at.min(lines - 1);
    if act & (UP | DOWN) != 0 {
        p.at = if act & UP != 0 { (at + lines - 1) % lines } else { (at + 1) % lines };
        let rows = f1::ROWS - usize::from(p.names.is_empty());
        p.top = p.top.clamp((p.at + 1).saturating_sub(rows), p.at).min(lines.saturating_sub(rows));
        s.menu.note.clear();
    } else if act & BACK != 0 || (act & CONFIRM != 0 && at == p.names.len()) {
        s.menu.picking = None;
        s.menu.note.clear();
    } else if act & CONFIRM != 0 {
        if armed != Some(Armed::Import(at)) {
            s.menu.armed = Some(Armed::Import(at));
            s.menu.note = "ENTER AGAIN: IMPORT IT AND RESTART THE GAME".to_owned();
            return;
        }
        let name = p.names[at].clone();
        import(s, &name);
    }
}

/// Stages the save `name` from `Saves` and restarts: it is put in place at
/// the start (`crate::save_share::start`).
fn import(s: &mut State, name: &str) {
    use crate::save_share;
    let (Some(data), Some(share)) = (save_share::data(), save_share::share()) else {
        s.menu.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
        return;
    };
    if let Err(e) = save_share::stage(&data, &share, name) {
        tracing::warn!("save import: {name} not staged ({e})");
        s.menu.note = if e.kind() == std::io::ErrorKind::NotFound {
            "IMPORT FAILED: NO SAVE IN THAT ZIP".to_owned()
        } else {
            "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE".to_owned()
        };
        return;
    }
    println!("save import    {name} staged: put in place at the restart");
    let _ = save(&s.path, &s.file.text());
    match player::restart("settings menu: import save") {
        Ok(()) => close(s),
        Err(_) => {
            s.menu.picking = None;
            s.menu.note = "IMPORTED, BUT THE RESTART FAILED: CLOSE THE GAME NOW".to_owned();
        }
    }
}

/// Zips the logs on a thread of its own (a long log takes a moment); the
/// note says how it went when it is done.
fn zip_logs(s: &mut State) {
    let zipping = std::thread::Builder::new().name("darner: zip logs".to_owned()).spawn(|| {
        use crate::log_zip;
        let made = match log_zip::home() {
            Some(home) => log_zip::make(&home, &log_zip::titles_in(&home), log_zip::current_log().as_deref()),
            None => Err(std::io::Error::new(std::io::ErrorKind::NotFound, "no data folder")),
        };
        let note = match made {
            Ok((_, names)) if names.is_empty() => "NO LOG FOUND: NOTHING WAS ZIPPED".to_owned(),
            Ok((zip, names)) => {
                println!("logs zip       {} ({})", zip.display(), names.join(", "));
                log_zip::show(&zip);
                "FILE EXPLORER OPENS WITH THE ZIP".to_owned()
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => "NO LOG FOUND: NOTHING WAS ZIPPED".to_owned(),
            Err(e) => {
                tracing::warn!("logs zip: not written ({e})");
                let why = match e.kind() {
                    std::io::ErrorKind::PermissionDenied => "ACCESS DENIED",
                    std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded => "DISK FULL",
                    _ => "SEE THE LOG FILE",
                };
                format!("ZIP FAILED: {why}")
            }
        };
        let mut guard = state();
        if let Some(s) = guard.as_mut() {
            s.menu.note = note;
            redraw(s);
        }
    });
    s.menu.note = match zipping {
        Ok(_) => "ZIPPING THE LOGS, ONE MOMENT".to_owned(),
        Err(_) => "ZIP FAILED: SEE THE LOG FILE".to_owned(),
    };
}

// --- The box ---

/// How the box closes, by what drives it.
fn hint(s: &State) -> &'static str {
    if std::env::var("DARNER_MENU_PAD").is_ok_and(|v| v.trim() == "1") {
        "F1/ESC OR L3+R3 OR B/CIRCLE CLOSES"
    } else if s.menu.pad {
        "F1/ESC OR B/CIRCLE CLOSES"
    } else {
        "F1 OR ESC CLOSES"
    }
}

/// The colour of a value: on, off, the picture's main choices, the rest.
fn value_colour(key: &str, shown: &str) -> Rgb {
    let first = shown.split([' ', '(']).next().unwrap_or("");
    match first {
        "ON" | "2X" | "3X" | "4X" | "BOOST" | "SHOWN" => theme::MINT,
        "OFF" | "NONE" | "HIDDEN" => theme::MUTED,
        _ if matches!(key, "resolution" | "upscaler" | "upscaler_mode" | "controls" | "DARNER_ASPECT" | "DARNER_CONSOLE") => {
            theme::CYAN
        }
        _ => theme::TEXT,
    }
}

/// Row `i` as it is drawn.
fn row_of(s: &State, i: usize) -> Row {
    let item = &items()[i];
    let label = item.label.clone();
    match item.what {
        What::Opt(key) => {
            let Some(o) = opt_of(s, key) else {
                return Row::Line { text: label, colour: theme::MUTED, strong: false, action: false };
            };
            let opt = &s.opts[o];
            let live = matches!(opt.when(s.live), When::Now | When::Reset);
            let mut detail = None;
            let toggle = on_off(opt.def.choices).map(|_| opt_on(s, o) != item.invert);
            let value = match (&opt.env, toggle) {
                (Some((text, _)), _) => {
                    detail = opt.def.env.map(|var| format!("FIXED BY {var}={} IN THE ENVIRONMENT", text.to_ascii_uppercase()));
                    text.to_ascii_uppercase()
                }
                (None, Some(on)) => (if on { "ON" } else { "OFF" }).to_owned(),
                (None, None) => opt_shown(s, o, opt.wanted),
            };
            if detail.is_none() {
                let status = if !live && opt.wanted != opt.running {
                    format!("THIS RUN: {}", opt_shown(s, o, opt.running))
                } else if s.manager.is_none() && opt.def.target.in_block() {
                    "NO HOOKS FOR THIS BUILD: THE GAME'S SETTINGS ARE NOT CHANGED".to_owned()
                } else {
                    super::ours_status(opt.def.target).to_ascii_uppercase()
                };
                detail = (!status.is_empty()).then_some(status);
            }
            let colour = if opt.env.is_some() { theme::AMBER } else { value_colour(key, &value) };
            let place = match toggle {
                Some(_) => None,
                None => {
                    let picks = opt_picks(s, o);
                    opt_at(s, o, &picks).map(|at| (at + 1, picks.len()))
                }
            };
            Row::Setting { label, value, detail, colour, changed: !live && opt.wanted != opt.running, live, toggle, place }
        }
        What::Player(p) => {
            let v = &player::VALUES[p];
            let toggle = (v.choices == ["off", "on"]).then(|| s.player.value(p) != 0.0);
            let value = match (&s.player.env[p], toggle) {
                (Some((text, _)), _) => text.to_ascii_uppercase(),
                (None, Some(on)) => (if on { "ON" } else { "OFF" }).to_owned(),
                (None, None) => player_shown(p, s.player.picks[p].unwrap_or(v.default)),
            };
            let detail = s.player.env[p].as_ref().map(|(text, _)| format!("FIXED BY {}={} IN THE ENVIRONMENT", v.env, text.to_ascii_uppercase()));
            let colour = if s.player.env[p].is_some() { theme::AMBER } else { value_colour(v.key, &value) };
            let place = match toggle {
                Some(_) => None,
                None => Some((s.player.picks[p].unwrap_or(v.default) + 1, v.choices.len())),
            };
            Row::Setting { label, value, detail, colour, changed: false, live: true, toggle, place }
        }
        What::Switch(w) => {
            let sw = SWITCHES[w];
            let now = &s.menu.switches[w];
            let at = sw.values.iter().position(|(v, _)| v.eq_ignore_ascii_case(now));
            let value = at.map_or_else(|| now.to_ascii_uppercase(), |a| sw.values[a].1.to_owned());
            // On and off, or shown and hidden: drawn as a switch.
            let lit = |a: usize| matches!(sw.values[a].1, "ON" | "SHOWN");
            let toggle = (sw.values.len() == 2 && (lit(0) || lit(1))).then(|| at.is_some_and(lit));
            let running = match sw.now {
                Some(this_run) => this_run(),
                None => std::env::var(sw.var).unwrap_or_default(),
            };
            let live = sw.live.is_some();
            let changed = !live && !running.trim().eq_ignore_ascii_case(now);
            let detail = changed.then(|| {
                let shown = sw.values.iter().find(|(v, _)| v.eq_ignore_ascii_case(running.trim())).map_or(running.trim().to_ascii_uppercase(), |x| x.1.to_owned());
                format!("THIS RUN: {shown}")
            });
            let colour = value_colour(sw.var, &value);
            let place = if toggle.is_some() { None } else { at.map(|a| (a + 1, sw.values.len())) };
            Row::Setting { label, value, detail, colour, changed, live, toggle, place }
        }
        What::Folder(cache) => {
            let f = super::folders::row(cache);
            let colour = if f.outside { theme::AMBER } else { theme::TEXT };
            Row::Setting { label, value: f.value, detail: f.detail, colour, changed: f.changed, live: false, toggle: None, place: f.place }
        }
        What::Bindings => Row::Setting {
            label,
            value: "ENTER OPENS".to_owned(),
            detail: Some(crate::modules::gameinput::mnk::bindings_path().display().to_string().to_ascii_uppercase()),
            colour: theme::CYAN,
            changed: false,
            live: true,
            toggle: None,
            place: None,
        },
    }
}

/// The box for the menu as it stands, shown from the next present.
fn show(s: &State) {
    // The build's name (`darner_gpu::build`), a test build's marked as one.
    let build = format!("darner {}", crate::build::label());
    let note_or = |default: &str| if s.menu.note.is_empty() { default.to_owned() } else { s.menu.note.clone() };
    if let Some(p) = &s.menu.picking {
        let lines = p.names.len() + 1;
        let shown = f1::ROWS - usize::from(p.names.is_empty());
        let rows: Vec<Row> = (p.top..(p.top + shown).min(lines))
            .map(|l| match p.names.get(l) {
                Some(name) => Row::Line {
                    text: name.to_ascii_uppercase(),
                    colour: if l == p.at { theme::CYAN } else { theme::TEXT },
                    strong: l == p.at,
                    action: false,
                },
                None => Row::Line { text: "BACK TO THE SETTINGS".to_owned(), colour: theme::PINK, strong: true, action: false },
            })
            .collect();
        f1::show(View {
            title: "IMPORT SAVE".to_owned(),
            hint: if s.menu.pad { "ESC OR B/CIRCLE GOES BACK" } else { "ESC GOES BACK" }.to_owned(),
            help: if s.menu.pad { "UP/DOWN PICK   ENTER OR A/CROSS TWICE TO IMPORT" } else { "UP/DOWN PICK  ENTER TWICE IMPORTS IT" }
                .to_owned(),
            lead: p.names.is_empty().then(|| "NONE YET: PUT A SAVE ZIP INTO SAVES IN THE GAME FOLDER".to_owned()),
            picked: p.at.checked_sub(p.top).filter(|&i| i < rows.len()),
            rows,
            about: "THE SAVE ZIPS IN SAVES, IN THE GAME FOLDER, NEWEST FIRST. ENTER TWICE: THE GAME RESTARTS WITH THE SAVE PICKED. YOUR OLD SAVE IS ZIPPED INTO SAVES FIRST, SO IT IS KEPT."
                .to_owned(),
            note: note_or(&format!("{} IN SAVES", p.names.len())),
            tabs: None,
            scroll: (p.top, lines),
            build,
            link: LINK.to_owned(),
            hover_tab: None,
            pressed: s.menu.press.filter(|held| held.picking).map(|held| held.hit),
        });
        return;
    }
    let tab = s.menu.tab;
    let list = page_items(tab);
    let top = s.menu.top.min(list.len().saturating_sub(f1::ROWS));
    let shown = shown_lines(s);
    let rows: Vec<Row> = shown
        .iter()
        .map(|line| match *line {
            Line::Item(i) => row_of(s, i),
            Line::Action(a) => Row::Line { text: ACTIONS[a].1.to_owned(), colour: ACTIONS[a].3, strong: true, action: true },
            Line::Tabs => unreachable!("the tabs are not a row"),
        })
        .collect();
    let picked = shown.iter().position(|l| *l == s.menu.at);
    let about = match s.menu.at {
        Line::Tabs => "WHICH ROWS ARE SHOWN: LEFT AND RIGHT TURN THE PAGE. PICTURE, SCREEN EFFECTS, MEMORY, FRAME GEN, DISPLAY, STATS PANEL, CONTROLS, TOOLS AND ADVANCED.".to_owned(),
        Line::Item(i) => items()[i].about.clone(),
        Line::Action(a) => ACTIONS[a].2.to_owned(),
    };
    let help = if s.menu.pad {
        "D-PAD/ARROWS PICK OR CHANGE   A/CROSS OR ENTER SELECTS"
    } else {
        "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER DOES IT"
    };
    f1::show(View {
        // A test build says so in the header too.
        title: if crate::build::is_test() { format!("{TITLE}  TEST BUILD") } else { TITLE.to_owned() },
        hint: hint(s).to_owned(),
        help: help.to_owned(),
        lead: list.is_empty().then(|| match TABS[tab].0 {
            Tab::Tools => "THE TOOLS ARE THE BUTTONS BELOW".to_owned(),
            _ => "NOTHING ON THIS PAGE".to_owned(),
        }),
        rows,
        picked,
        about,
        note: note_or("* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE"),
        tabs: Some((TABS.iter().map(|(_, name)| (*name).to_owned()).collect(), tab, s.menu.at == Line::Tabs)),
        scroll: (top, list.len()),
        build,
        link: LINK.to_owned(),
        hover_tab: s.menu.hover_tab,
        pressed: s.menu.press.filter(|held| !held.picking && held.tab == tab).map(|held| held.hit),
    });
}

/// The settings' lines shown, in the order of the view's rows ([`show`]):
/// the page's rows in the list's window, then its buttons.
fn shown_lines(s: &State) -> Vec<Line> {
    let tab = s.menu.tab;
    let list = page_items(tab);
    let top = s.menu.top.min(list.len().saturating_sub(f1::ROWS));
    list[top..(top + f1::ROWS).min(list.len())]
        .iter()
        .map(|&i| Line::Item(i))
        .chain(page_actions(tab).into_iter().map(Line::Action))
        .collect()
}

// --- The mouse (ported from Darner's darner-gpu/src/host/menu.rs: `handle_hover`,
// `handle_left_click`, `handle_right_click`, `scroll`, `wheel_lines`) ---

/// Whether the menu is open, for the window's procedure, which does not
/// take the settings' lock (the poll's thread holds it while it may wait
/// on the window).
static OPEN: AtomicBool = AtomicBool::new(false);

/// A mouse button the window's procedure saw go down or up while the menu
/// is open, and where the mouse was then (`darner_gpu::overlay::cursor_client`).
#[derive(Clone, Copy, Debug)]
struct Click {
    right: bool,
    down: bool,
    at: Option<(i32, i32, i32, i32)>,
}

static CLICKS: Mutex<Vec<Click>> = Mutex::new(Vec::new());
/// The wheel's turn while the menu is open (120 a notch), not yet scrolled.
static WHEEL: AtomicI32 = AtomicI32::new(0);

/// A message of the title's window, before the mouse and keyboard's and the
/// title's own handling (`crate::modules::lifecycle`). While the menu is
/// open: the pointer is the system's arrow, shown whatever hid it, and the
/// mouse's buttons and wheel are the menu's; `Some` is the answer then,
/// and the title does not see the message.
pub fn window_message(message: u32, wparam: usize, lparam: isize) -> Option<isize> {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let open = OPEN.load(Ordering::Acquire);
    show_pointer(open);
    if !open {
        return None;
    }
    let button = |right: bool, down: bool| {
        let at = darner_gpu::overlay::cursor_client();
        CLICKS.lock().unwrap_or_else(|e| e.into_inner()).push(Click { right, down, at });
    };
    match message {
        wm::WM_SETCURSOR if (lparam & 0xFFFF) as u32 == wm::HTCLIENT => {
            // SAFETY: plain calls on the window's own thread; the system's arrow.
            unsafe { wm::SetCursor(wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW)) };
            Some(1)
        }
        wm::WM_LBUTTONDOWN | wm::WM_LBUTTONDBLCLK => {
            button(false, true);
            Some(0)
        }
        wm::WM_LBUTTONUP => {
            button(false, false);
            Some(0)
        }
        wm::WM_RBUTTONDOWN | wm::WM_RBUTTONDBLCLK => {
            button(true, true);
            Some(0)
        }
        wm::WM_RBUTTONUP => {
            button(true, false);
            Some(0)
        }
        wm::WM_MBUTTONDOWN | wm::WM_MBUTTONUP | wm::WM_MBUTTONDBLCLK | wm::WM_MOUSEHWHEEL => Some(0),
        wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP | wm::WM_XBUTTONDBLCLK => Some(1),
        wm::WM_MOUSEWHEEL => {
            WHEEL.fetch_add(i32::from((wparam >> 16) as u16 as i16), Ordering::Relaxed);
            Some(0)
        }
        _ => None,
    }
}

thread_local! {
    /// How many times this thread raised the pointer's display count to show
    /// it while the menu is open; `None` while it is not raised.
    static RAISED: Cell<Option<i32>> = const { Cell::new(None) };
}

/// On the window's thread: the pointer's display count raised until it
/// shows while the menu is open (a pad's play may have it hidden), put back
/// as it was once it closes.
fn show_pointer(open: bool) {
    use windows_sys::Win32::UI::WindowsAndMessaging::ShowCursor;
    RAISED.with(|raised| match (open, raised.get()) {
        (true, None) => {
            let mut times = 0;
            // SAFETY: plain calls; each is counted and taken back at the close.
            unsafe {
                loop {
                    let count = ShowCursor(1);
                    times += 1;
                    if count >= 0 || times >= 64 {
                        // Shown already before: nothing to raise.
                        if times == 1 && count > 0 {
                            ShowCursor(0);
                            times = 0;
                        }
                        break;
                    }
                }
            }
            raised.set(Some(times));
        }
        (false, Some(times)) => {
            for _ in 0..times {
                // SAFETY: a plain call, taking back one of ours.
                unsafe { ShowCursor(0) };
            }
            raised.set(None);
        }
        _ => {}
    });
}

/// Has the window set its pointer again (the arrow while the menu is open;
/// what it was, or hidden while the mouse is held, after).
fn refresh_cursor() {
    use windows_sys::Win32::UI::WindowsAndMessaging as wm;
    let hwnd = darner_gpu::overlay::window();
    if hwnd != 0 {
        // SAFETY: a posted message to a window of this process.
        unsafe {
            wm::PostMessageW(hwnd as _, wm::WM_SETCURSOR, hwnd, (wm::HTCLIENT as isize) | ((wm::WM_MOUSEMOVE as isize) << 16));
        }
    }
}

/// The wheel's whole notches since the last call, the rest kept (positive:
/// away from the player, up the list).
fn wheel_notches() -> i32 {
    const NOTCH: i32 = 120;
    let mut now = WHEEL.load(Ordering::Relaxed);
    loop {
        let notches = now / NOTCH;
        if notches == 0 {
            return 0;
        }
        match WHEEL.compare_exchange_weak(now, now % NOTCH, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return notches,
            Err(actual) => now = actual,
        }
    }
}

/// The lines one wheel notch scrolls, as the system's mouse setting has it
/// (3 by default; a page where it says a page at a time, `shown`).
fn wheel_lines(shown: usize) -> usize {
    use windows_sys::Win32::UI::WindowsAndMessaging::{SPI_GETWHEELSCROLLLINES, SystemParametersInfoW};
    const WHEEL_PAGESCROLL: u32 = u32::MAX;
    let mut lines: u32 = 3;
    // SAFETY: SPI_GETWHEELSCROLLLINES writes one UINT to the pointer given.
    let ok = unsafe { SystemParametersInfoW(SPI_GETWHEELSCROLLLINES, 0, (&raw mut lines).cast(), 0) };
    if ok != 0 {
        return if lines == WHEEL_PAGESCROLL { shown.max(1) } else { (lines as usize).max(1) };
    }
    3
}

/// The mouse's share of a poll while the menu is open: the row under it
/// picked as it moves, the clicks since the last poll, the wheel. True if
/// the box is to be drawn again.
fn mouse(s: &mut State) -> bool {
    let cursor = darner_gpu::overlay::cursor_client();
    let mut redraw = hover(s, cursor);
    let clicks = std::mem::take(&mut *CLICKS.lock().unwrap_or_else(|e| e.into_inner()));
    for click in clicks {
        if !s.menu.open {
            break;
        }
        if click.right {
            // A right click in the window: back from the list of saves, else closed.
            if !click.down && click.at.is_some() {
                s.menu.armed = None;
                if s.menu.picking.take().is_some() {
                    s.menu.note.clear();
                } else {
                    close(s);
                }
                redraw = true;
            }
        } else if click.down {
            // Kept until the button goes up: dragging off cancels the click.
            s.menu.press = target(s, click.at);
            redraw |= s.menu.press.is_some();
        } else if let Some(held) = s.menu.press.take() {
            redraw = true;
            if target(s, click.at) == Some(held) {
                left_click(s, held.hit);
            }
        }
    }
    let notches = wheel_notches();
    if notches != 0 && s.menu.open {
        redraw |= scroll(s, notches, cursor);
    }
    redraw
}

/// What the mouse at `at` is on, in the list shown.
fn target(s: &State, at: Option<(i32, i32, i32, i32)>) -> Option<Press> {
    let hit = f1::hit(at?)?;
    Some(Press { picking: s.menu.picking.is_some(), tab: s.menu.tab, hit })
}

/// The tab under the mouse lit; the row under it picked when it has moved.
fn hover(s: &mut State, cursor: Option<(i32, i32, i32, i32)>) -> bool {
    let hit = cursor.and_then(f1::hit);
    let lit = match hit {
        Some(f1::Hit::Tab { place, .. }) if s.menu.picking.is_none() => Some(place),
        _ => None,
    };
    let mut redraw = std::mem::replace(&mut s.menu.hover_tab, lit) != lit;
    let Some((x, y, ..)) = cursor else {
        s.menu.last_cursor = None;
        return redraw;
    };
    if s.menu.last_cursor == Some((x, y)) {
        return redraw;
    }
    s.menu.last_cursor = Some((x, y));
    // The row is on screen already: picking it leaves the list where it is.
    if let Some(hit) = hit
        && pick(s, hit)
    {
        // A second Enter or click is asked of the line it was asked for.
        if s.menu.armed.take().is_some() {
            s.menu.note.clear();
        }
        redraw = true;
    }
    redraw
}

/// Picks the line of `hit` in the list shown; true if another was picked.
fn pick(s: &mut State, hit: f1::Hit) -> bool {
    if let Some(p) = s.menu.picking.as_mut() {
        let f1::Hit::Row { row, .. } = hit else { return false };
        let at = p.top + row;
        if at > p.names.len() {
            return false;
        }
        return std::mem::replace(&mut p.at, at) != at;
    }
    let line = match hit {
        f1::Hit::Tab { .. } => Line::Tabs,
        f1::Hit::Row { row, .. } => match shown_lines(s).get(row) {
            Some(&line) => line,
            None => return false,
        },
    };
    std::mem::replace(&mut s.menu.at, line) != line
}

/// A left click on `hit`: a tab turned to; a setting stepped on (back on
/// its left arrow); a button run, as Enter runs it.
fn left_click(s: &mut State, hit: f1::Hit) {
    let armed = s.menu.armed.take();
    if s.menu.picking.is_some() {
        if matches!(hit, f1::Hit::Row { .. }) {
            pick(s, hit);
            pick_act(s, CONFIRM, armed);
        }
        return;
    }
    match hit {
        f1::Hit::Tab { to, .. } => {
            s.menu.tab = to % TABS.len();
            s.menu.at = Line::Tabs;
            s.menu.top = 0;
            s.menu.note.clear();
        }
        f1::Hit::Row { row, back } => {
            let Some(&line) = shown_lines(s).get(row) else { return };
            s.menu.at = line;
            match line {
                Line::Item(i) => change(s, i, if back { -1 } else { 1 }),
                Line::Action(a) => run(s, ACTIONS[a].0, armed),
                Line::Tabs => {}
            }
        }
    }
}

/// Scrolls the list shown by `notches` of the wheel (positive: up) as lists
/// scroll on the desktop: by the system's lines a notch, stopping at the
/// ends without going round. The line picked is the one now under the
/// mouse (`cursor`), else the one picked if it is still shown (the tabs and
/// the buttons stay picked), else the nearest one shown. A list that fits
/// does not move.
fn scroll(s: &mut State, notches: i32, cursor: Option<(i32, i32, i32, i32)>) -> bool {
    let shift = |top: usize, shown: usize, total: usize| {
        let step = wheel_lines(shown).saturating_mul(notches.unsigned_abs() as usize);
        let last = total.saturating_sub(shown);
        let top = top.min(last);
        let moved = if notches > 0 { top.saturating_sub(step) } else { top.saturating_add(step).min(last) };
        (top, moved)
    };
    if let Some(p) = s.menu.picking.as_mut() {
        let lines = p.names.len() + 1;
        let shown = f1::ROWS - usize::from(p.names.is_empty());
        let (top, moved) = shift(p.top, shown, lines);
        if moved == top {
            return false;
        }
        p.top = moved;
        p.at = p.at.clamp(moved, (moved + shown).min(lines).saturating_sub(1).max(moved));
    } else {
        let list = page_items(s.menu.tab);
        let (top, moved) = shift(s.menu.top, f1::ROWS, list.len());
        if moved == top {
            return false;
        }
        s.menu.top = moved;
        if let Line::Item(i) = s.menu.at
            && let Some(at) = list.iter().position(|&r| r == i)
        {
            let kept = at.clamp(moved, (moved + f1::ROWS).min(list.len()).saturating_sub(1).max(moved));
            s.menu.at = Line::Item(list[kept]);
        }
    }
    if let Some(hit) = cursor.and_then(f1::hit) {
        pick(s, hit);
    }
    if s.menu.armed.take().is_some() {
        s.menu.note.clear();
    }
    true
}
