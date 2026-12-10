//! Darner's stats panel (F3) and its "what limits FPS" advisor (F2), drawn as
//! Darner draws them: a slim box of names and numbers in a top corner of the
//! picture (the left one; the right one while the layer's own performance
//! panel, F9, has the left), in Consolas over a shadow in the F1 menu's
//! theme, the accents' gradient along its top, its parts between lines: the
//! frame rate, the build, the picture (render and output size, upscaler,
//! frame generation, Reflex, ray tracing), the card, memory, the processor
//! and the PC's parts; under them four graphs of the last two minutes (frame
//! rate, the game's CPU, its memory, the card's memory) and two bars: where a
//! frame's time goes against 30 FPS, and what holds the card's memory. Made
//! again twice a second from the layer's counters; a part each with
//! `DARNER_PANEL_<PART>=0/1` (FPS, GAME, PICTURE, GPU, MEMORY, CPU, SPECS, COST,
//! GRAPHS), shown from the start with `DARNER_PANEL=1`.
//!
//! The advisor, in the middle of the top, says what limits the frame rate now
//! (pipelines being made, the cap, the card or the processor; memory running
//! out) and what helps; shown for the first minute of a new build's first
//! start (`DARNER_ADVISOR_FIRST=0`: never by itself), with F2, or from the start
//! with `DARNER_ADVISOR=1`.
//!
//! Both are drawn on the F1 menu's canvas ([`super::canvas`]) and copied as
//! the layer's other panels are ([`super`]); hidden, a present reads two
//! atomics here.
//!
//! Ported from Darner's darner-gpu/src/host/panel.rs (`rows`, `below`,
//! `render_stats`, `advice`, `render_advisor`) and specs.rs (the PC's lines).
//! Not ported: rows of counters only Darner's renderer has (its submitting
//! thread's stages, card ledger kinds, write watch), Reflex's latency, the
//! DLSS preset, the memory's rated speed and the see-through mode.
//!
//! The mouse, while its pointer shows (the F1 menu open, the title's menus
//! with mouse and keyboard, a pad's play): the part of a bar under it is
//! marked, and a line under the bar names it in full with its GB or
//! milliseconds, as Darner's does (`bar_hover`, `hovered`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::canvas::{Canvas, Face, Rgb, border, layout_scale, s, shadow, text_px, theme, ui_scale};
use super::{Content, Picture, Place, Tone};
use crate::hostmem::Pool;

/// How often the numbers change.
const EVERY: Duration = Duration::from_millis(500);

/// The longest line of the PC's parts, in characters.
const COLUMNS: usize = 40;

/// Graphs under the rows, the newest sample on the right: [`HISTORY`]
/// samples across each (two minutes at [`EVERY`]).
const GRAPHS: usize = 4;
const HISTORY: usize = 240;
const GRAPH_NAMES: [&str; GRAPHS] = ["FPS/60", "CPU", "RAM/PC", "VRAM"];
const GRAPH_COLOURS: [Rgb; GRAPHS] = [theme::CYAN, theme::PINK, theme::AMBER, theme::MINT];

/// The VRAM bar's parts under this many bytes are joined into [`OTHER`].
const PIECE_LEAST: u64 = 100 << 20;
/// The short names of the joined small parts, and of what DXGI says is used
/// past the layer's pools (the driver's own, what DLSS makes inside itself).
const OTHER: &str = "OTH";
const OTHER_FULL: &str = "SMALLER PARTS";
const DRIVER: &str = "DRV";
const DRIVER_FULL: &str = "DRIVER AND OTHERS";
const DRIVER_COLOUR: Rgb = (125, 118, 145);
/// The free space of the layer's heaps on the card.
const FREE: (&str, &str, Rgb) = ("FRE", "FREE IN THE LAYER'S HEAPS", (90, 140, 165));

/// The VRAM bar's short name, full name and colour of a pool of the
/// layer's (`crate::hostmem`).
fn look(pool: Pool) -> (&'static str, &'static str, Rgb) {
    match pool {
        Pool::Streamed => ("STR", "STREAMED TEXTURES", theme::CYAN),
        Pool::Textures => ("TEX", "TEXTURES AND TARGETS", (70, 160, 255)),
        Pool::Copies => ("CPY", "COPIES OF TITLE MEMORY", theme::AMBER),
        Pool::FedHeap => ("FED", "GRAPHICS HEAP", (255, 230, 100)),
        Pool::Geometry => ("GEO", "GEOMETRY", (200, 120, 255)),
        Pool::RayTracing => ("BVH", "RAY TRACING", theme::MINT),
        Pool::Bind => ("BND", "BINDING", (200, 190, 160)),
        Pool::FrameGen => ("FG", "FRAME GENERATION", (150, 215, 60)),
        Pool::Sharpen => ("SHP", "SHARPENING", (160, 240, 205)),
        Pool::Upload => ("UPL", "UPLOAD", (255, 140, 70)),
        Pool::ReadBack => ("RBK", "READ-BACK", (215, 165, 110)),
        Pool::Diagnostics => ("DIA", "DIAGNOSTICS", theme::LABEL),
        Pool::AliasPool => ("ALI", "ALIAS POOL", (235, 130, 180)),
    }
}

/// A part of a bar under the graphs: its short name, its full name (the
/// line under the bar while the mouse is on it), amount (bytes, or
/// microseconds) and colour.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Piece {
    name: &'static str,
    full: &'static str,
    amount: u64,
    color: Rgb,
}

/// What a bar's amounts are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unit {
    Bytes,
    Micros,
}

/// The line under a bar for the part the mouse is on: its full name, and
/// its GB or its milliseconds.
fn detail(piece: &Piece, unit: Unit) -> StatRow {
    let value = match unit {
        Unit::Bytes => format!("{:.2} GB", piece.amount as f64 / (1u64 << 30) as f64),
        Unit::Micros => format!("{:.1} MS", piece.amount as f64 / 1e3),
    };
    StatRow::Metric { label: piece.full.to_owned(), value, color: piece.color, bold: true, small: true }
}

/// `all` largest first, those under `least` and those named [`OTHER`] joined
/// into one [`OTHER`] part at the end.
fn largest_first(all: Vec<Piece>, least: u64) -> Vec<Piece> {
    let (mut out, small): (Vec<Piece>, Vec<Piece>) = all.into_iter().partition(|p| p.name != OTHER && p.amount >= least);
    out.sort_by(|a, b| b.amount.cmp(&a.amount).then(a.name.cmp(b.name)));
    let amount: u64 = small.iter().map(|p| p.amount).sum();
    if amount > 0 {
        out.push(Piece { name: OTHER, full: OTHER_FULL, amount, color: theme::MUTED });
    }
    out
}

/// The VRAM bar's parts: the layer's pools on the card and its heaps' free
/// space, and what DXGI says is `used` past their sum; largest first, those
/// under [`PIECE_LEAST`] joined into [`OTHER`] at the end.
fn vram_pieces(used: u64) -> Vec<Piece> {
    let a = crate::hostmem::now();
    let card = crate::hostmem::Place::Card;
    let mut all: Vec<Piece> = a
        .largest(card)
        .into_iter()
        .map(|(pool, amount)| {
            let (name, full, color) = look(pool);
            Piece { name, full, amount, color }
        })
        .collect();
    let free = a.free[card as usize];
    if free > 0 {
        all.push(Piece { name: FREE.0, full: FREE.1, amount: free, color: FREE.2 });
    }
    let sum: u64 = all.iter().map(|p| p.amount).sum();
    all.push(Piece { name: DRIVER, full: DRIVER_FULL, amount: used.saturating_sub(sum), color: DRIVER_COLOUR });
    largest_first(all, PIECE_LEAST)
}

/// Where each part of a bar lies across `x0..x1`, as its parts over `whole`:
/// at least a pixel each, none past `x1`.
fn spans(pieces: &[Piece], whole: u64, x0: u32, x1: u32) -> Vec<(u32, u32)> {
    let across = u64::from(x1.saturating_sub(x0));
    let whole = whole.max(1);
    let mut at = x0;
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let wide = ((piece.amount * across + whole / 2) / whole).max(1) as u32;
        let end = (at + wide).min(x1);
        if at >= end {
            break;
        }
        out.push((at, end));
        at = end;
    }
    out
}

/// The frame time the time bar holds up to, in microseconds: 30 FPS. The bar
/// runs on past it to half as much again, on a red ground.
const TARGET_US: u64 = 33_333;
/// The time bar's parts under this many microseconds are joined into [`OTHER`].
const TIME_LEAST: u64 = 500;
/// How much of each new sample the time bar takes; the rest is what it
/// showed, so that one slow second does not throw it about.
const SMOOTH: f64 = 0.25;

/// The parts of a frame's time the layer's frame line counts (`crate::host`):
/// preparing submissions (less the copies), copying title memory, copying
/// back, waiting for the card, and the rest of the frame outside submissions.
const STAGES: [(&str, &str, Rgb); TIMES] = [
    ("PRP", "PREPARING SUBMISSIONS", theme::CYAN),
    ("CPY", "COPYING TITLE MEMORY", theme::PINK),
    ("BCK", "COPYING BACK", theme::AMBER),
    ("GPW", "WAITING FOR THE CARD", (200, 120, 255)),
    ("OUT", "OUTSIDE SUBMISSIONS", DRIVER_COLOUR),
];
const TIMES: usize = 5;

/// The frame line's figures of its last second, as f32 bits (NaN before the
/// first): the card's busy share in percent, MB of title memory a frame
/// copied, draws and dropped draws a frame, and ms a frame preparing
/// submissions, of that copying title memory, copying back and waiting for
/// the card.
static SECOND: [AtomicU32; 8] = [const { AtomicU32::new(u32::MAX) }; 8];
const BUSY: usize = 0;
const COPIED: usize = 1;
const DRAWS: usize = 2;
const DROPPED: usize = 3;
const PREPARE: usize = 4;
const COPY: usize = 5;
const BACK: usize = 6;
const WAIT: usize = 7;

/// The frame line's figures of the second just counted (`crate::host`'s
/// meter), in [`SECOND`]'s order.
pub(crate) fn second(figures: [f64; 8]) {
    for (to, v) in SECOND.iter().zip(figures) {
        to.store((v as f32).to_bits(), Ordering::Relaxed);
    }
}

/// [`SECOND`]; none before the frame line's first second.
fn figures() -> Option<[f64; 8]> {
    let f = SECOND.each_ref().map(|a| f64::from(f32::from_bits(a.load(Ordering::Relaxed))));
    (!f[BUSY].is_nan()).then_some(f)
}

/// The time bar's samples of one text, in microseconds a frame, from the
/// frame line's figures `f` and the frame's time `ms`.
fn time_samples(f: &[f64; 8], ms: f64) -> [f64; TIMES] {
    let copy = f[COPY].max(0.0);
    let mut out = [(f[PREPARE] - copy).max(0.0), copy, f[BACK].max(0.0), f[WAIT].max(0.0), 0.0].map(|ms| ms * 1e3);
    let inside: f64 = out[..TIMES - 1].iter().sum();
    out[TIMES - 1] = (ms * 1e3 - inside).max(0.0);
    out
}

/// `smooth` moved toward `new` by [`SMOOTH`]; `new` itself the first time.
fn smoothed(smooth: Option<[f64; TIMES]>, new: [f64; TIMES]) -> [f64; TIMES] {
    match smooth {
        Some(old) => std::array::from_fn(|i| old[i] * (1.0 - SMOOTH) + new[i] * SMOOTH),
        None => new,
    }
}

/// The FRAME bar's parts from smoothed samples `t`: largest first, the small
/// ones at the end.
fn time_pieces(t: &[f64; TIMES]) -> Vec<Piece> {
    let all = STAGES.iter().zip(t).map(|(&(name, full, color), &us)| Piece { name, full, amount: us.round() as u64, color }).collect();
    largest_first(all, TIME_LEAST)
}

/// The output's size as the last present had it (width in the high half).
static OUTPUT: AtomicU64 = AtomicU64::new(0);

/// The picture presented is `width` x `height` (`super::record`).
pub(super) fn output(width: u32, height: u32) {
    OUTPUT.store((u64::from(width) << 32) | u64::from(height), Ordering::Relaxed);
}

fn output_size() -> (u32, u32) {
    let v = OUTPUT.load(Ordering::Relaxed);
    ((v >> 32) as u32, v as u32)
}

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !matches!(v.trim(), "" | "0"))
}

/// Whether the panel is shown (`DARNER_PANEL=1` at the start; F3).
fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(env_on("DARNER_PANEL")))
}

/// Whether the advisor is asked for (`DARNER_ADVISOR=1` at the start; F2).
fn advisor_shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(env_on("DARNER_ADVISOR")))
}

/// The first start's minute of the advisor is over, or was never due: a
/// present with neither box asked for reads no more.
static FIRST_OVER: AtomicBool = AtomicBool::new(false);

/// What the panel and the advisor are made from, made at the first present.
struct State {
    panel: Panel,
    advisor: Advisor,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn made(held: &mut Option<State>) -> &mut State {
    held.get_or_insert_with(|| State { panel: Panel::new(), advisor: Advisor::new() })
}

/// F3: shows the panel if it is hidden, hides it if it shows.
pub fn toggle() {
    // Under the state's lock, so that a panel being made as it is hidden is
    // not shown after.
    let mut held = state();
    let on = !shown().fetch_xor(true, Ordering::AcqRel);
    let panel = &mut made(&mut held).panel;
    panel.frames = 0;
    (panel.base, panel.hover) = (None, None);
    if !on {
        super::take_away(Place::Stats);
    }
}

/// F2: shows the advisor if it is hidden, hides it if it shows. On during
/// the first start's minute: kept on; off: off, that minute too.
pub fn toggle_advisor() {
    let mut held = state();
    let advisor = &mut made(&mut held).advisor;
    let on = !advisor.on();
    advisor_shown().store(on, Ordering::Release);
    advisor.end_first();
    advisor.frames = 0;
    if !on {
        super::take_away(Place::Advisor);
    }
}

/// The settings menu's STATS PANEL row: the panel shown or hidden, as F3
/// does it.
pub fn set_shown(on: bool) {
    if shown().load(Ordering::Acquire) != on {
        toggle();
    }
}

/// Whether the panel is shown now (F3, `DARNER_PANEL`, the settings menu).
pub fn is_shown() -> bool {
    shown().load(Ordering::Acquire)
}

/// The settings menu's advisor row: the advisor asked for or not, as F2
/// does it (the first start's minute ends either way).
pub fn set_advisor(on: bool) {
    let mut held = state();
    let advisor = &mut made(&mut held).advisor;
    advisor_shown().store(on, Ordering::Release);
    advisor.end_first();
    advisor.frames = 0;
    if !on {
        super::take_away(Place::Advisor);
    }
}

/// Whether the advisor is asked for now (F2, `DARNER_ADVISOR`, the menu).
pub fn advisor_on() -> bool {
    advisor_shown().load(Ordering::Acquire)
}

/// The panel's parts' switches, in [`PART_SET`]'s bit order.
const PART_VARS: [&str; 9] = [
    "DARNER_PANEL_FPS",
    "DARNER_PANEL_GAME",
    "DARNER_PANEL_PICTURE",
    "DARNER_PANEL_GPU",
    "DARNER_PANEL_MEMORY",
    "DARNER_PANEL_CPU",
    "DARNER_PANEL_SPECS",
    "DARNER_PANEL_COST",
    "DARNER_PANEL_GRAPHS",
];
/// The parts the settings menu set in this run (a bit each), and of them
/// the ones it shows: they win over the environment's `DARNER_PANEL_<PART>`.
static PART_SET: AtomicU32 = AtomicU32::new(0);
static PART_ON: AtomicU32 = AtomicU32::new(0);

/// The settings menu's STATS rows: the part of `var` (`DARNER_PANEL_FPS` ...)
/// shown or hidden from the panel's next text. False for a name that is no
/// part's.
pub fn set_part(var: &str, on: bool) -> bool {
    let Some(i) = PART_VARS.iter().position(|v| *v == var) else {
        return false;
    };
    let bit = 1u32 << i;
    if on {
        PART_ON.fetch_or(bit, Ordering::AcqRel);
    } else {
        PART_ON.fetch_and(!bit, Ordering::AcqRel);
    }
    PART_SET.fetch_or(bit, Ordering::AcqRel);
    true
}

/// One of the title's frames reached the host's present (on either path).
pub(crate) fn frame() {
    let panel = shown().load(Ordering::Acquire);
    if !panel && !advisor_shown().load(Ordering::Acquire) && FIRST_OVER.load(Ordering::Acquire) {
        return;
    }
    let mut held = state();
    let s = made(&mut held);
    if shown().load(Ordering::Acquire) {
        let p = &mut s.panel;
        let fresh = p.frame();
        let new = fresh.is_some();
        if fresh.is_some() {
            p.base = fresh;
        }
        // The bar's part under the mouse, checked at every present.
        let hover = p.base.as_ref().and_then(|base| hover_now(base, p.hover));
        if let Some(base) = &p.base
            && (new || hover != p.hover)
        {
            p.hover = hover;
            let view = View { below: hovered(&base.below, hover), ..base.clone() };
            super::put(Place::Stats, Content::Stats(Box::new(view)));
        }
    } else {
        s.panel.frames = 0;
        (s.panel.base, s.panel.hover) = (None, None);
    }
    match s.advisor.frame() {
        Some(Some(lines)) => {
            super::put(Place::Advisor, Content::Advice(lines));
        }
        Some(None) => super::take_away(Place::Advisor),
        None => {}
    }
}

/// Which parts the panel shows (`DARNER_PANEL_<PART>`, read at each text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Parts {
    fps: bool,
    game: bool,
    picture: bool,
    gpu: bool,
    memory: bool,
    cpu: bool,
    specs: bool,
    cost: bool,
    graphs: bool,
}

fn parts() -> Parts {
    let (set, shown) = (PART_SET.load(Ordering::Acquire), PART_ON.load(Ordering::Acquire));
    let on = |var: &str, default: bool| {
        if let Some(i) = PART_VARS.iter().position(|v| *v == var)
            && set & (1 << i) != 0
        {
            return shown & (1 << i) != 0;
        }
        match std::env::var(var).as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => default,
        }
    };
    Parts {
        fps: on("DARNER_PANEL_FPS", true),
        game: on("DARNER_PANEL_GAME", true),
        picture: on("DARNER_PANEL_PICTURE", true),
        gpu: on("DARNER_PANEL_GPU", true),
        memory: on("DARNER_PANEL_MEMORY", true),
        cpu: on("DARNER_PANEL_CPU", true),
        specs: on("DARNER_PANEL_SPECS", true),
        cost: on("DARNER_PANEL_COST", false),
        graphs: on("DARNER_PANEL_GRAPHS", true),
    }
}

/// What is left to commit before the system's limit (RAM plus page file),
/// in bytes.
fn commit_left() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    m.ullAvailPageFile
}

/// A row of the stats panel.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum StatRow {
    /// A name on the left and its number on the right, in `color`; `small`:
    /// in the smaller text of what matters less.
    Metric { label: String, value: String, color: Rgb, bold: bool, small: bool },
    /// A whole line of small text (the PC's parts).
    Line(String),
    /// A line between two parts.
    Divider,
    /// A bar under the graphs, named in its corner: its parts left to right
    /// across `whole`, where a line marks `mark` (the budget, the time a
    /// frame may take), and whether what lies past the mark is too much (on a
    /// red ground).
    /// `unit`: what its amounts are; `hover`: the part the mouse is on.
    Bar { name: &'static str, unit: Unit, pieces: Vec<Piece>, whole: u64, mark: u64, over: bool, hover: Option<usize> },
}

fn metric(label: &str, value: String, color: Rgb) -> StatRow {
    StatRow::Metric { label: label.to_owned(), value, color, bold: false, small: false }
}

fn small(label: &str, value: String) -> StatRow {
    StatRow::Metric { label: label.to_owned(), value, color: theme::MUTED, bold: false, small: true }
}

/// What the stats panel shows: its rows, the graphs' samples (none without
/// graphs) and the rows under them.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct View {
    rows: Vec<StatRow>,
    graphs: Option<Vec<Vec<f32>>>,
    below: Vec<StatRow>,
}

/// The upscaler's mode by its render scale (`crate::dlss::render_size` over
/// the output's height).
fn upscaler_mode(scale: f64) -> &'static str {
    const MODES: [(f64, &str); 5] =
        [(1.0, "DLAA"), (2.0 / 3.0, "QUALITY"), (0.58, "BALANCED"), (0.5, "PERFORMANCE"), (1.0 / 3.0, "ULTRA PERFORMANCE")];
    MODES.iter().min_by(|a, b| (a.0 - scale).abs().total_cmp(&(b.0 - scale).abs())).map_or("", |m| m.1)
}

/// The upscaler that answers now, and its render size and mode for the
/// output `(width, height)`; none while the title's own upscales.
fn upscaling((width, height): (u32, u32)) -> Option<(u32, [u32; 2], &'static str)> {
    let which = crate::dlss::upscaler();
    if which == crate::dlss::OWN || width == 0 || height == 0 {
        return None;
    }
    let (w, h) = crate::dlss::render_size(width as i32, height as i32);
    let scene = [w.max(0) as u32, h.max(0) as u32];
    Some((which, scene, upscaler_mode(f64::from(scene[1]) / f64::from(height))))
}

/// A tone of the layer's panels in the theme's colours.
fn colour(tone: Tone) -> Rgb {
    match tone {
        Tone::Fixed => theme::CORAL,
        Tone::Dim => theme::MUTED,
        Tone::Rgb([r, g, b]) => (r, g, b),
        _ => theme::TEXT,
    }
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The PC's parts, each at most [`COLUMNS`] long: the processor's name and
/// threads, the memory, and the card's name and memory. Read once.
fn specs(host: &crate::host::Host) -> Vec<String> {
    static LINES: OnceLock<Vec<String>> = OnceLock::new();
    LINES
        .get_or_init(|| {
            let cpu = registry_text(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
                .map_or_else(|| "UNKNOWN".to_owned(), |n| short_cpu(&n));
            let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
            let (_, total) = super::perf::limits::pc_memory();
            let gpu = match host.adapter_description() {
                Some((name, vram)) => {
                    let name = name.to_ascii_uppercase().replace("NVIDIA ", "").replace("AMD ", "");
                    format!("GPU {}  {:.0} GB", drawable(&name), gb(vram))
                }
                None => "GPU UNKNOWN".to_owned(),
            };
            let mut out = vec![format!("CPU {cpu}"), format!("CPU {threads} THREADS"), format!("RAM {:.0} GB", gb(total)), gpu];
            for line in &mut out {
                *line = line.chars().take(COLUMNS).collect();
            }
            out
        })
        .clone()
}

/// A processor's name, short: without the marks and the clock.
fn short_cpu(name: &str) -> String {
    let mut s = name.to_ascii_uppercase();
    for cut in ["(R)", "(TM)", " CPU", " PROCESSOR", " WITH RADEON GRAPHICS", " W/ RADEON GRAPHICS"] {
        s = s.replace(cut, "");
    }
    if let Some(at) = s.find(" @ ") {
        s.truncate(at);
    }
    drawable(&s)
}

/// `s` in capitals and plain characters, its runs of spaces made one.
fn drawable(s: &str) -> String {
    let kept: String = s
        .to_ascii_uppercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || ".-/()+,_:%".contains(c) { c } else { ' ' })
        .collect();
    kept.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A text value under `HKEY_LOCAL_MACHINE`.
fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (key, value) = (wide(key), wide(value));
    let mut buffer = [0u16; 256];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated names and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Nanoseconds spent drawing the panel's pictures since the last text.
static DRAWING_NS: AtomicU64 = AtomicU64::new(0);

/// The panel's sampling.
struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    /// Swap chain presents at `since` (frame generation's with the title's).
    presents: u64,
    /// The graphs' samples, 0 to 1 of their scales ([`GRAPHS`]).
    history: Vec<Vec<f32>>,
    /// The time bar's samples, smoothed ([`smoothed`]).
    times: Option<[f64; TIMES]>,
    /// What making the last text took.
    cost: Duration,
    /// The last view made, before the mouse's part is marked in it.
    base: Option<View>,
    /// The bar's part under the mouse in the view shown ([`bar_hover`]).
    hover: Option<(usize, usize)>,
}

impl Panel {
    fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            presents: 0,
            history: vec![Vec::new(); GRAPHS],
            times: None,
            cost: Duration::ZERO,
            base: None,
            hover: None,
        }
    }

    /// A frame was presented: the panel's view when it is due.
    fn frame(&mut self) -> Option<View> {
        let now = Instant::now();
        if self.frames == 0 {
            // Shown from here on, whatever the hidden gap was: it is not a
            // frame time.
            (self.since, self.last, self.worst) = (now, now, 0.0);
            self.presents = super::perf::presents();
            self.times = None;
        }
        self.frames += 1;
        self.worst = self.worst.max((now - self.last).as_secs_f64() * 1e3);
        self.last = now;
        let elapsed = now - self.since;
        if elapsed < EVERY {
            return None;
        }
        let frames = f64::from(self.frames);
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let presents = super::perf::presents();
        let shown_fps = presents.saturating_sub(self.presents) as f64 / elapsed.as_secs_f64();
        let drawing = Duration::from_nanos(DRAWING_NS.swap(0, Ordering::Relaxed));
        let cost = (self.cost + drawing).as_secs_f64() * 1e6 / frames;
        let view = self.view(ms, shown_fps, cost);
        (self.since, self.frames, self.worst, self.presents) = (now, 0, 0.0, presents);
        self.cost = now.elapsed();
        Some(view)
    }

    /// The view now: `ms` a frame's time, `shown_fps` the rate the swap
    /// chain was given, `cost` what the panel takes of a frame in
    /// microseconds.
    fn view(&mut self, ms: f64, shown_fps: f64, cost: f64) -> View {
        let parts = parts();
        let host = crate::host::host();
        let fps = 1e3 / ms.max(0.001);
        let f = figures();
        let cpu = super::perf::limits::cpu_use();
        let (free, total) = super::perf::limits::pc_memory();
        let private = crate::host::private_resident();
        let groups = host.and_then(|h| h.video_memory_groups());
        let [own, shared] = groups.unwrap_or_default();
        let card = crate::cardmem::figures();
        let (used, budget, system) = card.map_or((own[1], own[0], own[0]), |c| (c.used, c.budget, c.system));
        let making = crate::pipeline::host_counts();

        // The graphs' samples.
        let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f32 / b as f32 };
        let samples = [(fps / 60.0) as f32, cpu.map_or(0.0, |c| (c.0 / 100.0) as f32), ratio(private, total), ratio(used, budget)];
        for (graph, sample) in self.history.iter_mut().zip(samples) {
            if graph.len() == HISTORY {
                graph.remove(0);
            }
            graph.push(sample);
        }

        let size = |[w, h]: [u32; 2]| format!("{w}X{h}");
        let mut groups_out: Vec<Vec<StatRow>> = Vec::new();
        if parts.fps {
            groups_out.push(vec![
                StatRow::Metric { label: "FPS".to_owned(), value: format!("{fps:.1}"), color: theme::CYAN, bold: true, small: false },
                metric("FRAME", format!("{ms:.1} MS"), theme::TEXT),
                metric("LONGEST", format!("{:.0} MS", self.worst), theme::MUTED),
            ]);
        }
        if parts.game {
            let console = match crate::console::current() {
                crate::console::Console::SeriesS => "SERIES S",
                crate::console::Console::SeriesX => "SERIES X",
            };
            groups_out.push(vec![
                metric("CONSOLE", console.to_owned(), theme::TEXT),
                metric(
                    "BUILD",
                    format!("DARNER {}", crate::build::label()),
                    if crate::build::is_test() { theme::AMBER } else { theme::MUTED },
                ),
            ]);
        }
        if parts.picture {
            let output = output_size();
            let mut group = Vec::new();
            let upscaling = upscaling(output);
            if let Some((_, scene, _)) = upscaling {
                group.push(metric("SCENE", size(scene), theme::TEXT));
            }
            let hdr = crate::hdr::display_info().filter(|_| crate::hdr::active()).map(|[_, max, _]| max.round() as u32);
            let out = match hdr {
                Some(nits) => format!("{}  HDR {nits} NITS", size([output.0, output.1])),
                None => size([output.0, output.1]),
            };
            group.push(metric("OUTPUT", out, theme::TEXT));
            group.push(match upscaling {
                Some((crate::dlss::DLSS, _, mode)) => metric("DLSS", mode.to_owned(), theme::CYAN),
                Some((_, _, mode)) => {
                    let version = crate::fsr::version().unwrap_or_default();
                    let mode = if mode == "DLAA" { "NATIVE" } else { mode };
                    metric("FSR", format!("{version}  {mode}").trim().to_owned(), theme::MINT)
                }
                None => metric("DLSS", "OFF  THE TITLE UPSCALES".to_owned(), theme::MUTED),
            });
            let each = crate::dlssfg::generated_each();
            group.push(match crate::dlssfg::running().filter(|_| each > 0) {
                None => metric("FRAME GEN", "OFF".to_owned(), theme::MUTED),
                Some(generator) => {
                    let shown = if shown_fps > 0.0 { shown_fps } else { fps * f64::from(each + 1) };
                    let label = match generator {
                        crate::dlssfg::Generator::Dlss => format!("FRAME GEN {}X", each + 1),
                        crate::dlssfg::Generator::Fsr => format!("FSR FRAME GEN {}X", each + 1),
                    };
                    StatRow::Metric { label, value: format!("SHOWN {shown:.1} FPS"), color: theme::MINT, bold: true, small: false }
                }
            });
            group.push(match crate::reflex::reading() {
                None => metric("REFLEX", "OFF".to_owned(), theme::MUTED),
                Some(mode) => {
                    let value = if mode == crate::reflex::Mode::Boost { "ON + BOOST" } else { "ON" };
                    StatRow::Metric { label: "REFLEX".to_owned(), value: value.to_owned(), color: theme::MINT, bold: true, small: false }
                }
            });
            let rays = crate::rt::hardware();
            group.push(StatRow::Metric {
                label: "RAY TRACING".to_owned(),
                value: if rays { "HARDWARE" } else { "OFF" }.to_owned(),
                color: if rays { theme::PINK } else { theme::MUTED },
                bold: rays,
                small: false,
            });
            groups_out.push(group);
        }
        if parts.gpu {
            let row = |label: &str, value: Option<String>| match value {
                Some(value) => metric(label, value, theme::TEXT),
                None => metric(label, "-".to_owned(), theme::MUTED),
            };
            // Draws skipped show in the warning colour.
            let dropped = f.map_or(0.0, |f| f[DROPPED]);
            groups_out.push(vec![
                row("GPU BUSY", f.map(|f| format!("{:.1} MS", ms * f[BUSY] / 100.0))),
                row("WAITS FOR GPU", f.map(|f| format!("{:.1} MS", f[WAIT]))),
                row("DRAWS", f.map(|f| format!("{:.0}", f[DRAWS]))),
                metric("DROPPED", format!("{dropped:.0}"), if dropped >= 1.0 { theme::CORAL } else { theme::MINT }),
                small("TITLE COPIES", f.map_or_else(|| "-".to_owned(), |f| format!("{:.0} MB", f[COPIED]))),
            ]);
        }
        if parts.memory {
            // Video memory near its budget shows in the warning colour.
            let vram = if budget > 0 && used as f64 > budget as f64 * 0.85 { theme::CORAL } else { theme::TEXT };
            let label = if budget < system { "VRAM LIMIT" } else { "VRAM" };
            let mut group = vec![
                metric("GAME RAM", format!("{:.1} GB", gb(private)), theme::TEXT),
                metric(label, format!("{:.1}/{:.1} GB", gb(used), gb(budget)), vram),
            ];
            if let Some(card) = card {
                group.push(small("KEPT UNDER", format!("{:.1} GB", gb(card.target()))));
            }
            group.push(metric("SHARED", format!("{:.1} GB", gb(shared[1])), theme::MUTED));
            groups_out.push(group);
        }
        if parts.cpu {
            let busy = f.map_or(f32::NAN, |f| f[BUSY] as f32);
            let (limit, tone) = super::perf::limits::limit(Some(fps as f32), busy, making[2], crate::frame::rate_cap());
            // Little free memory shows in the note's colour.
            let free_colour = if free < (3u64 << 30) { theme::AMBER } else { theme::TEXT };
            let percent = |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |v| format!("{v:.0}%"));
            // Pipelines being made and queued: while there are any, stutter
            // and missing objects are the compiling, not the settings.
            let shaders = if making[3] > 0 {
                metric("SHADERS", format!("{} COMPILING", making[3]), theme::AMBER)
            } else {
                metric("SHADERS", "READY".to_owned(), theme::MUTED)
            };
            groups_out.push(vec![
                metric("LIMIT", limit.to_ascii_uppercase(), colour(tone)),
                metric("CPU GAME", percent(cpu.map(|c| c.0)), theme::TEXT),
                metric("CPU PC", percent(cpu.map(|c| c.1)), theme::TEXT),
                metric("FREE RAM", format!("{:.1}/{:.0} GB", gb(free), gb(total)), free_colour),
                small("RAM + PAGE FILE LEFT", format!("{:.1} GB", gb(commit_left()))),
                shaders,
                small("PIPELINES", format!("{}", making[0] + making[1])),
            ]);
        }
        if parts.specs
            && let Some(host) = host
        {
            groups_out.push(specs(host).into_iter().map(StatRow::Line).collect());
        }
        if parts.cost {
            groups_out.push(vec![small("THIS PANEL", format!("{cost:.0} US A FRAME"))]);
        }
        let mut rows = Vec::new();
        for group in groups_out {
            if !rows.is_empty() {
                rows.push(StatRow::Divider);
            }
            rows.extend(group);
        }

        // The rows under the graphs: where a frame's time goes against 30 FPS,
        // and what holds the card's memory.
        let mut below = Vec::new();
        if parts.graphs {
            if let Some(f) = f {
                let times = smoothed(self.times, time_samples(&f, ms));
                self.times = Some(times);
                below.push(StatRow::Bar {
                    name: "FRAME",
                    unit: Unit::Micros,
                    pieces: time_pieces(&times),
                    whole: TARGET_US * 3 / 2,
                    mark: TARGET_US,
                    over: true,
                    hover: None,
                });
            }
            if groups.is_some() {
                let pieces = vram_pieces(used);
                let whole = pieces.iter().map(|p| p.amount).sum::<u64>().max(budget).max(used);
                below.push(StatRow::Bar { name: "VRAM", unit: Unit::Bytes, pieces, whole, mark: budget, over: false, hover: None });
            }
        }
        View { rows, graphs: parts.graphs.then(|| self.history.clone()), below }
    }
}

/// The measures of the stats panel at a scale, in pixels.
#[derive(Clone, Copy)]
struct StatsMeasures {
    width: u32,
    pad: u32,
    /// The first row's top, and the room under the last.
    top: u32,
    bottom: u32,
    /// The rows' text and their step down, and the smaller rows'.
    face: u32,
    step: u32,
    small_face: u32,
    small_step: u32,
    /// A dividing line's room, and how far under the row above it lies.
    divider: u32,
    divider_at: u32,
    graph: u32,
    graph_gap: u32,
}

/// The stats panel's width at 100%.
const STATS_WIDTH: u32 = 264;

fn stats_measures(pct: u32) -> StatsMeasures {
    let lp = layout_scale(pct);
    StatsMeasures {
        width: s(STATS_WIDTH, lp),
        pad: s(10, lp),
        top: bar(pct) + s(7, lp),
        bottom: s(7, lp),
        face: text_px(12, pct),
        step: s(15, lp),
        small_face: text_px(10, pct),
        small_step: s(13, lp),
        divider: s(7, lp),
        divider_at: s(2, lp),
        graph: s(14, lp),
        graph_gap: s(4, lp),
    }
}

/// The coloured bar along the top of a box.
fn bar(pct: u32) -> u32 {
    s(3, layout_scale(pct))
}

/// The space between a box and the picture's edges, for a picture `height`
/// lines high.
pub(super) fn margin(height: u32) -> u32 {
    s(10, layout_scale(ui_scale(height)))
}

/// Where the stats panel's rows lie: the top of each row, of each graph and
/// of each row under the graphs, and the height of the box that holds them.
struct StatsPlaces {
    rows: Vec<u32>,
    graphs: Vec<u32>,
    below: Vec<u32>,
    height: u32,
}

/// The ground of a time bar past the time a frame may take.
const OVER_BG: Rgb = (64, 22, 40);

/// How far down the next row lies after `row`.
fn row_step(m: &StatsMeasures, row: &StatRow) -> u32 {
    match row {
        StatRow::Metric { small: false, .. } => m.step,
        StatRow::Metric { small: true, .. } | StatRow::Line(_) => m.small_step,
        StatRow::Divider => m.divider,
        StatRow::Bar { .. } => m.graph + m.graph_gap,
    }
}

fn stats_places(rows: &[StatRow], graphs: bool, below: &[StatRow], pct: u32) -> StatsPlaces {
    let m = stats_measures(pct);
    let mut y = m.top;
    let mut tops = Vec::with_capacity(rows.len());
    for row in rows {
        tops.push(y);
        y += row_step(&m, row);
    }
    // A dividing line, unless the graphs and what is under them are all there is.
    if (graphs || !below.is_empty()) && !rows.is_empty() {
        y += m.divider;
    }
    let mut graph_tops = Vec::new();
    if graphs {
        for _ in 0..GRAPHS {
            graph_tops.push(y);
            y += m.graph + m.graph_gap;
        }
        y -= m.graph_gap;
        if !below.is_empty() {
            y += m.graph_gap;
        }
    }
    let mut below_tops = Vec::with_capacity(below.len());
    for row in below {
        below_tops.push(y);
        y += row_step(&m, row);
    }
    StatsPlaces { rows: tops, graphs: graph_tops, below: below_tops, height: y + m.bottom }
}

/// Draws `row` at `y` in a stats box `w` wide at `pct` percent.
fn draw_row(c: &mut Canvas, row: &StatRow, y: u32, w: u32, pct: u32) {
    let m = stats_measures(pct);
    let line = border(pct);
    let shade = shadow(pct);
    let (left, right) = (m.pad as i32, (w - m.pad) as i32);
    match row {
        StatRow::Metric { label, value, color, bold, small } => {
            let px = if *small { m.small_face } else { m.face };
            let name = if *small { theme::MUTED } else { theme::LABEL };
            c.text_at(left, y as i32, label, Face::mono(px, false), name, shade, false);
            // (A number too long for its row is cut, not drawn over the name.)
            let room = right - left - c.text_width(label, Face::mono(px, false)) - c.text_width(" ", Face::mono(px, false));
            let value = c.fitted(value, Face::mono(px, *bold), room);
            c.text_at(right, y as i32, value, Face::mono(px, *bold), *color, shade, true);
        }
        StatRow::Line(text) => {
            let face = Face::mono(m.small_face, false);
            let text = c.fitted(text, face, right - left);
            c.text_at(left, y as i32, text, face, theme::MUTED, shade, false);
        }
        StatRow::Divider => c.fill_rect(m.pad, y + m.divider_at, w - m.pad, y + m.divider_at + line, theme::DIVIDER),
        StatRow::Bar { name, pieces, whole, mark, over, hover, .. } => {
            let (x0, x1) = (m.pad, w - m.pad);
            let whole = (*whole).max(1);
            let at_mark = x0 + ((*mark).min(whole) * u64::from(x1 - x0) / whole) as u32;
            c.fill_rect(x0, y, x1, y + m.graph, theme::GRAPH_BG);
            if *over {
                c.fill_rect(at_mark, y, x1, y + m.graph, OVER_BG);
            }
            let face = Face::mono(text_px(9, pct), true);
            for (i, (piece, &(at, end))) in pieces.iter().zip(&spans(pieces, whole, x0, x1)).enumerate() {
                // A line of the background between two parts.
                let right = if end - at > 2 { end - line.max(1) } else { end };
                c.fill_rect(at, y, right, y + m.graph, piece.color);
                if c.text_width(piece.name, face) + 2 <= (right - at) as i32 {
                    c.text_at(at as i32 + 2, y as i32, piece.name, face, theme::BG, 0, false);
                }
                // Under the mouse: a light line along its foot.
                if *hover == Some(i) {
                    c.fill_rect(at, y + m.graph - 2 * line, right, y + m.graph, theme::TEXT);
                }
            }
            if *mark > 0 && (*over || *mark < whole) {
                c.fill_rect(at_mark, y, (at_mark + line).min(x1), y + m.graph, theme::TEXT);
            }
            // Its name in the right corner, on a patch of the bar's
            // background; in the warning colour when the bar is too short for
            // its parts.
            let cut = pieces.iter().map(|p| p.amount).sum::<u64>() > whole;
            let patch = c.text_width(name, face).max(0) as u32 + 2 * line + 2;
            c.fill_rect(x1.saturating_sub(patch).max(x0), y, x1, y + (face.px() + 2 * line).min(m.graph), theme::GRAPH_BG);
            c.text_at(x1 as i32 - 2, y as i32, name, face, if cut { theme::CORAL } else { theme::TEXT }, 0, true);
        }
    }
}

/// The dark box with its border and the accents' gradient along its top.
fn ground(c: &mut Canvas, w: u32, height: u32, pct: u32) {
    c.clear(theme::BG);
    c.stroke_border(border(pct), height, theme::BORDER);
    c.shade((0.0, 0.0, w as f32, bar(pct) as f32), theme::PINK, theme::CYAN, 1.0, 1.0);
}

/// The stats panel's picture at `pct` percent.
fn render_stats(view: &View, pct: u32) -> Option<Canvas> {
    let m = stats_measures(pct);
    let places = stats_places(&view.rows, view.graphs.is_some(), &view.below, pct);
    let (w, height) = (m.width, places.height);
    let mut c = Canvas::new(w, height)?;
    let line = border(pct);
    ground(&mut c, w, height, pct);

    for (row, &y) in view.rows.iter().zip(&places.rows) {
        draw_row(&mut c, row, y, w, pct);
    }
    if let (Some(&first), false) = (places.graphs.first().or(places.below.first()), view.rows.is_empty()) {
        let at = first - m.divider + m.divider_at;
        c.fill_rect(m.pad, at, w - m.pad, at + line, theme::DIVIDER);
    }
    if let Some(history) = &view.graphs {
        let (x0, x1) = (m.pad, w - m.pad);
        let across = x1 - x0;
        for (i, &top) in places.graphs.iter().enumerate() {
            c.fill_rect(x0, top, x1, top + m.graph, theme::GRAPH_BG);
            let samples = history.get(i).map_or(&[][..], Vec::as_slice);
            for dx in 0..across {
                // The newest on the right; the whole history across the graph,
                // whatever its width.
                let back = ((across - 1 - dx) as usize * HISTORY) / across as usize;
                let Some(&value) = samples.len().checked_sub(1 + back).and_then(|k| samples.get(k)) else { continue };
                let high = (value.clamp(0.0, 1.0) * m.graph as f32).round() as u32;
                c.fill_rect(x0 + dx, top + m.graph - high, x0 + dx + 1, top + m.graph, GRAPH_COLOURS[i]);
            }
            // Its name in its corner, on a patch of the graph's background:
            // the bars under it are bright.
            let face = Face::mono(text_px(9, pct), true);
            let label = GRAPH_NAMES[i];
            let patch = c.text_width(label, face).max(0) as u32 + 2 * line + 2;
            c.fill_rect(x0, top, (x0 + patch).min(x1), top + (face.px() + 2 * line).min(m.graph), theme::GRAPH_BG);
            c.text_at(x0 as i32 + 2, top as i32, label, face, theme::TEXT, 0, false);
        }
    }
    for (row, &y) in view.below.iter().zip(&places.below) {
        draw_row(&mut c, row, y, w, pct);
    }
    Some(c)
}

/// The largest scale at most the picture's own whose box of `size(pct)`
/// fits an output `width` x `height` with its margin; none under half size.
fn fitting(width: u32, height: u32, size: impl Fn(u32) -> (u32, u32)) -> Option<u32> {
    let edge = 2 * margin(height);
    let mut pct = ui_scale(height);
    loop {
        let (w, h) = size(pct);
        if w + edge <= width && h + edge <= height {
            return Some(pct);
        }
        if pct <= 50 {
            return None;
        }
        pct -= 5;
    }
}

/// The stats panel's picture for an output `width` x `height`.
pub(super) fn picture(view: &View, width: u32, height: u32) -> Option<Picture> {
    let began = Instant::now();
    let pct = fitting(width, height, |pct| {
        (stats_measures(pct).width, stats_places(&view.rows, view.graphs.is_some(), &view.below, pct).height)
    })?;
    let picture = render_stats(view, pct).map(|c| c.picture());
    DRAWING_NS.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    picture
}

/// The bar under the graphs and its part at `mouse`, given in the box's own
/// pixels: which bar of `below`, counting bars only, and which part. `rows`,
/// `graphs` and `below` as the box is laid out at `pct` percent.
fn bar_hover(rows: &[StatRow], graphs: bool, below: &[StatRow], pct: u32, mouse: (u32, u32)) -> Option<(usize, usize)> {
    let m = stats_measures(pct);
    let places = stats_places(rows, graphs, below, pct);
    let bars = below.iter().zip(&places.below).filter_map(|(row, &top)| match row {
        StatRow::Bar { pieces, whole, .. } => Some((pieces, *whole, top)),
        _ => None,
    });
    bars.enumerate().find_map(|(i, (pieces, whole, top))| {
        if !(top..top + m.graph).contains(&mouse.1) {
            return None;
        }
        let part = spans(pieces, whole, m.pad, m.width - m.pad).iter().position(|&(at, end)| (at..end).contains(&mouse.0))?;
        Some((i, part))
    })
}

/// `below` with the part `hover` (which bar, counting bars only, which
/// part) marked and its line under its bar.
fn hovered(below: &[StatRow], hover: Option<(usize, usize)>) -> Vec<StatRow> {
    let mut out = Vec::with_capacity(below.len() + 1);
    let mut bars = 0;
    for row in below {
        let mut row = row.clone();
        let mut told = None;
        if let StatRow::Bar { pieces, unit, hover: mark, .. } = &mut row {
            if let Some((bar, part)) = hover
                && bar == bars
                && let Some(piece) = pieces.get(part)
            {
                *mark = Some(part);
                told = Some(detail(piece, *unit));
            }
            bars += 1;
        }
        out.push(row);
        out.extend(told);
    }
    out
}

/// The bar's part under the mouse in the panel `base` as it is placed now
/// (`was`: the part marked in it, whose line under its bar makes the box
/// taller): none while the pointer is hidden or off the box.
fn hover_now(base: &View, was: Option<(usize, usize)>) -> Option<(usize, usize)> {
    if !base.below.iter().any(|r| matches!(r, StatRow::Bar { .. })) || !super::cursor_showing() {
        return None;
    }
    let (width, height) = output_size();
    let below = hovered(&base.below, was);
    let graphs = base.graphs.is_some();
    let pct = fitting(width, height, |pct| (stats_measures(pct).width, stats_places(&base.rows, graphs, &below, pct).height))?;
    let (w, h) = (stats_measures(pct).width, stats_places(&base.rows, graphs, &below, pct).height);
    // Where `super::record` copies it: the left corner, unless the corner's
    // panel (F9) is there.
    let inset = margin(height);
    let corner = super::SLOTS[Place::Corner as usize].shown.load(Ordering::Acquire);
    let x = if corner { width.checked_sub(w + inset)? } else { inset };
    let (mx, my) = super::client_to_output(super::cursor_client()?, (width, height))?;
    let at = (mx.checked_sub(x)?, my.checked_sub(inset)?);
    if at.0 >= w || at.1 >= h {
        return None;
    }
    bar_hover(&base.rows, graphs, &below, pct, at)
}

// ---- the advisor ----

/// The lines [`advice`] may fill; the first start's two ([`FIRST_START`])
/// come under them.
const ADVICE_LINES: usize = 7;

/// How long the advisor is shown on the first start of a build, whether it
/// is asked for, and what it says then, below the advice.
const FIRST_START_FOR: Duration = Duration::from_secs(60);
const FIRST_START: [&str; 2] = [
    "SHOWN FOR 1 MINUTE ON THE FIRST START OF A NEW BUILD, TO SAY WHAT",
    "THE GAME IS DOING. KEEP IT ON WITH F2",
];

/// Whether this is the first start of this build here: its mark
/// (`<data>\advisor-shown\<build>`, the data folder `DARNER_DATA_DIR`, else
/// `%LOCALAPPDATA%\darner\data`) is written now, so the next start is not.
/// `DARNER_ADVISOR_FIRST=0`: never shown by itself.
fn first_start_of_build() -> bool {
    if std::env::var_os("DARNER_ADVISOR_FIRST").is_some_and(|v| v == "0") {
        return false;
    }
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let Some(home) = set("DARNER_DATA_DIR").or_else(|| set("LOCALAPPDATA").map(|base| base.join("darner").join("data"))) else {
        return false;
    };
    // The build: the version and when the program was written.
    let written = std::env::current_exe()
        .and_then(std::fs::metadata)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mark = home.join("advisor-shown").join(format!("{}-{written}", env!("CARGO_PKG_VERSION")));
    if mark.exists() {
        return false;
    }
    let _ = std::fs::create_dir_all(mark.parent().unwrap_or(&mark));
    // (Unwritten, it is shown again at the next start: no harm.)
    let _ = std::fs::write(&mark, "the performance advisor was shown on this build's first start\r\n");
    true
}

/// What a half second of play said, for [`advice`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sample {
    fps: f64,
    /// A frame's time, the card's busy part of it and the submitting thread's
    /// wait for the card.
    ms: f64,
    gpu_ms: f64,
    wait_ms: f64,
    /// Pipelines being made and queued, and draws a frame dropped for want
    /// of one.
    making: u64,
    dropped: f64,
    /// The card's memory in use, the layer's budget (`--card-budget` where
    /// lower) and the system's, in GB.
    vram: f64,
    budget: f64,
    windows_budget: f64,
    /// The frame-rate cap (0: none), ray tracing, the upscaler's mode, frames
    /// shown for each of the title's.
    cap: f64,
    rays: bool,
    upscaler: Option<&'static str>,
    framegen: u32,
    /// What Windows can still promise (RAM plus page file), in GB.
    commit_left: Option<f64>,
    /// The PC's memory shared with the card: in use and Windows' budget for
    /// it, in GB.
    shared: f64,
    shared_budget: f64,
}

/// At this share of its budget the memory shared with the card is called
/// nearly full.
const SHARED_FULL: f64 = 0.9;

/// Under this much RAM + page file left (GB), the advisor says so first:
/// allocations start to fail there and the run ends.
const COMMIT_LEFT_LOW_GB: f64 = 2.0;

/// The advisor's lines for `s`: a headline, then each cause with what helps.
fn advice(s: &Sample) -> Vec<String> {
    let mut out = vec![format!("{:.0} FPS  ({:.1} MS PER FRAME)", s.fps, s.ms)];
    let mut add = |what: String, help: &str| {
        if out.len() + 2 <= ADVICE_LINES {
            out.push(what);
            out.push(format!("  TRY: {help}"));
        }
    };
    let capped = s.cap > 0.0 && s.fps >= s.cap * 0.95;
    // Waits for the card count only while it is busy half the frame or more.
    let gpu = s.gpu_ms >= s.ms * 0.85 || (s.wait_ms >= s.ms * 0.25 && s.gpu_ms >= s.ms * 0.5);
    let gpu_help = if s.rays {
        "SET RAY TRACING TO OFF OR PICK A LOWER UPSCALER MODE IN F1 (RAY TRACING COSTS THE CARD)"
    } else if s.upscaler.is_none() {
        "TURN ON THE UPSCALER (DLSS OR FSR) IN F1"
    } else if matches!(s.upscaler, Some("QUALITY" | "DLAA")) {
        "SET THE UPSCALER MODE TO BALANCED OR PERFORMANCE IN F1"
    } else if s.framegen < 2 {
        "TURN ON FRAME GENERATION IN F1"
    } else {
        "PICK A LOWER UPSCALER MODE OR A SMALLER RESOLUTION IN F1"
    };
    if let Some(left) = s.commit_left.filter(|&left| left < COMMIT_LEFT_LOW_GB) {
        add(
            format!("WARNING: WINDOWS IS OUT OF MEMORY TO GIVE ({left:.1} GB RAM + PAGE FILE)"),
            "FREE ~30 GB OF DISK FOR THE PAGE FILE, OR CLOSE OTHER APPS",
        );
    }
    if s.shared_budget > 0.0 && s.shared >= s.shared_budget * SHARED_FULL {
        add(
            format!("WARNING: GPU SHARED MEMORY NEARLY FULL ({:.1} OF {:.1} GB)", s.shared, s.shared_budget),
            "LOWER TEXTURE DETAIL OR TURN OFF FRAME GENERATION IN F1",
        );
    }
    let gpu_line = |lead: &str| format!("{lead} YOUR GPU IS FULLY BUSY ({:.0} OF EVERY {:.0} MS)", s.gpu_ms, s.ms);
    if s.making > 0 {
        // The processor is making them: what it says of the CPU then is the
        // compiling.
        add(
            format!("LIMIT: {} SHADERS STILL COMPILING (STUTTER, MISSING OBJECTS)", s.making),
            "WAIT, IT CLEARS BY ITSELF. RUN THE PRELOAD BEFORE PLAYING",
        );
        if gpu {
            add(gpu_line("ALSO:"), gpu_help);
        }
    } else if capped {
        add(format!("LIMIT: THE FRAME RATE CAP ({:.0} FPS)", s.cap), "RAISE THE FRAME-RATE CAP IN F1");
    } else if gpu {
        add(gpu_line("LIMIT:"), gpu_help);
    } else {
        let help = if s.framegen < 2 {
            "TURN ON FRAME GENERATION IN F1. LOWER GRAPHICS WILL NOT HELP"
        } else {
            "CLOSE BACKGROUND APPS. LOWER GRAPHICS WILL NOT HELP"
        };
        let idle = (s.ms - s.gpu_ms).max(0.0);
        add(format!("LIMIT: YOUR CPU (THE GPU WAITS {idle:.0} OF EVERY {:.0} MS)", s.ms), help);
    }
    if s.windows_budget > 0.0 && s.vram >= s.windows_budget * 0.97 {
        add(
            format!("ALSO: WINDOWS VRAM BUDGET NEARLY FULL ({:.1} OF {:.1} GB)", s.vram, s.windows_budget),
            "LOWER TEXTURE DETAIL IN F1 OR CLOSE APPS THAT USE THE GPU",
        );
    } else if s.budget > 0.0 && s.budget < s.windows_budget && s.vram >= s.budget * 0.97 {
        add(
            format!("ALSO: NEAR THE VRAM LIMIT ({:.1} OF {:.1} GB)", s.vram, s.budget),
            "RAISE --card-budget, OR LOWER TEXTURE DETAIL IN F1",
        );
    }
    if s.making == 0 && s.dropped >= 1.0 {
        add(
            format!("NOTE: {:.0} DRAWS SKIPPED, THEIR SHADERS CANNOT BE CONVERTED YET", s.dropped),
            "NOTHING ON YOUR SIDE. A LATER BUILD FIXES THESE",
        );
    }
    out
}

/// The advisor's sampling.
struct Advisor {
    since: Instant,
    frames: u32,
    /// The first start of this build ([`first_start_of_build`]): shown for
    /// [`FIRST_START_FOR`] from its first lines, whether it is asked for.
    first: bool,
    first_since: Option<Instant>,
}

impl Advisor {
    fn new() -> Advisor {
        let first = first_start_of_build();
        if !first {
            FIRST_OVER.store(true, Ordering::Release);
        }
        Advisor { since: Instant::now(), frames: 0, first, first_since: None }
    }

    /// Whether it is shown now: asked for, or the first start's minute.
    fn on(&self) -> bool {
        advisor_shown().load(Ordering::Acquire) || self.first
    }

    fn end_first(&mut self) {
        self.first = false;
        FIRST_OVER.store(true, Ordering::Release);
    }

    /// A frame was presented: the lines to show when they are due
    /// (`Some(Some)`), `Some(None)` when it is to be hidden.
    fn frame(&mut self) -> Option<Option<Vec<String>>> {
        if self.first_since.is_some_and(|at| at.elapsed() >= FIRST_START_FOR) {
            self.end_first();
            if !self.on() {
                self.frames = 0;
                return Some(None);
            }
        }
        if !self.on() {
            self.frames = 0;
            return None;
        }
        let now = Instant::now();
        if self.frames == 0 {
            self.since = now;
        }
        self.frames += 1;
        let elapsed = now - self.since;
        if elapsed < EVERY || self.frames < 2 {
            return None;
        }
        let frames = f64::from(self.frames - 1);
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let f = figures();
        let busy = f.map_or(0.0, |f| f[BUSY]);
        let host = crate::host::host();
        let [_, shared] = host.and_then(|h| h.video_memory_groups()).unwrap_or_default();
        let card = crate::cardmem::figures();
        let cap = match crate::frame::rate_cap() {
            0 | 1000.. => 0.0,
            rate => f64::from(rate),
        };
        let each = crate::dlssfg::generated_each();
        let sample = Sample {
            fps: 1e3 / ms.max(0.001),
            ms,
            gpu_ms: ms * busy / 100.0,
            wait_ms: f.map_or(0.0, |f| f[WAIT]),
            making: crate::pipeline::host_counts()[3],
            dropped: f.map_or(0.0, |f| f[DROPPED]),
            vram: card.map_or(0.0, |c| gb(c.used)),
            budget: card.map_or(0.0, |c| gb(c.budget)),
            windows_budget: card.map_or(0.0, |c| gb(c.system)),
            cap,
            rays: crate::rt::hardware(),
            upscaler: upscaling(output_size()).map(|(_, _, mode)| mode),
            framegen: if crate::dlssfg::running().is_some() && each > 0 { each + 1 } else { 1 },
            commit_left: Some(gb(commit_left())),
            shared: gb(shared[1]),
            shared_budget: gb(shared[0]),
        };
        let mut lines = advice(&sample);
        lines.truncate(ADVICE_LINES);
        if self.first && !advisor_shown().load(Ordering::Acquire) {
            lines.extend(FIRST_START.map(str::to_owned));
        }
        if self.first && self.first_since.is_none() {
            self.first_since = Some(now);
        }
        (self.since, self.frames) = (now, 1);
        Some(Some(lines))
    }
}

/// The measures of the advisor: the text's left edge, its first line's top,
/// its size and its step down.
fn advisor_measures(pct: u32) -> (u32, u32, u32, u32) {
    let lp = layout_scale(pct);
    (s(14, lp), bar(pct) + s(8, lp), text_px(12, pct), s(17, lp))
}

/// The advisor's size at `pct` percent for `lines` lines.
fn advisor_size(lines: usize, pct: u32) -> (u32, u32) {
    let lp = layout_scale(pct);
    let (_, top, _, step) = advisor_measures(pct);
    (s(610, lp), top + lines.max(1) as u32 * step + s(6, lp))
}

/// How an advisor's line is drawn: the headline, what limits, what helps, a
/// note, the rest.
fn advice_look(index: usize, line: &str) -> (Rgb, bool) {
    if index == 0 {
        (theme::CYAN, true)
    } else if line.starts_with("LIMIT:") || line.starts_with("ALSO:") {
        (theme::CORAL, true)
    } else if line.trim_start().starts_with("TRY:") {
        (theme::MINT, false)
    } else if line.starts_with("NOTE:") {
        (theme::AMBER, false)
    } else {
        (theme::MUTED, false)
    }
}

/// The advisor's picture at `pct` percent: as high as its lines.
fn render_advisor(lines: &[String], pct: u32) -> Option<Canvas> {
    let (w, height) = advisor_size(lines.len(), pct);
    let mut c = Canvas::new(w, height)?;
    let (left, top, px, step) = advisor_measures(pct);
    ground(&mut c, w, height, pct);
    for (i, line) in lines.iter().enumerate() {
        let (color, bold) = advice_look(i, line);
        let face = Face::mono(px, bold);
        let line = c.fitted(line, face, (w - 2 * left) as i32);
        c.text_at(left as i32, (top + i as u32 * step) as i32, line, face, color, shadow(pct), false);
    }
    Some(c)
}

/// The advisor's picture for an output `width` x `height`.
pub(super) fn advice_picture(lines: &[String], width: u32, height: u32) -> Option<Picture> {
    let pct = fitting(width, height, |pct| advisor_size(lines.len(), pct))?;
    render_advisor(lines, pct).map(|c| c.picture())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vram_bar_goes_largest_first() {
        let p = |name, amount| Piece { name, full: name, amount, color: theme::TEXT };
        let out = largest_first(vec![p("A", 200 << 20), p("B", 10 << 20), p("C", 900 << 20)], PIECE_LEAST);
        assert_eq!(out.iter().map(|p| p.name).collect::<Vec<_>>(), ["C", "A", OTHER]);
    }

    #[test]
    fn the_advisor_names_what_limits_the_frame_rate() {
        let base = Sample { fps: 30.0, ms: 33.3, upscaler: Some("BALANCED"), framegen: 1, ..Sample::default() };
        let gpu = advice(&Sample { gpu_ms: 32.0, ..base });
        assert!(gpu[1].starts_with("LIMIT: YOUR GPU"), "{gpu:?}");
        let cpu = advice(&Sample { gpu_ms: 10.0, ..base });
        assert!(cpu[1].starts_with("LIMIT: YOUR CPU"), "{cpu:?}");
        let capped = advice(&Sample { cap: 30.0, gpu_ms: 10.0, ..base });
        assert!(capped[1].starts_with("LIMIT: THE FRAME RATE CAP"), "{capped:?}");
        let making = advice(&Sample { making: 12, ..base });
        assert!(making[1].contains("12 SHADERS"), "{making:?}");
    }

    #[test]
    fn modes_are_named_by_their_scale() {
        assert_eq!(upscaler_mode(0.667), "QUALITY");
        assert_eq!(upscaler_mode(0.5), "PERFORMANCE");
        assert_eq!(upscaler_mode(0.34), "ULTRA PERFORMANCE");
    }
}
