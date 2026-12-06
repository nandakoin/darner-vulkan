//! `darner play`'s preload window: before the title starts, the pipelines the
//! title created in earlier runs are made, with a window that says how far
//! it is, about how long it still takes, and two buttons: Play now (the
//! title starts; what is not made yet is made beside it and on demand) or
//! Quit. Ported from Darner's apps/darner/src/preload_ui.rs (its window, in
//! the project's colours) and play.rs (`preload`, its done mark).
//!
//! The work is the layer's own warm-up (`darner_gpu::pipeline`, `make.rs`):
//! the list of the title's creations of earlier runs (`created.rs`) is
//! queued for its pipeline workers, which translate each shader through the
//! shader cache and make each host pipeline once for its blob on disk
//! (`blobs.rs`), exactly as the title's first creation would have them
//! made; only now it happens before the title, not while it is held at its
//! menu with a bar across the top. The window reads the workers' counts.
//!
//! Not ported from Darner, as they exist for its own pipeline book: the
//! separate preload process and its lines (`darner preload`), its load
//! limit and pause (`preload_gate`), the record of a stopped preload
//! (`preload_resume`: here every pipeline made is on disk at once, and the
//! next preload passes over it) and the choice of pipelines (`preload_scope`:
//! the list here is the title's whole set).
//!
//! - The window shows when the list names pipelines and no preload of this
//!   program's build, this title build, this graphics driver and this
//!   translator finished since (a mark beside the list, [`MARK`]), or the
//!   list has grown by more than [`GROWN`] since. Otherwise the listed
//!   pipelines are made beside the title from its start, with no window.
//! - `DARNER_PRELOAD=0`: no window; `DARNER_PRELOAD=1`: the window whatever the
//!   mark says.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use darner_hle::modules::d3d12x as pipelines;

/// The mark of a finished preload, in the pipelines' cache folder: this
/// program's build, the title's build, the graphics driver, the size of
/// the list it made and the translator's key, a line each.
const MARK: &str = "preloaded.txt";

/// List growth since the mark that is made beside the title with no window:
/// the tens of creations a run of play adds (a few hundred bytes each).
const GROWN: u64 = 512 * 1024;

/// `darner play` asked for the preload ([`ask`]); other commands start the
/// title as before.
static ASKED: AtomicBool = AtomicBool::new(false);

/// Called by `darner play`: the start shows the preload window before the
/// title if it is needed ([`before_title`]).
pub(crate) fn ask() {
    ASKED.store(true, Ordering::Relaxed);
}

/// What `DARNER_PRELOAD` says: `Some(false)` no window, `Some(true)` the window
/// always, `None` the window when the mark asks for it.
fn switch() -> Option<bool> {
    match std::env::var("DARNER_PRELOAD").ok()?.trim() {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Called by the run once the title is mapped, bound and hooked, right before
/// its main thread starts (`run.rs`), so that every translation is made with
/// the run's own settings. With `darner play` the listed pipelines are queued
/// now; the window shows while they are made, if they need it. Quit ends the
/// process here.
pub(crate) fn before_title(title_hash: &str) {
    if !ASKED.load(Ordering::Relaxed) {
        return;
    }
    let listed = pipelines::listed_bytes();
    let mark = pipelines::pipeline_cache_dir().map(|dir| dir.join(MARK));
    pipelines::preload_listed();
    // The translator's key makes the host device if it is not made yet, so
    // it is asked for once preload_listed has set what a host failure does;
    // not with nothing listed, where no window shows and no mark is written.
    let translator = if listed > 0 {
        pipelines::translator_key()
    } else {
        String::new()
    };
    let this = Mark {
        build: crate::play::BUILD.to_owned(),
        title: title_hash.to_owned(),
        driver: driver(),
        listed,
        translator,
    };
    let window = match switch() {
        _ if listed == 0 => false,
        Some(asked) => asked,
        None => !mark.as_deref().and_then(Mark::read).is_some_and(|done| done.covers(&this)),
    };
    if !window {
        if listed > 0 {
            println!("pipelines      preloaded before; any new ones are made beside the title");
        }
        pipelines::preload_title_starts();
        return;
    }
    println!("pipelines      preloading the title's pipelines before it starts (Play now starts it at once)");
    let began = Instant::now();
    let minutes = || format!("{:.1}", began.elapsed().as_secs_f64() / 60.0);
    match run() {
        Outcome::Finished => {
            if let Some(mark) = &mark
                && let Err(e) = this.record(mark, !pipelines::no_warmup())
            {
                println!("Could not record the completed preload ({}): {e}", mark.display());
            }
            println!("Pipelines preloaded in {} min. Starting the title.", minutes());
        }
        Outcome::PlayNow => println!(
            "The preload was stopped to play after {} min; what it made is kept, the rest is made beside the title.",
            minutes()
        ),
        Outcome::Quit => {
            // What the workers made and the blob writer still holds goes to disk first.
            pipelines::save_pipeline_cache();
            println!("The preload was stopped; what it made is kept. Not starting the title.");
            std::process::exit(0);
        }
    }
    pipelines::preload_title_starts();
}

/// What a finished preload covered ([`MARK`]).
#[derive(Debug, PartialEq, Eq)]
struct Mark {
    build: String,
    title: String,
    driver: String,
    listed: u64,
    /// The translator's key (`darner_gpu::shader_cache::translator_key`):
    /// the build's name does not tell translators apart (every build with
    /// no release tag behind it is named `DEFAULT_BUILD_NAME`, in
    /// `apps/darner/build.rs`), nor the translation switches a run sets.
    translator: String,
}

impl Mark {
    fn read(path: &Path) -> Option<Mark> {
        Mark::parse(&std::fs::read_to_string(path).ok()?)
    }

    fn parse(text: &str) -> Option<Mark> {
        let mut lines = text.lines().map(str::trim);
        Some(Mark {
            build: lines.next()?.to_owned(),
            title: lines.next()?.to_owned(),
            driver: lines.next()?.to_owned(),
            listed: lines.next()?.parse().ok()?,
            translator: lines.next()?.to_owned(),
        })
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        let text = format!(
            "{}\n{}\n{}\n{}\n{}\n",
            self.build, self.title, self.driver, self.listed, self.translator
        );
        path.parent().map_or(Ok(()), std::fs::create_dir_all)?;
        std::fs::write(path, text)
    }

    /// Records a finished preload at `path`, if the layer made the listed
    /// pipelines (`warm_up`). With `DARNER_NO_WARMUP=1` it queues none, the
    /// preload ends at once with none made, and a mark would keep the
    /// window from the next runs, which do make them.
    fn record(&self, path: &Path, warm_up: bool) -> std::io::Result<()> {
        if !warm_up {
            return Ok(());
        }
        self.write(path)
    }

    /// Whether this finished preload leaves nothing for a window to do at
    /// `now`: the same program, title, driver and translator, and the list
    /// grown by no more than [`GROWN`]. A new translator translates anew,
    /// and a new driver refuses the blobs of the old one.
    fn covers(&self, now: &Mark) -> bool {
        self.build == now.build
            && self.title == now.title
            && self.driver == now.driver
            && now.listed <= self.listed.saturating_add(GROWN)
            && self.translator == now.translator
    }
}

/// The first adapter's vendor, device and user-mode driver version (the
/// adapter the layer makes its device on); empty when it cannot be told.
fn driver() -> String {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIDevice, IDXGIFactory1};
    use windows::core::Interface;
    // SAFETY: plain calls on objects made here.
    unsafe {
        let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory1>().and_then(|f| f.EnumAdapters1(0)) else {
            return String::new();
        };
        let ids = adapter.GetDesc1().map(|d| format!("{:04x}:{:04x}", d.VendorId, d.DeviceId)).unwrap_or_default();
        let version = adapter.CheckInterfaceSupport(&IDXGIDevice::IID).map(|v| v as u64).unwrap_or(0);
        let part = |shift: u32| (version >> shift) & 0xFFFF;
        format!("{ids} {}.{}.{}.{}", part(48), part(32), part(16), part(0))
    }
}

/// How the window ended.
enum Outcome {
    /// Every listed pipeline is made (or there was no window to show).
    Finished,
    /// "Play now": the title starts; the rest is made beside it.
    PlayNow,
    /// The window was closed or "Quit" pressed: the title is not started.
    Quit,
}

/// The steps, as the window names them: the list read and queued, then the
/// pipelines made.
const STEPS: [&str; 2] = ["Reading the list of pipelines", "Building pipelines"];

/// A count standing still this long gets a note.
const STILL_AFTER: Duration = Duration::from_secs(60);

#[derive(Clone)]
struct Progress {
    /// 0 before the first reading, then 1 or 2 ([`STEPS`]).
    step: usize,
    done: u64,
    total: u64,
    /// When the step's first count came, for the time left.
    since: Option<Instant>,
    /// `done` at `since`: made before it (while the list was read and queued, or in step 2
    /// before its first poll), so not in the pace.
    done_at_since: u64,
    /// When the step began, for the time in it.
    step_since: Option<Instant>,
    /// When the count last changed.
    changed: Option<Instant>,
}

impl Progress {
    const NEW: Progress = Progress { step: 0, done: 0, total: 0, since: None, done_at_since: 0, step_since: None, changed: None };
}

static PROGRESS: Mutex<Progress> = Mutex::new(Progress::NEW);
/// Every listed pipeline is made.
static ENDED: AtomicBool = AtomicBool::new(false);
/// 0: nothing chosen; 1: play now; 2: quit.
static CHOICE: AtomicU8 = AtomicU8::new(0);
/// The button under the pointer: 0 none, 1 play now, 2 quit.
static HOVER: AtomicU8 = AtomicU8::new(0);

fn progress() -> Progress {
    PROGRESS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The layer's counts into the window's progress (every 250 ms, from its timer).
fn update() {
    let now = Instant::now();
    let counts = pipelines::preload_progress();
    let mut p = PROGRESS.lock().unwrap_or_else(|e| e.into_inner());
    let step = if counts.listed { 2 } else { 1 };
    if p.step != step {
        p.since = None;
        p.step_since = Some(now);
        p.changed = Some(now);
    }
    if p.since.is_none() && counts.made > 0 && step == 2 {
        p.since = Some(now);
        p.done_at_since = counts.made;
    }
    if (p.done, p.total) != (counts.made, counts.of) {
        p.changed = Some(now);
    }
    (p.step, p.done, p.total) = (step, counts.made, counts.of);
    if counts.done() {
        ENDED.store(true, Ordering::Relaxed);
    }
}

/// `n` with a comma every three digits.
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// "about 32 min left" from the step's own pace, once there is enough of it to go by:
/// those made since its first count over the time since, not those made before it.
fn time_left(p: &Progress, now: Instant) -> Option<String> {
    let secs = now.duration_since(p.since?).as_secs_f64();
    let made = p.done.saturating_sub(p.done_at_since);
    if secs < 8.0 || made == 0 || p.total <= p.done {
        return None;
    }
    let left = secs * (p.total - p.done) as f64 / made as f64;
    Some(if left < 90.0 { "about a minute left".to_owned() } else { format!("about {:.0} min left", left / 60.0) })
}

/// "7:05" or "1:02:09".
fn clock(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

/// The line naming what the preload is doing; after [`STILL_AFTER`] without a
/// new count, a pipeline in the making is said to be slow, not stuck.
fn activity_line(p: &Progress, now: Instant) -> String {
    match p.step {
        0 => String::new(),
        1 => "Reading the pipelines the title made in earlier runs.".to_owned(),
        _ => match p.changed.map(|c| now.duration_since(c)).filter(|quiet| *quiet >= STILL_AFTER) {
            Some(quiet) => format!("Still working: no new count for {} s. Large pipelines take a while.", quiet.as_secs()),
            None => "Making pipelines. A slow one can take seconds.".to_owned(),
        },
    }
}

/// The lines of the window for `p`: the step with the time in it, the count
/// under the bar, and what it is doing.
fn lines(p: &Progress, now: Instant) -> (String, String, String) {
    let activity = activity_line(p, now);
    if p.step == 0 {
        return ("Getting started".to_owned(), "Reading what is already made".to_owned(), activity);
    }
    let mut step = format!("Step {} of {}: {}", p.step, STEPS.len(), STEPS[p.step - 1]);
    if let Some(began) = p.step_since {
        step = format!("{step}  ({} in this step)", clock(now.duration_since(began).as_secs()));
    }
    if p.total == 0 {
        return (step, "Counting".to_owned(), activity);
    }
    let mut count = format!("{} of {} pipelines  ({} %)", grouped(p.done), grouped(p.total), p.done * 100 / p.total);
    if p.step == 1 {
        count.push_str(" so far");
    } else if let Some(left) = time_left(p, now) {
        count.push_str("  ");
        count.push_str(&left);
    }
    (step, count, activity)
}

/// Shows the window until every listed pipeline is made or the player
/// chooses. Without a window (none could be made) it waits for the end.
fn run() -> Outcome {
    *PROGRESS.lock().unwrap_or_else(|e| e.into_inner()) = Progress::NEW;
    ENDED.store(false, Ordering::Relaxed);
    CHOICE.store(0, Ordering::Relaxed);
    update();
    if !ENDED.load(Ordering::Relaxed) {
        window::show();
    }
    match CHOICE.load(Ordering::Relaxed) {
        1 => Outcome::PlayNow,
        2 => Outcome::Quit,
        _ => Outcome::Finished,
    }
}

mod window {
    use super::{CHOICE, ENDED, HOVER, Ordering, lines, progress, update};
    use std::time::Instant;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{
        BeginPaint, BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreateSolidBrush, DeleteDC, DeleteObject,
        DrawTextW, EndPaint, FillRect, FrameRect, HDC, InvalidateRect, PAINTSTRUCT, SRCCOPY, SelectObject, SetBkMode,
        SetTextColor,
    };
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::HiDpi::GetDpiForSystem;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        AdjustWindowRect, CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
        GetClientRect, GetMessageW, GetSystemMetrics, IDC_ARROW, KillTimer, LoadCursorW, LoadIconW, MSG, PostQuitMessage,
        RegisterClassExW, SM_CXSCREEN, SM_CYSCREEN, SW_SHOW, SetForegroundWindow, SetTimer, ShowWindow, TranslateMessage,
        WM_CLOSE, WM_DESTROY, WM_ERASEBKGND, WM_KEYDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_TIMER, WNDCLASSEXW,
        WS_CAPTION, WS_MINIMIZEBOX, WS_SYSMENU,
    };

    /// The client area at 96 dots an inch.
    const SIZE: (i32, i32) = (600, 276);
    const MARGIN: i32 = 26;
    /// Play now and Quit, at 96 dots an inch: left, top, right, bottom.
    const PLAY: [i32; 4] = [SIZE.0 - MARGIN - 160, 226, SIZE.0 - MARGIN, 262];
    const QUIT: [i32; 4] = [SIZE.0 - MARGIN - 160 - 12 - 96, 226, SIZE.0 - MARGIN - 160 - 12, 262];
    const DT_LEFT: u32 = 0x0;
    const DT_CENTER: u32 = 0x1;
    const DT_RIGHT: u32 = 0x2;
    const DT_VCENTER: u32 = 0x4;
    const DT_SINGLELINE: u32 = 0x20;
    const DT_NOPREFIX: u32 = 0x800;
    const VK_RETURN: usize = 0x0D;

    const fn rgb(r: u32, g: u32, b: u32) -> u32 {
        r | g << 8 | b << 16
    }
    const BACK: u32 = rgb(13, 20, 15);
    const TRACK: u32 = rgb(30, 42, 34);
    const GREEN: u32 = rgb(84, 210, 58);
    const GREEN_HOT: u32 = rgb(120, 232, 92);
    const WHITE: u32 = rgb(240, 246, 241);
    const SOFT: u32 = rgb(160, 182, 167);
    const DIM: u32 = rgb(122, 142, 128);
    const EDGE: u32 = rgb(70, 92, 76);
    const INK: u32 = rgb(8, 22, 10);

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn dpi() -> i32 {
        // SAFETY: a plain query.
        (unsafe { GetDpiForSystem() } as i32).max(96)
    }

    fn scaled(v: i32) -> i32 {
        v * dpi() / 96
    }

    fn rect(at: [i32; 4]) -> RECT {
        RECT { left: scaled(at[0]), top: scaled(at[1]), right: scaled(at[2]), bottom: scaled(at[3]) }
    }

    /// The button at a point of the client area (pixels): 1 play now, 2 quit, 0 none.
    fn button_at(x: i32, y: i32) -> u8 {
        let inside = |r: RECT| x >= r.left && x < r.right && y >= r.top && y < r.bottom;
        if inside(rect(PLAY)) {
            1
        } else if inside(rect(QUIT)) {
            2
        } else {
            0
        }
    }

    /// # Safety
    /// `dc` is a device context to draw into.
    unsafe fn fill(dc: HDC, r: &RECT, colour: u32) {
        unsafe {
            let brush = CreateSolidBrush(colour);
            FillRect(dc, r, brush);
            DeleteObject(brush);
        }
    }

    /// # Safety
    /// `dc` is a device context to draw into.
    unsafe fn text(dc: HDC, what: &str, at: [i32; 4], size: i32, weight: i32, colour: u32, format: u32) {
        unsafe {
            let face = wide("Segoe UI");
            let font = CreateFontW(-scaled(size), 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 5, 0, face.as_ptr());
            let old = SelectObject(dc, font);
            SetTextColor(dc, colour);
            let mut r = rect(at);
            let w = wide(what);
            DrawTextW(dc, w.as_ptr(), -1, &mut r, format | DT_SINGLELINE | DT_NOPREFIX);
            SelectObject(dc, old);
            DeleteObject(font);
        }
    }

    /// # Safety
    /// `dc` is a device context the size of the client area.
    unsafe fn paint(dc: HDC, client: &RECT) {
        let p = progress();
        let (step, count, activity) = lines(&p, Instant::now());
        let hover = HOVER.load(Ordering::Relaxed);
        unsafe {
            fill(dc, client, BACK);
            // A green line along the top, the project's colour.
            fill(dc, &RECT { left: 0, top: 0, right: client.right, bottom: scaled(3) }, GREEN);
            SetBkMode(dc, 1);
            let right = SIZE.0 - MARGIN;
            text(dc, "Preparing shaders", [MARGIN, 20, right, 52], 24, 600, WHITE, DT_LEFT);
            text(dc, &darner_hle::build::label(), [MARGIN, 30, right, 50], 13, 400, DIM, DT_RIGHT);
            text(dc, &step, [MARGIN, 58, right, 80], 15, 400, SOFT, DT_LEFT);
            let bar = rect([MARGIN, 92, right, 104]);
            fill(dc, &bar, TRACK);
            if p.total > 0 {
                let width = i64::from(bar.right - bar.left) * p.done.min(p.total) as i64 / p.total as i64;
                fill(dc, &RECT { right: bar.left + width as i32, ..bar }, GREEN);
            }
            text(dc, &count, [MARGIN, 114, right, 136], 15, 400, WHITE, DT_LEFT);
            text(dc, &activity, [MARGIN, 138, right, 158], 13, 400, SOFT, DT_LEFT);
            text(dc, "Built once, so the game does not stop to make them while you play.", [MARGIN, 172, right, 192], 13, 400, DIM, DT_LEFT);
            text(dc, "Play now keeps what is built; the rest is made as the game needs it.", [MARGIN, 192, right, 212], 13, 400, DIM, DT_LEFT);
            let play = rect(PLAY);
            fill(dc, &play, if hover == 1 { GREEN_HOT } else { GREEN });
            text(dc, "Play now", PLAY, 15, 600, INK, DT_CENTER | DT_VCENTER);
            let quit = rect(QUIT);
            if hover == 2 {
                fill(dc, &quit, TRACK);
            }
            let edge = CreateSolidBrush(EDGE);
            FrameRect(dc, &quit, edge);
            DeleteObject(edge);
            text(dc, "Quit", QUIT, 15, 400, SOFT, DT_CENTER | DT_VCENTER);
        }
    }

    unsafe extern "system" fn proc(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        let point = || ((lparam & 0xFFFF) as i16 as i32, (lparam >> 16 & 0xFFFF) as i16 as i32);
        unsafe {
            match message {
                WM_ERASEBKGND => return 1,
                WM_PAINT => {
                    let mut ps: PAINTSTRUCT = std::mem::zeroed();
                    let dc = BeginPaint(hwnd, &mut ps);
                    let mut client: RECT = std::mem::zeroed();
                    GetClientRect(hwnd, &mut client);
                    // Drawn off screen and copied over, so nothing flickers.
                    let mem = CreateCompatibleDC(dc);
                    let bitmap = CreateCompatibleBitmap(dc, client.right, client.bottom);
                    let old = SelectObject(mem, bitmap);
                    paint(mem, &client);
                    BitBlt(dc, 0, 0, client.right, client.bottom, mem, 0, 0, SRCCOPY);
                    SelectObject(mem, old);
                    DeleteObject(bitmap);
                    DeleteDC(mem);
                    EndPaint(hwnd, &ps);
                    return 0;
                }
                WM_TIMER => {
                    update();
                    if ENDED.load(Ordering::Relaxed) {
                        DestroyWindow(hwnd);
                    } else {
                        InvalidateRect(hwnd, std::ptr::null(), 0);
                    }
                    return 0;
                }
                WM_MOUSEMOVE => {
                    let (x, y) = point();
                    let over = button_at(x, y);
                    if HOVER.swap(over, Ordering::Relaxed) != over {
                        InvalidateRect(hwnd, std::ptr::null(), 0);
                    }
                    return 0;
                }
                WM_LBUTTONUP => {
                    let (x, y) = point();
                    let pressed = button_at(x, y);
                    if pressed != 0 {
                        CHOICE.store(pressed, Ordering::Relaxed);
                        DestroyWindow(hwnd);
                    }
                    return 0;
                }
                WM_KEYDOWN if wparam == VK_RETURN => {
                    CHOICE.store(1, Ordering::Relaxed);
                    DestroyWindow(hwnd);
                    return 0;
                }
                WM_CLOSE => {
                    CHOICE.store(2, Ordering::Relaxed);
                    DestroyWindow(hwnd);
                    return 0;
                }
                WM_DESTROY => {
                    KillTimer(hwnd, 1);
                    PostQuitMessage(0);
                    return 0;
                }
                _ => {}
            }
            DefWindowProcW(hwnd, message, wparam, lparam)
        }
    }

    /// Shows the window and returns once it is gone: the preload ended, or a
    /// choice was made. Without a window it waits for the preload's end.
    pub(super) fn show() {
        // SAFETY: a window of our own class on this thread, with its message loop.
        let made = unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let class = wide("DarnerPreload");
            let wc = WNDCLASSEXW {
                cbSize: size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(proc),
                hInstance: instance,
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                // The program's own icon, where it has one.
                hIcon: LoadIconW(instance, std::ptr::without_provenance(1)),
                lpszClassName: class.as_ptr(),
                ..std::mem::zeroed()
            };
            RegisterClassExW(&wc);
            let style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
            let mut r = RECT { left: 0, top: 0, right: scaled(SIZE.0), bottom: scaled(SIZE.1) };
            AdjustWindowRect(&mut r, style, 0);
            let (w, h) = (r.right - r.left, r.bottom - r.top);
            let (x, y) = ((GetSystemMetrics(SM_CXSCREEN) - w) / 2, (GetSystemMetrics(SM_CYSCREEN) - h) / 2);
            let title = wide(&format!("Darner {}", darner_hle::build::label()));
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                style,
                x.max(0),
                y.max(0),
                w,
                h,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                println!("(The preload's window could not be made: {}. It goes on here.)", std::io::Error::last_os_error());
            } else {
                SetTimer(hwnd, 1, 250, None);
                ShowWindow(hwnd, SW_SHOW);
                SetForegroundWindow(hwnd);
                let mut msg: MSG = std::mem::zeroed();
                while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            !hwnd.is_null()
        };
        if !made {
            while !ENDED.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(200));
                update();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(listed: u64) -> Mark {
        Mark {
            build: "v1".into(),
            title: "abc".into(),
            driver: "10de:2684 32.0.15.6094".into(),
            listed,
            translator: "aaaa".into(),
        }
    }

    #[test]
    fn a_mark_reads_back_and_covers_small_growth_only() {
        let dir = std::env::temp_dir().join(format!("darner-preload-test-{}", std::process::id()));
        let path = dir.join(MARK);
        mark(1000).write(&path).unwrap();
        let read = Mark::read(&path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(read, mark(1000));
        assert!(read.covers(&mark(1000)));
        assert!(read.covers(&mark(1000 + GROWN)));
        assert!(!read.covers(&mark(1001 + GROWN)));
        assert!(!read.covers(&Mark { driver: "other".into(), ..mark(1000) }));
        assert!(!read.covers(&Mark { build: "v2".into(), ..mark(1000) }));
    }

    #[test]
    fn a_new_translator_preloads_again() {
        // The same build name, title, driver and list (every untagged build
        // is named DEFAULT_BUILD_NAME): only the translator's key differs.
        let done = Mark::parse("v1\nabc\ndrv\n1000\naaaa\n").unwrap();
        assert!(done.covers(&Mark::parse("v1\nabc\ndrv\n1000\naaaa\n").unwrap()));
        assert!(!done.covers(&Mark::parse("v1\nabc\ndrv\n1000\nbbbb\n").unwrap()));
        // A mark with no key, as builds before it wrote, covers nothing.
        assert_eq!(Mark::parse("v1\nabc\ndrv\n1000\n"), None);
    }

    #[test]
    fn a_preload_with_the_warm_up_off_leaves_no_mark() {
        let dir = std::env::temp_dir().join(format!("darner-preload-off-{}", std::process::id()));
        let path = dir.join(MARK);
        let _ = std::fs::remove_dir_all(&dir);
        mark(1000).record(&path, false).unwrap();
        let marked_when_off = path.exists();
        mark(1000).record(&path, true).unwrap();
        let read = Mark::read(&path);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!marked_when_off, "no mark when the warm-up made nothing");
        assert_eq!(read, Some(mark(1000)));
    }

    #[test]
    fn the_window_says_how_far_and_how_long() {
        assert_eq!(grouped(83559), "83,559");
        assert_eq!(clock(3729), "1:02:09");
        let now = Instant::now();
        assert_eq!(lines(&Progress::NEW, now).0, "Getting started");
        let since = now.checked_sub(Duration::from_secs(600));
        let p = Progress { step: 2, done: 21000, total: 84000, since, ..Progress::NEW };
        let (step, count, _) = lines(&p, now);
        assert_eq!(step, "Step 2 of 2: Building pipelines");
        assert_eq!(count, "21,000 of 84,000 pipelines  (25 %)  about 30 min left");
    }

    #[test]
    fn the_time_left_leaves_out_what_was_made_before_its_first_count() {
        // 2,000 made while the list was read, 1,000 in the 600 s since: 81,000 left
        // at 1,000 per 600 s is 810 min, not the 270 min of 3,000 per 600 s.
        let now = Instant::now();
        let since = now.checked_sub(Duration::from_secs(600));
        let p = Progress { step: 2, done: 3000, done_at_since: 2000, total: 84000, since, ..Progress::NEW };
        assert_eq!(time_left(&p, now).as_deref(), Some("about 810 min left"));
    }
}
