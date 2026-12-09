//! `darner`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository). `play` (and `darner`
//! started with nothing after its name, a double click) also keeps a switches
//! file and the files it fetches under `%LOCALAPPDATA%\darner`, and
//! Microsoft's Direct3D 12 runtime beside the program (`play.rs`).

mod agility;
mod aspect;
mod census;
mod copyback;
mod effects;
mod embedded_shaders;
mod folders;
mod heap_events;
mod hooks;
mod inspect;
mod mips;
mod nvprofile;
mod pieces;
mod play;
mod play_log;
mod preload;
mod run;
mod shader;
mod subrender;
mod support;
mod translate;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// The process's allocator: mimalloc, whose per-thread heaps keep the
/// translation workers and the recording threads from queueing on the
/// system heap's locks.
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "diagnostics")]
#[global_allocator]
static HEAP: darner_gpu::Counting<mimalloc::MiMalloc> = darner_gpu::Counting(mimalloc::MiMalloc);

#[derive(Parser)]
#[command(
    name = "darner",
    version = env!("DARNER_BUILD"),
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// Parsed once at start: the size of its largest variant does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// Play: the title with the switches file and these options (`darner`
    /// alone, a double click, does this with none). Fetches what is missing
    /// first, after asking: NVIDIA's DLSS files, AMD's FSR files, Microsoft's
    /// Direct3D 12 runtime.
    Play(play::Play),
    /// Fetch NVIDIA's DLSS and frame generation files (from NVIDIA's GitHub).
    GetDlss,
    /// Fetch AMD's FSR upscaling and frame generation files (from AMD's GitHub).
    GetFsr,
    /// Fetch Microsoft's Direct3D 12 runtime into D3D12 beside this program
    /// (from nuget.org).
    GetD3d12,
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`DARNER_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Print each container's key — the first 16 hex of its BLAKE3, what
        /// the layer's shader table and the card-time report key programs by
        /// — with its kind and place.
        #[arg(long)]
        hashes: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`DARNER_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host D3D12 pipeline for each emitted shader.
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB")]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`DARNER_GAME_DIR`,
    /// `DARNER_CACHE_DIR`, `DARNER_DATA_DIR`) and check them.
    Config,
    /// Pick where the saves and settings (data) and the shader caches
    /// (cache) go, for the next start, which moves their files there.
    /// Without a pick: the folders in use and the PC's fixed drives.
    Folders {
        /// The data folder (saves, the settings file), or `default`.
        #[arg(long, value_name = "DIR")]
        data: Option<String>,
        /// The cache folder (translated shaders, images), or `default`.
        #[arg(long, value_name = "DIR")]
        cache: Option<String>,
    },
    /// NVIDIA's shader heap for the title through a driver profile (needs an
    /// administrator prompt to write): 2 GiB by default, which stops the
    /// device losses of a full heap with many pipelines.
    NvProfile {
        /// The shader heap's size, MiB: 1024 or 2048.
        #[arg(long, default_value_t = 2048)]
        mb: u32,
        /// Delete the profile this made instead.
        #[arg(long, conflicts_with = "status")]
        remove: bool,
        /// Only show what the driver applies now (no administrator needed).
        #[arg(long)]
        status: bool,
        /// Another exe name the title runs under (a renamed darner.exe); may be given again.
        #[arg(long = "exe", value_name = "NAME")]
        exes: Vec<String>,
    },
    /// Put the logs for a report (the run's log, the crash logs) into one
    /// zip in the data folder's `reports`, and show it in File Explorer.
    ZipLogs,
    /// Export the title's save into a zip in `Saves` beside the executable,
    /// to send to another player.
    ExportSave {
        exe: PathBuf,
        /// The zip's name (default: `save <date> <time>`).
        #[arg(long)]
        name: Option<String>,
    },
    /// Import a save from `Saves` beside the executable at the next start
    /// (the save it replaces is zipped first). Without a name, list them.
    ImportSave {
        exe: PathBuf,
        /// The zip (or save folder) in `Saves` to import.
        name: Option<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

fn main() -> Result<()> {
    // The build's name for every place that shows it (F1, F3, crash reports).
    darner_hle::build::set(play::BUILD);
    // The folders picked with `darner folders`, before anything reads them; the
    // first start after a pick moves the old folders' files.
    // SAFETY: no other thread is started yet.
    for line in unsafe { folders::apply() } {
        println!("{line}");
    }
    // The replacement shaders built into the executable, when no folder has them.
    embedded_shaders::ensure();
    darner_core::logging::init();
    darner_tracy::thread_name("darner-main");
    darner_tracy::wait_for_profiler();
    // Started with nothing after its name (a double click): play. Started
    // with options and no command (a shortcut's): play's options. An error in
    // what was given stays on screen in a console of its own, which otherwise
    // closes before it can be read.
    let command_line: Vec<_> = std::env::args_os().collect();
    let bare = command_line.len() == 1;
    let cli = match Cli::try_parse_from(play::with_play(command_line)) {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            if e.use_stderr() && play::console_is_ours() {
                println!("Press Enter to close this window.");
                let _ = std::io::stdin().read_line(&mut String::new());
            }
            std::process::exit(e.exit_code());
        }
    };
    match cli.command {
        Command::Play(options) => play::start(&options, bare),
        Command::GetDlss => play::get_dlss(),
        Command::GetFsr => play::get_fsr(),
        Command::GetD3d12 => play::get_d3d12(),
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            hashes,
        } => shader::run(paths, verbose || disasm, disasm, hashes),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `DARNER_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = std::env::var("DARNER_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                darner_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => run::run(&exe, unimplemented, strict, execute, console, stream_budget, card_budget, &title_args)
            // Kept in a log file: the console that shows it closes with the start.
            .inspect_err(|e| darner_hle::startup_error::record(&format!("{e:#}"), &darner_hle::build::label())),
        Command::Config => show_config(),
        Command::Folders { data, cache } => {
            let pick = |p: Option<String>| p.map(|p| (!p.trim().eq_ignore_ascii_case("default")).then(|| PathBuf::from(p.trim())));
            folders::command(pick(data), pick(cache))
        }
        Command::NvProfile { mb, remove, status, exes } => {
            let own = std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
            let exes = nvprofile::exe_names(own.as_deref(), &exes);
            if remove {
                nvprofile::remove()
            } else if status {
                nvprofile::status(&exes)
            } else {
                nvprofile::install(mb, &exes)
            }
        }
        Command::ZipLogs => support::zip_logs(),
        Command::ExportSave { exe, name } => support::export_save(&exe, name.as_deref()),
        Command::ImportSave { exe, name } => support::import_save(&exe, name.as_deref()),
    }
}

fn show_config() -> Result<()> {
    let cfg = darner_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = darner_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the game directory (`DARNER_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let game = darner_core::Config::load()?.game_dir;
    anyhow::ensure!(game.is_some(), "no paths given and DARNER_GAME_DIR is not set");
    Ok(game.into_iter().collect())
}
