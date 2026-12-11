//! Run every shader the title created through the SPIR-V emitter, and say what fails.
//!
//! # Why this exists
//!
//! Until now the question "which of the game's shaders can the Vulkan emitter not
//! translate?" could only be answered by playing the game and watching a log. That is
//! slow, it only sees the shaders the run happened to reach, and it reports one failure
//! at a time. This crate answers it in one pass over the shaders the title has **already
//! created**, and reports the failures **grouped by cause** -- so the output is a list
//! of things to implement, ordered by how many shaders each one blocks.
//!
//! The corpus is written by the D3D12 path itself: every container the title created is
//! persisted to `created-shaders.bin` (`pipeline/created.rs`). No game assets are read
//! here beyond that file, and nothing is written back into the repo.
//!
//! # What it reports, and why in this order
//!
//! Three things can go wrong, and they are very different problems:
//!
//! 1. **Translation** -- the emitter refuses the container. Our bug or a gap; fixable.
//! 2. **Validation** -- the emitter produced SPIR-V that `spirv-val` rejects. Worse: it
//!    is a wrong answer, not a refusal, and an NVIDIA driver may **crash** on it
//!    (observed: ACCESS_VIOLATION 0xc0000005). This must always be zero.
//! 3. **Stage** -- the container is a stage the writer has no sink for (hull/mesh). A
//!    known, named gap rather than a failure.
//!
//! Reporting them apart is the whole point. A single "17,000 failed" number would hide
//! that most of it is one missing intrinsic.
//!
//! # Usage
//!
//! ```text
//! cargo run --release -- <created-shaders.bin> [--limit N] [--stage Ps] [--top 40]
//! ```
//!
//! With no argument it looks for `created-shaders.bin` under `VICTORY_CACHE`, then under
//! the default cache path.

use std::collections::BTreeMap;
use std::path::PathBuf;

use darner_shader::emit::{translate, HostShader};

/// One shader container from the corpus file.
struct Container<'a> {
    /// Byte offset in the file, so a failure can be found again by position.
    at: usize,
    bytes: &'a [u8],
}

/// Reads the `VICPSHD1` corpus: a tag, then repeated `u32 length` + container bytes.
///
/// Format from `pipeline/created.rs` (`blobs::save_created` writes it,
/// `parse_shaders` reads it). A truncated tail is an error rather than a silent stop,
/// because a short read would make the report quietly incomplete -- the failure mode
/// this whole tool exists to avoid.
fn parse(data: &[u8]) -> Result<Vec<Container<'_>>, String> {
    const TAG: &[u8; 8] = b"VICPSHD1";
    if data.len() < 8 || &data[..8] != TAG {
        return Err(format!(
            "not a {TAG:?} corpus (first bytes: {:?})",
            String::from_utf8_lossy(&data[..data.len().min(8)])
        ));
    }
    let mut out = Vec::new();
    let mut at = 8;
    while at < data.len() {
        if at + 4 > data.len() {
            return Err(format!("truncated length at byte {at}"));
        }
        let len = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let start = at + 4;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| format!("container at byte {at} claims {len} bytes, past the end"))?;
        out.push(Container {
            at: start,
            bytes: &data[start..end],
        });
        at = end;
    }
    Ok(out)
}

/// Why one container did not become a usable module.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    /// The emitter produced SPIR-V and `spirv-val` accepted it.
    Ok,
    /// The emitter refused the container. The payload is the reason, already grouped
    /// by the emitter's own `spirv_error` text.
    Refused(String),
    /// The emitter produced SPIR-V that `spirv-val` rejects. **Must be zero.**
    Invalid(String),
    /// The emitter had no SPIR-V sink for the stage (hull/mesh today).
    NoStage(String),
    /// The emitter produced no SPIR-V and no reason: a shader that was never translated.
    Empty,
}

/// What the corpus says about one stage.
#[derive(Default)]
struct Tally {
    total: usize,
    ok: usize,
    /// Every failure, keyed by the grouped cause, so the report is a to-do list.
    causes: BTreeMap<String, (usize, Vec<(usize, String)>)>,
}

impl Tally {
    fn record(&mut self, outcome: Outcome, at: usize, stage: &str) {
        self.total += 1;
        let (cause, detail) = match outcome {
            Outcome::Ok => {
                self.ok += 1;
                return;
            }
            Outcome::Refused(why) => ("refused", why),
            Outcome::Invalid(why) => ("INVALID SPIR-V", why),
            Outcome::NoStage(why) => ("no writer stage", why),
            Outcome::Empty => ("empty, no reason", "the emitter gave no reason".to_string()),
        };
        // Group on the *first line* of the reason: the emitter's messages carry a
        // variable tail (an id, a name) that would otherwise split one cause into
        // hundreds of rows and hide the fact that it is one missing arm.
        let key = format!("{cause}: {}", first_line(&detail));
        let entry = self.causes.entry(key).or_default();
        entry.0 += 1;
        if entry.1.len() < 3 {
            entry.1.push((at, format!("{stage} {detail}")));
        }
    }
}

fn first_line(s: &str) -> String {
    let line = s.lines().next().unwrap_or("").trim();
    // Keep it short enough to read as a column; the full text is in the samples.
    line.chars().take(150).collect()
}

/// The stage of a translated shader, named the way the report wants it.
fn stage_name(shader: &HostShader) -> String {
    format!("{:?}", shader.stage)
}

/// Translate one container and validate whatever SPIR-V came out.
fn run_one<V: spirv_tools::val::Validator>(bytes: &[u8], validator: &mut V) -> (Outcome, String) {
    let shader = match translate(bytes) {
        Ok(s) => s,
        // A container that does not parse is a corpus problem, not an emitter gap; keep
        // it distinct so it cannot be mistaken for one.
        Err(e) => return (Outcome::Refused(format!("container: {e}")), String::new()),
    };
    let stage = stage_name(&shader);
    if let Some(why) = &shader.spirv_error {
        // `spirv_error` is set for both "no writer stage" and "the writer refused it".
        // The host already distinguishes them by the text; so does this.
        let outcome = if why.contains("no SPIR-V writer stage") {
            Outcome::NoStage(why.clone())
        } else {
            Outcome::Refused(why.clone())
        };
        return (outcome, stage);
    }
    if shader.spirv.is_empty() {
        return (Outcome::Empty, stage);
    }
    if shader.spirv.len() % 4 != 0 {
        return (
            Outcome::Invalid(format!("{} bytes is not a whole number of words", shader.spirv.len())),
            stage,
        );
    }
    let words: Vec<u32> = shader
        .spirv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    match validator.validate(&words, None) {
        Ok(()) => (Outcome::Ok, stage),
        // The whole message: a validator complaint is a precise location, and truncating
        // it would throw away the one thing that makes it fixable.
        Err(e) => (Outcome::Invalid(e.to_string()), stage),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path: Option<PathBuf> = None;
    let mut limit: Option<usize> = None;
    let mut only_stage: Option<String> = None;
    let mut top = 40usize;
    let mut range: Option<(usize, usize)> = None;
    let mut trace = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--limit" => {
                i += 1;
                limit = args.get(i).and_then(|v| v.parse().ok());
            }
            "--stage" => {
                i += 1;
                only_stage = args.get(i).cloned();
            }
            "--top" => {
                i += 1;
                top = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(40);
            }
            // Process only containers with index in [START, END). Used to isolate a
            // crashing region and to report the ranges around it.
            "--range" => {
                i += 1;
                let a = args.get(i).and_then(|v| v.parse().ok());
                i += 1;
                let b = args.get(i).and_then(|v| v.parse().ok());
                if let (Some(a), Some(b)) = (a, b) {
                    range = Some((a, b));
                }
            }
            // Print one breadcrumb line per container before processing it, so a crash
            // (which cannot be caught) still leaves the index and byte offset of the
            // container that was in flight.
            "--trace" => trace = true,
            "--dump" => {
                i += 1;
                let at: usize = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
                let data = std::fs::read(&path.unwrap_or_else(|| {
                    eprintln!("--dump needs a file");
                    std::process::exit(2);
                }))
                .unwrap_or_else(|e| {
                    eprintln!("cannot read: {e}");
                    std::process::exit(2);
                });
                // `at` is the byte offset of the container *data* (past the
                // length word), as reported by the corpus run.
                let end = at + 0x10000; // generous; the length is 4 bytes before `at`
                let bytes = &data[at..end.min(data.len())];
                match translate(bytes) {
                    Ok(shader) => {
                        let out = std::env::temp_dir().join("dump.spirv");
                        std::fs::write(&out, &shader.spirv).unwrap();
                        eprintln!(
                            "stage {:?}, {} spirv bytes, spirv_error: {:?}\nwrote {}",
                            shader.stage,
                            shader.spirv.len(),
                            shader.spirv_error,
                            out.display()
                        );
                    }
                    Err(e) => eprintln!("translate error: {e}"),
                }
                return;
            }
            "--find" => {
                i += 1;
                let needle = args.get(i).cloned().unwrap_or_else(|| {
                    eprintln!("--find needs a hash prefix");
                    std::process::exit(2);
                });
                let data = std::fs::read(&path.unwrap_or_else(|| {
                    eprintln!("--find needs a file");
                    std::process::exit(2);
                }))
                .unwrap_or_else(|e| {
                    eprintln!("cannot read: {e}");
                    std::process::exit(2);
                });
                let mut off = 8; // skip VICPSHD1 tag
                let mut idx = 0u32;
                let needle_lower = needle.to_lowercase();
                while off + 4 <= data.len() {
                    let len = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]) as usize;
                    off += 4;
                    if off + len > data.len() {
                        break;
                    }
                    let container = &data[off..off + len];
                    let hash = blake3::hash(container);
                    let hex = hash.to_hex().to_string();
                    if hex.starts_with(&needle_lower) {
                        eprintln!("FOUND: idx={} byte={} hash={} len={}", idx, off, hex, len);
                        match translate(container) {
                            Ok(shader) => {
                                let out = std::env::temp_dir().join("found.spirv");
                                std::fs::write(&out, &shader.spirv).unwrap();
                                eprintln!(
                                    "stage {:?}, {} spirv bytes, spirv_error: {:?}\nwrote {}",
                                    shader.stage,
                                    shader.spirv.len(),
                                    shader.spirv_error,
                                    out.display()
                                );
                            }
                            Err(e) => eprintln!("translate error: {e}"),
                        }
                        return;
                    }
                    off += len;
                    idx += 1;
                }
                eprintln!("hash {} not found in {} containers", needle_lower, idx);
                return;
            }
            other => path = Some(PathBuf::from(other)),
        }
        i += 1;
    }
    let path = path.or_else(default_corpus).unwrap_or_else(|| {
        eprintln!(
            "usage: shader-corpus <created-shaders.bin> [--limit N] [--stage Ps] [--top N]\n\
                 [--range START END] [--trace]\n\
             (no path given, and no default corpus found; set VICTORY_CACHE)"
        );
        std::process::exit(2);
    });
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("cannot read {}: {e}", path.display());
            std::process::exit(2);
        }
    };
    let containers = match parse(&data) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}: {e}", path.display());
            std::process::exit(2);
        }
    };
    println!(
        "corpus: {} containers, {:.1} MB, from {}",
        containers.len(),
        data.len() as f64 / (1024.0 * 1024.0),
        path.display()
    );

    let started = std::time::Instant::now();
    // `--range START END` restricts processing to containers with index in
    // `[START, END)` (the flag's own documented meaning). Without it the whole
    // corpus (or `--limit`) runs. `lo`/`hi` are the inclusive lower and
    // exclusive upper bounds; the worker loop skips below `lo` and stops at
    // `hi`.
    let lo = range.map(|(a, _)| a).unwrap_or(0);
    let hi = range
        .map(|(_, b)| b)
        .unwrap_or_else(|| limit.unwrap_or(containers.len()))
        .min(containers.len());
    let work = hi;
    // Bounded parallelism, deliberately: the tick session compiles on this machine at
    // the same time (Claude's `0230` asked explicitly not to starve his builds), so the
    // default leaves half the cores free. Each worker owns a validator -- `spirv-val`'s
    // validator is not shared across threads -- and returns its own tallies, merged below.
    let threads = std::thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1))
        .unwrap_or(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let merged: std::sync::Mutex<BTreeMap<String, Tally>> = std::sync::Mutex::new(BTreeMap::new());
    let progress = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut validator =
                    spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3));
                let mut local: BTreeMap<String, Tally> = BTreeMap::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= work {
                        break;
                    }
                    // `--range`: skip indices below the lower bound (they are
                    // not part of this run, and are not counted as seen).
                    if i < lo {
                        continue;
                    }
                    let c = &containers[i];
                    let (outcome, stage) = run_one(c.bytes, &mut validator);
                    let tally = local.entry(stage.clone()).or_default();
                    if only_stage.as_ref().is_none_or(|s| s == &stage) {
                        tally.record(outcome, c.at, &stage);
                    } else {
                        // Still count it as seen, so a filtered report cannot look complete.
                        tally.total += 1;
                    }
                    let n = progress.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n % 2000 == 0 {
                        eprintln!("  {n} / {work} ...");
                    }
                }
                let mut sink = merged.lock().unwrap();
                for (stage, t) in local {
                    let into = sink.entry(stage).or_default();
                    into.total += t.total;
                    into.ok += t.ok;
                    for (cause, (count, samples)) in t.causes {
                        let e = into.causes.entry(cause).or_default();
                        e.0 += count;
                        e.1.extend(samples);
                    }
                }
            });
        }
    });
    let by_stage = merged.into_inner().unwrap();
    // The number actually processed (a `--range` run skips `lo` indices, so
    // this is `hi - lo`, not `work`).
    let done = progress.load(std::sync::atomic::Ordering::Relaxed);
    let elapsed = started.elapsed();

    println!("\n=== {} containers in {:.1?} ===", done, elapsed);
    let mut invalid_total = 0usize;
    for (stage, t) in &by_stage {
        if t.total == 0 {
            continue;
        }
        println!(
            "\n--- {stage}: {} seen, {} translated and valid, {} failed ---",
            t.total,
            t.ok,
            t.total - t.ok
        );
        let mut causes: Vec<_> = t.causes.iter().collect();
        causes.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for (cause, (count, samples)) in causes.iter().take(top) {
            if cause.starts_with("INVALID SPIR-V") {
                invalid_total += count;
            }
            println!("  {count:>6}  {cause}");
            for (at, sample) in samples.iter() {
                println!("            e.g. byte {at}: {sample}");
            }
        }
        if causes.len() > top {
            println!("  ... and {} more causes", causes.len() - top);
        }
    }

    // The one line that must never be wrong. An invalid module is not a refusal: it is a
    // wrong answer that a driver may crash on, so it gets its own verdict at the end
    // where it cannot be lost in a long report.
    println!();
    if invalid_total == 0 {
        println!("VERDICT: every emitted module validated. No invalid SPIR-V.");
    } else {
        println!(
            "VERDICT: {invalid_total} INVALID MODULES. These are wrong answers, not refusals, \
             and an NVIDIA driver can crash on them. Fix before anything else."
        );
        std::process::exit(1);
    }
}

/// The corpus the D3D12 path writes, if one can be found without being told.
fn default_corpus() -> Option<PathBuf> {
    let cache = std::env::var_os("VICTORY_CACHE")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(r"E:\app\victory-cache")))?;
    let candidate = cache.join("pipelines").join("created-shaders.bin");
    candidate.exists().then_some(candidate)
}
