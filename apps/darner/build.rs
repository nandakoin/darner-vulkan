//! Exports the two data symbols the D3D12 loader reads to pick the Agility
//! SDK's runtime (`src/agility.rs`), and compiles the replacement shaders.
//!
//! The replacement shaders (`shaders/replace/`, its `README.md`) are loaded
//! by the layer from `target/shader-replace/`, compiled. They are compiled
//! here so that no build of the program leaves them out or behind their
//! sources: each `<16 hex>.<stage>.hlsl` into `<16 hex>.<stage>.dxil` when
//! that is missing or older than the source or than any include (`*.hlsli`,
//! `*.h` under `shaders/`); and a `.views` or `.interface` file beside a
//! source is copied beside the output. A file that fails, or is misnamed,
//! fails the build.
//!
//! The compiler is dxc: the one `DXC` names, else on a Windows host the
//! newest of the Windows Kits, else `dxc` on the path. Flags: `-O3` (dxc's
//! default, stated); validation on, which also writes the container's hash
//! (native D3D12 refuses a container without one outside developer mode);
//! `-Qstrip_reflect` drops the reflection part, which no runtime reads.
//!
//! The script runs again when anything under `shaders/` changes, and when
//! the output folder does: a compiled file taken out of it (to see a fault
//! go with a replacement) is put back by the next build. A build that
//! wrote into that folder is therefore followed by one more run of the
//! script, which writes nothing.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        icon();
    }
    build_name();
    replacements();
}

/// The program's icon (`darner.ico` beside this file) as a compiled resource
/// file written here, so no resource compiler is needed: the icon of the file
/// in Explorer and of shortcuts to it. Ported from Darner's `apps/darner/build.rs`.
fn icon() {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("darner.ico");
    println!("cargo:rerun-if-changed={}", file.display());
    let Ok(ico) = std::fs::read(&file) else { return };
    let word = |at: usize| u16::from_le_bytes([ico[at], ico[at + 1]]) as usize;
    let long = |at: usize| u32::from_le_bytes([ico[at], ico[at + 1], ico[at + 2], ico[at + 3]]) as usize;
    if ico.len() < 6 || word(0) != 0 || word(2) != 1 || ico.len() < 6 + 16 * word(4) {
        println!("cargo:warning=darner.ico is not an icon file: no icon");
        return;
    }
    fn entry(out: &mut Vec<u8>, kind: u16, id: u16, data: &[u8]) {
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(32u32.to_le_bytes());
        for n in [0xFFFF, kind, 0xFFFF, id] {
            out.extend(n.to_le_bytes());
        }
        out.extend(0u32.to_le_bytes()); // data version
        out.extend(0x1030u16.to_le_bytes()); // moveable, pure, discardable
        out.extend(0x0409u16.to_le_bytes()); // language
        out.extend([0u8; 8]); // version, characteristics
        out.extend(data);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }
    let mut res = Vec::new();
    entry(&mut res, 0, 0, &[]);
    let count = word(4);
    let mut group = ico[..6].to_vec();
    for i in 0..count {
        let at = 6 + 16 * i;
        let (size, offset) = (long(at + 8), long(at + 12));
        let Some(picture) = ico.get(offset..offset + size) else {
            println!("cargo:warning=darner.ico is cut short: no icon");
            return;
        };
        entry(&mut res, 3, i as u16 + 1, picture);
        group.extend(&ico[at..at + 12]);
        group.extend((i as u16 + 1).to_le_bytes());
    }
    entry(&mut res, 14, 1, &group);
    let out = Path::new(&std::env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("darner-icon.res");
    std::fs::write(&out, res).expect("the .res is written into OUT_DIR");
    println!("cargo:rustc-link-arg-bins={}", out.display());
}

/// The name of a build of this repository with no release tag: Darner's
/// releases went up to v2026.12.04.01, and this one continues from there as
/// a test build (`darner_gpu::build`, shown as a TEST BUILD).
const DEFAULT_BUILD_NAME: &str = "v2026.12.05.01-test";

/// The build `play`'s update check compares with the newest release
/// (`DARNER_BUILD`): `DARNER_BUILD_NAME` when set, else the release tag it was
/// built at (v2026.12.05.01), with the commits since when it was built later
/// (v2026.12.05.01-3), else [`DEFAULT_BUILD_NAME`]. Ported from Darner's
/// darner-gpu `build.rs`.
fn build_name() {
    println!("cargo:rerun-if-env-changed=DARNER_BUILD_NAME");
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(here)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    for path in ["HEAD", "logs/HEAD", "packed-refs", "refs/tags"] {
        if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let build = std::env::var("DARNER_BUILD_NAME").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| {
        match git(&["describe", "--tags", "--match", "v20*", "--long", "HEAD"]) {
            // tag-commits-gHASH
            Some(d) => {
                let mut parts = d.rsplitn(3, '-');
                let (_, since, tag) = (parts.next(), parts.next().unwrap_or("0"), parts.next().unwrap_or(&d));
                if since == "0" { tag.to_owned() } else { format!("{tag}-{since}") }
            }
            // No release tag in this repository.
            None => DEFAULT_BUILD_NAME.to_owned(),
        }
    });
    println!("cargo:rustc-env=DARNER_BUILD={build}");
}

/// A replacement's stage names and dxc's target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];

/// The target profile of a file named `<16 hex>.<stage>` (without its
/// extension); `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The newest include under `dir`, by modification time.
fn newest_include(dir: &Path, newest: &mut Option<SystemTime>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            newest_include(&path, newest);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
        }
    }
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

/// One file compiled; written beside the output and renamed, so a reader
/// never sees half a file, and on failure the old output stays.
fn compile(dxc: &Path, from: &Path, to: &Path, profile: &str) -> Result<(), String> {
    compile_opt(dxc, from, to, profile, "-O3")
}

/// The RT diagnostics counters (`rt_count` in the replacements) compile in
/// only when the build asks: `DARNER_SHADERS_RT_COUNTS=1`. Play builds ship
/// without them (Run 15): the atomics cost GPU time in the hot RT passes and
/// their only reader is the debug-level RT report (`crate::rt`), which play
/// builds do not print. The replacements carry the `#ifdef LARP_RT_COUNTS`
/// gate; without the define `rt_count` is a no-op and the `u252` binding the
/// host makes stays unused.
fn rt_counts_on() -> bool {
    matches!(std::env::var("DARNER_SHADERS_RT_COUNTS").as_deref(), Ok("1"))
}

fn rt_counts_args() -> Vec<&'static str> {
    if rt_counts_on() {
        vec!["-DLARP_RT_COUNTS"]
    } else {
        Vec::new()
    }
}

fn compile_opt(dxc: &Path, from: &Path, to: &Path, profile: &str, opt: &str) -> Result<(), String> {
    if let Some(parent) = to.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let part = to.with_extension("dxil.part");
    let run = Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", opt, "-Qstrip_reflect"])
        .args(rt_counts_args())
        .arg(from)
        .arg("-Fo")
        .arg(&part)
        .output()
        .map_err(|e| format!("dxc ({}) did not start: {e}; name the compiler in DXC", dxc.display()))?;
    if !run.status.success() {
        return Err(format!("{}:\n{}", from.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn replacements() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let out = repo.join("target").join("shader-replace");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=DARNER_SHADERS_RT_COUNTS");
    let Ok(entries) = std::fs::read_dir(&sources) else {
        embed(&out);
        return;
    };
    // The counters define changes what every gated replacement compiles to,
    // and the sources do not change when it does: a marker beside the outputs
    // records the state they were built with, and a mismatch recompiles all.
    let counts_want = if rt_counts_on() { "on" } else { "off" };
    let marker = out.join("rt-counts.txt");
    let counts_stale = std::fs::read_to_string(&marker).map(|s| s.trim() != counts_want).unwrap_or(true);
    let mut files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    files.sort();
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let mut include = None;
    newest_include(&shaders, &mut include);
    let mut compiler: Option<PathBuf> = None;
    let mut failed: Vec<String> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let to = out.join(format!("{name}.dxil"));
        if (counts_stale
            || !modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include))
            && let Err(e) = compile(compiler.get_or_insert_with(dxc), path, &to, profile)
        {
            failed.push(e);
        }
        // Build the NVIDIA Blackwell -Od sidecar for CS_ShadowRenderTiledCascades
        // so RTX 50 drivers avoid ptxas OOM and pixelated/black shadow corruption.
        if name == "191ecaed66eea3b1.compute" {
            let od_to = out.join("nvidia-od").join("191ecaed66eea3b1.compute.dxil");
            if (counts_stale
                || !modified(&od_to).is_some_and(|made| Some(made) >= from && Some(made) >= include))
                && let Err(e) = compile_opt(compiler.get_or_insert_with(dxc), path, &od_to, profile, "-Od")
            {
                failed.push(e);
            }
        }
    }
    if let Err(e) = std::fs::write(&marker, counts_want) {
        failed.push(format!("{}: {e}", marker.display()));
    }
    assert!(failed.is_empty(), "replacement shaders:\n{}", failed.join("\n"));
    embed(&out);
}

/// The compiled replacements go into the executable too (`src/embedded_shaders.rs`
/// unpacks them when no folder is found), so darner.exe alone is enough: a list of
/// `(file name, include_bytes!)` written into OUT_DIR.
fn embed(out: &Path) {
    let mut names: Vec<(String, PathBuf)> = std::fs::read_dir(out)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("dxil" | "views" | "interface")))
        .filter_map(|p| Some((p.file_name()?.to_str()?.to_owned(), p)))
        .collect();
    let od_dir = out.join("nvidia-od");
    for entry in std::fs::read_dir(&od_dir).into_iter().flatten().flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("dxil")
            && let Some(file_name) = p.file_name().and_then(|s| s.to_str())
        {
            names.push((format!("nvidia-od/{file_name}"), p));
        }
    }
    names.sort();
    let mut code = String::from("pub static FILES: &[(&str, &[u8])] = &[\n");
    for (name, path) in &names {
        let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        code.push_str(&format!("    ({name:?}, include_bytes!({:?})),\n", full.display().to_string()));
    }
    code.push_str("];\n");
    let file = Path::new(&std::env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("embedded_shaders.rs");
    std::fs::write(&file, code).expect("the list is written into OUT_DIR");
}
