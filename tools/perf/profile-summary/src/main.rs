//! Summarises a samply CPU profile (`samply record -s --unstable-presymbolicate -o x.json.gz`):
//! per thread the sample count, then for the busiest threads the functions with the most
//! self samples and the most inclusive samples (a function counted once per sample).
//!
//! Usage: profile-summary <profile.json.gz> [threads to detail, default 6] [functions, default 25] [process]
//!
//! Symbols come from the `<profile>.syms.json` sidecar samply writes with
//! `--unstable-presymbolicate`; frames it cannot resolve are shown as `lib+0xrva`.

use serde_json::Value;
use std::collections::HashMap;
use std::io::Read;

struct Symbols {
    /// debug name (lowercase) -> sorted (rva, size, name)
    by_lib: HashMap<String, Vec<(u64, u64, String)>>,
}

impl Symbols {
    fn load(path: &str) -> Symbols {
        let mut by_lib = HashMap::new();
        let Ok(text) = std::fs::read_to_string(path) else {
            eprintln!("no symbol sidecar at {path}: addresses only");
            return Symbols { by_lib };
        };
        let v: Value = serde_json::from_str(&text).expect("syms json");
        let strings: Vec<String> = v["string_table"]
            .as_array()
            .map(|a| a.iter().map(|s| s.as_str().unwrap_or("").to_owned()).collect())
            .unwrap_or_default();
        for lib in v["data"].as_array().into_iter().flatten() {
            let name = lib["debug_name"].as_str().unwrap_or("").to_lowercase();
            let mut table: Vec<(u64, u64, String)> = lib["symbol_table"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|e| {
                    let rva = e["rva"].as_u64().unwrap_or(0);
                    let size = e["size"].as_u64().unwrap_or(0);
                    let sym = match &e["symbol"] {
                        Value::Number(n) => strings.get(n.as_u64().unwrap_or(0) as usize).cloned().unwrap_or_default(),
                        Value::String(s) => s.clone(),
                        _ => String::new(),
                    };
                    (rva, size, sym)
                })
                .collect();
            table.sort_by_key(|t| t.0);
            by_lib.insert(name, table);
        }
        Symbols { by_lib }
    }

    fn lookup(&self, lib: &str, rva: u64) -> Option<&str> {
        let table = self.by_lib.get(&lib.to_lowercase())?;
        let i = table.partition_point(|t| t.0 <= rva);
        if i == 0 {
            return None;
        }
        let (start, size, name) = &table[i - 1];
        if *size == 0 || rva < start + size { Some(name.as_str()) } else { None }
    }
}

fn arr<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key).and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[])
}

fn idx(v: &Value) -> Option<usize> {
    v.as_u64().map(|n| n as usize)
}

/// Rust symbols carry a `::h<16 hex>` hash suffix; drop it, and shorten long generic paths.
fn tidy(name: &str) -> String {
    let mut s = name.to_owned();
    if let Some(p) = s.rfind("::h") {
        if s.len() - p == 19 && s[p + 3..].chars().all(|c| c.is_ascii_hexdigit()) {
            s.truncate(p);
        }
    }
    if s.len() > 140 {
        s.truncate(140);
        s.push('…');
    }
    s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: profile-summary <profile.json.gz> [threads] [functions] [process name filter]");
    let show_threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let show_funcs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(25);
    // Only threads of processes whose name contains this (case-insensitive); empty: all.
    let process_filter = args.get(4).map(|s| s.to_lowercase()).unwrap_or_default();

    let mut raw = Vec::new();
    let file = std::fs::File::open(path).expect("open profile");
    if path.ends_with(".gz") {
        flate2::read::GzDecoder::new(file).read_to_end(&mut raw).expect("gunzip");
    } else {
        std::io::BufReader::new(file).read_to_end(&mut raw).expect("read");
    }
    let profile: Value = serde_json::from_slice(&raw).expect("profile json");
    let syms_path = format!("{}.syms.json", path.trim_end_matches(".gz"));
    let symbols = Symbols::load(&syms_path);

    let libs: Vec<String> = arr(&profile, "libs")
        .iter()
        .map(|l| l["debugName"].as_str().or(l["name"].as_str()).unwrap_or("?").to_owned())
        .collect();
    let shared_strings: Vec<String> = profile
        .pointer("/shared/stringArray")
        .and_then(|a| a.as_array())
        .map(|a| a.iter().map(|s| s.as_str().unwrap_or("").to_owned()).collect())
        .unwrap_or_default();
    let interval_ms = profile.pointer("/meta/interval").and_then(|v| v.as_f64()).unwrap_or(1.0);

    struct ThreadSum {
        label: String,
        samples: u64,
        self_counts: HashMap<String, u64>,
        incl_counts: HashMap<String, u64>,
        lib_counts: HashMap<String, u64>,
    }
    let mut sums: Vec<ThreadSum> = Vec::new();

    for t in arr(&profile, "threads") {
        let strings: Vec<String> = t
            .get("stringArray")
            .or_else(|| t.get("stringTable"))
            .and_then(|a| a.as_array())
            .map(|a| a.iter().map(|s| s.as_str().unwrap_or("").to_owned()).collect())
            .unwrap_or_else(|| shared_strings.clone());
        let name = t["name"].as_str().unwrap_or("?");
        let tid = t["tid"].to_string();
        let process = t["processName"].as_str().unwrap_or("").to_lowercase();
        if !process_filter.is_empty() && !process.contains(&process_filter) {
            continue;
        }
        let samples = &t["samples"];
        let stack_col = arr(samples, "stack");
        // Weight by CPU time actually used since the previous sample where the profile has it
        // (ETW imports sample every thread, also while it sleeps), else by sample count/weight.
        let cpu_delta = arr(samples, "threadCPUDelta");
        let weights = if cpu_delta.is_empty() { arr(samples, "weight") } else { cpu_delta };
        let stack_table = &t["stackTable"];
        let st_frame = arr(stack_table, "frame");
        let st_prefix = arr(stack_table, "prefix");
        let frame_table = &t["frameTable"];
        let fr_addr = arr(frame_table, "address");
        let fr_func = arr(frame_table, "func");
        let func_table = &t["funcTable"];
        let fn_name = arr(func_table, "name");
        let fn_res = arr(func_table, "resource");
        let res_lib = arr(&t["resourceTable"], "lib");

        // A frame's label: symbol from the sidecar where the frame has a library address,
        // else the function name the profile carries.
        let mut frame_label: HashMap<usize, (String, String)> = HashMap::new();
        let mut label_of = |f: usize| -> (String, String) {
            if let Some(l) = frame_label.get(&f) {
                return l.clone();
            }
            let func = fr_func.get(f).and_then(idx);
            let lib = func
                .and_then(|fi| fn_res.get(fi).and_then(idx))
                .and_then(|ri| res_lib.get(ri).and_then(idx))
                .and_then(|li| libs.get(li).cloned());
            let addr = fr_addr.get(f).and_then(|a| a.as_i64()).filter(|a| *a >= 0).map(|a| a as u64);
            let label = match (&lib, addr) {
                (Some(lib), Some(rva)) => match symbols.lookup(lib, rva) {
                    Some(s) => format!("{} ({})", tidy(s), lib),
                    None => format!("{lib}+0x{rva:x}"),
                },
                _ => func
                    .and_then(|fi| fn_name.get(fi).and_then(idx))
                    .and_then(|si| strings.get(si).cloned())
                    .map(|s| tidy(&s))
                    .unwrap_or_else(|| "?".into()),
            };
            let l = (label, lib.unwrap_or_else(|| "?".into()));
            frame_label.insert(f, l.clone());
            l
        };

        let mut sum = ThreadSum {
            label: format!("{name} (tid {tid})"),
            samples: 0,
            self_counts: HashMap::new(),
            incl_counts: HashMap::new(),
            lib_counts: HashMap::new(),
        };
        for (i, s) in stack_col.iter().enumerate() {
            let Some(mut st) = idx(s) else { continue };
            let w = if cpu_delta.is_empty() {
                weights.get(i).and_then(|w| w.as_u64()).unwrap_or(1)
            } else {
                weights.get(i).and_then(|w| w.as_f64()).unwrap_or(0.0).max(0.0) as u64
            };
            if w == 0 {
                continue;
            }
            sum.samples += w;
            let mut seen: Vec<String> = Vec::new();
            let mut leaf = true;
            loop {
                let Some(f) = st_frame.get(st).and_then(idx) else { break };
                let (label, lib) = label_of(f);
                if leaf {
                    *sum.self_counts.entry(label.clone()).or_default() += w;
                    *sum.lib_counts.entry(lib).or_default() += w;
                    leaf = false;
                }
                if !seen.contains(&label) {
                    *sum.incl_counts.entry(label.clone()).or_default() += w;
                    seen.push(label);
                }
                match st_prefix.get(st).and_then(idx) {
                    Some(p) => st = p,
                    None => break,
                }
            }
        }
        if sum.samples > 0 {
            sums.push(sum);
        }
    }

    sums.sort_by(|a, b| b.samples.cmp(&a.samples));
    let total: u64 = sums.iter().map(|s| s.samples).sum();
    println!("profile: {path}\nsampling interval {interval_ms} ms; {total} samples in {} threads\n", sums.len());
    println!("threads by samples (busiest first):");
    for s in sums.iter().take(20) {
        println!("  {:>7} samples  {:>6.1}%  {}", s.samples, 100.0 * s.samples as f64 / total.max(1) as f64, s.label);
    }
    let top = |m: &HashMap<String, u64>, n: usize| {
        let mut v: Vec<(&String, &u64)> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        v.into_iter().take(n).map(|(k, c)| (k.clone(), *c)).collect::<Vec<_>>()
    };
    for s in sums.iter().take(show_threads) {
        println!("\n=== {}  ({} samples)", s.label, s.samples);
        println!("  self time by library:");
        for (k, c) in top(&s.lib_counts, 6) {
            println!("    {:>6.1}%  {k}", 100.0 * c as f64 / s.samples as f64);
        }
        println!("  self time (the function itself):");
        for (k, c) in top(&s.self_counts, show_funcs) {
            println!("    {:>6.1}%  {k}", 100.0 * c as f64 / s.samples as f64);
        }
        println!("  inclusive time (the function and what it calls):");
        for (k, c) in top(&s.incl_counts, show_funcs) {
            println!("    {:>6.1}%  {k}", 100.0 * c as f64 / s.samples as f64);
        }
    }
}
