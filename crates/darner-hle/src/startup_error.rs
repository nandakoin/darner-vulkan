//! A start that fails before the title runs (a missing file, a build the
//! layer has no hooks for, no D3D12 device) prints its error to a console
//! that closes with it. [`record`] keeps the error in a log file in
//! `<data>\logs` (`darner-start-<date>-<time>-<pid>.log`), where the logs zip
//! (`crate::log_zip`, `darner zip-logs`) finds it, and says where.
//! Ported from Darner's apps/darner/src/play.rs (`record_startup_error`).

use std::path::{Path, PathBuf};

/// The start of these logs' names (`crate::log_zip` takes `darner-*.log`).
const PREFIX: &str = "darner-start-";
/// How many of these logs are kept, the newest.
const KEPT: usize = 10;

/// Writes `error` into a new log in `<data>\logs` and prints its path (or why
/// it could not be written). `version` names the build in the log's first line.
pub fn record(error: &dyn std::fmt::Display, version: &str) {
    let write = || -> std::io::Result<PathBuf> {
        let home = crate::log_zip::home()
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no data folder (DARNER_DATA_DIR, LOCALAPPDATA)"))?;
        let log = log_file(&home.join("logs"), PREFIX)?;
        std::fs::write(&log, format!("# version={version}\r\nError preparing to run the title: {error}\r\n"))?;
        Ok(log)
    };
    match write() {
        Ok(log) => eprintln!("darner: the error is kept in {}", log.display()),
        Err(e) => eprintln!("darner: could not keep the error in a log file ({e})"),
    }
}

/// A new log for a run of `darner play` in `<data>\logs`
/// (`darner-play-<date>-<time>-<pid>.log`, the [`KEPT`] newest kept), where
/// the logs zip finds it: the folder made, the file not.
pub fn play_log() -> std::io::Result<PathBuf> {
    let home = crate::log_zip::home()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no data folder (DARNER_DATA_DIR, LOCALAPPDATA)"))?;
    log_file(&home.join("logs"), "darner-play-")
}

/// A new log file's name under `logs` starting `prefix`, the [`KEPT`] newest
/// of those kept (the oldest removed first). The process id is part of it:
/// two starts in one second have different names.
fn log_file(logs: &Path, prefix: &str) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(logs)?;
    let mut old: Vec<(String, PathBuf)> = std::fs::read_dir(logs)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let stamp = name.strip_prefix(prefix)?.to_owned();
            Some((stamp, e.path()))
        })
        .collect();
    old.sort();
    for (_, gone) in old.iter().rev().skip(KEPT - 1) {
        let _ = std::fs::remove_file(gone);
    }
    Ok(logs.join(format!("{prefix}{}-{}.log", stamp(), std::process::id())))
}

/// The local time as it sorts in a name: `20261205-143012`.
fn stamp() -> String {
    let t = crate::save_share::now();
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}
