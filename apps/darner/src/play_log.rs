//! The run's log on disk. `darner play` prints its log to its console only,
//! and the logs zip (`darner zip-logs`) looks for a run's log in
//! `<data>\logs`, so a run started by hand, by a shortcut or by a launcher
//! that only reads the output left a zip with the crash logs alone.
//! [`start`] copies everything written to the standard output and error
//! from then on into `<data>\logs\darner-play-<date>-<time>-<pid>.log`
//! (`darner_hle::startup_error::play_log`, the ten newest kept), the
//! console still showing it, and names it in `DARNER_LOG_FILE` for the zip.
//! Left out where `DARNER_LOG_FILE` is set already (whatever started the
//! layer writes the log) or `DARNER_PLAY_LOG=0`.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{ReadFile, WriteFile};
use windows_sys::Win32::System::Console::{
    GetConsoleMode, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle, WriteConsoleW,
};
use windows_sys::Win32::System::Pipes::CreatePipe;

/// Starts the copy, if wanted; says where the log is.
pub fn start() {
    if std::env::var_os("DARNER_LOG_FILE").is_some_and(|v| !v.is_empty())
        || std::env::var("DARNER_PLAY_LOG").is_ok_and(|v| v.trim() == "0")
    {
        return;
    }
    match open() {
        Ok(path) => println!("log            {}", path.display()),
        Err(e) => eprintln!("darner: the run's log is not written to a file ({e})"),
    }
}

fn open() -> std::io::Result<PathBuf> {
    let path = darner_hle::startup_error::play_log()?;
    let file = File::create(&path)?;
    // SAFETY: plain Win32 calls on handles of this process; the pipe's
    // write end stays open for the life of the process (it is the standard
    // output and error from here on).
    unsafe {
        let console = GetStdHandle(STD_OUTPUT_HANDLE);
        let (mut read, mut write): (HANDLE, HANDLE) = (std::ptr::null_mut(), std::ptr::null_mut());
        if CreatePipe(&mut read, &mut write, std::ptr::null(), 0) == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let to = Sink::new(console);
        // Raw pointers are not Send: carried as numbers.
        let (read, out) = (read as usize, to);
        std::thread::Builder::new()
            .name("darner-log".into())
            .spawn(move || pump(read as HANDLE, out, file))?;
        SetStdHandle(STD_OUTPUT_HANDLE, write);
        SetStdHandle(STD_ERROR_HANDLE, write);
    }
    // SAFETY: set before the title runs, while no other thread of ours reads
    // the environment (as `play`'s switches are).
    unsafe { std::env::set_var("DARNER_LOG_FILE", &path) };
    Ok(path)
}

/// Where the console copy goes: the console (as UTF-16, so the text shows
/// whatever its code page), a file or pipe it was redirected to (as bytes),
/// or nowhere.
struct Sink {
    handle: usize,
    console: bool,
    /// The start of a UTF-8 sequence cut at a read's end.
    carry: Vec<u8>,
}

impl Sink {
    fn new(handle: HANDLE) -> Sink {
        let usable = !handle.is_null() && handle != INVALID_HANDLE_VALUE;
        let mut mode = 0;
        // SAFETY: a query on the process's own handle.
        let console = usable && unsafe { GetConsoleMode(handle, &mut mode) } != 0;
        Sink {
            handle: if usable { handle as usize } else { 0 },
            console,
            carry: Vec::new(),
        }
    }

    fn write(&mut self, bytes: &[u8]) {
        if self.handle == 0 {
            return;
        }
        let handle = self.handle as HANDLE;
        if !self.console {
            let mut done = 0;
            // SAFETY: the bytes outlive the call.
            unsafe {
                WriteFile(
                    handle,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                    &mut done,
                    std::ptr::null_mut(),
                )
            };
            return;
        }
        self.carry.extend_from_slice(bytes);
        let whole = match std::str::from_utf8(&self.carry) {
            Ok(_) => self.carry.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.carry.len(),
        };
        let text: Vec<u16> = String::from_utf8_lossy(&self.carry[..whole])
            .encode_utf16()
            .collect();
        self.carry.drain(..whole);
        let mut done = 0;
        // SAFETY: the text outlives the call.
        unsafe {
            WriteConsoleW(
                handle,
                text.as_ptr().cast(),
                text.len() as u32,
                &mut done,
                std::ptr::null(),
            )
        };
    }
}

/// Reads the pipe until it closes: each piece to the console, and to the
/// file without the colour codes (`ESC [ ... m`), flushed at once so a crash
/// loses nothing written before it.
fn pump(read: HANDLE, mut console: Sink, mut file: File) {
    let mut buf = vec![0u8; 64 * 1024];
    let mut plain = Vec::with_capacity(buf.len());
    let mut escape = false;
    loop {
        let mut got = 0u32;
        // SAFETY: the buffer is ours and as long as said.
        let ok = unsafe {
            ReadFile(
                read,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut got,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || got == 0 {
            return;
        }
        let piece = &buf[..got as usize];
        console.write(piece);
        plain.clear();
        for &b in piece {
            match (escape, b) {
                (false, 0x1b) => escape = true,
                (false, _) => plain.push(b),
                (true, b'm') => escape = false,
                (true, _) => {}
            }
        }
        let _ = file.write_all(&plain);
    }
}
