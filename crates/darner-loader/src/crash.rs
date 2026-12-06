//! Names the faulting code when title code crashes.
//!
//! A vectored handler sees every exception first, so it only prints the
//! kinds that end a process (access violations and the like, and
//! breakpoints: titles assert with `int3`, fatal without a debugger) as
//! first-chance, since a handler may still take them (ntdll's loader does
//! with its own probes). What nobody handles, of any kind (an uncaught C++
//! exception too), is reported from the unhandled-exception filter
//! (`report_unhandled`, which the runtime calls ahead of the title's own)
//! and appended to the crash log, with the title's last debug output, which
//! often states the reason. Panics of ours go to the crash log too.
//!
//! A report names the fault, the registers, the code in memory around the
//! fault (read through the kernel, so an unreadable page leaves out only its
//! part), the stack, and what the layer was doing at the time
//! ([`note_at_crash`]: the pipeline creations running). Each report is one
//! append to the crash log, so two threads' reports never interleave.
//! (The fuller report, the code bytes and the single append are ported from
//! Darner's darner-loader/src/crash.rs.)

use std::ptr::null_mut;
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
    NTSTATUS,
};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, M128A, RtlLookupFunctionEntry,
    RtlVirtualUnwind, SetUnhandledExceptionFilter, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// Frames listed per report.
pub(crate) const MAX_FRAMES: usize = 40;

/// The file crash reports are appended to, besides being printed.
static LOG: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// A line the crash report adds after the stack, from a part of the program the loader
/// does not know (the pipelines being made: a driver's compiler that faults while making
/// one is named only by its offset otherwise).
static NOTE: std::sync::OnceLock<fn() -> String> = std::sync::OnceLock::new();

/// Sets [`NOTE`]'s source, once. It runs on the crashing thread and must
/// not wait on a lock (the crash may be inside it).
pub fn note_at_crash(note: fn() -> String) {
    let _ = NOTE.set(note);
}

/// The crash log, if [`log_crashes_to`] set one (for the logs zip).
pub fn crash_log() -> Option<&'static std::path::Path> {
    LOG.get().map(std::path::PathBuf::as_path)
}

/// The build's name every crash record carries (`v2026.12.05.01-test (TEST
/// BUILD)`), given by the program.
static BUILD: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Names the build in every crash record from now on.
pub fn crash_build(name: &str) {
    let _ = BUILD.set(name.to_owned());
}

/// Also appends every unhandled-exception report and panic to `file`, so a
/// crash can be read after the console is gone.
pub fn log_crashes_to(file: std::path::PathBuf) {
    if LOG.set(file).is_ok() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            print(info);
            append_to_log(&format!(
                "darner: panic on thread {:?}: {info}\n{}",
                std::thread::current().name().unwrap_or("?"),
                title_output()
            ));
        }));
    }
}

/// Appends a failure that is not an exception (the host GPU's) to the crash
/// log, with the title's last debug output, and prints it.
pub fn log_crash(text: &str) {
    let text = format!("{text}
{}", title_output());
    eprint!("{text}");
    append_to_log(&text);
}

fn append_to_log(text: &str) {
    let Some(file) = LOG.get() else { return };
    let _ = append_record(file, text);
}

fn append_record(file: &std::path::Path, text: &str) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let build = BUILD.get().map_or(String::new(), |b| format!(", darner {b}"));
    let record = format!("unix time {now}, process {}{build}\n{text}\n", std::process::id());
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(file)?;
    // Formatting directly into the file can append fragments separately.
    // Use one append, with no lock to acquire from an exception handler.
    // Under Wine, records that two threads append at the same time can
    // interleave. There the file is locked for the write. The wait is
    // bounded, and the record is written anyway if the lock never comes.
    if on_wine() {
        lock_briefly(&file);
    }
    if file.write(record.as_bytes())? == record.len() {
        Ok(())
    } else {
        // Retrying a short write could put another report between its pieces.
        Err(Error::new(ErrorKind::WriteZero, "incomplete crash record append"))
    }
}

/// Whether this runs under Wine (its ntdll exports `wine_get_version`).
fn on_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, which is always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Takes the file's lock, trying for a bounded time: a thread that faulted
/// while holding it lets it go when its handle closes. The lock goes with the
/// handle.
fn lock_briefly(file: &std::fs::File) {
    for _ in 0..10_000 {
        match file.try_lock() {
            Err(std::fs::TryLockError::WouldBlock) => std::thread::yield_now(),
            _ => return,
        }
    }
}

/// The title's last lines of debug output, kept for crash reports.
static SAID: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const SAID_LINES: usize = 8;

/// Keeps a line of the title's debug output for the next crash report.
pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

/// The kept lines, one per report line; nothing if another thread holds
/// them (it may be the one that faulted).
fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter().map(|l| format!("  title said: {l}\n")).collect()
}

/// Installs the handlers; call once before running title code.
pub fn report_crashes() {
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe { report_unhandled(info) };
        EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: registers handlers that only read the exception they are
    // given; the title's own filter, once it sets one, takes the place of
    // ours and calls `report_unhandled` first.
    unsafe {
        AddVectoredExceptionHandler(0, Some(handler));
        SetUnhandledExceptionFilter(Some(filter));
    }
    #[cfg(feature = "diagnostics")]
    crate::tls_watch::install();
}

/// What the vectored handler reports as it happens.
const FATAL: [i32; 6] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
];

/// Console CPUs are Zen 2: titles use AMD-only instructions Intel CPUs
/// lack. Does their job instead: `clzero` (`0f 01 fc`) zeroes the 64-byte
/// line at `rax`; `monitorx`/`mwaitx` (`0f 01 fa`/`fb`) are wait hints, so
/// a spin loop around them works with mwaitx as a yield.
unsafe fn emulate_amd_only(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes valid exception pointers; the faulting
    // instruction's bytes are readable within its page, as the CPU just fetched them.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        // Only bytes inside the faulting instruction's page are read: the next page may
        // not be mapped.
        let code = context.Rip as *const u8;
        let room = 0x1000 - (context.Rip as usize & 0xfff);
        let mut bytes = [0u8; 32];
        let n = room.min(bytes.len());
        std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n);
        let bytes = &bytes[..n];
        match bytes.get(..3) {
            Some([0x0f, 0x01, 0xfc]) => ((context.Rax & !63) as *mut u8).write_bytes(0, 64),
            Some([0x0f, 0x01, 0xfa]) => {}
            Some([0x0f, 0x01, 0xfb]) => std::thread::yield_now(),
            _ => {
                if let Some(pass) = clwb_loop(bytes) {
                    // A whole write-back loop in one exception (see `clwb_loop`).
                    let limit = *gpr(context, pass.limit);
                    let base = gpr(context, pass.base);
                    *base = if *base <= limit {
                        base.wrapping_add(((limit - *base) / 64 + 1).wrapping_mul(64))
                    } else {
                        base.wrapping_add(64)
                    };
                    let flags = cmp_flags(*base, limit);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                    context.Rip += pass.len as u64;
                    return true;
                }
                if let Some(len) = clwb_len(bytes) {
                    // A write-back hint: the PC's memory is coherent, so it has nothing to do.
                    context.Rip += len as u64;
                    return true;
                }
                let Some(len) = sse4a(bytes, &mut context.Anonymous.FltSave.XmmRegisters) else {
                    return false;
                };
                context.Rip += len as u64;
                return true;
            }
        }
        context.Rip += 3;
    }
    true
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction.
fn clwb_len(code: &[u8]) -> Option<usize> {
    if *code.first()? != 0x66 {
        return None;
    }
    let at = if *code.get(1)? & 0xf0 == 0x40 { 2 } else { 1 };
    if code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = *code.get(len)? & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (len <= code.len()).then_some(len)
}

/// A `clwb` write-back loop as the title's compilers build it, one cache line a
/// pass (`base` and `limit` any registers):
///
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
///
/// An exception costs about a microsecond and the title writes back whole
/// buffers this way while it loads, so the loop is done in one: `clwb` has
/// nothing to do on the PC, `base` ends past `limit` as the last pass leaves it.
struct ClwbLoop {
    base: u8,
    limit: u8,
    /// Bytes from `clwb` to the instruction after `jbe`.
    len: usize,
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    // add base, 0x40: REX.W(+B) 83 /0 ib.
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    // cmp base, limit: REX.W 39 /r with base in r/m.
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    // jbe top.
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// The general register numbered `n` as instructions encode it.
fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

/// SSE4a's `extrq`/`insertq` (register forms, the only ones there are) on
/// the saved XMM registers; returns the instruction's length.
fn sse4a(code: &[u8], xmm: &mut [M128A; 16]) -> Option<usize> {
    let prefix = *code.first()?;
    let b1 = *code.get(1)?;
    let (rex, at) = if b1 & 0xf0 == 0x40 { (b1, 2) } else { (0, 1) };
    let op = *code.get(at + 1)?;
    if !matches!(prefix, 0x66 | 0xf2) || *code.get(at)? != 0x0f || !matches!(op, 0x78 | 0x79) {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = op == 0x78;
    let (fields, len) = if immediate {
        ((*code.get(at + 3)?, *code.get(at + 4)?), at + 5)
    } else {
        // extrq reads its fields from src's low half, insertq from its high.
        let f = if prefix == 0x66 { xmm[src].Low } else { xmm[src].High as u64 };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    if len > code.len() {
        return None;
    }
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if prefix == 0x66 {
        // extrq: register form takes its fields from src, works on dst.
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
    } else {
        let value = (xmm[src].Low & mask) << at_bit;
        xmm[dst].Low = xmm[dst].Low & !(mask << at_bit) | value;
    }
    Some(len)
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // an instruction of the console's CPU this one lacks: emulated, the title goes on
    // SAFETY: the system passes valid exception pointers.
    if unsafe { (*(*info).ExceptionRecord).ExceptionCode } == EXCEPTION_ILLEGAL_INSTRUCTION {
        // SAFETY: the faulting thread's context, for the exception being dispatched.
        let r = unsafe { crate::console_insn::emulate(&mut *(*info).ContextRecord) };
        if r != 0 {
            return r;
        }
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { emulate_amd_only(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: as above.
    if FATAL.contains(&unsafe { (*(*info).ExceptionRecord).ExceptionCode }) {
        // SAFETY: as above.
        unsafe { report("first-chance exception", info, false) };
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// For an unhandled-exception filter: reports the exception that is about
/// to end the process, and appends it to the crash log.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
pub unsafe fn report_unhandled(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    unsafe { report("unhandled exception", info, true) };
}

/// The bytes at `at` as hex, as many as the longest x86 instruction (15),
/// but none past the end of `at`'s page: the next page may not be mapped.
/// For an instruction the CPU refused, they name it (`0f 01 fd` is
/// `rdpru`), which the address alone does not. Read through the kernel: the
/// page can become unreadable before the report is written.
fn instruction_bytes(at: usize) -> Option<String> {
    let n = (0x1000 - (at & 0xfff)).min(15);
    let mut bytes = [0; 15];
    if !read_memory(at as u64, &mut bytes[..n]) {
        return None;
    }
    let hex: Vec<_> = bytes[..n].iter().map(|b| format!("{b:02x}")).collect();
    Some(hex.join(" "))
}

/// The 32 bytes before `at` and the 16 from it, as hex with `|` at `at`; each part read on its
/// own, so a page that cannot be read leaves out only its part (`??`). `None` if neither reads.
fn code_around(at: usize) -> Option<String> {
    let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ");
    let mut before = [0u8; 32];
    let mut after = [0u8; 16];
    let b = at.checked_sub(before.len()).is_some_and(|s| read_memory(s as u64, &mut before));
    let a = read_memory(at as u64, &mut after);
    if !a && !b {
        return None;
    }
    let part = |ok: bool, bytes: &[u8]| if ok { hex(bytes) } else { "??".into() };
    Some(format!("{} | {}", part(b, &before), part(a, &after)))
}

/// `buf.len()` bytes of this process from `at`, through the kernel, which
/// refuses a page that cannot be read instead of faulting: whether all of
/// them were read.
fn read_memory(at: u64, buf: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut read = 0usize;
    // SAFETY: a read into our own buffer of its length; the kernel checks
    // the source.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), at as *const _, buf.as_mut_ptr().cast(), buf.len(), &mut read)
    } != 0;
    ok && read == buf.len()
}

fn read_u32(at: usize) -> Option<u32> {
    let mut buf = [0u8; 4];
    read_memory(at as u64, &mut buf).then(|| u32::from_le_bytes(buf))
}

fn read_usize(at: usize) -> Option<usize> {
    let mut buf = [0u8; size_of::<usize>()];
    read_memory(at as u64, &mut buf).then(|| usize::from_le_bytes(buf))
}

fn read_cstr(at: usize) -> Option<String> {
    const MAX_LEN: usize = 256;
    let mut bytes = Vec::new();
    for offset in 0..MAX_LEN {
        let addr = at.checked_add(offset)?;
        let mut b = 0u8;
        if !read_memory(addr as u64, std::slice::from_mut(&mut b)) {
            return None;
        }
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// The label for the instruction bytes a report gives for this exception,
/// if it gives them: a refused instruction's, or a breakpoint's (an `int3`
/// and what follows it tell an assertion from padding).
fn faulting_instruction_label(code: NTSTATUS) -> Option<&'static str> {
    match code {
        EXCEPTION_ILLEGAL_INSTRUCTION | EXCEPTION_PRIV_INSTRUCTION => Some("code"),
        EXCEPTION_BREAKPOINT => Some("breakpoint"),
        _ => None,
    }
}

/// MSVC's code for a C++ `throw`, and its magic first parameter.
const CPP_EXCEPTION: i32 = 0xE06D_7363_u32 as i32;
const CPP_MAGIC: usize = 0x1993_0520;

/// What a C++ throw threw: the decorated name of its type, then its value
/// where that names the cause (an integer, e.g. an HRESULT; a standard
/// exception's message).
fn thrown(p: &[usize]) -> String {
    thrown_inner(p).unwrap_or_else(|| "unknown".into())
}

fn thrown_inner(p: &[usize]) -> Option<String> {
    if p.len() < 4 || p[2] == 0 {
        return None;
    }
    // ThrowInfo's RVAs are relative to `p[3]`: catchable type array at +12
    // (count, then type RVAs), each type's descriptor at +4, whose decorated
    // name starts at +16; the object is at `p[1]`.
    let types_rva = read_u32(p[2].checked_add(12)?)? as usize;
    let types = p[3].checked_add(types_rva)?;
    let count = read_u32(types)? as usize;
    if count == 0 {
        return None;
    }
    let name = |i: usize| -> Option<String> {
        let slot = types.checked_add(4)?.checked_add(i.checked_mul(4)?)?;
        let ct_rva = read_u32(slot)? as usize;
        let ct = p[3].checked_add(ct_rva)?;
        let td_rva = read_u32(ct.checked_add(4)?)? as usize;
        let descriptor = p[3].checked_add(td_rva)?;
        read_cstr(descriptor.checked_add(16)?)
    };
    let first = name(0)?;
    let value = match &*first {
        // int, unsigned, long (HRESULT), unsigned long
        ".H" | ".I" | ".J" | ".K" if p[1] != 0 => {
            read_u32(p[1]).map_or_else(String::new, |v| format!(" = {v:#010x}"))
        }
        // std::exception keeps its message after the table pointer.
        _ if p[1] != 0
            && (first == ".?AVexception@std@@"
                || (1..count.min(64))
                    .any(|i| name(i).as_deref() == Some(".?AVexception@std@@"))) =>
        {
            p[1].checked_add(size_of::<usize>())
                .and_then(read_usize)
                .filter(|&ptr| ptr != 0)
                .and_then(read_cstr)
                .map_or_else(String::new, |msg| format!(": {msg}"))
        }
        _ => String::new(),
    };
    Some(format!("{first}{value}"))
}

/// # Safety
/// See [`report_unhandled`].
unsafe fn report(what: &str, info: *const EXCEPTION_POINTERS, to_file: bool) {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    let code = record.ExceptionCode;
    let at = record.ExceptionAddress as usize;
    let p = record.ExceptionInformation;
    let detail = if code == EXCEPTION_ACCESS_VIOLATION {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({kind} {:#x}: {})", p[1], memory_at(p[1]))
    } else if code == CPP_EXCEPTION && record.NumberParameters >= 4 && p[0] == CPP_MAGIC {
        format!(" (C++ {} thrown)", thrown(&p))
    } else if let Some(label) = faulting_instruction_label(code)
        && let Some(bytes) = instruction_bytes(at)
    {
        format!(" ({label} {bytes})")
    } else {
        String::new()
    };
    // Printed line by line (a fault while unwinding must not lose the
    // lines before it), and kept for the file.
    let mut text = String::new();
    let mut line = |l: String| {
        eprintln!("{l}");
        text.push_str(&l);
        text.push('\n');
    };
    line(format!(
        "darner: {what} {:#010x} at {}{detail}",
        code as u32,
        locate(at)
    ));
    line(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        context.Rax,
        context.Rbx,
        context.Rcx,
        context.Rdx,
        context.Rsi,
        context.Rdi,
        context.Rsp,
        context.Rbp
    ));
    line(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        context.R8,
        context.R9,
        context.R10,
        context.R11,
        context.R12,
        context.R13,
        context.R14,
        context.R15
    ));
    // The code as it is in memory around the fault, to hold against the file's bytes at that
    // offset: a code byte that differs (a bad cached image, RAM or disk) shows here alone.
    if let Some(code) = code_around(at) {
        line(format!("  code in memory around the fault: {code}"));
    }
    for (i, pc) in unwind(*context).into_iter().enumerate() {
        line(format!("  #{i:<2} {}", locate(pc as usize)));
    }
    // What the layer was doing (the pipelines being made), which the stack
    // alone does not name inside a driver's compiler.
    if let Some(note) = NOTE.get().map(|f| f()).filter(|n| !n.is_empty()) {
        line(format!("  at the crash: {note}"));
    }
    // A breakpoint is a title assertion. One of them fires on a pointer
    // read from the thread's static block (the texture-request job's lists
    // at +0x188 to +0x1C8): the words
    // there say how wide the write that spoiled it was.
    if code as u32 == 0x8000_0003 {
        if let Some(index) = crate::tls::title_tls_index() {
            let array: usize;
            // SAFETY: the thread's TLS array pointer, a plain load.
            unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
            // SAFETY: the array has the title's slot; its block, if the
            // thread has one, is larger than the words read.
            let block = if array == 0 { 0 } else { unsafe { ((array + index as usize * 8) as *const usize).read() } };
            if block != 0 {
                // SAFETY: as above.
                let words: Vec<String> =
                    (0x180..0x1D0).step_by(8).map(|at| format!("{:#x}", unsafe { ((block + at) as *const u64).read() })).collect();
                line(format!("  the title's thread-local block at {block:#x}, +0x180 to +0x1c8: {}", words.join(" ")));
                #[cfg(feature = "diagnostics")]
                line(crate::tls_watch::at_assertion(block));
            }
        }
    }
    if to_file {
        let said = title_output();
        eprint!("{said}");
        text.push_str(&said);
        append_to_log(&text);
    }
}

/// Return addresses of the faulting thread's frames, from the faulting
/// instruction up, by the unwind data of each image (the Windows loader
/// registered it for title images too). Code without unwind data (our
/// thunks, leaf functions) is taken to have its return address at `rsp`.
pub(crate) fn unwind(context: CONTEXT) -> Vec<u64> {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(context, low, high, &mut frames);
    frames
}

/// A `CONTEXT` at the 16-byte alignment the unwind and capture functions need.
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) CONTEXT);

/// [`unwind`] for any thread of the process, its stack being `low..high`;
/// pushes no more than `MAX_FRAMES`, so it does not allocate when `frames`
/// has that capacity (another thread may be suspended holding the heap).
pub(crate) fn unwind_into(context: CONTEXT, low: usize, high: usize, frames: &mut Vec<u64>) {
    // `RtlVirtualUnwind` writes the context with 16-byte aligned stores, and
    // windows-sys declares `CONTEXT` without that alignment: a by-value copy on
    // the stack can land 8 bytes off and fault (seen in a debug build).
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    while frames.len() < MAX_FRAMES {
        // Stop where reading the stack would fault inside this handler.
        let rsp = context.Rsp as usize;
        if rsp < low || rsp.checked_add(8).is_none_or(|end| end > high) {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack.
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            // A function that keeps a frame register is unwound through it:
            // RtlVirtualUnwind reads the stack at that register. Sampling a
            // live thread, after a step taken by `rsp` above, the register
            // can hold anything, and the read faulted inside ntdll. Stop
            // where it does not point into this thread's stack.
            // SAFETY: `entry` is the table entry the lookup gave for `image`;
            // its unwind information lies in that image, the frame register
            // in the low four bits of its fourth byte.
            let frame_register = unsafe {
                let info = image as usize + (*entry).Anonymous.UnwindInfoAddress as usize;
                (info as *const u8).add(3).read() & 0x0F
            };
            if frame_register != 0 {
                let value = match frame_register {
                    1 => context.Rcx,
                    2 => context.Rdx,
                    3 => context.Rbx,
                    4 => context.Rsp,
                    5 => context.Rbp,
                    6 => context.Rsi,
                    7 => context.Rdi,
                    8 => context.R8,
                    9 => context.R9,
                    10 => context.R10,
                    11 => context.R11,
                    12 => context.R12,
                    13 => context.R13,
                    14 => context.R14,
                    15 => context.R15,
                    _ => context.Rax,
                } as usize;
                if value < low || value >= high {
                    break;
                }
            }
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// `module+rva`, or the bare address.
pub fn locate(address: usize) -> String {
    module_of(address).unwrap_or_else(|| format!("{address:#x}"))
}

fn module_of(address: usize) -> Option<String> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    Some(format!("{name}+{:#x}", address - module as usize))
}

/// What is at `address`, for an access violation there: nothing, memory
/// reserved but never committed, a guard page, or the protection the access
/// broke (with the module, for an image's pages). Each points at a different
/// cause: a wild pointer, an allocation whose commit failed, a stack
/// overrun, a write to code or constants.
fn memory_at(address: usize) -> String {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_IMAGE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE,
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        // Above the process's address space: Windows reports a
        // non-canonical address as all ones.
        return "outside the address space".into();
    }
    let protect = match info.State {
        MEM_FREE => return "nothing mapped there".into(),
        MEM_RESERVE => return "reserved, never committed".into(),
        _ if info.Protect & PAGE_GUARD != 0 => return "a guard page".into(),
        _ => match info.Protect & 0xff {
            PAGE_NOACCESS => "no access".into(),
            PAGE_READONLY => "read-only".into(),
            PAGE_READWRITE => "read-write".into(),
            PAGE_WRITECOPY => "copy-on-write".into(),
            PAGE_EXECUTE => "execute-only".into(),
            PAGE_EXECUTE_READ => "read-execute".into(),
            PAGE_EXECUTE_READWRITE => "read-write-execute".into(),
            PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".into(),
            _ => format!("protection {:#x}", info.Protect),
        },
    };
    match module_of(address) {
        Some(module) if info.Type == MEM_IMAGE => format!("{protect}, in {module}"),
        _ => protect,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn unwind_into_stops_cleanly_when_rsp_near_usize_max() {
        // SAFETY: zeroed CONTEXT is valid for test input.
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rip = 0x1234_5678;
        context.Rsp = u64::MAX - 4;

        let mut frames = Vec::with_capacity(MAX_FRAMES);
        unwind_into(context, 0, usize::MAX, &mut frames);
        assert_eq!(frames, [0x1234_5678]);

        context.Rsp = u64::MAX - 7;
        frames.clear();
        unwind_into(context, 0, usize::MAX, &mut frames);
        assert_eq!(frames, [0x1234_5678]);
    }

    #[test]
    fn clwb_len_and_sse4a_handle_short_page_tail_slices() {
        // Empty and truncated prefixes must return None without panicking.
        assert_eq!(clwb_len(&[]), None);
        assert_eq!(clwb_len(&[0x66]), None);
        assert_eq!(clwb_len(&[0x66, 0x0f]), None);
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae]), None);
        // Short 4-byte `clwb [rax]` near a page end (< 15 bytes) must decode.
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x30]), Some(4));
        // REX + `clwb [r8]` (5 bytes).
        assert_eq!(clwb_len(&[0x66, 0x41, 0x0f, 0xae, 0x30]), Some(5));
        // `clwb [rax + disp8]` truncated at 4 bytes -> None; complete 5 bytes -> Some(5).
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x70]), None);
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x70, 0x10]), Some(5));
        // `clwb [rsp]` (SIB) truncated at 4 bytes -> None; complete 5 bytes -> Some(5).
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34]), None);
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34, 0x24]), Some(5));
        // `clwb [rsp + disp32]` truncated at 8 bytes -> None; complete 9 bytes -> Some(9).
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34, 0x25, 0, 0, 0]), None);
        assert_eq!(clwb_len(&[0x66, 0x0f, 0xae, 0x34, 0x25, 0, 0, 0, 0]), Some(9));

        let mut xmm = [M128A { Low: 0, High: 0 }; 16];
        // Truncated SSE4a slices must return None without mutating xmm.
        assert_eq!(sse4a(&[], &mut xmm), None);
        assert_eq!(sse4a(&[0x66], &mut xmm), None);
        assert_eq!(sse4a(&[0x66, 0x0f], &mut xmm), None);
        assert_eq!(sse4a(&[0x66, 0x0f, 0x78], &mut xmm), None);
        assert_eq!(sse4a(&[0x66, 0x0f, 0x78, 0xc0], &mut xmm), None);
        assert_eq!(sse4a(&[0x66, 0x0f, 0x78, 0xc0, 0x08], &mut xmm), None);

        // Register `extrq xmm1, xmm0` (4 bytes): extract 8 bits at bit 4.
        xmm[0].Low = 0x0408;
        xmm[1].Low = 0x0ff0;
        assert_eq!(sse4a(&[0x66, 0x0f, 0x79, 0xc8], &mut xmm), Some(4));
        assert_eq!(xmm[1].Low, 0xff);

        // Immediate `extrq xmm0, 8, 4` (6 bytes).
        xmm[0].Low = 0x0ff0;
        assert_eq!(sse4a(&[0x66, 0x0f, 0x78, 0xc0, 0x08, 0x04], &mut xmm), Some(6));
        assert_eq!(xmm[0].Low, 0xff);

        // Register `insertq xmm1, xmm0` (4 bytes): insert 8 bits at bit 8.
        xmm[0] = M128A { Low: 0xab, High: 0x0808 };
        xmm[1].Low = 0x0011_0022;
        assert_eq!(sse4a(&[0xf2, 0x0f, 0x79, 0xc8], &mut xmm), Some(4));
        assert_eq!(xmm[1].Low, 0x0011_ab22);
    }

    #[test]
    fn thrown_handles_rethrow_and_invalid_pointers_safely() {
        assert_eq!(thrown(&[]), "unknown");
        assert_eq!(thrown(&[CPP_MAGIC, 0, 0]), "unknown");
        // Rethrow (`p[2] == 0`).
        assert_eq!(thrown(&[CPP_MAGIC, 0, 0, 0]), "unknown");
        // Bogus unreadable ThrowInfo pointer.
        assert_eq!(thrown(&[CPP_MAGIC, 0x1000, 0x1000, 0]), "unknown");

        #[repr(C)]
        struct MockThrow {
            throw_info: [u32; 4],
            catchable_array: [u32; 3],
            ct0: [u32; 2],
            ct1: [u32; 2],
            td0: [u8; 48],
            td1: [u8; 48],
        }

        let mut mock = MockThrow {
            throw_info: [0, 0, 0, offset_of!(MockThrow, catchable_array) as u32],
            catchable_array: [
                0,
                offset_of!(MockThrow, ct0) as u32,
                offset_of!(MockThrow, ct1) as u32,
            ],
            ct0: [0, offset_of!(MockThrow, td0) as u32],
            ct1: [0, offset_of!(MockThrow, td1) as u32],
            td0: [0; 48],
            td1: [0; 48],
        };
        let base = (&raw const mock) as usize;
        let throw_info = base + offset_of!(MockThrow, throw_info);

        // Zero catchable types -> "unknown".
        assert_eq!(thrown(&[CPP_MAGIC, 0, throw_info, base]), "unknown");

        // Integer throw (`.H`).
        mock.catchable_array[0] = 1;
        mock.td0[16..19].copy_from_slice(b".H\0");
        let int_val: u32 = 0x1234_5678;
        assert_eq!(
            thrown(&[CPP_MAGIC, (&raw const int_val) as usize, throw_info, base]),
            ".H = 0x12345678"
        );
        // Bogus object pointer still reports the type safely.
        assert_eq!(thrown(&[CPP_MAGIC, 0x1000, throw_info, base]), ".H");

        // `std::exception` subclass with valid, null, and unreadable `what()` pointers.
        #[repr(C)]
        struct MockStdException {
            vptr: usize,
            what: usize,
        }
        let runtime_err = b".?AVruntime_error@std@@\0";
        let std_exc = b".?AVexception@std@@\0";
        mock.catchable_array[0] = 2;
        mock.td0[16..16 + runtime_err.len()].copy_from_slice(runtime_err);
        mock.td1[16..16 + std_exc.len()].copy_from_slice(std_exc);

        let exc = MockStdException {
            vptr: 0,
            what: c"boom".as_ptr() as usize,
        };
        assert_eq!(
            thrown(&[CPP_MAGIC, (&raw const exc) as usize, throw_info, base]),
            ".?AVruntime_error@std@@: boom"
        );
        assert_eq!(thrown(&[CPP_MAGIC, 0, throw_info, base]), ".?AVruntime_error@std@@");
        let bad_exc = MockStdException { vptr: 0, what: 0x1000 };
        assert_eq!(
            thrown(&[CPP_MAGIC, (&raw const bad_exc) as usize, throw_info, base]),
            ".?AVruntime_error@std@@"
        );
    }
}
