//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command; the order of results is the order of commands.
//!
//! Like the console's decoder, which works beside the title's CPU, commands
//! run on our own decoder threads (`DARNER_APU_ASYNC`, on unless `0`;
//! `DARNER_APU_THREADS`, 4): a title's mixer thread queues a packet and
//! comes back for its result, which is "pending" until it is decoded. A
//! stream's commands always go to the same thread, in order. `0` decodes
//! each command when it is queued, as before.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    options: u32,
    per_stream: u32,
    asynchronous: bool,
    shared: Arc<Shared>,
    state: Mutex<State>,
}

struct Shared {
    event: usize,
    streams: Vec<Mutex<Option<OpusDecoder>>>,
    in_flight: AtomicU32,
}

struct State {
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    results: VecDeque<Arc<Slot>>,
    commands: u32,
    dequeued: u32,
}

struct Slot {
    done: AtomicBool,
    result: Mutex<ApuResult>,
}

impl Slot {
    fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

enum Command {
    Activate { channels: u32 },
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

struct Job {
    shared: Arc<Shared>,
    options: u32,
    stream: usize,
    signal: bool,
    command: Command,
    slot: Arc<Slot>,
}

// SAFETY: a process command's pointers are into the connection's memory,
// which `XApuDisconnect` frees only once no command is in flight.
unsafe impl Send for Job {}

fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !cfg!(test) && std::env::var("DARNER_APU_ASYNC").map_or(true, |v| v.trim() != "0");
        tracing::info!(
            on,
            threads = threads(),
            "audio decoder: Opus decoded on our own threads (DARNER_APU_ASYNC)"
        );
        on
    })
}

fn threads() -> usize {
    std::env::var("DARNER_APU_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(4, |n| n.clamp(1, 16))
}

fn workers() -> &'static [Mutex<Sender<Job>>] {
    static WORKERS: OnceLock<Vec<Mutex<Sender<Job>>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        (0..threads())
            .map(|i| {
                let (tx, rx) = channel::<Job>();
                std::thread::Builder::new()
                    .name(format!("darner-apu-{i}"))
                    .spawn(move || {
                        raise_priority();
                        while let Ok(job) = rx.recv() {
                            run(job);
                        }
                    })
                    .expect("audio decoder thread");
                Mutex::new(tx)
            })
            .collect()
    })
}

fn raise_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: our own thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

fn run(job: Job) {
    let Job { shared, options, stream, signal, command, slot } = job;
    let mut result = *slot.result.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut decoder = shared.streams[stream].lock().unwrap_or_else(|e| e.into_inner());
        match command {
            Command::Activate { channels } => {
                tracing::trace!(stream, channels, "Opus stream: activated");
                result.error = if decoder.is_some() {
                    ALREADY_ACTIVE
                } else {
                    match OpusDecoder::new(48_000, channels as usize) {
                        Ok(d) if (1..=2).contains(&channels) => {
                            *decoder = Some(d);
                            S_OK
                        }
                        _ => {
                            odd("Opus stream: activation refused", stream, format_args!("channels={channels}"));
                            E_INVALIDARG
                        }
                    }
                };
            }
            Command::Deactivate => *decoder = None,
            Command::Reset => {
                if let Some(d) = decoder.as_mut() {
                    let _ = d.reset_state();
                }
            }
            Command::Notify => {}
            Command::Process(command) => match decoder.as_mut() {
                Some(d) => process(d, options, &command, &mut result),
                None => {
                    odd("Opus stream: packet for a stream not active", stream, format_args!(""));
                    result.error = INVALID_STREAM;
                }
            },
        }
    }
    *slot.result.lock().unwrap_or_else(|e| e.into_inner()) = result;
    slot.done.store(true, Ordering::Release);
    if signal && shared.event != 0 {
        // SAFETY: the connection's event, closed only once nothing is in flight.
        unsafe { SetEvent(shared.event as HANDLE) };
    }
    shared.in_flight.fetch_sub(1, Ordering::AcqRel);
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::debug!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder: connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        options: input.options,
        per_stream: input.commands_per_stream,
        asynchronous: asynchronous(),
        shared: Arc::new(Shared {
            event: event as usize,
            streams: (0..streams).map(|_| Mutex::new(None)).collect(),
            in_flight: AtomicU32::new(0),
        }),
        state: Mutex::new(State {
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    let started = std::time::Instant::now();
    while connection.shared.in_flight.load(Ordering::Acquire) != 0 {
        if started.elapsed() > std::time::Duration::from_secs(5) {
            tracing::warn!(
                "audio decoder: commands still running at disconnect; its memory is kept"
            );
            std::mem::forget(connection);
            return S_OK;
        }
        std::thread::yield_now();
    }
    if connection.shared.event != 0 {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.shared.event as HANDLE) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let mut state = lock(connection);
    let stream = id.stream as usize;
    if stream >= state.queued.len() {
        return INVALID_STREAM;
    }
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    let command = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let channels = unsafe { command.cast::<Activate>().read_unaligned() }.channels;
            Command::Activate { channels }
        }
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset,
        NOTIFY => Command::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return INVALID_COMMAND,
    };
    let slot = Arc::new(Slot {
        done: AtomicBool::new(false),
        result: Mutex::new(result),
    });
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    let commands = state.commands;
    state.results.push_back(Arc::clone(&slot));
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(commands) };
    }
    drop(state);
    let job = Job {
        shared: Arc::clone(&connection.shared),
        options: connection.options,
        stream,
        signal: id.options & SIGNAL != 0,
        command,
        slot,
    };
    connection.shared.in_flight.fetch_add(1, Ordering::AcqRel);
    if connection.asynchronous {
        let workers = workers();
        let worker = &workers[stream % workers.len()];
        worker.lock().unwrap_or_else(|e| e.into_inner()).send(job).expect("audio decoder thread gone");
    } else {
        run(job);
    }
    S_OK
}

thread_local! {
    static PCM_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_pcm_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    PCM_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        f(&mut buf[..len])
    })
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(decoder: &mut OpusDecoder, options: u32, command: &Process, result: &mut ApuResult) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    with_pcm_scratch(MAX_FRAMES * channels, |pcm| {
        let decoded = match decoder.decode(packet, MAX_FRAMES, pcm) {
            Ok(n) => n,
            Err(e) => {
                odd("Opus stream: packet did not decode", command.id.stream as usize, format_args!("bytes={input_length} {e:?}"));
                result.error = BAD_PACKET;
                return;
            }
        };
        let first = (command.first_frame as usize).min(decoded);
        let frames = (decoded - first)
            .min(command.frame_count as usize)
            .min(output_length as usize / (4 * channels));
        let kept = &pcm[first * channels..(first + frames) * channels];
        // SAFETY: the title's output buffer holds `output_length` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(output.cast::<f32>(), frames * channels) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                (out[i], out[frames + i]) = (frame[0], frame[1]);
            }
        } else {
            out.copy_from_slice(kept);
        }
        result.frames = frames as u32;
        result.output_length = (frames * channels * 4) as u32;
        if frames == 0 {
            odd(
                "Opus stream: packet gave no frames",
                command.id.stream as usize,
                format_args!(
                    "decoded={decoded} first_frame={} frame_count={} output_bytes={output_length}",
                    { command.first_frame },
                    { command.frame_count }
                ),
            );
        }
    });
}

/// TEMPORARY (phone audio): the first few of each kind of Opus command that gives the title no
/// sound, which the title is otherwise told only by a result's error or length.
fn odd(what: &'static str, stream: usize, detail: std::fmt::Arguments) {
    static SAID: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let count = match said.iter_mut().find(|(w, _)| *w == what) {
        Some((_, n)) => n,
        None => {
            said.push((what, 0));
            &mut said.last_mut().expect("pushed").1
        }
    };
    *count += 1;
    if *count <= 20 || count.is_power_of_two() {
        tracing::debug!(stream, count = *count, "{what}: {detail}");
    }
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    if !state.results.front().is_some_and(|slot| slot.is_done()) {
        return PENDING_RESULTS;
    }
    let slot = state.results.pop_front().expect("checked front");
    let result = *slot.result.lock().unwrap_or_else(|e| e.into_inner());
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.iter().take_while(|slot| slot.is_done()).count() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}
