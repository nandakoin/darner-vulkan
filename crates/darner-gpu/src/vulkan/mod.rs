//! The Vulkan host back end: D3D12.X command streams run on host Vulkan.
//!
//! The title's code calls D3D12.X methods through function tables it builds
//! into its own memory ([`crate::object`]). Those tables and their signatures
//! are fixed by the title and by D3D12, so this back end keeps every one of
//! them and changes only what the methods *do*: where the D3D12 host objects
//! were made with `ID3D12Device::CreateCommittedResource` and friends, the
//! Vulkan host makes `VkBuffer`s and `VkImage`s.
//!
//! * [`device`] — the instance, the physical device pick, the logical device
//!   and its queues. The bottom of everything.
//! * [`memory`] — `VkDeviceMemory` and the suballocation the title's heaps
//!   need (the place of the D3D12 Memory Allocator).
//! * [`cmd`] — `VkCommandPool` and the primary buffers a list thread records
//!   into (the place of `ID3D12CommandAllocator` + `ID3D12GraphicsCommandList`).
//! * [`sync`] — timeline semaphores and `vkQueueSubmit2` (the place of
//!   `ID3D12Fence` and `ExecuteCommandLists`).
//! * [`swapchain`] — the window's `VkSwapchainKHR` and `vkQueuePresentKHR`
//!   (the place of DXGI's swap chain and `Present`).
//! * [`barriers`] — `D3D12_BARRIER_GROUP` to `vkCmdPipelineBarrier2`. The
//!   title records *enhanced* barriers, whose three enums are D3D12's mirror
//!   of `VkPipelineStageFlags2`/`VkAccessFlags2`/`VkImageLayout`, so this is
//!   a remap and not a state machine.
//! * [`descriptor`] — root signature and heaps to `VkPipelineLayout` and one
//!   bindless set (the place of `ID3D12RootSignature` and the descriptor
//!   heaps).
//!
//! Chosen at run time by `DARNER_BACKEND=vulkan`; without it the D3D12 host
//! runs exactly as before. Compiled only with the `vulkan` feature, so a
//! build without it carries no Vulkan code at all.

pub(crate) mod addresses;
pub(crate) mod barriers;
pub(crate) mod bringup;
pub(crate) mod budget;
pub(crate) mod cache;
pub(crate) mod cmd;
pub(crate) mod coverage;
pub(crate) mod descriptor;
pub(crate) mod device;
pub(crate) mod format;
pub(crate) mod guest_cmds;
pub(crate) mod frame;
pub(crate) mod memory;
pub(crate) mod pipeline;
pub(crate) mod present_boot;
pub(crate) mod pso;
pub(crate) mod record;
pub(crate) mod replay;
pub(crate) mod resource;
pub(crate) mod retire;
pub(crate) mod shader;
pub(crate) mod solid_pair;
pub(crate) mod suballoc;
pub(crate) mod swapchain;
pub(crate) mod sync;

/// M0: a zeroed block of system RAM standing in for a texture's readback buffer
/// when the guest reads it by address and there is no D3D12 host to copy from.
/// Public because the app's copyback path (`apps/darner`) is what calls it when
/// `buffers::texture_buffer` refuses under the Vulkan backend. See
/// [`present_boot::bringup_buffer`].
pub fn bringup_buffer(resource: usize, case: u32) -> u64 {
    present_boot::bringup_buffer(resource, case)
}

/// M1 first rung: records the colour the guest cleared a render target to, so
/// the Vulkan present can show the guest's own clear instead of an invented one.
/// Called from `list::clear_rtv` before it returns early for lack of a D3D12
/// host. See [`present_boot::record_guest_clear`].
pub fn record_guest_clear(colour: [f32; 4]) {
    present_boot::record_guest_clear(colour)
}

/// Record/replay: records a guest command-list call into the per-list stream
/// and bumps the histogram. Called from list entry points under Vulkan bring-up,
/// before their early return. `list_ptr` is the list object pointer.
/// See [`guest_cmds`].
pub fn record_cmd(list_ptr: usize, r: guest_cmds::Record) {
    guest_cmds::record(list_ptr, r)
}

/// Record/replay: clears the per-list stream for the given list. Called from
/// `list::reset`.
pub fn clear_cmd_stream(list_ptr: usize) {
    guest_cmds::clear_stream(list_ptr)
}

/// Record/replay: the histogram of recorded command kinds, as `(name, count)`.
pub fn cmd_histogram() -> Vec<(&'static str, u64)> {
    guest_cmds::histogram()
}

/// Record/replay: total recorded commands.
pub fn cmd_total() -> u64 {
    guest_cmds::total()
}

/// Record/replay: per-frame counts from the last `take_stream()` call.
pub fn frame_counts() -> guest_cmds::FrameCounts {
    guest_cmds::frame_counts()
}

/// How many hard stops the boot has taken, and where. Under bring-up, a stop
/// that cannot be skipped (a non-returning branch, `mips::unreached`) is counted
/// here first, so the log and the coverage line say how far the run got before
/// it ended rather than only that it ended.
static ABORTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a hard stop at `address`. Called just before the process ends.
pub fn count_abort(address: u64) {
    let n = ABORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    tracing::error!(address = format_args!("{address:#x}"), total = n, "vulkan: a hard stop was reached");
}

/// How many hard stops were counted this run.
pub fn aborts() -> u64 {
    ABORTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Counts one guest ask the Vulkan host did **not** perform, into the
/// coverage numbers every frame carries ([`coverage`]). Public because the
/// app's copyback path (`apps/darner`) counts what it skips in bring-up the
/// same way the host's own refusals are counted: a skip that is only logged
/// is a skip the status line cannot see.
pub fn count_skipped(name: &'static str) {
    coverage::skipped(name);
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod barrier_tests;

#[cfg(test)]
mod shader_tests;

/// Reports a Vulkan-path failure the way the D3D12 path reports its own: one
/// line in the log, then the process ends with the reason in the crash report.
/// A back end cannot carry on without its device.
pub(crate) fn fail(reason: std::fmt::Arguments<'_>) {
    tracing::error!("vulkan: {reason}");
    eprintln!("vulkan: {reason}");
    std::process::exit(1);
}
