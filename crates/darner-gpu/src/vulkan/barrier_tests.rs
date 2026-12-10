//! Tests for the barrier translator: the D3D12 enhanced-barrier remap and the
//! shape every title `Barrier` call takes.
//!
//! Kept in their own file so they do not collide with the device/memory tests
//! in `tests.rs`. Run with:
//! `cargo test -p darner-gpu --features vulkan --lib vulkan::barrier_tests -- --nocapture`
//!
//! `ash`'s flag types are not `Debug` without its `debug` feature, so every
//! check compares the underlying bits. That also reads closer to the enum
//! tables being tested: the point is that D3D12's bit 0x80 becomes Vulkan's
//! `COMPUTE_SHADER` bit, and the numbers are what the assertion is about.

use super::barriers::{self, Batch};
use super::cmd::Pool;
use super::device::{Family, Runtime};
use ash::vk;

fn sync_bits(v: u32) -> u64 {
    barriers::sync(v).as_raw()
}
fn access_bits(v: u32) -> u64 {
    barriers::access(v).as_raw()
}
fn layout_raw(v: u32) -> i32 {
    barriers::layout(v).as_raw()
}
fn stage(f: vk::PipelineStageFlags2) -> u64 {
    f.as_raw()
}
fn acc(f: vk::AccessFlags2) -> u64 {
    f.as_raw()
}
fn image_layout(l: vk::ImageLayout) -> i32 {
    l.as_raw()
}

/// The three D3D12 enums remap onto Vulkan's the way the title's own
/// constants say they should. Every check is against a value the title
/// records (`crate::barriers`' constants), so this test fails if the title's
/// enum numbers ever move.
#[test]
fn barrier_bits_remap() {
    // SYNC: the bits the title's `gctx_state_code_to_barrier_sync` produces.
    assert_eq!(sync_bits(0x1), stage(vk::PipelineStageFlags2::ALL_COMMANDS), "ALL");
    assert_eq!(
        sync_bits(0x1000),
        stage(vk::PipelineStageFlags2::ALL_COMMANDS),
        "ALL_SHADING"
    );
    assert_ne!(
        sync_bits(0x80) & stage(vk::PipelineStageFlags2::COMPUTE_SHADER),
        0,
        "COMPUTE_SHADING"
    );
    assert_ne!(
        sync_bits(0x40) & stage(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
        0,
        "RENDER_TARGET"
    );
    assert_ne!(
        sync_bits(0x200) & stage(vk::PipelineStageFlags2::COPY),
        0,
        "COPY"
    );
    assert_ne!(
        sync_bits(0x800) & stage(vk::PipelineStageFlags2::DRAW_INDIRECT),
        0,
        "EXECUTE_INDIRECT"
    );
    assert_ne!(
        sync_bits(0x20) & stage(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS),
        0,
        "DEPTH_STENCIL"
    );
    assert_ne!(
        sync_bits(0x4) & stage(vk::PipelineStageFlags2::INDEX_INPUT),
        0,
        "INDEX_INPUT"
    );
    // A bit no Vulkan stage covers over-synchronises rather than dropping.
    assert_eq!(
        sync_bits(0x2000),
        stage(vk::PipelineStageFlags2::ALL_COMMANDS),
        "VIDEO_DECODE"
    );

    // ACCESS: UAV is both read and write; NO_ACCESS is nothing.
    let uav = access_bits(0x10);
    assert_ne!(
        uav & acc(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE),
        0,
        "UAV"
    );
    assert_eq!(
        access_bits(0x8000_0000),
        acc(vk::AccessFlags2::empty()),
        "NO_ACCESS"
    );
    assert_eq!(access_bits(0), acc(vk::AccessFlags2::empty()), "COMMON");
    assert_ne!(
        access_bits(0x8) & acc(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
        0,
        "RENDER_TARGET"
    );
    assert_ne!(
        access_bits(0x400) & acc(vk::AccessFlags2::TRANSFER_WRITE),
        0,
        "COPY_DEST"
    );
    assert_ne!(
        access_bits(0x80) & acc(vk::AccessFlags2::SHADER_READ),
        0,
        "SHADER_RESOURCE"
    );

    // LAYOUT: the table, including the direct-queue twins and the console's 31.
    assert_eq!(
        layout_raw(0xFFFF_FFFF),
        image_layout(vk::ImageLayout::UNDEFINED),
        "UNDEFINED"
    );
    assert_eq!(
        layout_raw(2),
        image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        "RENDER_TARGET"
    );
    assert_eq!(
        layout_raw(6),
        image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        "SHADER_RESOURCE"
    );
    assert_eq!(
        layout_raw(7),
        image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        "COPY_SOURCE"
    );
    assert_eq!(
        layout_raw(8),
        image_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        "COPY_DEST"
    );
    assert_eq!(
        layout_raw(21),
        image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        "DIRECT_SHADER_RESOURCE"
    );
    assert_eq!(
        layout_raw(22),
        image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        "DIRECT_COPY_SOURCE"
    );
    assert_eq!(
        layout_raw(31),
        image_layout(vk::ImageLayout::PRESENT_SRC_KHR),
        "the console's displayed"
    );

    println!("barrier bits: sync, access and layout all remap as the title's constants say");
}

/// An entry that orders nothing is dropped, exactly as the D3D12 path drops
/// it: the title records plenty that only state a layout.
#[test]
fn barrier_drops_empty_entries() {
    assert!(barriers::orders_nothing(0, 0, 0, 0), "no sync, no access");
    assert!(
        barriers::orders_nothing(0, 0, 0x8000_0000, 0x8000_0000),
        "NO_ACCESS both sides"
    );
    assert!(
        !barriers::orders_nothing(0x200, 0x200, 0x400, 0x800),
        "a copy orders something"
    );
    assert!(!barriers::orders_nothing(0x200, 0, 0, 0), "sync alone orders something");

    let mut batch = Batch::new();
    batch.global(0, 0, 0, 0);
    assert!(batch.is_empty(), "an entry that orders nothing adds no barrier");
    batch.global(0x200, 0x800, 0x400, 0x80);
    assert!(!batch.is_empty(), "a real entry adds one");
    println!("barrier drop: empty entries dropped, real ones kept");
}

/// A batch records into a live command buffer: the shape every title
/// `Barrier` call takes on the Vulkan path.
#[test]
fn barrier_batch_records() {
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };

    let mut pool = Pool::new(runtime, Family::Graphics).expect("command pool");
    let cmd = pool.begin(runtime).expect("begin");

    let mut batch = Batch::new();
    // A UAV barrier: the most common one the title records.
    batch.global(0x10, 0x10, 0x10, 0x10);
    // And a compute-to-copy one.
    batch.global(0x80, 0x200, 0x10, 0x400);
    assert_eq!(batch.globals.len(), 2, "two real entries recorded");
    batch.record(runtime.device(), cmd);

    assert!(pool.end(runtime, cmd), "the recording closes");
    pool.give_back(cmd);

    // SAFETY: nothing is in flight.
    unsafe {
        let _ = runtime.device().device_wait_idle();
    }
    println!("barrier batch: 2 global barriers recorded into a live command buffer");
}

/// A texture barrier's aspect selection: a depth layout on either side names
/// the depth aspect, anything else colour. This is the check that is easiest
/// to get silently wrong, because a depth texture the title reads as colour
/// still names depth (its twin copy relies on it).
#[test]
fn texture_barrier_aspects() {
    let aspects = |o: vk::ImageLayout, n: vk::ImageLayout| barriers::aspects_for(o, n).as_raw();
    let depth = vk::ImageAspectFlags::DEPTH.as_raw();
    let color = vk::ImageAspectFlags::COLOR.as_raw();

    assert_eq!(
        aspects(
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        ),
        depth,
        "leaving a depth layout"
    );
    assert_eq!(
        aspects(
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        ),
        depth,
        "entering a depth layout"
    );
    assert_eq!(
        aspects(
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        ),
        color,
        "a colour texture"
    );
    println!("barrier aspects: depth layouts select depth, everything else colour");
}
