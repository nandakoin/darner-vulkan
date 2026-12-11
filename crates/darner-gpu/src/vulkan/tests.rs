//! A smoke test for the Vulkan host: make the device, allocate memory of
//! every kind, record a command buffer, submit it and wait.
//!
//! This is the first *executable* evidence that the back end's bottom works
//! on this machine. It touches no game data and needs no game files: it makes
//! its own buffer, its own memory and its own submission.
//!
//! Run with:
//! `cargo test -p darner-gpu --features vulkan --lib vulkan::tests -- --nocapture`
//!
//! It skips (and says so) on a machine with no Vulkan device, so the suite
//! stays green on a bare runner.

use super::device::Runtime;
use super::memory::{self, Kind};
use ash::vk;

/// The device comes up and reports the features the port needs.
#[test]
fn device_comes_up() {
    let _device_guard = super::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };

    let f = &runtime.features;
    println!("device: {}", super::device::device_name(&runtime.properties));
    println!("  sync2={} dynamic_rendering={} timeline={} device_address={}",
        f.sync2, f.dynamic_rendering, f.timeline, f.device_address);
    println!("  descriptor_indexing={} descriptor_buffer={} ray_query={} mesh_shader={}",
        f.descriptor_indexing, f.descriptor_buffer, f.ray_query, f.mesh_shader);
    println!("  storage_image_write_without_format={}", f.storage_image_write_without_format);
    println!("  limits: samplers={} sampled_images={} storage_images={} push_constants={}",
        f.max_sampler_descriptors, f.max_sampled_images, f.max_storage_images,
        f.max_push_constants);

    // The three the port cannot work without: `Runtime::new` already refused
    // a card that lacks them, so reaching here proves them.
    assert!(f.sync2, "synchronization2 is required");
    assert!(f.dynamic_rendering, "dynamic rendering is required");
    assert!(f.timeline, "timeline semaphores are required");

    // The three the port wants on this hardware.
    assert!(f.device_address, "buffer device address is required by the address model");
    assert!(f.descriptor_indexing, "descriptor indexing is required by the bindless model");
    assert!(f.ray_query, "this card should have ray query");
    assert!(f.mesh_shader, "this card should have mesh shaders");
    // `textureStore` to a format-`Unknown` storage image -- the title's typed
    // texture UAVs. Every Vulkan 1.0 device worth the name has it, but the
    // port's answer to DeepSeek 2's `MSG-…-0945` §3 depends on it being
    // requested AND present, so it is asserted rather than assumed.
    assert!(
        f.storage_image_write_without_format,
        "shaderStorageImageWriteWithoutFormat is required by textureStore on a typed UAV"
    );
}

/// A buffer, its memory, a command buffer that fills it, a submit and a wait.
/// The whole bottom of the stack in one test.
#[test]
fn buffer_round_trip() {
    let _device_guard = super::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    if super::device::too_starved_to_submit() {
        return;
    }
    let device = runtime.device();

    // 1. A buffer with a device address (the title's GPU virtual addresses).
    let size = 4096u64;
    let create = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `create` outlives the call.
    let buffer = unsafe { device.create_buffer(&create, None) }
        .expect("vkCreateBuffer");
    // SAFETY: the buffer was just made.
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    println!("buffer: {} bytes, requirements {:?}", requirements.size, requirements.memory_type_bits);

    // 2. Device-local memory for it, then bind.
    let (mem, allocated) = memory::allocate(runtime, &requirements, Kind::Default, false, true, "test")
        .expect("device-local allocation");
    // SAFETY: `mem` was allocated for exactly this buffer's requirements.
    unsafe { device.bind_buffer_memory(buffer, mem, 0) }.expect("vkBindBufferMemory");
    println!("device-local memory: {} bytes", allocated);

    // 3. A host-visible buffer to fill from the CPU.
    let staging_create = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: as above.
    let staging = unsafe { device.create_buffer(&staging_create, None) }
        .expect("vkCreateBuffer (staging)");
    // SAFETY: the buffer was just made.
    let staging_req = unsafe { device.get_buffer_memory_requirements(staging) };
    let (staging_mem, _) = memory::allocate(runtime, &staging_req, Kind::Upload, false, false, "staging")
        .expect("upload allocation");
    // SAFETY: as above.
    unsafe { device.bind_buffer_memory(staging, staging_mem, 0) }
        .expect("vkBindBufferMemory (staging)");

    // 4. Write a pattern into the staging buffer.
    // SAFETY: the memory is host-visible and the buffer is this size.
    let ptr = unsafe { device.map_memory(staging_mem, 0, size, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory");
    let pattern: Vec<u8> = (0..size as usize).map(|i| (i % 251) as u8).collect();
    // SAFETY: `ptr` maps `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), ptr.cast::<u8>(), pattern.len()) };
    // SAFETY: the memory was mapped above.
    unsafe { device.unmap_memory(staging_mem) };

    // 5. Record: a copy and a full barrier.
    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let pool = unsafe { device.create_command_pool(&pool_create, None) }
        .expect("vkCreateCommandPool");
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cmds = unsafe { device.allocate_command_buffers(&alloc) }.expect("allocate");
    let cmd = cmds[0];

    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cmd, &begin) }.expect("begin");

    let region = vk::BufferCopy::default().size(size);
    // SAFETY: both buffers are `size` and in transfer states.
    unsafe { device.cmd_copy_buffer(cmd, staging, buffer, &[region]) };

    // A `VkDependencyInfo` barrier — the shape every D3D12 `ResourceBarrier`
    // becomes.
    let barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
    let dependency = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
    // SAFETY: `dependency` outlives the call.
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cmd) }.expect("end");

    // 6. Submit with a timeline semaphore, then wait on its value.
    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");

    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded. The guard makes the
    // queue exclusive, which is what keeps parallel tests from interleaving.
    let submitted = unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    };
    // The result is asserted, not `.expect`ed, so a rare concurrent failure
    // reports *which* `VkResult` it was instead of just "vkQueueSubmit2".
    assert_eq!(submitted, Ok(()), "vkQueueSubmit2 must accept the submission");

    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: the semaphore is a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the submission should finish within 5 s");
    println!("submit: finished, timeline value 1 reached");

    // 7. Read the copy back through a readback buffer.
    let rb_create = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: as above.
    let readback = unsafe { device.create_buffer(&rb_create, None) }.expect("readback buffer");
    // SAFETY: just made.
    let rb_req = unsafe { device.get_buffer_memory_requirements(readback) };
    let (rb_mem, _) = memory::allocate(runtime, &rb_req, Kind::Readback, false, false, "readback")
        .expect("readback allocation");
    // SAFETY: as above.
    unsafe { device.bind_buffer_memory(readback, rb_mem, 0) }.expect("bind readback");

    // SAFETY: pool and command buffer are alive and reset first.
    unsafe { device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()) }.expect("reset");
    // SAFETY: as above.
    unsafe { device.begin_command_buffer(cmd, &begin) }.expect("begin 2");
    // SAFETY: both buffers are `size`.
    unsafe { device.cmd_copy_buffer(cmd, buffer, readback, &[region]) };
    // SAFETY: begun.
    unsafe { device.end_command_buffer(cmd) }.expect("end 2");

    let signal2 = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore).value(2)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit2 = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal2));
    // SAFETY: everything named is alive and recorded. The guard makes the
    // queue exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit2), vk::Fence::null())
    }
    .expect("submit 2");
    let wait2 = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore)).values(&[2u64]);
    // SAFETY: timeline semaphore.
    unsafe { device.wait_semaphores(&wait2, 5_000_000_000) }.expect("wait 2");

    // 8. Compare: the pattern must have made the round trip.
    // SAFETY: `rb_mem` is host-visible and `size` long.
    let rb_ptr = unsafe { device.map_memory(rb_mem, 0, size, vk::MemoryMapFlags::empty()) }
        .expect("map readback");
    // SAFETY: `rb_ptr` maps `size` bytes.
    let got = unsafe { std::slice::from_raw_parts(rb_ptr.cast::<u8>(), size as usize) };
    let mismatches = got.iter().zip(&pattern).filter(|(a, b)| a != b).count();
    // SAFETY: mapped above.
    unsafe { device.unmap_memory(rb_mem) };

    // SAFETY: everything is idle; destroy in reverse order.
    unsafe {
        let _ = device.device_wait_idle();
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(pool, None);
        device.destroy_buffer(readback, None);
        device.destroy_buffer(staging, None);
        device.destroy_buffer(buffer, None);
    }
    memory::free(runtime, rb_mem);
    memory::free(runtime, staging_mem);
    memory::free(runtime, mem);

    assert_eq!(mismatches, 0, "the copy should be byte-exact; {mismatches} bytes differ");
    println!("round trip: {size} bytes copied and read back, 0 mismatches");
}

/// Every heap kind resolves to a memory type on this card.
#[test]
fn memory_kinds_resolve() {
    let _device_guard = super::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    for kind in [Kind::Default, Kind::Upload, Kind::Readback] {
        // A plausible requirement: 64 KiB, any type bit the device has.
        let any_bits = (1u32 << runtime.memory.memory_type_count) - 1;
        let req = vk::MemoryRequirements {
            size: 64 * 1024,
            alignment: 256,
            memory_type_bits: any_bits,
        };
        let picked = memory::memory_type(runtime, &req, kind);
        println!("{kind:?} -> memory type {picked:?}");
        assert!(picked.is_some(), "{kind:?} should find a memory type on this card");
    }
}
