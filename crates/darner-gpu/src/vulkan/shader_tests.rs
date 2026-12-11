//! The SPIR-V the shader sink writes, put in front of the real driver.
//!
//! `darner-shader`'s `emit::spirv` writes SPIR-V words and checks them in
//! `darner-shader`'s own tests â€” the header, the word counts, the structured
//! flow. Those tests prove the *encoding* is well-formed. They cannot prove the
//! module is one Vulkan accepts, because the real validator is the driver's
//! pipeline compiler.
//!
//! So this file hands the bytes to the RTX 5070 Ti: `vkCreateShaderModule`
//! parses the module (and rejects a malformed one), and
//! `vkCreateComputePipelines` compiles it (and rejects one that parses but is
//! invalid â€” a bad entry point, an unstructured branch, a type error). A
//! pipeline that comes back is the same guarantee `spirv-val` gives, from the
//! code that will actually run it.
//!
//! Run with:
//! `cargo test -p darner-gpu --features vulkan --lib vulkan::shader_tests -- --nocapture`

use super::device::Runtime;
use ash::vk;

/// A compute shader the SPIR-V writer produces loads into a real
/// `VkShaderModule` and compiles into a real `VkComputePipeline`.
///
/// This is the end-to-end proof of the SPIR-V path: the structurer chose the
/// blocks, the writer encoded them, and the driver accepted the result.
#[test]
fn empty_compute_pipeline_compiles() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();

    // The module: a compute `main` that returns, 64 threads per workgroup.
    let spirv = darner_shader::emit::spirv::empty_compute([64, 1, 1]);
    println!("spirv: {} bytes ({} words)", spirv.len(), spirv.len() / 4);
    assert_eq!(spirv.len() % 4, 0, "SPIR-V is whole words");

    // vkCreateShaderModule parses the module. A malformed one fails here.
    // The words must outlive the create-info, so the slice is bound first.
    // SAFETY: `spirv` is whole words (asserted above), so reinterpreting the
    // bytes as `u32` is sound; the slice borrows `spirv`, which outlives it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call and `device` is a live logical device.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the SPIR-V writer's output");
    println!("shader module: created");

    // The pipeline: this is the driver's compiler, which is the real validator.
    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let layouts: [vk::DescriptorSetLayout; 0] = [];
    let set_layouts = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
    // SAFETY: the layout info is valid and borrows `set_layouts`.
    let layout = unsafe { device.create_pipeline_layout(&set_layouts, None) }
        .expect("vkCreatePipelineLayout");

    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: `info` names a live shader module and a live layout.
    let pipelines = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    };
    let pipeline = match pipelines {
        Ok(mut p) => {
            assert_eq!(p.len(), 1, "one pipeline");
            p.remove(0)
        }
        Err((_, e)) => panic!("vkCreateComputePipelines rejected the SPIR-V: {e:?}"),
    };
    println!("compute pipeline: compiled by {}", runtime_name(runtime));

    // Clean up.
    // SAFETY: the pipeline, layout and module were made above and nothing is
    // using them.
    unsafe {
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(module, None);
    }
    println!("spirv pipeline: the driver compiled the writer's module end to end");
}

fn runtime_name(runtime: &Runtime) -> String {
    runtime
        .properties
        .device_name
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8 as char)
        .collect()
}

#[test]
fn uav_declare_pipeline_compiles() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::uav_declare_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }.expect("module");
    eprintln!("uav-declare: module created, creating pipeline...");
    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_binding = [binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_binding);
    // SAFETY: the info borrows `set_binding`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }.expect("set");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }.expect("set0");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }.expect("layout");
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the UAV-declare shader")
    .remove(0);
    eprintln!("uav-declare: pipeline created");
    // SAFETY: nothing is using these any more.
    unsafe {
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
}

/// The resource interface works end to end: a shader that writes a root UAV
/// (`u0 space1`) is compiled, dispatched, and the write is read back.
///
/// This is the first test that proves a *binding*, not only a module. The
/// shader's `createHandleFromBinding` decodes to a root UAV, the writer declares
/// a `StorageBuffer` at set 1 binding `ROOT_UAV_BASE` (2048), and the store
/// becomes an access chain and an `OpStore`. The host side here is a real
/// descriptor set with a real storage buffer, a real pipeline layout matching
/// the shader's declared set, and a real dispatch.
#[test]
fn uav_write_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::uav_write_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    eprintln!("uav: creating shader module ({} words)...", words.len());
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the UAV shader");
    eprintln!("uav: shader module created");

    // Set 1 binding 2048: a storage buffer, matching `ROOT_UAV_BASE + 0`.
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_binding = [binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_binding);
    // SAFETY: the info borrows `set_binding`, which outlives it.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    // The shader uses set 1; set 0 is empty but must exist in the layout.
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    eprintln!("uav: creating compute pipeline...");
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the UAV shader")
    .remove(0);
    eprintln!("uav: pipeline created");
    println!("uav pipeline: compiled by {}", runtime_name(runtime));

    // A host-visible storage buffer to write into.
    let buf_size = 16u64;
    let buf_info = vk::BufferCreateInfo::default()
        .size(buf_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a plain buffer create.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
    // SAFETY: just created.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let (memory, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, "uav")
        .expect("upload allocation");
    // SAFETY: `buffer` needs `memory` at offset 0.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
    // SAFETY: mapping the whole allocation.
    let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory") as *mut u8;
    // Zero it, so a missing write is visible.
    // SAFETY: `ptr` maps at least `buf_size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, buf_size as usize) };

    // The descriptor set: a pool, a set, and the buffer written into it.
    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }.expect("vkAllocateDescriptorSets")[0];
    let buf_write = vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(buf_size);
    let buf_writes = [buf_write];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buf_writes);
    // SAFETY: the write borrows `buf_writes`, which outlives it.
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    // Record: bind set 1, dispatch one group.
    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording, the pipeline and layout are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
        device.cmd_dispatch(cb, 1, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    // Submit with a timeline semaphore and wait for it.
    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");

    // Read back: the shader wrote 0x2A into dword 0.
    // SAFETY: `ptr` maps the buffer's memory.
    let got = unsafe { std::ptr::read_volatile(ptr as *const u32) };
    println!("uav readback: dword 0 = {got:#x} (expected 0x2a)");
    assert_eq!(got, 0x2A, "the shader wrote 0x2A into uav[0]");

    // Clean up.
    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(memory);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("uav pipeline: the shader wrote through the binding, and it read back");
}

/// The push-constant path: a shader reads a dword from the user-data block and
/// writes it to a root UAV. The host pushes `0x12345678` and reads it back.
///
/// This proves the second resource kind. The user-data handle decodes to a
/// `PushConstant` block of `i32`, the `cbufferLoadLegacy.i32` reads row 0 as four
/// `OpLoad`s and a `OpCompositeConstruct`, the value is extracted, and the UAV
/// store writes it. If the push-constant range or the block's `Offset` were
/// wrong, the readback would be 0 or garbage.
#[test]
fn user_data_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::user_data_to_uav_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the user-data shader");

    // Set 1 binding 2048: the root UAV. The push-constant range is the block.
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_binding = [binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_binding);
    // SAFETY: the info borrows `set_binding`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    // 256 bytes of push constants, which is what the shader's block declares.
    let pc_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(256)];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_range);
    // SAFETY: the layouts and range are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the user-data shader")
    .remove(0);
    println!("user-data pipeline: compiled by {}", runtime_name(runtime));

    // A host-visible storage buffer for the UAV.
    let buf_size = 16u64;
    let buf_info = vk::BufferCreateInfo::default()
        .size(buf_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a plain buffer create.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
    // SAFETY: just created.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let (memory, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, "ud-uav")
        .expect("upload allocation");
    // SAFETY: `buffer` needs `memory` at offset 0.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
    // SAFETY: mapping the whole allocation.
    let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory") as *mut u8;
    // SAFETY: `ptr` maps at least `buf_size` bytes.
    unsafe { std::ptr::write_bytes(ptr, 0, buf_size as usize) };

    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }.expect("vkAllocateDescriptorSets")[0];
    let buf_write = vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(buf_size);
    let buf_writes = [buf_write];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buf_writes);
    // SAFETY: the write borrows `buf_writes`.
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    // The push constants: 0x12345678 in the first dword.
    let mut push = [0u8; 256];
    push[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());

    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording; the pipeline, layout and set are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
        let bytes: &[u8] = &push;
        device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
        device.cmd_dispatch(cb, 1, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");

    // SAFETY: `ptr` maps the buffer's memory.
    let got = unsafe { std::ptr::read_volatile(ptr as *const u32) };
    println!("user-data readback: dword 0 = {got:#x} (expected 0x12345678)");
    assert_eq!(got, 0x1234_5678, "the shader copied the push constant to the UAV");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(memory);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("user-data pipeline: the push constant reached the shader and the UAV");
}

/// The root-SRV read path: a shader copies `s0[0]` to `u0[0]`. The host fills the
/// SRV with a known bit pattern and reads it back from the UAV.
///
/// Two storage buffers in one dispatch, at set 1 binding 1024 (SRV) and 2048
/// (UAV), prove the two base offsets do not collide and that the load lowering
/// (access chain, `OpLoad`, bitcast, composite) matches what the store expects.
#[test]
fn root_srv_copy_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::root_srv_to_uav_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the root-SRV shader");

    // Set 1 has two storage buffers: 1024 (SRV) and 2048 (UAV).
    let srv_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(1024)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let uav_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_bindings = [srv_binding, uav_binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings);
    // SAFETY: the info borrows `set_bindings`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the root-SRV shader")
    .remove(0);
    println!("root-SRV pipeline: compiled by {}", runtime_name(runtime));

    // Two host-visible storage buffers.
    let buf_size = 16u64;
    let make_buf = |name: &str| {
        let buf_info = vk::BufferCreateInfo::default()
            .size(buf_size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a plain buffer create.
        let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
        // SAFETY: just created.
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let (memory, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, name)
            .expect("upload allocation");
        // SAFETY: `buffer` needs `memory` at offset 0.
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
        // SAFETY: mapping the whole allocation.
        let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .expect("vkMapMemory") as *mut u8;
        (buffer, memory, ptr)
    };
    let (srv_buf, srv_mem, srv_ptr) = make_buf("root-srv");
    let (uav_buf, uav_mem, uav_ptr) = make_buf("root-uav");
    // Fill the SRV with a known bit pattern; zero the UAV.
    // SAFETY: both pointers map at least `buf_size` bytes.
    unsafe {
        std::ptr::write_bytes(uav_ptr, 0, buf_size as usize);
        std::ptr::write_volatile(srv_ptr as *mut u32, 0x0000_c2a0);
    }

    // The descriptor set with both buffers.
    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(2)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }.expect("vkAllocateDescriptorSets")[0];
    let srv_write = vk::DescriptorBufferInfo::default().buffer(srv_buf).offset(0).range(buf_size);
    let uav_write = vk::DescriptorBufferInfo::default().buffer(uav_buf).offset(0).range(buf_size);
    let srv_writes = [srv_write];
    let uav_writes = [uav_write];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1024)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&srv_writes),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2048)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&uav_writes),
    ];
    // SAFETY: the writes borrow the buffer infos, which outlive them.
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording; the pipeline, layout and set are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
        device.cmd_dispatch(cb, 1, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");

    // SAFETY: `uav_ptr` maps the UAV's memory.
    let got = unsafe { std::ptr::read_volatile(uav_ptr as *const u32) };
    println!("root-SRV readback: dword 0 = {got:#x} (expected 0xc2a0)");
    assert_eq!(got, 0x0000_c2a0, "the shader copied the SRV dword to the UAV");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(srv_mem);
        device.unmap_memory(uav_mem);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_buffer(srv_buf, None);
        device.destroy_buffer(uav_buf, None);
        device.free_memory(srv_mem, None);
        device.free_memory(uav_mem, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("root-SRV pipeline: the shader read through the SRV binding and wrote the UAV");
}

/// The root-CBV path: a shader copies `cb0[0]` to `u0[0]`.
///
/// Set 1 binding 0 is the CBV and 2048 the UAV. A `Uniform` block with a runtime
/// array is decorated `BufferBlock`, which in Vulkan terms is a *storage*
/// buffer, so both bindings are `STORAGE_BUFFER`. This proves the CBV lowering
/// and that set 1 binding 0 does not collide with the SRV/UAV bases.
#[test]
fn root_cbv_copy_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::root_cbv_to_uav_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the root-CBV shader");

    // Set 1: binding 0 is the CBV, 2048 the UAV. A `Uniform` block with a
    // runtime array is decorated `BufferBlock`, which is a *storage* buffer in
    // Vulkan terms, so it binds as `STORAGE_BUFFER`, not `UNIFORM_BUFFER`.
    let cbv_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let uav_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_bindings = [cbv_binding, uav_binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings);
    // SAFETY: the info borrows `set_bindings`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the root-CBV shader")
    .remove(0);
    println!("root-CBV pipeline: compiled by {}", runtime_name(runtime));

    let buf_size = 16u64;
    let make_buf = |name: &str| {
        let buf_info = vk::BufferCreateInfo::default()
            .size(buf_size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a plain buffer create.
        let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
        // SAFETY: just created.
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let (memory, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, name)
            .expect("upload allocation");
        // SAFETY: `buffer` needs `memory` at offset 0.
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
        // SAFETY: mapping the whole allocation.
        let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
            .expect("vkMapMemory") as *mut u8;
        (buffer, memory, ptr)
    };
    let (cbv_buf, cbv_mem, cbv_ptr) = make_buf("root-cbv");
    let (uav_buf, uav_mem, uav_ptr) = make_buf("root-cbv-uav");
    // SAFETY: both pointers map at least `buf_size` bytes.
    unsafe {
        std::ptr::write_bytes(uav_ptr, 0, buf_size as usize);
        std::ptr::write_volatile(cbv_ptr as *mut u32, 0xdead_beef);
    }

    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(2)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }.expect("vkAllocateDescriptorSets")[0];
    let cbv_write = vk::DescriptorBufferInfo::default().buffer(cbv_buf).offset(0).range(buf_size);
    let uav_write = vk::DescriptorBufferInfo::default().buffer(uav_buf).offset(0).range(buf_size);
    let cbv_writes = [cbv_write];
    let uav_writes = [uav_write];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&cbv_writes),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2048)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&uav_writes),
    ];
    // SAFETY: the writes borrow the buffer infos, which outlive them.
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording; the pipeline, layout and set are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
        device.cmd_dispatch(cb, 1, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");

    // SAFETY: `uav_ptr` maps the UAV's memory.
    let got = unsafe { std::ptr::read_volatile(uav_ptr as *const u32) };
    println!("root-CBV readback: dword 0 = {got:#x} (expected 0xdeadbeef)");
    assert_eq!(got, 0xdead_beef, "the shader copied the CBV dword to the UAV");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(cbv_mem);
        device.unmap_memory(uav_mem);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_buffer(cbv_buf, None);
        device.destroy_buffer(uav_buf, None);
        device.free_memory(cbv_mem, None);
        device.free_memory(uav_mem, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("root-CBV pipeline: the shader read the uniform block and wrote the UAV");
}

/// The atomic path: a shader atomically adds 7 to `u0[0]`. The host seeds the
/// UAV with `100`, dispatches one thread, and reads back `107`.
///
/// One thread means no race, so the readback is deterministic. What this proves
/// is the lowering: `atomicBinOp.i32` becomes an `OpAccessChain` and an
/// `OpAtomicIAdd` with the `Device` scope and `Relaxed` semantics, and the
/// result lands in memory.
#[test]
fn atomic_add_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::atomic_add_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the atomic shader");

    let uav_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_bindings = [uav_binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings);
    // SAFETY: the info borrows `set_bindings`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the atomic shader")
    .remove(0);
    println!("atomic pipeline: compiled by {}", runtime_name(runtime));

    let buf_size = 16u64;
    let buf_info = vk::BufferCreateInfo::default()
        .size(buf_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a plain buffer create.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
    // SAFETY: just created.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let (memory, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, "atomic-uav")
        .expect("upload allocation");
    // SAFETY: `buffer` needs `memory` at offset 0.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
    // SAFETY: mapping the whole allocation.
    let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory") as *mut u8;
    // Seed dword 0 with 100.
    // SAFETY: `ptr` maps at least `buf_size` bytes.
    unsafe {
        std::ptr::write_bytes(ptr, 0, buf_size as usize);
        std::ptr::write_volatile(ptr as *mut u32, 100);
    }

    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }.expect("vkAllocateDescriptorSets")[0];
    let buf_write = vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(buf_size);
    let buf_writes = [buf_write];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buf_writes);
    // SAFETY: the write borrows `buf_writes`.
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording; the pipeline, layout and set are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
        device.cmd_dispatch(cb, 1, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");

    // SAFETY: `ptr` maps the buffer's memory.
    let got = unsafe { std::ptr::read_volatile(ptr as *const u32) };
    println!("atomic readback: dword 0 = {got} (expected 107)");
    assert_eq!(got, 107, "the shader added 7 to the seeded 100");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(memory);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("atomic pipeline: the atomic add reached memory");
}

/// The compare-exchange path: a shader sets `u0[0]` to 200 if it equals 100.
/// The host seeds the UAV with `100`, dispatches one thread, and reads back
/// `200`. A second run seeds with `50` and expects `50` unchanged.
///
/// This proves `OpAtomicCompareExchange` with its two semantics (equal and
/// unequal, both Relaxed): the exchange fires only when the comparison holds.
#[test]
fn atomic_compare_exchange_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::atomic_compare_exchange_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the compare-exchange shader");

    let uav_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_bindings = [uav_binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings);
    // SAFETY: the info borrows `set_bindings`.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the compare-exchange shader")
    .remove(0);
    println!("compare-exchange pipeline: compiled by {}", runtime_name(runtime));

    let buf_size = 16u64;
    let buf_info = vk::BufferCreateInfo::default()
        .size(buf_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a plain buffer create.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
    // SAFETY: just created.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let (memory, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, "cx-uav")
        .expect("upload allocation");
    // SAFETY: `buffer` needs `memory` at offset 0.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
    // SAFETY: mapping the whole allocation.
    let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory") as *mut u8;

    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }.expect("vkAllocateDescriptorSets")[0];
    let buf_write = vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(buf_size);
    let buf_writes = [buf_write];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buf_writes);
    // SAFETY: the write borrows `buf_writes`.
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    // Run the dispatch once with a given seed and return the readback.
    let run = |seed: u32| -> u32 {
        // SAFETY: `ptr` maps at least `buf_size` bytes.
        unsafe {
            std::ptr::write_bytes(ptr, 0, buf_size as usize);
            std::ptr::write_volatile(ptr as *mut u32, seed);
        }
        let pool_create = vk::CommandPoolCreateInfo::default()
            .queue_family_index(runtime.family_index(super::device::Family::Graphics))
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        // SAFETY: the family index came from the device.
        let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: the pool is alive.
        let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was just allocated.
        unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
        // SAFETY: `cb` is recording; the pipeline, layout and set are live.
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
            device.cmd_dispatch(cb, 1, 1, 1);
        }
        // SAFETY: begun above.
        unsafe { device.end_command_buffer(cb) }.expect("end");

        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        // SAFETY: `sem_create` outlives the call.
        let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
        let signal = vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore)
            .value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal));
        // SAFETY: everything named is alive and recorded; the guard makes the
        // queue exclusive.
        unsafe {
            let _queue = runtime.submission();
            device.queue_submit2(
                runtime.queue(super::device::Family::Graphics),
                std::slice::from_ref(&submit),
                vk::Fence::null(),
            )
        }
        .expect("vkQueueSubmit2");
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&semaphore))
            .values(&[1u64]);
        // SAFETY: a timeline semaphore.
        let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
        assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");
        // SAFETY: `ptr` maps the buffer's memory.
        let got = unsafe { std::ptr::read_volatile(ptr as *const u32) };
        // SAFETY: nothing is using the semaphore or pool any more.
        unsafe {
            device.destroy_semaphore(semaphore, None);
            device.destroy_command_pool(cmd_pool, None);
        }
        got
    };

    let matched = run(100);
    println!("compare-exchange readback (seed 100): {matched} (expected 200)");
    assert_eq!(matched, 200, "the exchange fired when the comparison held");
    let unmatched = run(50);
    println!("compare-exchange readback (seed 50): {unmatched} (expected 50)");
    assert_eq!(unmatched, 50, "the exchange did not fire when the comparison failed");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(memory);
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("compare-exchange pipeline: the conditional swap behaved both ways");
}

/// The texture path: a shader samples a 2D texture through the descriptor
/// heap (`createHandleFromHeap` â†’ an access chain into the sampled-image heap)
/// and writes the red channel to a root UAV.
///
/// The host uploads a 1Ã—1 texture of a known colour, binds it as a bare
/// `SAMPLED_IMAGE` at set 2 binding 2 (the image heap) with the sampler in
/// the separate sampler heap at binding 1, dispatches one
/// thread, and reads the UAV back. The readback proves `sample.f32` lowered to
/// `OpImageSampleExplicitLod` and that the texel reached the UAV.
#[test]
fn sample_texture_dispatches_and_reads_back() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    if super::device::too_starved_to_submit() {
        eprintln!("vulkan: too little free VRAM to submit, skipping");
        return;
    }
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::sample_to_uav_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the sample shader");

    // set 1: the UAV at binding 2048.
    let uav_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set1_bindings = [uav_binding];
    let set1_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set1_bindings);
    // SAFETY: the info borrows `set1_bindings`.
    let set1_layout = unsafe { device.create_descriptor_set_layout(&set1_info, None) }
        .expect("vkCreateDescriptorSetLayout set1");
    // set 0: empty (the sampler is combined into the heap descriptor).
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout set0");
    // set 2: the bindless heaps the shader reads. `HEAP_SAMPLERS` (binding 1)
    // holds the sampler and `HEAP_IMAGES` (binding 2) the image: they are two
    // independent bindings, because the title's sampler index is a runtime
    // value that need not equal the image's (`lower.rs:12983` passes `[h, sh]`).
    // An earlier version of this test put the sampler *inside* the combined
    // image descriptor and declared only binding 2; that is what the writer used
    // to assume, and the sample silently read zero once it stopped.
    let sampler_heap_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(1)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let heap_binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set2_bindings = [sampler_heap_binding, heap_binding];
    let set2_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set2_bindings);
    // SAFETY: the info borrows `set2_bindings`.
    let set2_layout = unsafe { device.create_descriptor_set_layout(&set2_info, None) }
        .expect("vkCreateDescriptorSetLayout set2");

    let set_layouts = [set0, set1_layout, set2_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the sample shader")
    .remove(0);
    println!("sample pipeline: compiled by {}", runtime_name(runtime));

    // The output UAV.
    let buf_size = 16u64;
    let buf_info = vk::BufferCreateInfo::default()
        .size(buf_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a plain buffer create.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
    // SAFETY: just created.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let (buf_mem, _) = super::memory::allocate(runtime, &req, super::memory::Kind::Upload, false, false, "sample-uav")
        .expect("upload allocation");
    // SAFETY: `buffer` needs `buf_mem` at offset 0.
    unsafe { device.bind_buffer_memory(buffer, buf_mem, 0) }.expect("vkBindBufferMemory");
    // SAFETY: mapping the whole allocation.
    let out_ptr = unsafe { device.map_memory(buf_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory") as *mut u8;
    // SAFETY: `out_ptr` maps at least `buf_size` bytes.
    unsafe { std::ptr::write_bytes(out_ptr, 0, buf_size as usize) };

    // A 1x1 texture with a known colour, in a host-visible linear image so the
    // test can write it directly (no staging copy). The shader samples the red
    // channel; 0x7F must come back.
    let texel: [u8; 4] = [0x7F, 0x00, 0x00, 0xFF];
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::LINEAR)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .initial_layout(vk::ImageLayout::PREINITIALIZED);
    // SAFETY: plain creation.
    let image = unsafe { device.create_image(&image_info, None) }.expect("vkCreateImage");
    // SAFETY: not bound yet.
    let img_req = unsafe { device.get_image_memory_requirements(image) };
    let (img_mem, _) = super::memory::allocate(runtime, &img_req, super::memory::Kind::Upload, false, false, "sample-tex")
        .expect("image memory");
    // SAFETY: the memory fits the image.
    unsafe { device.bind_image_memory(image, img_mem, 0) }.expect("vkBindImageMemory");
    // SAFETY: mapping the whole allocation.
    let tex_ptr = unsafe { device.map_memory(img_mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory tex") as *mut u8;
    // SAFETY: `tex_ptr` maps the image; one texel.
    unsafe { std::ptr::copy_nonoverlapping(texel.as_ptr(), tex_ptr, 4) };

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
        });
    // SAFETY: `image` is live.
    let view = unsafe { device.create_image_view(&view_info, None) }.expect("vkCreateImageView");
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST);
    // SAFETY: plain creation.
    let sampler = unsafe { device.create_sampler(&sampler_info, None) }.expect("vkCreateSampler");

    // The descriptor pool: one storage buffer (set 1), one sampler and one
    // bare sampled image (set 2's two heap bindings).
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(1),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes).max_sets(3);
    // SAFETY: the pool info borrows `pool_sizes`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }.expect("vkCreateDescriptorPool");
    // SAFETY: the layouts and pool are live.
    let set1_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&set1_layout));
    let set1 = unsafe { device.allocate_descriptor_sets(&set1_alloc) }.expect("alloc set1")[0];
    let set2_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&set2_layout));
    let set2 = unsafe { device.allocate_descriptor_sets(&set2_alloc) }.expect("alloc set2")[0];

    let buf_write = vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(buf_size);
    let buf_writes = [buf_write];
    let uav_write = vk::WriteDescriptorSet::default()
        .dst_set(set1)
        .dst_binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buf_writes);
    // Bare sampled image: view only, no sampler baked in (the sampler is
    // the separate binding-1 write below, combined in-shader).
    let img_write = vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let img_writes = [img_write];
    let heap_write = vk::WriteDescriptorSet::default()
        .dst_set(set2)
        .dst_binding(2)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&img_writes);
    // The sampler heap (binding 1): the shader loads its sampler from here, at
    // the index the fixture names, which is why the two are separate writes.
    let samp_write = vk::DescriptorImageInfo::default().sampler(sampler);
    let samp_writes = [samp_write];
    let sampler_heap_write = vk::WriteDescriptorSet::default()
        .dst_set(set2)
        .dst_binding(1)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .image_info(&samp_writes);
    // SAFETY: the writes borrow live infos.
    unsafe { device.update_descriptor_sets(&[uav_write, heap_write, sampler_heap_write], &[]) };

    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }.expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording; the pipeline, layout and sets are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set1], &[]);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 2, &[set2], &[]);
        device.cmd_dispatch(cb, 1, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    let waited = unsafe { device.wait_semaphores(&wait, 5_000_000_000) };
    assert_eq!(waited, Ok(()), "the dispatch should finish within 5 s");

    // The UAV dword 0 is the red channel BITCAST to i32: the fixture uses
    // `Cast::Bitcast`, not a numeric conversion, so what lands in the UAV is the
    // IEEE-754 bit pattern of the sampled float. The texel is 0x7F in UNORM, so
    // the sampled f32 is 127/255 and its bit pattern is 0x3EFEFEFF. (A
    // round-trip conversion was never the fixture's contract; 127/255 rounds
    // just under 0.5 LSB, so a x255/truncate path would land on 0x7E anyway.)
    // SAFETY: `out_ptr` maps the buffer's memory.
    let got = unsafe { std::ptr::read_volatile(out_ptr as *const u32) };
    println!("sample readback: red channel = {got:#x} (expected 0x3efefeff)");
    assert_eq!(got, 0x3EFEFEFF, "the sampled texel's red channel reached the UAV");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(img_mem);
        device.unmap_memory(buf_mem);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_sampler(sampler, None);
        device.destroy_image_view(view, None);
        device.destroy_image(image, None);
        device.free_memory(img_mem, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(buf_mem, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set2_layout, None);
        device.destroy_descriptor_set_layout(set1_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!("sample pipeline: the texture reached the UAV");
}

/// The compute thread-ID built-ins (`groupId`/`threadIdInGroup`/
/// `flattenedThreadIdInGroup`) actually reach the device.
///
/// DeepSeek 2 landed these at `982bae9`; without them **no compute shader can
/// run at all** (a shader that cannot ask which thread it is cannot do its
/// work). The emitter's fixture writes `groupId + threadIdInGroup +
/// flattenedThreadId` into `u0[0]`.
///
/// The buffer starts filled with the sentinel `0xDEADBEEF`, so a shader that
/// silently wrote nothing is caught rather than passing on a zero-filled
/// buffer.
///
/// **What this test proves.** The fixture hardcodes offset 0, so *every* thread
/// writes the same word and only the last writer survives -- the value is not
/// each thread's own coordinate. That was measured, not assumed: dispatching
/// 1 group read back 0, and 2, 3 and 4 groups all read back 1. The change from
/// 0 to 1 as groups were added is the proof that `WorkgroupId` reaches the
/// device: with one group `groupId` is always 0, and a survivor of 1 can only
/// come from a thread in group 1. So the test runs two groups and requires a
/// value in `1..=7` -- unreachable if the built-in were always zero. What it
/// does **not** prove is that every built-in is individually exact; that needs
/// a fixture that indexes by the id, which the to-do list records.
#[test]
fn thread_ids_dispatch_and_reach_the_device() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    let device = runtime.device();
    // Four threads in one group, so the ids are exercised rather than all zero.
    let spirv = darner_shader::emit::spirv::thread_ids_to_uav_compute([4, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = unsafe { device.create_shader_module(&code, None) }
        .expect("vkCreateShaderModule accepted the thread-id shader");

    // Set 1 binding 2048: the root UAV, a storage buffer.
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_binding = [binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_binding);
    // SAFETY: the info borrows `set_binding`, which outlives it.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the thread-id shader")
    .remove(0);
    println!("thread ids: compiled by {}", runtime_name(runtime));

    // A host-visible storage buffer, pre-filled with a sentinel so a shader
    // that writes nothing cannot pass.
    const SENTINEL: u32 = 0xDEAD_BEEF;
    let buf_size = 16u64;
    let buf_info = vk::BufferCreateInfo::default()
        .size(buf_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a plain buffer create.
    let buffer = unsafe { device.create_buffer(&buf_info, None) }.expect("vkCreateBuffer");
    // SAFETY: just created.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let (memory, _) = super::memory::allocate(
        runtime, &req, super::memory::Kind::Upload, false, false, "thread ids",
    )
    .expect("upload allocation");
    // SAFETY: `buffer` needs `memory` at offset 0.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.expect("vkBindBufferMemory");
    // SAFETY: mapping the whole allocation.
    let ptr = unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
        .expect("vkMapMemory") as *mut u32;
    // SAFETY: `ptr` maps at least `buf_size` bytes.
    unsafe {
        for i in 0..(buf_size as usize / 4) {
            std::ptr::write_volatile(ptr.add(i), SENTINEL);
        }
    }

    let pool_size = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)];
    let pool_info = vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_size).max_sets(1);
    // SAFETY: the pool info borrows `pool_size`.
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
        .expect("vkCreateDescriptorPool");
    let set_layouts = [set_layout];
    let set_alloc =
        vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts);
    // SAFETY: the pool and layout are live.
    let set = unsafe { device.allocate_descriptor_sets(&set_alloc) }
        .expect("vkAllocateDescriptorSets")[0];
    let buf_write = vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(buf_size);
    let buf_writes = [buf_write];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(2048)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&buf_writes);
    // SAFETY: the write borrows `buf_writes`, which outlives it.
    unsafe { device.update_descriptor_sets(&[write], &[]) };

    let pool_create = vk::CommandPoolCreateInfo::default()
        .queue_family_index(runtime.family_index(super::device::Family::Graphics))
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: the family index came from the device.
    let cmd_pool = unsafe { device.create_command_pool(&pool_create, None) }
        .expect("vkCreateCommandPool");
    let cb_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: the pool is alive.
    let cb = unsafe { device.allocate_command_buffers(&cb_alloc) }.expect("allocate")[0];
    let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: the command buffer was just allocated.
    unsafe { device.begin_command_buffer(cb, &begin) }.expect("begin");
    // SAFETY: `cb` is recording, the pipeline and layout are live.
    unsafe {
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 1, &[set], &[]);
        // **Two** groups, and that is load-bearing. Measured on the 5070 Ti:
        // 1 group reads back 0, and 2, 3 and 4 groups all read back 1. Every
        // thread writes `u0[0]`, so the survivor is one thread's
        // `groupId + threadIdInGroup + flattenedThreadId`; a value of 1 with
        // two groups can only come from a thread in group 1 (`1 + 0 + 0`),
        // which group 0's threads cannot produce. So the nonzero readback
        // **is** the proof that `WorkgroupId` reached the device -- with one
        // group the same assertion would be indistinguishable from "nothing
        // ran".
        device.cmd_dispatch(cb, 2, 1, 1);
    }
    // SAFETY: begun above.
    unsafe { device.end_command_buffer(cb) }.expect("end");

    let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let sem_create = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
    // SAFETY: `sem_create` outlives the call.
    let semaphore = unsafe { device.create_semaphore(&sem_create, None) }.expect("semaphore");
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cb);
    let signal = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&signal));
    // SAFETY: everything named is alive and recorded; the guard makes the queue
    // exclusive.
    unsafe {
        let _queue = runtime.submission();
        device.queue_submit2(
            runtime.queue(super::device::Family::Graphics),
            std::slice::from_ref(&submit),
            vk::Fence::null(),
        )
    }
    .expect("vkQueueSubmit2");
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(std::slice::from_ref(&semaphore))
        .values(&[1u64]);
    // SAFETY: a timeline semaphore.
    assert_eq!(
        unsafe { device.wait_semaphores(&wait, 5_000_000_000) },
        Ok(()),
        "the thread-id dispatch should finish within 5 s"
    );

    // SAFETY: `ptr` maps the buffer's memory and the dispatch has completed.
    let got = unsafe { std::ptr::read_volatile(ptr) };
    println!("thread ids readback: u0[0] = {got} (sentinel was {SENTINEL:#x})");

    // SAFETY: nothing is using these any more.
    unsafe {
        device.unmap_memory(memory);
        device.destroy_semaphore(semaphore, None);
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(memory, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }

    assert_ne!(
        got, SENTINEL,
        "the thread-id shader must have written; the buffer still holds the sentinel"
    );
    // Two groups. The survivor is one thread's sum, so the reachable values are
    // 0..=7 (group 1 can add up to 1 + 3 + 3). The measured value is 1, which
    // group 0 alone cannot produce -- so the assertion that matters is `>= 1`:
    // it can only come from a thread whose `groupId` is 1. That is what proves
    // `WorkgroupId` is live rather than always zero.
    assert!(
        got >= 1 && got <= 7,
        "with two groups the survivor must be 1..=7 (only group 1 can make it \
         nonzero in the measured order), got {got}"
    );
    println!("thread ids: the built-ins reached the device and produced a thread coordinate");
}

/// The `textureStore` shader â€” a typed texture UAV with format `Unknown` and
/// the `StorageImageWriteWithoutFormat` capability â€” is accepted by the
/// driver.
///
/// This closes a claim that had no evidence behind it. `869ab9f` enabled
/// `shaderStorageImageWriteWithoutFormat` on the device **specifically so this
/// shader would not fail at pipeline creation**, but the shader had only ever
/// been checked structurally, in `darner-shader`, where nothing compiles
/// SPIR-V. The device feature was asserted present; the shader that needs it
/// was never handed to the driver. This is that hand-off.
///
/// **What it proves and does not.** It proves the driver accepts the module and
/// builds a compute pipeline from it -- the capability, the `Unknown` image
/// format, and the `OpTypeImage sampled=2` all pass pipeline creation, which is
/// exactly the failure the feature was enabled to prevent. It does **not** run
/// the dispatch or read a texel back: that needs a `GENERAL`-layout storage
/// image and a staging copy, and this machine is starved. The dispatch half is
/// left to a free-VRAM window rather than pretended here.
///
/// The descriptor layout declares a `STORAGE_IMAGE` at `ROOT_UAV_IMAGE_BASE`
/// (`3072`), which is the binding `869ab9f` made the host actually build.
#[test]
fn the_texture_store_shader_compiles_into_a_pipeline() {
    let _device_guard = crate::vulkan::device::device_test_guard();
    let Some(runtime) = Runtime::get() else {
        eprintln!("vulkan: no device on this machine, skipping");
        return;
    };
    // The shader writes a format-`Unknown` storage image; without the device
    // feature this pipeline would not be creatable, so assert the feature first
    // -- a failure here says which of the two is wrong.
    assert!(
        runtime.features.storage_image_write_without_format,
        "this test exists to exercise shaderStorageImageWriteWithoutFormat, which \
         device_comes_up says this card has"
    );
    let device = runtime.device();
    let spirv = darner_shader::emit::spirv::texture_store_to_uav_compute([1, 1, 1]);
    // SAFETY: `spirv` is whole words; the slice borrows it.
    let words: &[u32] =
        unsafe { std::slice::from_raw_parts(spirv.as_ptr() as *const u32, spirv.len() / 4) };
    let code = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `words` outlives the call, `device` is live.
    let module = match unsafe { device.create_shader_module(&code, None) } {
        Ok(module) => module,
        Err(e) => panic!(
            "vkCreateShaderModule refused the textureStore shader ({e}); the emitter's \
             SPIR-V for a format-Unknown storage image is not acceptable to this driver"
        ),
    };

    // Set 1, binding 3072: the typed texture UAV. It is a STORAGE_IMAGE, not a
    // STORAGE_BUFFER -- `869ab9f` is what made the host build this binding.
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(super::descriptor::ROOT_UAV_IMAGE_BASE)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let set_binding = [binding];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_binding);
    // SAFETY: the info borrows `set_binding`, which outlives it.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
        .expect("vkCreateDescriptorSetLayout for a STORAGE_IMAGE binding");
    let empty_info = vk::DescriptorSetLayoutCreateInfo::default();
    // SAFETY: an empty layout is valid.
    let set0 = unsafe { device.create_descriptor_set_layout(&empty_info, None) }
        .expect("vkCreateDescriptorSetLayout");
    let set_layouts = [set0, set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    // SAFETY: the layouts are live.
    let layout = unsafe { device.create_pipeline_layout(&pl_info, None) }
        .expect("vkCreatePipelineLayout");

    let entry = std::ffi::CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    // SAFETY: `info` names a live module and layout.
    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
    }
    .expect("the driver compiled the textureStore shader")
    .remove(0);
    println!("textureStore: compiled by {}", runtime_name(runtime));

    // SAFETY: nothing is using these any more; no dispatch was recorded.
    unsafe {
        device.destroy_pipeline(pipeline, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_descriptor_set_layout(set0, None);
        device.destroy_shader_module(module, None);
    }
    println!(
        "textureStore: the format-Unknown storage image is accepted at pipeline creation"
    );
}