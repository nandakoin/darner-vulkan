//! The SPIR-V the shader sink writes, put in front of the real driver.
//!
//! `darner-shader`'s `emit::spirv` writes SPIR-V words and checks them in
//! `darner-shader`'s own tests — the header, the word counts, the structured
//! flow. Those tests prove the *encoding* is well-formed. They cannot prove the
//! module is one Vulkan accepts, because the real validator is the driver's
//! pipeline compiler.
//!
//! So this file hands the bytes to the RTX 5070 Ti: `vkCreateShaderModule`
//! parses the module (and rejects a malformed one), and
//! `vkCreateComputePipelines` compiles it (and rejects one that parses but is
//! invalid — a bad entry point, an unstructured branch, a type error). A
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
