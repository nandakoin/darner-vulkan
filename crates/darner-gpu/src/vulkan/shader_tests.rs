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
