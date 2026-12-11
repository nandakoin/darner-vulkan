//! Turning a title's shader into a `VkShaderModule`.
//!
//! This is the seam between the two halves of the port: `darner-shader` lowers
//! the title's DXIL to a module and writes SPIR-V from it, and the Vulkan host
//! needs a `VkShaderModule` before a pipeline can exist. Nothing joined those
//! two until this file.
//!
//! # Why it names its refusals
//!
//! An empty SPIR-V blob is **not** an error Vulkan can see. `vkCreateShaderModule`
//! with a zero-length `pCode` is invalid usage, but a module that is well-formed
//! and simply does nothing is perfectly legal — the pipeline builds, the draw
//! runs, and the screen stays black with no message. So "the screen is black"
//! and "the screen is black because `sampleBias.f32` has no SPIR-V arm" would
//! otherwise look identical.
//!
//! [`HostShader::spirv_error`] exists so they do not: the emitter records *why*
//! it could not translate, and this module reports that reason rather than
//! handing back an empty module. That is the whole point of the type here —
//! every way this can fail is a named arm, and none of them is "silently
//! nothing".
//!
//! # What this does not do
//!
//! It does not validate the SPIR-V. Structural validation lives in
//! `darner-shader`'s tests, and full validation wants `spirv-val` or the
//! validation layers, neither of which is on this machine. The driver is the
//! last check, and it is a real one: `vkCreateShaderModule` and then pipeline
//! creation reject a module that does not make sense.

use ash::vk;

use super::device::Runtime;

/// Why a shader could not become a `VkShaderModule`.
///
/// Every arm names something the caller can act on. This is deliberately not
/// `Option`: a shader that produced nothing is never "no shader", it is one of
/// these reasons, and collapsing them to `None` is the failure this module
/// exists to avoid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The emitter could not translate the module, and said why (its
    /// [`HostShader::spirv_error`](darner_shader::emit::HostShader::spirv_error)).
    Emitter(String),
    /// The emitter produced no SPIR-V and no reason: a shader that was
    /// translated but has nothing to say, or the `vulkan` feature was off in
    /// `darner-shader` when it was built. Either way it is a bug or a
    /// misconfiguration, never a shader to skip.
    Empty,
    /// The SPIR-V is not a whole number of words. A shader module is `u32`s;
    /// a trailing byte means the blob is not SPIR-V at all.
    NotWords(usize),
    /// The driver refused the module.
    Driver(vk::Result),
}

impl Refused {
    /// The reason in one line, for a log or a refusal message. Wording is fixed
    /// here so it cannot drift between the places that report it.
    pub(crate) fn reason(&self) -> String {
        match self {
            Refused::Emitter(why) => {
                format!("the SPIR-V emitter could not translate this shader: {why}")
            }
            Refused::Empty => {
                "the shader produced no SPIR-V and no reason; either nothing was translated or \
                 darner-shader was built without its `vulkan` feature"
                    .to_string()
            }
            Refused::NotWords(len) => {
                format!("the SPIR-V is {len} bytes, not a whole number of 32-bit words")
            }
            Refused::Driver(e) => format!("the driver refused the shader module ({e})"),
        }
    }
}

/// The Vulkan stage for a shader's hardware stage.
///
/// The title's merged stages (`Ls`/`Hs`, and `Es`/`Gs`) map to their Vulkan
/// equivalents. `Ms` maps to `MESH_EXT`; whether the card supports it is a
/// pipeline-creation question, not this one.
pub(crate) fn stage_of(stage: darner_shader::HwStage) -> vk::ShaderStageFlags {
    use darner_shader::HwStage;
    match stage {
        HwStage::Ls | HwStage::Hs => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        HwStage::Es | HwStage::Gs => vk::ShaderStageFlags::GEOMETRY,
        HwStage::Vs => vk::ShaderStageFlags::VERTEX,
        HwStage::Ps => vk::ShaderStageFlags::FRAGMENT,
        HwStage::Cs => vk::ShaderStageFlags::COMPUTE,
        HwStage::Ms => vk::ShaderStageFlags::MESH_EXT,
    }
}

/// The SPIR-V words of a translated shader, or why there are none.
///
/// Separated from [`create`] so the blob can be checked (and tested) with no
/// device: a bring-up run and the corpus runner both want to know *whether* a
/// shader translated before they have a card to hand it to.
pub(crate) fn words(shader: &darner_shader::emit::HostShader) -> Result<Vec<u32>, Refused> {
    if let Some(why) = &shader.spirv_error {
        return Err(Refused::Emitter(why.clone()));
    }
    if shader.spirv.is_empty() {
        return Err(Refused::Empty);
    }
    if shader.spirv.len() % 4 != 0 {
        return Err(Refused::NotWords(shader.spirv.len()));
    }
    Ok(shader
        .spirv
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

/// Makes a `VkShaderModule` from a translated shader.
///
/// The caller owns the module and must `destroy_shader_module` it. A refusal
/// leaves nothing behind: the module is created in one call and either exists
/// or does not.
pub(crate) fn create(
    runtime: &Runtime,
    shader: &darner_shader::emit::HostShader,
) -> Result<vk::ShaderModule, Refused> {
    let words = words(shader)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    // SAFETY: `info` points at `words`, which outlives the call, and the device
    // is live.
    match unsafe { runtime.device().create_shader_module(&info, None) } {
        Ok(module) => Ok(module),
        Err(e) => {
            tracing::error!(
                stage = ?shader.stage,
                words = words.len(),
                "vulkan: the driver refused a shader module ({e})"
            );
            Err(Refused::Driver(e))
        }
    }
}

/// Destroys a module [`create`] made.
///
/// # Safety
///
/// The module must not be in use: every pipeline that names it is destroyed
/// first, and the device is idle behind it.
pub(crate) unsafe fn destroy(runtime: &Runtime, module: vk::ShaderModule) {
    if module == vk::ShaderModule::null() {
        return;
    }
    // SAFETY: the caller promised nothing uses it.
    unsafe { runtime.device().destroy_shader_module(module, None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `HostShader` with just the fields this module reads, so the checks
    /// can be exercised with no device and no real translation.
    fn shader(spirv: Vec<u8>, error: Option<&str>) -> darner_shader::emit::HostShader {
        let mut s = darner_shader::emit::HostShader {
            stage: darner_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            table_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            spirv,
            spirv_error: None,
        };
        s.spirv_error = error.map(str::to_string);
        s
    }

    /// A shader the emitter refused reports **the emitter's reason**, not a
    /// generic "empty". This is the whole point of the type: the person
    /// debugging a black screen needs to be told `sampleBias.f32` is missing,
    /// not that there was no SPIR-V.
    #[test]
    fn an_emitter_refusal_is_reported_with_its_reason() {
        let s = shader(Vec::new(), Some("sampleBias.f32 is not implemented"));
        let refused = words(&s).expect_err("a refused shader has no words");
        assert_eq!(
            refused,
            Refused::Emitter("sampleBias.f32 is not implemented".into())
        );
        let reason = refused.reason();
        assert!(
            reason.contains("sampleBias.f32"),
            "the emitter's own words must survive: {reason}"
        );
        assert!(
            reason.contains("could not translate"),
            "and be framed as a refusal: {reason}"
        );
    }

    /// An empty blob with **no** reason is its own arm, and says so plainly:
    /// it is a bug or a missing feature, never a shader to skip.
    #[test]
    fn an_empty_blob_with_no_reason_is_named_as_such() {
        let refused = words(&shader(Vec::new(), None)).expect_err("empty has no words");
        assert_eq!(refused, Refused::Empty);
        assert!(
            refused.reason().contains("no reason"),
            "{}",
            refused.reason()
        );
        assert!(
            refused.reason().contains("vulkan"),
            "the most likely cause (feature off) must be named: {}",
            refused.reason()
        );
    }

    /// A blob that is not a whole number of words is refused rather than
    /// rounded down. Rounding would hand the driver a truncated module, which
    /// is the kind of thing that fails far from here.
    #[test]
    fn a_blob_that_is_not_whole_words_is_refused() {
        let refused = words(&shader(vec![0x03, 0x02, 0x23, 0x07, 0xff], None))
            .expect_err("five bytes is not words");
        assert_eq!(refused, Refused::NotWords(5));
        assert!(
            refused.reason().contains("5 bytes"),
            "the length must be in the reason: {}",
            refused.reason()
        );
    }

    /// A well-formed blob becomes words in little-endian order — the order
    /// SPIR-V is defined in, and the order the driver reads.
    #[test]
    fn a_well_formed_blob_becomes_little_endian_words() {
        let magic = 0x0723_0203u32.to_le_bytes();
        let mut blob = magic.to_vec();
        blob.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        let got = words(&shader(blob, None)).expect("a whole blob translates");
        assert_eq!(got, vec![0x0723_0203, 0x0001_0000]);
        assert_eq!(got[0], 0x0723_0203, "the SPIR-V magic number");
    }

    /// Every hardware stage maps to a Vulkan stage, and the merged ones map to
    /// the stage they run as. A stage that mapped to `empty()` would produce a
    /// pipeline that silently never runs that shader.
    #[test]
    fn every_hardware_stage_maps_to_a_vulkan_stage() {
        use darner_shader::HwStage;
        let cases = [
            (HwStage::Ls, vk::ShaderStageFlags::TESSELLATION_CONTROL),
            (HwStage::Hs, vk::ShaderStageFlags::TESSELLATION_CONTROL),
            (HwStage::Es, vk::ShaderStageFlags::GEOMETRY),
            (HwStage::Gs, vk::ShaderStageFlags::GEOMETRY),
            (HwStage::Vs, vk::ShaderStageFlags::VERTEX),
            (HwStage::Ps, vk::ShaderStageFlags::FRAGMENT),
            (HwStage::Cs, vk::ShaderStageFlags::COMPUTE),
            (HwStage::Ms, vk::ShaderStageFlags::MESH_EXT),
        ];
        for (hw, want) in cases {
            let got = stage_of(hw);
            // `ash` flag types do not implement `Debug`, so compare raw.
            assert_eq!(
                got.as_raw(),
                want.as_raw(),
                "{hw:?} mapped to {:#x}, wanted {:#x}",
                got.as_raw(),
                want.as_raw()
            );
            assert_ne!(got.as_raw(), 0, "{hw:?} is not a stage");
        }
    }
}
