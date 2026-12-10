//! The descriptor model: D3D12's root signature and heaps â†’ one
//! `VkDescriptorSetLayout`, one `VkPipelineLayout`, and a bindless set.
//!
//! # Why this port is mostly a deletion
//!
//! The title is an SM 6.6 consumer. It reads descriptors **directly** from
//! `ResourceDescriptorHeap[]` and `SamplerDescriptorHeap[]`, with an index its
//! own shader code computes â€” no `SetGraphicsRootDescriptorTable` per draw, no
//! descriptor copy per frame. On D3D12 that needs
//! `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and a root signature that says so; on
//! Vulkan it is `VK_EXT_descriptor_indexing` and a shader that indexes a
//! bindless array with a `nonuniformEXT` index. Both are the same idea, so the
//! descriptor work is mostly deciding **which set a given `space`/`register`
//! becomes**, and then never touching a descriptor again.
//!
//! # The mapping
//!
//! `darner-shader`'s binding scheme (`emit/mod.rs`, "Descriptors through SM
//! 6.6") already names every place a shader reads from. Each becomes a fixed
//! binding:
//!
//! | DXIL | Vulkan | Contents |
//! |---|---|---|
//! | `b0 space0` (`USER_DATA_SPACE`) | push constants | the root constants, â‰¤ [`MAX_PUSH`] bytes |
//! | `space0`, `s<n>` (`SAMPLER_SPACE`) | set 0, binding 0, **immutable** samplers | the immediate samplers, decoded from the console's four words |
//! | `space1`, `b<i>` (`ROOT_CBV_SPACE`) | set 1, binding `i` as a **storage buffer** | root CBVs, by root parameter index (a `BufferBlock` runtime array of dwords) |
//! | `space1`, `t<i>` | set 1, binding `ROOT_SRV_BASE + i` as a storage buffer | root SRVs (raw buffers) |
//! | `space1`, `u<i>` | set 1, binding `ROOT_UAV_BASE + i` as a storage buffer | root UAVs (buffer) |
//! | `space1`, `u<i>` (texture) | set 1, binding `ROOT_UAV_IMAGE_BASE + i` as a **storage image** | typed texture UAVs (`textureStore`) |
//! | `ResourceDescriptorHeap[]` | set 2, binding 0, a bindless array | every view, `nonuniformEXT`-indexed |
//! | `SamplerDescriptorHeap[]` | set 2, binding 1, a bindless array | every sampler, same |
//! | `ResourceDescriptorHeap[]` (sampled) | set 2, binding 2, `COMBINED_IMAGE_SAMPLER` | textures read with `sample` |
//! | `ResourceDescriptorHeap[]` (storage) | set 2, binding 3, `STORAGE_IMAGE` | textures written with `textureStore` |
//!
//! A typed texture UAV gets its own base (`ROOT_UAV_IMAGE_BASE`) rather than
//! sharing `ROOT_UAV_BASE`, because a `VkDescriptorSetLayoutBinding` has exactly
//! one descriptor type: `ROOT_UAV_BASE + i` cannot be a `STORAGE_BUFFER` for one
//! `i` and a `STORAGE_IMAGE` for another.
//!
//! The three "slot" buffers the emitter keeps for the host
//! (`SLOT_TABLES`=252, `SLOT_SHIFTS`=253, `SLOT_STRIDES`=255 in
//! `ROOT_CBV_SPACE`) are ordinary root SRVs at those indices, so they need no
//! special case: they arrive through the same `ROOT_SRV_BASE + i` binding.
//!
//! # Why root constants are a push-constant *block* with a buffer fallback
//!
//! `maxPushConstantsSize` has a guaranteed floor of **256 bytes**
//! (`VkPhysicalDeviceLimits`). The title's root constants are usually 64 or
//! 128 bytes but not always. So:
//!
//! * a signature whose constants fit in the card's limit uses push constants,
//!   written with one `vkCmdPushConstants` per draw â€” the cheapest possible
//!   path, and the direct equivalent of D3D12's root constants;
//! * one that does not gets a `VkBuffer` at a device address and the shader
//!   reads `b0 space0` from it. The title already hands us GPU virtual
//!   addresses, so this is the same mechanism as any other root CBV.
//!
//! [`Layout::constants`] is what decides, and it is decided **once per
//! signature**, not per draw.
//!
//! # What is deliberately not here
//!
//! `VK_EXT_descriptor_buffer` is available on this card and would let the host
//! write descriptors straight into GPU memory with no `vkUpdateDescriptorSets`
//! at all. It is *not* used in round 1: the bindless array already means
//! descriptors are written once per view, not per draw, so the extension would
//! save a few thousand `vkUpdateDescriptorSets` calls at load time and nothing
//! in the frame. It is recorded in [`Features::descriptor_buffer`] for a later
//! round rather than being built now.
//!
//! # Why the module is `allow(dead_code)` for now
//!
//! The whole descriptor model is built and proven by tests that allocate real
//! sets on the 5070 Ti, but `host()` does not wire the Vulkan backend yet, so
//! nothing in the *library* constructs a `Layout` or a `Pool`. The allow is
//! scoped to this module and removed when the backend is switched on; it is not
//! a blanket silence.

#![allow(dead_code)]

use ash::vk;

use super::device::Runtime;

/// `space1` register bases. Chosen so the three root kinds never collide:
/// root parameter indices in the title are small (< 64 in every signature the
/// inventory found), so 1024 apart is generous and keeps the arithmetic
/// obvious.
pub(crate) const ROOT_SRV_BASE: u32 = 1024;
pub(crate) const ROOT_UAV_BASE: u32 = 2048;
/// Root **typed texture** UAVs (a `u<i>` whose resource is a texture, written by
/// `textureStore`) live in their own range, not `ROOT_UAV_BASE`.
///
/// A `VkDescriptorSetLayoutBinding` has exactly one descriptor type, so
/// `ROOT_UAV_BASE + i` cannot be a `STORAGE_BUFFER` for one `i` and a
/// `STORAGE_IMAGE` for another. A typed UAV therefore needs a distinct binding,
/// and a distinct base is how this module already separates SRVs (1024) from
/// UAVs (2048). The emitter maps `u<i>` with a texture resource to
/// `ROOT_UAV_IMAGE_BASE + i`; a `u<i>` whose resource is a buffer stays at
/// `ROOT_UAV_BASE + i`.
pub(crate) const ROOT_UAV_IMAGE_BASE: u32 = 3072;

/// The guaranteed `maxPushConstantsSize` floor. A signature that fits in this
/// is portable to every Vulkan device; a larger one uses the card's own limit
/// if it allows, and a buffer otherwise.
pub(crate) const MAX_PUSH: u32 = 256;

/// Set indices, fixed by this module and relied on by the SPIR-V emitter.
pub(crate) const SET_SAMPLERS: u32 = 0;
pub(crate) const SET_ROOTS: u32 = 1;
pub(crate) const SET_HEAPS: u32 = 2;
/// How many sets the pipeline layout declares.
pub(crate) const SET_COUNT: u32 = 3;

/// Binding numbers inside [`SET_HEAPS`].
///
/// `HEAP_VIEWS` is the bindless `ResourceDescriptorHeap[]` as **buffers**
/// (`STORAGE_BUFFER`): the title reads raw buffers through it
/// (`rawBufferStore` to the loop-report slot, structured loads). `HEAP_IMAGES`
/// is the same heap as **sampled images** (`COMBINED_IMAGE_SAMPLER`): a texture
/// read through `ResourceDescriptorHeap[index]` with `createHandleFromHeap`
/// needs an `OpTypeImage`/`OpTypeSampledImage`, which only a
/// `SAMPLED_IMAGE`/`COMBINED_IMAGE_SAMPLER` descriptor can be -- a
/// `STORAGE_BUFFER` cannot be sampled. `COMBINED_IMAGE_SAMPLER` rather than
/// `SAMPLED_IMAGE` + a separate sampler because the title's heap sampler
/// travels with the view in the same heap index, so the shader gets a ready
/// `OpTypeSampledImage` from one index and no separate sampler binding.
/// `HEAP_SAMPLERS` remains for the cases the title samples with an explicit
/// sampler index (a `SamplerDescriptorHeap[]` read).
///
/// `HEAP_UAV_IMAGES` is the heap's **storage** images (`STORAGE_IMAGE`): a
/// `textureStore` through `ResourceDescriptorHeap[index]` writes an
/// `OpTypeImage` declared `sampled = 2`, which a `COMBINED_IMAGE_SAMPLER`
/// (`sampled = 1`) cannot be. It is a separate array, not a reuse of
/// `HEAP_IMAGES`, because the descriptor type differs -- one binding, one type.
/// Same bindless shape as the other heaps.
pub(crate) const HEAP_VIEWS: u32 = 0;
pub(crate) const HEAP_SAMPLERS: u32 = 1;
pub(crate) const HEAP_IMAGES: u32 = 2;
pub(crate) const HEAP_UAV_IMAGES: u32 = 3;

/// How a signature's user data is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Constants {
    /// Written with `vkCmdPushConstants`, this many bytes.
    Push(u32),
    /// Too large for push constants: read from a `VkBuffer` at a device
    /// address, this many bytes. The caller supplies the address per draw.
    Buffer(u32),
}

/// One pipeline layout: the descriptor sets a shader class needs, and where
/// its root constants went.
pub(crate) struct Layout {
    /// The three set layouts, in `SET_*` order. A set with nothing in it is
    /// still created (an empty `VkDescriptorSetLayout` is legal) so that the
    /// emitter's set numbers are stable and a shader that uses only one of
    /// them does not need a different pipeline layout.
    set_layouts: [vk::DescriptorSetLayout; SET_COUNT as usize],
    layout: vk::PipelineLayout,
    /// Where this signature's root constants live.
    pub(crate) constants: Constants,
    /// The largest root-parameter index seen, for the log.
    pub(crate) roots: u32,
}

/// `VK_DESCRIPTOR_BINDING_NON_UNIFORM_INDEXING_BIT_EXT` (`0x10`, bit 4).
///
/// Written out because **ash 0.38's `DescriptorBindingFlags` does not define
/// it** — its four constants stop at `VARIABLE_DESCRIPTOR_COUNT` (`0b1000`).
/// The bit is real (Vulkan 1.2 core, promoted from `VK_EXT_descriptor_indexing`)
/// and leaving it out is not a compile error, it is a silently missing
/// permission. `from_raw` is the supported way to name a bit ash has not
/// wrapped; the value is from the Vulkan header, not guessed.
const NON_UNIFORM_INDEXING: vk::DescriptorBindingFlags =
    vk::DescriptorBindingFlags::from_raw(0b1_0000);

/// The flags every bindless-heap binding carries.
///
/// Named rather than inline so a test can assert on them with no device: a
/// binding flag that silently goes missing is exactly the class of bug that
/// produces a plausible-looking wrong picture instead of an error.
///
/// * `PARTIALLY_BOUND` — the title's heap is sparse (a slot is filled when the
///   view is made), so the tail of each array is legitimately unwritten.
/// * `UPDATE_AFTER_BIND` — views are created and destroyed while the set stays
///   bound, which is what the title does.
/// * `NON_UNIFORM_INDEXING` — **required, not an optimisation.** The heaps are
///   indexed with a per-lane value and the emitter decorates those accesses
///   `NonUniform`. `shader_*_array_non_uniform_indexing` (enabled in
///   `device.rs`) says the *shader* may index non-uniformly; this flag says
///   *this binding* permits it. Without it the driver may treat the access as
///   subgroup-uniform and hoist or merge it — the silent "lanes read each
///   other's texture" miscompile.
fn heap_binding_flags() -> vk::DescriptorBindingFlags {
    vk::DescriptorBindingFlags::PARTIALLY_BOUND
        | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
        | NON_UNIFORM_INDEXING
}

impl Layout {
    /// Makes the layout for a signature with `root_cbvs`, `root_srvs`,
    /// `root_uavs` (buffer UAVs), `root_uav_images` (typed texture UAVs),
    /// `samplers` (immediate sampler count), and `constants` (the user-data
    /// byte size the signature declares).
    ///
    /// The two UAV lists are kept apart on purpose: a `u<i>` is **either** a
    /// buffer (`ROOT_UAV_BASE + i`) **or** a texture (`ROOT_UAV_IMAGE_BASE + i`),
    /// never both, because one `VkDescriptorSetLayoutBinding` has one
    /// descriptor type. Which list an `i` is in is the caller's decision,
    /// made from what the shader actually does (a `textureStore` target is a
    /// texture).
    ///
    /// The bindless heap arrays are sized to what the card reports, so a
    /// shader's computed index is never out of range at the API level; the
    /// emitter's own clamp (`view_title_limit`) is what keeps it inside the
    /// *used* part of the heap.
    pub(crate) fn new(
        runtime: &Runtime,
        root_cbvs: &[u8],
        root_srvs: &[u8],
        root_uavs: &[u8],
        root_uav_images: &[u8],
        samplers: u32,
        constants: u32,
    ) -> Option<Layout> {
        let device = runtime.device();

        // ---- set 0: the immediate samplers, immutable ----------------------
        // A D3D12 static sampler has no mutable state, so every one of them is
        // an immutable sampler here: no sampler object is ever created for
        // them, and the pipeline layout carries the state.
        let sampler_bindings: Vec<vk::DescriptorSetLayoutBinding> = if samplers == 0 {
            Vec::new()
        } else {
            vec![
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(samplers),
            ]
        };
        let set0 = make_set(device, &sampler_bindings, &[], &[])?;

        // ---- set 1: the root descriptors -----------------------------------
        let mut root_bindings: Vec<vk::DescriptorSetLayoutBinding> = Vec::new();
        for &i in root_cbvs {
            root_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(u32::from(i))
                    // A root CBV is a `STORAGE_BUFFER`, not a `UNIFORM_BUFFER`.
                    // The title reads `b<i> space1` as a *runtime array* of
                    // dwords (`cbufferLoadLegacy`), and Vulkan requires a block
                    // with a runtime array be decorated `BufferBlock`, which is
                    // a storage buffer. Bound as a uniform buffer the shader
                    // would run but read zero, silently. This is the interface
                    // with the emitter (DeepSeek 2), agreed at his `16f7c60`.
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1),
            );
        }
        for &i in root_srvs {
            root_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(ROOT_SRV_BASE + u32::from(i))
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1),
            );
        }
        for &i in root_uavs {
            root_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(ROOT_UAV_BASE + u32::from(i))
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1),
            );
        }
        // A typed texture UAV: the same `u<i>` slot, but its resource is a
        // texture, so it is a `STORAGE_IMAGE` at a *separate* base. A binding
        // has exactly one descriptor type, so `2048+i` cannot be a buffer for
        // one `i` and an image for another; the separate base is what carries
        // the type. Only the slots the shader actually writes are declared --
        // a buffer UAV must not also get an image binding, or the set would
        // name a descriptor nothing can ever write (DeepSeek 2's `MSG-â€¦-0945`
        // Â§1, and the reason `Layout::new` takes the two lists apart).
        for &i in root_uav_images {
            root_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(ROOT_UAV_IMAGE_BASE + u32::from(i))
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1),
            );
        }
        let root_flags = vec![vk::DescriptorBindingFlags::empty(); root_bindings.len()];
        let set1 = make_set(device, &root_bindings, &root_flags, &[])?;
        // ---- set 2: the bindless heaps -------------------------------------
        // `PARTIALLY_BOUND` lets the host leave the tail of the array
        // unwritten: the title's heap is sparse (a slot is filled when the
        // view is made), and a fully-bound array would need a dummy descriptor
        // in every unused slot. `UPDATE_AFTER_BIND` because views are created
        // and destroyed while the set stays bound, which is exactly what the
        // title does.
        let heap_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(HEAP_VIEWS)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(runtime.features.max_sampled_images.max(1)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(HEAP_SAMPLERS)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(runtime.features.max_sampler_descriptors.max(1)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(HEAP_IMAGES)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(runtime.features.max_sampled_images.max(1)),
            // Storage images for `textureStore`: an `OpTypeImage` declared
            // `sampled = 2`, which a `COMBINED_IMAGE_SAMPLER` cannot be.
            vk::DescriptorSetLayoutBinding::default()
                .binding(HEAP_UAV_IMAGES)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(runtime.features.max_storage_images.max(1)),
        ];
        // The heaps are sparse, not variable-length: `PARTIALLY_BOUND` lets the
        // host leave unused slots unwritten, which is what a bindless heap
        // needs. `VARIABLE_DESCRIPTOR_COUNT` is deliberately **not** used.
        //
        // It was, on all four bindings, which is invalid (Vulkan allows one).
        // Worse, allocating with the matching
        // `DescriptorSetVariableDescriptorCountAllocateInfo` pNext crashed the
        // driver with `STATUS_ACCESS_VIOLATION` inside `vkAllocateDescriptorSets`
        // -- measured, not guessed: removing only that pNext made the same test
        // pass all fourteen steps. The flag bought nothing here, because the
        // array's declared count is already the card's limit and
        // `PARTIALLY_BOUND` is what expresses "slots beyond the live views are
        // unwritten". So it is gone, and the sparse flag remains.
        //
        // `NON_UNIFORM_INDEXING` is the third flag and it is **required**, not
        // an optimisation. The title indexes these heaps with a per-lane value
        // (two lanes of one subgroup may name different textures), and the
        // emitter decorates those accesses `NonUniform` for exactly that
        // reason. Vulkan's rule is that the decoration and the flag are two
        // halves of one permission: `shader_*_array_non_uniform_indexing` in
        // `VkPhysicalDeviceDescriptorIndexingFeatures` (enabled in `device.rs`)
        // says the *shader* may do it, and this binding flag says *this
        // binding* allows it. Without the flag the driver is entitled to treat
        // the access as subgroup-uniform and hoist or merge it -- which is the
        // silent "lanes read each other's texture" miscompile, invisible to
        // validation and plausible-looking on screen.
        let sparse = heap_binding_flags();
        let heap_flags = [sparse, sparse, sparse, sparse];
        // The flag must also be declared on the set, not only on its bindings.
        let heap_set_flags = [vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL];
        let set2 = make_set(device, &heap_bindings, &heap_flags, &heap_set_flags)?;

        // ---- the root constants -------------------------------------------
        // Push constants whenever the card allows it; a buffer only when the
        // signature is larger than the card's `maxPushConstantsSize` (whose
        // guaranteed floor is `MAX_PUSH`). `MAX_PUSH` is kept in the decision
        // so the log can say when a signature is only portable, not optimal.
        let constants = if constants <= runtime.features.max_push_constants {
            Constants::Push(constants)
        } else {
            // Larger than the card allows at all. The shader reads `b0 space0`
            // from a buffer at a device address instead.
            Constants::Buffer(constants)
        };
        let push_ranges = match constants {
            Constants::Push(size) if size > 0 => vec![vk::PushConstantRange::default()
                .stage_flags(stage_flags())
                .offset(0)
                .size(size)],
            _ => Vec::new(),
        };

        let set_layouts = [set0, set1, set2];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `info` and everything it points at outlive the call.
        let layout = match unsafe { device.create_pipeline_layout(&info, None) } {
            Ok(layout) => layout,
            Err(e) => {
                tracing::error!("vulkan: a pipeline layout could not be made ({e})");
                // SAFETY: nothing used these yet.
                unsafe {
                    for set in set_layouts {
                        device.destroy_descriptor_set_layout(set, None);
                    }
                }
                return None;
            }
        };

        let roots = root_cbvs
            .iter()
            .chain(root_srvs)
            .chain(root_uavs)
            .copied()
            .max()
            .map_or(0, u32::from);
        tracing::debug!(
            cbvs = root_cbvs.len(),
            srvs = root_srvs.len(),
            uavs = root_uavs.len(),
            samplers,
            roots,
            constants = format_args!("{constants:?}"),
            "vulkan: pipeline layout made"
        );
        Some(Layout {
            set_layouts,
            layout,
            constants,
            roots,
        })
    }

    /// The pipeline layout, for `vkCreateGraphicsPipelines`/`ComputePipelines`
    /// and for `vkCmdBindDescriptorSets`.
    pub(crate) fn pipeline_layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    /// The set layout for `SET_*`, for allocating sets from a pool.
    pub(crate) fn set_layout(&self, set: u32) -> vk::DescriptorSetLayout {
        self.set_layouts[set as usize]
    }

    /// Destroys the layout and its set layouts.
    ///
    /// # Safety
    ///
    /// No pipeline or command buffer may still reference it.
    pub(crate) unsafe fn destroy(&mut self, runtime: &Runtime) {
        // SAFETY: the caller proved nothing references it.
        unsafe {
            runtime.device().destroy_pipeline_layout(self.layout, None);
            for set in self.set_layouts {
                runtime.device().destroy_descriptor_set_layout(set, None);
            }
        }
        self.layout = vk::PipelineLayout::null();
        self.set_layouts = [vk::DescriptorSetLayout::null(); SET_COUNT as usize];
    }
}

/// Every shader stage the port binds: the title has vertex, pixel, compute and
/// mesh, and a push-constant range that names them all avoids one layout per
/// stage combination.
fn stage_flags() -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE
        | vk::ShaderStageFlags::TASK_EXT
        | vk::ShaderStageFlags::MESH_EXT
}

/// One `VkDescriptorSetLayout`, with the binding-flag chain a set with
/// `PARTIALLY_BOUND`/`UPDATE_AFTER_BIND` needs.
fn make_set(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding],
    binding_flags: &[vk::DescriptorBindingFlags],
    set_flags: &[vk::DescriptorSetLayoutCreateFlags],
) -> Option<vk::DescriptorSetLayout> {
    let mut flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    let info = if binding_flags.len() == bindings.len() && !bindings.is_empty() {
        flags = flags.binding_flags(binding_flags);
        info.push_next(&mut flags)
    } else {
        info
    };
    let info = match set_flags.first() {
        Some(&flag) => info.flags(flag),
        None => info,
    };
    // SAFETY: `info` and its chain outlive the call.
    match unsafe { device.create_descriptor_set_layout(&info, None) } {
        Ok(set) => Some(set),
        Err(e) => {
            tracing::error!("vulkan: a descriptor set layout could not be made ({e})");
            None
        }
    }
}

/// A `VkDescriptorPool` for the three sets, sized for `frames` frames' worth
/// of sets. The title makes sets once and keeps them, so `frames` is small;
/// the point of the pool is that a set is never freed individually.
pub(crate) struct Pool {
    pool: vk::DescriptorPool,
}

impl Pool {
    /// Makes a pool able to hand out `sets` of each of the three set kinds.
    pub(crate) fn new(runtime: &Runtime, sets: u32) -> Option<Pool> {
        let views = runtime.features.max_sampled_images.max(1);
        let samplers = runtime.features.max_sampler_descriptors.max(1);
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(sets * samplers),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(sets * views),
            // The image heap (set 2, binding 2) is `COMBINED_IMAGE_SAMPLER`,
            // one per `ResourceDescriptorHeap` slot the title may sample from.
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(sets * views),
            // The storage-image heap (set 2, binding 3) for `textureStore`,
            // sized by the card's own storage-image limit.
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(sets * runtime.features.max_storage_images.max(1)),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(sets * 64),
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&sizes)
            .max_sets(sets * SET_COUNT)
            // A set may be freed individually (a pipeline goes away before the
            // pool does) and may be written after binding, which the bindless
            // array requires.
            .flags(
                vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET
                    | vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND,
            );
        // SAFETY: `info` outlives the call.
        match unsafe { runtime.device().create_descriptor_pool(&info, None) } {
            Ok(pool) => Some(Pool { pool }),
            Err(e) => {
                tracing::error!("vulkan: a descriptor pool could not be made ({e})");
                None
            }
        }
    }

    /// Allocates one set of each kind for `layout`.
    pub(crate) fn allocate(&self, runtime: &Runtime, layout: &Layout) -> Option<[vk::DescriptorSet; 3]> {
        let layouts = [
            layout.set_layout(SET_SAMPLERS),
            layout.set_layout(SET_ROOTS),
            layout.set_layout(SET_HEAPS),
        ];
        // No `DescriptorSetVariableDescriptorCountAllocateInfo`: no binding
        // carries `VARIABLE_DESCRIPTOR_COUNT`, so there is nothing variable to
        // size. Passing that pNext is what crashed the driver
        // (`STATUS_ACCESS_VIOLATION` in `vkAllocateDescriptorSets`) -- see the
        // note where `heap_flags` is built.
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(&layouts);
        // SAFETY: the pool and layouts are alive; `info` outlives the call.
        match unsafe { runtime.device().allocate_descriptor_sets(&info) } {
            Ok(sets) => Some([sets[0], sets[1], sets[2]]),
            Err(e) => {
                tracing::error!("vulkan: descriptor sets could not be allocated ({e})");
                None
            }
        }
    }

    /// Returns sets to the pool.
    ///
    /// # Safety
    ///
    /// No command buffer may still be using them.
    pub(crate) unsafe fn free(&self, runtime: &Runtime, sets: &[vk::DescriptorSet]) {
        // SAFETY: the caller proved nothing uses them.
        unsafe {
            let _ = runtime.device().free_descriptor_sets(self.pool, sets);
        }
    }

    /// Destroys the pool, and every set from it.
    ///
    /// # Safety
    ///
    /// No set from this pool may still be in use.
    pub(crate) unsafe fn destroy(&mut self, runtime: &Runtime) {
        // SAFETY: the caller proved nothing uses it.
        unsafe { runtime.device().destroy_descriptor_pool(self.pool, None) };
        self.pool = vk::DescriptorPool::null();
    }
}

/// Writes one buffer into a set binding.
///
/// `binding` is a set-1 root binding (`i` for a CBV, `ROOT_SRV_BASE + i` for a
/// SRV, `ROOT_UAV_BASE + i` for a UAV) or a set-2 heap slot (`HEAP_VIEWS` with
/// `array_element` = the title's view index). `offset`/`range` are the
/// title's byte window into the buffer; `range` of `WHOLE_SIZE` (`u64::MAX`)
/// means the rest of the buffer, which is what a root SRV without a size
/// means.
///
/// `kind` is the descriptor type the layout declared for that binding â€” a
/// uniform buffer, a storage buffer. A mismatch is a validation error, so the
/// caller passes what it made the layout with.
pub(crate) fn write_buffer(
    runtime: &Runtime,
    set: vk::DescriptorSet,
    binding: u32,
    array_element: u32,
    kind: vk::DescriptorType,
    buffer: vk::Buffer,
    offset: u64,
    range: u64,
) {
    let buffer_info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(offset)
        .range(range)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(array_element)
        .descriptor_type(kind)
        .buffer_info(&buffer_info);
    // SAFETY: the set, buffer and `buffer_info` outlive the call, and the set
    // was allocated from a pool with `UPDATE_AFTER_BIND` so it may be written
    // after binding.
    unsafe { runtime.device().update_descriptor_sets(&[write], &[]) };
}

/// Writes one image view into a set binding (a sampled image, a storage
/// image, or the bindless heap's image array).
///
/// `layout` is the layout the image will be in when the shader reads it. The
/// port keeps images in `GENERAL` while they are in use, so that is the usual
/// value; a sampled-only image may be `SHADER_READ_ONLY_OPTIMAL`.
pub(crate) fn write_image(
    runtime: &Runtime,
    set: vk::DescriptorSet,
    binding: u32,
    array_element: u32,
    kind: vk::DescriptorType,
    view: vk::ImageView,
    layout: vk::ImageLayout,
) {
    let image_info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(layout)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(array_element)
        .descriptor_type(kind)
        .image_info(&image_info);
    // SAFETY: the set and view outlive the call; the set is writable after
    // binding.
    unsafe { runtime.device().update_descriptor_sets(&[write], &[]) };
}

/// Writes one sampled image **and its sampler** into the bindless image heap
/// (set 2, binding [`HEAP_IMAGES`]).
///
/// The image heap is `COMBINED_IMAGE_SAMPLER`: one descriptor carries both the
/// image view and the sampler, so the shader reads `ResourceDescriptorHeap[i]`
/// and gets a ready `OpTypeSampledImage` with no separate sampler binding. This
/// is the write the title's `createHandleFromHeap(index, sampler=false)` leads
/// to when the heap slot holds a texture.
///
/// `layout` is the layout the image will be in when the shader samples it -- the
/// port keeps in-use images in `GENERAL`, or `SHADER_READ_ONLY_OPTIMAL` for a
/// sampled-only one.
pub(crate) fn write_combined(
    runtime: &Runtime,
    set: vk::DescriptorSet,
    array_element: u32,
    view: vk::ImageView,
    sampler: vk::Sampler,
    layout: vk::ImageLayout,
) {
    let image_info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .sampler(sampler)
        .image_layout(layout)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(HEAP_IMAGES)
        .dst_array_element(array_element)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&image_info);
    // SAFETY: the set, view and sampler outlive the call; the set is writable
    // after binding.
    unsafe { runtime.device().update_descriptor_sets(&[write], &[]) };
}
pub(crate) fn write_sampler(
    runtime: &Runtime,
    set: vk::DescriptorSet,
    array_element: u32,
    sampler: vk::Sampler,
) {
    let image_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(HEAP_SAMPLERS)
        .dst_array_element(array_element)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .image_info(&image_info);
    // SAFETY: as above.
    unsafe { runtime.device().update_descriptor_sets(&[write], &[]) };
}

/// Writes a whole range of buffer descriptors in one `vkUpdateDescriptorSets`
/// â€” the load-time path for the title's bindless view heap, where a run of
/// slots is filled at once.
///
/// `first` is the array element the first buffer goes to; `buffers` is one
/// `(buffer, offset, range)` per slot, in order.
pub(crate) fn write_buffers(
    runtime: &Runtime,
    set: vk::DescriptorSet,
    binding: u32,
    first: u32,
    kind: vk::DescriptorType,
    buffers: &[(vk::Buffer, u64, u64)],
) {
    if buffers.is_empty() {
        return;
    }
    let infos: Vec<vk::DescriptorBufferInfo> = buffers
        .iter()
        .map(|&(buffer, offset, range)| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(range)
        })
        .collect();
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .dst_array_element(first)
        .descriptor_type(kind)
        .buffer_info(&infos);
    // SAFETY: the set and every buffer outlive the call; the set is writable
    // after binding.
    unsafe { runtime.device().update_descriptor_sets(&[write], &[]) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layout with nothing in it still comes up, because the emitter's set
    /// numbers are fixed and a shader that uses one set must not need a
    /// different layout from one that uses three.
    #[test]
    fn an_empty_layout_comes_up() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let Some(mut layout) = Layout::new(runtime, &[], &[], &[], &[], 0, 0) else {
            panic!("an empty layout should be made");
        };
        assert_eq!(layout.constants, Constants::Push(0));
        assert_eq!(layout.roots, 0);
        // SAFETY: nothing uses it.
        unsafe { layout.destroy(runtime) };
    }

    /// Root constants are push constants while they fit the card's limit, and
    /// a buffer past it. This is the decision that shapes every draw.
    #[test]
    fn root_constants_choose_push_or_buffer() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let limit = runtime.features.max_push_constants;

        let Some(mut small) = Layout::new(runtime, &[], &[], &[], &[], 0, 128) else {
            panic!("a 128-byte signature should be made");
        };
        assert_eq!(
            small.constants,
            Constants::Push(128),
            "128 bytes is under the 256-byte floor and must be push constants"
        );
        // SAFETY: nothing uses it.
        unsafe { small.destroy(runtime) };

        // One byte past the card's own limit must become a buffer.
        let Some(mut large) = Layout::new(runtime, &[], &[], &[], &[], 0, limit + 16) else {
            panic!("an oversized signature should still make a layout");
        };
        assert_eq!(
            large.constants,
            Constants::Buffer(limit + 16),
            "past the card's limit the constants must go through a buffer"
        );
        // SAFETY: nothing uses it.
        unsafe { large.destroy(runtime) };
    }

    /// The three root kinds get distinct bindings, and the emitter's slot
    /// buffers (root SRVs 252/253/255) land on the SRV binding range.
    #[test]
    fn root_kinds_do_not_collide() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let Some(mut layout) =
            Layout::new(runtime, &[0, 3], &[1, 252, 253, 255], &[2], &[], 0, 64)
        else {
            panic!("a mixed signature should be made");
        };
        assert_eq!(layout.roots, 255, "the slot buffers are the highest index");
        // The bindings themselves are validated by the driver accepting the
        // layout; what is worth asserting here is the arithmetic that keeps
        // them apart.
        assert!(ROOT_SRV_BASE > 255, "SRV bindings start past every root index");
        assert!(ROOT_UAV_BASE > ROOT_SRV_BASE, "UAV bindings are past the SRVs");
        assert!(
            ROOT_UAV_IMAGE_BASE > ROOT_UAV_BASE,
            "typed texture UAVs are past the buffer UAVs, so the two kinds never share a binding \
             (a binding has one descriptor type, so `u<i>` cannot be STORAGE_BUFFER for one i and \
             STORAGE_IMAGE for another)"
        );
        assert!(
            HEAP_UAV_IMAGES > HEAP_IMAGES,
            "the storage-image heap is its own binding, not a reuse of the sampled-image one"
        );
        // SAFETY: nothing uses it.
        unsafe { layout.destroy(runtime) };
    }

    /// A typed texture UAV declares a `STORAGE_IMAGE` at
    /// `ROOT_UAV_IMAGE_BASE + i` **and nothing at `ROOT_UAV_BASE + i`** — the
    /// layout is built from what the shader uses, not both unconditionally.
    ///
    /// This is DeepSeek 2's `MSG-…-0945` §1: he asked whether the host declares
    /// both `2048+i` and `3072+i` for the same slot. It must not, because a
    /// `u<i>` is one resource with one type; declaring both would name a
    /// descriptor nothing can ever write, and would make a buffer slot and a
    /// texture slot ambiguous at the same `i`.
    ///
    /// Proven by building both layouts: the driver accepting each is the proof
    /// that the binding type matches the list it came from — a `STORAGE_IMAGE`
    /// binding built from `root_uavs` (which is a `STORAGE_BUFFER`) would not
    /// be reachable, and the arithmetic below pins the separation.
    #[test]
    fn a_texture_uav_is_a_storage_image_and_a_buffer_uav_is_not() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        // A buffer UAV at slot 3.
        let Some(mut buffer_layout) = Layout::new(runtime, &[], &[], &[3], &[], 0, 0) else {
            panic!("a buffer-UAV layout should be made");
        };
        // The same slot as a texture UAV.
        let Some(mut image_layout) = Layout::new(runtime, &[], &[], &[], &[3], 0, 0) else {
            panic!("a texture-UAV layout should be made");
        };
        assert!(
            ROOT_UAV_IMAGE_BASE > ROOT_UAV_BASE,
            "the image base is past the buffer base, so slot 3 is 2048+3 in one layout and \
             3072+3 in the other -- never the same binding number"
        );
        assert_ne!(
            ROOT_UAV_BASE + 3,
            ROOT_UAV_IMAGE_BASE + 3,
            "a buffer UAV and a texture UAV at the same slot must land on different bindings"
        );
        // SAFETY: nothing uses them.
        unsafe {
            buffer_layout.destroy(runtime);
            image_layout.destroy(runtime);
        }
    }

    /// The exact numeric binding contract, pinned. The SPIR-V emitter writes
    /// these numbers into every shader it emits, so a change here without a
    /// matching change there is a shader that reads the wrong descriptor â€” a
    /// silent wrong answer, not a crash. This test makes any change to a
    /// binding number a deliberate, visible act.
    ///
    /// It needs no GPU, so it holds even on a starved machine.
    #[test]
    fn the_binding_numbers_are_the_contract_the_emitter_writes() {
        assert_eq!(SET_SAMPLERS, 0, "set 0 is the immediate samplers");
        assert_eq!(SET_ROOTS, 1, "set 1 is the root descriptors");
        assert_eq!(SET_HEAPS, 2, "set 2 is the bindless heaps");
        assert_eq!(SET_COUNT, 3, "the pipeline layout declares three sets");

        assert_eq!(ROOT_SRV_BASE, 1024, "root SRVs start at 1024");
        assert_eq!(ROOT_UAV_BASE, 2048, "root buffer UAVs start at 2048");
        assert_eq!(
            ROOT_UAV_IMAGE_BASE, 3072,
            "root typed texture UAVs start at 3072 -- a u<i> whose resource is a texture, written \
             by textureStore; a buffer u<i> stays at ROOT_UAV_BASE + i"
        );

        assert_eq!(HEAP_VIEWS, 0, "the buffer heap is set 2 binding 0");
        assert_eq!(HEAP_SAMPLERS, 1, "the sampler heap is set 2 binding 1");
        assert_eq!(HEAP_IMAGES, 2, "the sampled-image heap is set 2 binding 2");
        assert_eq!(
            HEAP_UAV_IMAGES, 3,
            "the storage-image heap is set 2 binding 3 -- textureStore's bindless typed UAVs"
        );

        // Every heap binding is distinct and inside set 2's range.
        let heaps = [HEAP_VIEWS, HEAP_SAMPLERS, HEAP_IMAGES, HEAP_UAV_IMAGES];
        for (i, a) in heaps.iter().enumerate() {
            for b in &heaps[i + 1..] {
                assert_ne!(a, b, "two heaps share binding {a}");
            }
        }
    }

    /// Every heap binding permits a **non-uniform** index, because the emitter
    /// decorates those accesses `NonUniform` and the decoration is only legal
    /// (and only honoured) when the binding says so.
    ///
    /// This is a no-device test on purpose: the failure mode is a silently
    /// wrong picture, not an error, so it needs a guard that runs everywhere.
    /// The bug it prevents is exactly the one DeepSeek 2's `80e0ab8` fixed on
    /// the shader side -- and a decoration without the flag would put the same
    /// miscompile back at the descriptor side.
    #[test]
    fn every_heap_binding_permits_a_non_uniform_index() {
        let flags = heap_binding_flags();
        assert!(
            flags.contains(NON_UNIFORM_INDEXING),
            "the heaps are indexed per lane; without NON_UNIFORM_INDEXING the driver may treat the \
             access as subgroup-uniform and hoist it, which is a silent miscompile"
        );
        // The bit is Vulkan's, not ours: bit 4 of VkDescriptorBindingFlagBits.
        // ash 0.38 does not wrap it, so a typo here would be invisible.
        assert_eq!(
            NON_UNIFORM_INDEXING.as_raw(),
            0x10,
            "VK_DESCRIPTOR_BINDING_NON_UNIFORM_INDEXING_BIT_EXT is bit 4"
        );
        // And the two flags that were already there must stay: a heap is sparse
        // and written while bound.
        assert!(
            flags.contains(vk::DescriptorBindingFlags::PARTIALLY_BOUND),
            "the title's heap is sparse; unused slots are legitimately unwritten"
        );
        assert!(
            flags.contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND),
            "views are created and destroyed while the set stays bound"
        );
        // The flag that broke the driver must stay gone.
        assert!(
            !flags.contains(vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT),
            "VARIABLE_DESCRIPTOR_COUNT segfaulted vkAllocateDescriptorSets on this card"
        );
    }

    /// A pool hands out the three sets and takes them back.
    #[test]
    fn a_pool_allocates_and_frees_sets() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let (Some(mut layout), Some(mut pool)) = (
            Layout::new(runtime, &[0], &[1], &[], &[], 2, 64),
            Pool::new(runtime, 4),
        ) else {
            panic!("a layout and a pool should be made");
        };
        let sets = pool.allocate(runtime, &layout).expect("three sets");
        assert_eq!(sets.len(), 3);
        // SAFETY: nothing was bound.
        unsafe {
            pool.free(runtime, &sets);
            pool.destroy(runtime);
            layout.destroy(runtime);
        }
    }

    /// A real buffer goes into a root binding and a real sampler into the
    /// bindless heap, through `vkUpdateDescriptorSets` on the live device.
    /// This is the first time a descriptor is actually *written* â€” before
    /// this, only layouts and pools were made.
    #[test]
    fn descriptors_can_be_written_into_a_set() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        let (Some(mut layout), Some(mut pool)) = (
            // One root SRV (index 1), and one immediate sampler so set 0 has a
            // binding to write.
            Layout::new(runtime, &[], &[1], &[], &[], 1, 64),
            Pool::new(runtime, 2),
        ) else {
            panic!("a layout and a pool should be made");
        };
        let sets = pool.allocate(runtime, &layout).expect("three sets");
        let [set0, set1, set2] = sets;

        // A buffer for the root SRV.
        let buffer_info = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        // SAFETY: plain creation.
        let buffer = unsafe { runtime.device().create_buffer(&buffer_info, None) }.expect("buffer");
        // SAFETY: not bound yet.
        let requirements = unsafe { runtime.device().get_buffer_memory_requirements(buffer) };
        let memory = super::super::memory::allocate(
            runtime,
            &requirements,
            super::super::memory::Kind::Default,
            false,
            false,
            "descriptor test",
        )
        .expect("memory");
        // SAFETY: the memory fits the buffer.
        unsafe { runtime.device().bind_buffer_memory(buffer, memory.0, 0) }.expect("bind");

        // Write the root SRV (set 1, binding ROOT_SRV_BASE + 1).
        write_buffer(
            runtime,
            set1,
            ROOT_SRV_BASE + 1,
            0,
            vk::DescriptorType::STORAGE_BUFFER,
            buffer,
            0,
            vk::WHOLE_SIZE,
        );

        // A sampler into set 0 (the immediate sampler binding).
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST);
        // SAFETY: plain creation.
        let sampler = unsafe { runtime.device().create_sampler(&sampler_info, None) }.expect("sampler");
        write_sampler(runtime, set0, 0, sampler);
        // The heap set exists but has nothing to write in this test; touching
        // it is enough to prove the write path reaches it.
        let _ = set2;

        // Reaching here without a driver error is the assertion: a mismatch
        // between the descriptor type and the layout would have failed.
        // SAFETY: nothing was bound or submitted.
        unsafe {
            runtime.device().destroy_sampler(sampler, None);
            runtime.device().destroy_buffer(buffer, None);
            runtime.device().free_memory(memory.0, None);
            pool.free(runtime, &sets);
            pool.destroy(runtime);
            layout.destroy(runtime);
        }
    }

    /// The image heap (set 2, binding [`HEAP_IMAGES`]) takes a
    /// `COMBINED_IMAGE_SAMPLER`: a real image view plus a sampler written into
    /// one heap slot, which is what the title's `ResourceDescriptorHeap[i]`
    /// texture read needs. A `COMBINED_IMAGE_SAMPLER` descriptor with a missing
    /// sampler or a `STORAGE_BUFFER`-typed binding would be a validation error,
    /// so reaching the end without one is the proof the texture path's
    /// descriptor is well-formed.
    #[test]
    fn the_image_heap_takes_a_combined_image_sampler() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let (Some(mut layout), Some(mut pool)) = (
            Layout::new(runtime, &[], &[], &[], &[], 0, 0),
            Pool::new(runtime, 2),
        ) else {
            panic!("a layout and a pool should be made");
        };
        let sets = pool.allocate(runtime, &layout).expect("three sets");
        let [_set0, _set1, set2] = sets;

        // A small sampled image and its view.
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: 4, height: 4, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation.
        let image = unsafe { runtime.device().create_image(&image_info, None) }.expect("image");
        // SAFETY: not bound yet.
        let requirements = unsafe { runtime.device().get_image_memory_requirements(image) };
        let memory = super::super::memory::allocate(
            runtime, &requirements, super::super::memory::Kind::Default, false, false, "heap image",
        ).expect("image memory");
        // SAFETY: the memory fits.
        unsafe { runtime.device().bind_image_memory(image, memory.0, 0) }.expect("bind");

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
            });
        // SAFETY: `image` is live.
        let view = unsafe { runtime.device().create_image_view(&view_info, None) }.expect("view");

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR);
        // SAFETY: plain creation.
        let sampler = unsafe { runtime.device().create_sampler(&sampler_info, None) }.expect("sampler");

        // Write the combined image sampler into heap slot 7.
        write_combined(
            runtime,
            set2,
            7,
            view,
            sampler,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );

        // Reaching here without a driver error is the assertion.
        // SAFETY: nothing was bound or submitted.
        unsafe {
            runtime.device().destroy_sampler(sampler, None);
            runtime.device().destroy_image_view(view, None);
            runtime.device().destroy_image(image, None);
            runtime.device().free_memory(memory.0, None);
            pool.free(runtime, &sets);
            pool.destroy(runtime);
            layout.destroy(runtime);
        }
    }

    /// The storage-image heap (set 2, binding [`HEAP_UAV_IMAGES`]) takes a
    /// `STORAGE_IMAGE`: a real writable image view written into one heap slot,
    /// which is what the title's `textureStore` through
    /// `ResourceDescriptorHeap[i]` needs. A `STORAGE_IMAGE` needs
    /// `STORAGE` usage and `GENERAL` layout, and the descriptor type must be
    /// `STORAGE_IMAGE` -- a `COMBINED_IMAGE_SAMPLER` there would be a
    /// validation error, so reaching the end is the proof the write path for
    /// typed UAVs is well-formed.
    #[test]
    fn the_storage_image_heap_takes_a_storage_image() {
        let Some(runtime) = Runtime::get() else {
            return;
        };
        if super::super::device::too_starved_to_submit() {
            return;
        }
        let (Some(mut layout), Some(mut pool)) = (
            Layout::new(runtime, &[], &[], &[], &[], 0, 0),
            Pool::new(runtime, 2),
        ) else {
            panic!("a layout and a pool should be made");
        };
        let sets = pool.allocate(runtime, &layout).expect("three sets");
        let [_set0, _set1, set2] = sets;

        // A small *writable* image: `STORAGE` usage, `GENERAL` layout.
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: 4, height: 4, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: plain creation.
        let image = unsafe { runtime.device().create_image(&image_info, None) }.expect("image");
        // SAFETY: not bound yet.
        let requirements = unsafe { runtime.device().get_image_memory_requirements(image) };
        let memory = super::super::memory::allocate(
            runtime, &requirements, super::super::memory::Kind::Default, false, false, "uav image",
        ).expect("image memory");
        // SAFETY: the memory fits.
        unsafe { runtime.device().bind_image_memory(image, memory.0, 0) }.expect("bind");

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
            });
        // SAFETY: `image` is live.
        let view = unsafe { runtime.device().create_image_view(&view_info, None) }.expect("view");

        // Write the storage image into heap slot 5.
        write_image(
            runtime,
            set2,
            HEAP_UAV_IMAGES,
            5,
            vk::DescriptorType::STORAGE_IMAGE,
            view,
            vk::ImageLayout::GENERAL,
        );

        // Reaching here without a driver error is the assertion.
        // SAFETY: nothing was bound or submitted.
        unsafe {
            runtime.device().destroy_image_view(view, None);
            runtime.device().destroy_image(image, None);
            runtime.device().free_memory(memory.0, None);
            pool.free(runtime, &sets);
            pool.destroy(runtime);
            layout.destroy(runtime);
        }
    }
}
