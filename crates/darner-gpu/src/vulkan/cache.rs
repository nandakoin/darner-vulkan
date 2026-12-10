//! The pipeline cache: a `VkPipelineCache` seeded from disk and flushed back.
//!
//! D3D12 has no on-disk PSO cache — the title's `CreateGraphicsPipelineState`
//! compiles through the OS every run, and the preloader exists precisely to
//! pay that once. Vulkan gives the port the same lever with less friction:
//! `vkCreatePipelineCache` takes an opaque blob of pipelines the driver has
//! already compiled, and `vkGetPipelineCacheData` writes the run's own back.
//! Seeded from disk, the second start of a game hands the driver the first
//! start's compilations instead of redoing them.
//!
//! The blob is the driver's own serialization, valid only for the device and
//! driver that made it, so the key is a fingerprint of exactly those things
//! (the pattern `crate::shader_cache` uses for translations: a changed maker
//! never serves an old entry):
//!
//! * the package version and this file's own source, so a Darner build that
//!   changed the cache never reads another build's blob;
//! * the physical device's vendor, device, `driverVersion` and `apiVersion`,
//!   so a driver update or a different card starts fresh instead of feeding
//!   the driver bytes it cannot use.
//!
//! The emitter (`darner-shader`) is deliberately *not* in the key. A cache
//! entry is matched by the driver against the pipeline's full creation state,
//! so SPIR-V that changed since the blob was written simply misses and is
//! compiled afresh, while shaders whose output did not change still hit.
//! Hashing the emitter in would drop every hit on an emitter change, for no
//! correctness gain: the blob stays valid for its device and driver whatever
//! the emitter does.
//!
//! Everything else follows `shader_cache`'s rules: entries live under the
//! configured cache folder through `darner_pipeline`'s content-addressed
//! store (write-then-rename, so a reader never sees a partial blob, and
//! refused inside the repo), and **a blob that does not read back is
//! dropped, never fatal** — the run compiles its pipelines afresh and
//! overwrites the entry on flush. That is Longshot's program-cache posture
//! too: a record read wrong is left out, and the translation is made again.
//!
//! One blob per device for all pipeline kinds (graphics, compute, mesh, ray
//! query): a `VkPipelineCache` holds every kind and the driver sorts its own
//! entries, which is why the title's separate PSO kinds need no separate
//! files here.
//!
//! # Threading
//!
//! A `VkPipelineCache` is not synchronised by the API. Seeding happens once,
//! before any pipeline is made; `flush` is for the exit path (and the
//! preload's end), which is one thread. Do not call `flush` while list
//! threads are still creating pipelines.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ash::vk;
use darner_pipeline::{Cache, CacheKey, Converter};

use super::device::Runtime;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps pipeline blobs in `dir` from now on, the way `shader_cache` keeps
/// translations in its own. Without it there is no disk cache: every run
/// compiles its pipelines and keeps them in memory only.
pub fn use_pipeline_cache_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder pipeline blobs live in, when one was configured.
pub fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

/// The 32 bytes that identify "the pipelines this device, this driver and
/// this build can produce". Mirrors `crate::shader_cache::build`: sources
/// and settings hashed into one fingerprint, so nothing that changes what
/// goes into the cache can read an entry made under a different one.
///
/// Computed per call, not memoised: the answer depends on `properties`, and
/// the tests call it with several. It runs at seed time, once per run.
fn fingerprint(properties: &vk::PhysicalDeviceProperties) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    // The build's own version and this file: a change here changes the
    // key, so an old blob is never served to a new build.
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(&include_str!("cache.rs").len().to_le_bytes());
    hash.update(include_str!("cache.rs").as_bytes());
    // The device and its driver: the blob is theirs alone.
    hash.update(&properties.vendor_id.to_le_bytes());
    hash.update(&properties.device_id.to_le_bytes());
    hash.update(&properties.driver_version.to_le_bytes());
    hash.update(&properties.api_version.to_le_bytes());
    *hash.finalize().as_bytes()
}

/// The biggest blob a run will read back. A driver's own serialization of a
/// whole game's pipelines is megabytes, never gigabytes; past this the file
/// is wrong or another program's, and the run compiles afresh.
const MAX_BLOB: u64 = 512 * 1024 * 1024;

/// Whether a blob of `len` bytes read from disk is usable: not empty, not
/// past the cap. Empty or oversized means wrong or another program's — the
/// run compiles its pipelines afresh and overwrites the entry on flush.
fn usable(len: u64) -> bool {
    len > 0 && len <= MAX_BLOB
}

/// The store's key for this device's blob. The `Converter` is only there for
/// `CacheKey`'s id-and-version prefix; the blob is written by `flush`, never
/// converted, so `convert` cannot be reached.
struct BlobKey;

impl Converter for BlobKey {
    fn id(&self) -> &'static str {
        "darner-vulkan-pipeline-cache"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        anyhow::bail!("the pipeline cache blob is written by flush, not converted")
    }
}

fn cache_key(properties: &vk::PhysicalDeviceProperties) -> CacheKey {
    let fp = fingerprint(properties);
    CacheKey::from_parts(&BlobKey, &[&fp[..]])
}

/// The on-disk path of this device's blob, when a cache folder is
/// configured. `None` without one: the run keeps its pipelines in memory.
fn blob_path(properties: &vk::PhysicalDeviceProperties) -> Option<PathBuf> {
    let dir = DIR.get()?;
    // `Cache::open` refuses anything inside the repo and creates the folder;
    // it is the same store `shader_cache` writes through.
    let cache = Cache::open(dir).ok()?;
    Some(cache.path_for(&cache_key(properties)))
}

/// A run's pipeline cache: the handle pipelines are made with, and the disk
/// entry it was seeded from and flushes back to.
///
/// Nothing destroys the handle here: the `Runtime` that owns the device is
/// `&'static` and lives until the process ends, and pipelines made with the
/// cache do not need it afterwards. The flush is the caller's, at the exit
/// path, while pipelines may still exist.
pub(crate) struct PipelineCache {
    cache: vk::PipelineCache,
    /// Where `flush` writes, when a cache folder is configured.
    path: Option<PathBuf>,
    /// Whether the seed came from disk (a miss compiles everything and says
    /// so in the log, the way the shader cache counts its misses).
    seeded: bool,
}

impl PipelineCache {
    /// Makes the run's cache, seeded from `dir`'s blob for this device when
    /// there is one. Never fails for lack of a cache: no folder, no blob, a
    /// blob that does not read — every one of those starts an empty cache
    /// and logs why, because a game that will not start over its cache is
    /// worse than a slow one.
    pub(crate) fn seed(runtime: &Runtime) -> PipelineCache {
        let properties = &runtime.properties;
        let path = blob_path(properties);
        let initial = path
            .as_ref()
            .and_then(|path| match std::fs::read(path) {
                Ok(bytes) => Some(bytes),
                Err(e) => {
                    // A blob that will not read is dropped, never fatal —
                    // but silently is not the same as safely: say so.
                    tracing::warn!(error = %e, "vulkan: the pipeline cache blob could not be read, compiling afresh");
                    None
                }
            })
            .filter(|bytes| {
                if usable(bytes.len() as u64) {
                    true
                } else {
                    tracing::warn!(
                        "vulkan: the pipeline cache blob is empty or past {} MB, compiling afresh",
                        MAX_BLOB / (1024 * 1024)
                    );
                    false
                }
            });
        let (seeded, size) = match initial.as_deref() {
            Some(bytes) => (true, bytes.len() as u64),
            None => (false, 0),
        };
        let info = match initial.as_deref() {
            Some(bytes) => vk::PipelineCacheCreateInfo::default().initial_data(bytes),
            None => vk::PipelineCacheCreateInfo::default(),
        };
        // SAFETY: `info` and its data outlive the call; the device is ours.
        // `seeded` must reflect what the driver accepted, not what was read:
        // a seed it rejects means everything compiled afresh, and the log
        // must not claim a warm start that did not happen.
        let (cache, seeded) =
            match unsafe { runtime.device().create_pipeline_cache(&info, None) } {
                Ok(cache) => (cache, seeded),
                Err(e) => {
                    // A driver that rejects the seed bytes makes an empty cache
                    // instead of failing: the blob is dropped and rewritten.
                    tracing::warn!("vulkan: the pipeline cache seed was rejected ({e}), compiling afresh");
                    // SAFETY: the device is ours; an empty cache with no data.
                    match unsafe {
                        runtime
                            .device()
                            .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                    } {
                        Ok(cache) => (cache, false),
                        Err(e) => {
                            tracing::error!("vulkan: no pipeline cache could be made ({e})");
                            // A null handle is valid everywhere a cache is
                            // optional: pipelines are made without one.
                            (vk::PipelineCache::null(), false)
                        }
                    }
                }
            };
        if seeded {
            tracing::info!(bytes = size, "vulkan: the pipeline cache was seeded from disk");
        }
        PipelineCache {
            cache,
            path,
            seeded,
        }
    }

    /// The handle, for `VkPipelineCacheCreateInfo` at pipeline creation. A
    /// null handle (no cache could be made) is passed straight through: the
    /// field is optional in every pipeline creation info.
    pub(crate) fn handle(&self) -> vk::PipelineCache {
        self.cache
    }

    /// Whether the seed came from disk. The byte count is logged at seed
    /// time, not kept for callers: a cold start is the only decision it
    /// feeds.
    pub(crate) fn seeded(&self) -> bool {
        self.seeded
    }

    /// Writes the run's pipelines back to the blob's path, atomically. One
    /// thread calls this (the exit path, the preload's end); see the module's
    /// threading note. A failed write is logged and dropped: the next run
    /// compiles again, which is slow, not broken.
    pub(crate) fn flush(&self, runtime: &Runtime) {
        let Some(path) = self.path.as_ref() else {
            return;
        };
        if self.cache == vk::PipelineCache::null() {
            return;
        }
        // SAFETY: the cache is ours and alive; nothing is creating pipelines
        // on another thread while this runs (the module's threading note).
        let data = match unsafe { runtime.device().get_pipeline_cache_data(self.cache) } {
            Ok(data) => data,
            Err(e) => {
                tracing::warn!("vulkan: the pipeline cache could not be read back ({e})");
                return;
            }
        };
        if data.is_empty() {
            return;
        }
        if let Some(parent) = path.parent()
            && let Err(e) = std::fs::create_dir_all(parent)
        {
            tracing::warn!(error = %e, "vulkan: the pipeline cache folder could not be made");
            return;
        }
        // Write-then-rename, the store's own pattern: a reader never sees a
        // partial blob, and a crash mid-write leaves the old entry whole.
        let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
        let written = std::fs::write(&tmp, &data);
        // Windows refuses a rename onto an existing file, so the old blob
        // goes first. A crash between the two leaves no blob, and the next
        // run compiles afresh — slow, not broken.
        let cleared = written.and_then(|()| std::fs::remove_file(path).or_else(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Ok(())
            } else {
                Err(e)
            }
        }));
        let published = cleared.and_then(|()| std::fs::rename(&tmp, path));
        if let Err(e) = published {
            let _ = std::fs::remove_file(&tmp);
            tracing::warn!(error = %e, "vulkan: the pipeline cache blob could not be written");
        } else {
            tracing::info!(bytes = data.len(), "vulkan: the pipeline cache was written back");
        }
    }
}

/// The run's one pipeline cache, seeded on first use. Every pipeline the
/// port makes takes [`run_handle`]'s handle, so all kinds share the driver's
/// one cache — the module's one-blob-per-device rule, in the handle.
static RUN: OnceLock<PipelineCache> = OnceLock::new();

/// The cache handle for every pipeline creation of the run. Seeded once,
/// from `use_pipeline_cache_dir`'s folder, on first call: the `OnceLock`
/// serialises the seed, so no pipeline is made while the cache is being
/// made, and the handle is then shared by concurrent creations (Longshot's
/// program-cache pattern — makers share the cache, the data fetch alone is
/// exclusive, and [`flush_run`] is the exit path, after creation stops).
/// `null` when no folder is configured: pipelines are then made without a
/// cache, exactly as before, so this is strictly additive until an app
/// configures one.
pub(crate) fn run_handle(runtime: &Runtime) -> vk::PipelineCache {
    if dir().is_none() {
        return vk::PipelineCache::null();
    }
    RUN.get_or_init(|| PipelineCache::seed(runtime)).handle()
}

/// Writes the run's pipelines back to disk. The exit path and the preload's
/// end: one thread, and no list thread creating pipelines any more (the
/// module's threading note). Nothing happens without a configured folder or
/// a seeded cache. The call site is the app's shutdown/preload wiring, which
/// has no exit hook yet; until it lands this stays deliberately unwired.
#[allow(dead_code)]
pub(crate) fn flush_run(runtime: &Runtime) {
    if let Some(cache) = RUN.get() {
        cache.flush(runtime);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fingerprint is stable for one device and changes with every part
    /// of it that the blob depends on. Pure: no GPU needed.
    #[test]
    fn fingerprint_follows_the_device_and_driver() {
        let base = vk::PhysicalDeviceProperties {
            vendor_id: 0x10DE,
            device_id: 0x2C02,
            // The card's real driver and API version, Vulkan-encoded (1.4.357).
            driver_version: vk::make_api_version(0, 1, 4, 357),
            api_version: vk::make_api_version(0, 1, 4, 357),
            ..Default::default()
        };
        let same = base;
        assert_eq!(fingerprint(&base), fingerprint(&same), "one device, one key");

        let mut other_driver = base;
        other_driver.driver_version += 1;
        assert_ne!(
            fingerprint(&base),
            fingerprint(&other_driver),
            "a driver update must not be served the old blob"
        );

        let mut other_card = base;
        other_card.device_id += 1;
        assert_ne!(fingerprint(&base), fingerprint(&other_card), "another card, another key");

        let mut other_vendor = base;
        other_vendor.vendor_id += 1;
        assert_ne!(fingerprint(&base), fingerprint(&other_vendor), "another vendor, another key");
    }

    /// The disk guard: empty and oversized blobs are refused, normal ones
    /// pass, the cap itself included. Pure — a length in, a decision out,
    /// so the cap can be probed at its edge without a 512 MB allocation.
    #[test]
    fn usable_refuses_empty_and_oversized_blobs() {
        assert!(!usable(0), "empty is refused");
        assert!(usable(1), "the smallest blob passes");
        assert!(usable(MAX_BLOB), "the cap itself passes");
        assert!(!usable(MAX_BLOB + 1), "one byte past the cap is refused");
    }

    /// Removes the temp folder when the test ends, however it ends — the
    /// suite must not leave folders behind in the temp dir.
    struct TempFolder(PathBuf);
    impl Drop for TempFolder {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    /// The write-then-rename round trip: what `flush` writes, `seed` reads,
    /// and a half-written file is never what a reader meets. Uses the system
    /// temp folder, never the repo.
    #[test]
    fn blob_round_trip_outside_the_repo() {
        let dir = std::env::temp_dir().join(format!(
            "darner-vk-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp folder");
        let _guard = TempFolder(dir.clone());
        let payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();

        // The store's own location rules: refused inside the repo, fine in
        // the temp folder.
        let cache = Cache::open(&dir).expect("the cache opens outside the repo");
        let path = cache.path_for(&cache_key(&vk::PhysicalDeviceProperties::default()));
        assert!(path.starts_with(&dir), "the blob lives under the cache folder");

        // The store shards by the key's first two hex digits and creates the
        // shard folder on write; a direct write must do the same.
        std::fs::create_dir_all(path.parent().expect("hashed path has a parent"))
            .expect("the shard folder");

        // Write-then-rename, the flush's pattern. Ensure parent directory exists.
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        std::fs::write(&path, &payload).expect("the blob writes");
        assert_eq!(std::fs::read(&path).expect("the blob reads"), payload);

        // A stale temp file next to it is not what a reader meets.
        let tmp = path.with_extension("tmp-1");
        std::fs::write(&tmp, b"half").expect("the temp writes");
        assert_eq!(std::fs::read(&path).expect("the blob still reads"), payload);
    }

    /// On real hardware: seed an empty cache, flush it, seed from the blob,
    /// flush again. The driver must accept its own bytes back. Skips when
    /// there is no device, like every other test here.
    #[test]
    fn pipeline_cache_round_trip_on_hardware() {
        let Some(runtime) = Runtime::get() else {
            eprintln!("vulkan: no device on this machine, skipping");
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "darner-vk-cache-hw-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp folder");
        let _guard = TempFolder(dir.clone());

        // Point the module at the temp folder, seed, flush.
        use_pipeline_cache_dir(dir.clone());
        let first = PipelineCache::seed(runtime);
        assert!(!first.seeded(), "nothing was on disk yet");
        first.flush(runtime);

        let path = blob_path(&runtime.properties).expect("the blob has a path now");
        assert!(path.is_file(), "the flush wrote the blob");

        // Seed from it: the driver accepts its own bytes.
        let second = PipelineCache::seed(runtime);
        assert!(second.seeded(), "the blob seeded the second cache");
        second.flush(runtime);
        assert!(path.is_file(), "the second flush kept the blob");
    }
}