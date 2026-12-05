use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        Self::from_parts(converter, &[input])
    }

    /// Computes a cache key over `parts` without concatenating them into a temporary buffer.
    pub fn from_parts(converter: &dyn Converter, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        darner_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        self.get_or_convert_keyed(converter, &[input], input)
    }

    /// Returns the cached output for `input`, keying by `key_parts` without concatenating them.
    pub fn get_or_convert_keyed(
        &self,
        converter: &dyn Converter,
        key_parts: &[&[u8]],
        input: &[u8],
    ) -> Result<PathBuf> {
        let looking = darner_tracy::zone!("cache: look up");
        let key = CacheKey::from_parts(converter, key_parts);
        let path = self.path_for(&key);
        let found = path.is_file();
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        let output = converter
            .convert(input)
            .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
        let _zone = darner_tracy::zone!("cache: write");
        let dir = path.parent().expect("hashed path has a parent");
        std::fs::create_dir_all(dir)?;
        // Write-then-rename so readers never see partial output.
        let tmp = tempfile_in(dir);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let written = file.write_all(&output);
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, &path));
        if published.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        published?;
        Ok(path)
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dummy;
    impl Converter for Dummy {
        fn id(&self) -> &'static str {
            "dummy"
        }
        fn version(&self) -> u32 {
            2
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            Ok(input.to_vec())
        }
    }

    #[test]
    fn from_parts_matches_new_on_concatenated_bytes() {
        let a = [1u8, 2, 3, 4];
        let b = [5u8];
        let c = [6u8, 7, 8, 9, 10];
        let joined = [&a[..], &b[..], &c[..]].concat();
        assert_eq!(
            CacheKey::from_parts(&Dummy, &[&a, &b, &c]),
            CacheKey::new(&Dummy, &joined)
        );
    }
}
