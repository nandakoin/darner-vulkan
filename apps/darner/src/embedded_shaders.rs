//! The replacement shaders built into darner.exe (`build.rs` `embed`): when
//! neither `DARNER_SHADER_REPLACE` (set, not empty) nor a `shader-replace` folder beside the
//! executable (or `..\..\shader-replace`, the repository's layout) is there,
//! they are unpacked into `%LOCALAPPDATA%\darner\shader-replace\<build>` and
//! `DARNER_SHADER_REPLACE` names that folder, so the executable alone runs.

use std::path::{Path, PathBuf};

use darner_hle::modules::d3d12x::shader_replace;

mod list {
    include!(concat!(env!("OUT_DIR"), "/embedded_shaders.rs"));
}

/// Before anything reads the replacements (at the top of `main`, no other
/// thread yet). Any failure is printed and leaves the old behaviour.
pub fn ensure() {
    if shader_replace::named_folder().is_some() || list::FILES.is_empty() {
        return;
    }
    let beside = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf));
    if let Some(at) = &beside {
        let found = [Some(at.clone()), at.parent().and_then(Path::parent).map(Path::to_path_buf)]
            .into_iter()
            .flatten()
            .any(|d| d.join("shader-replace").is_dir());
        if found {
            return;
        }
    }
    match unpack() {
        // SAFETY: called first thing in main, before any other thread starts.
        Ok(dir) => unsafe { std::env::set_var("DARNER_SHADER_REPLACE", &dir) },
        Err(e) => println!("built-in replacement shaders not unpacked: {e}"),
    }
}

fn unpack() -> Result<PathBuf, String> {
    let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).ok_or("no LOCALAPPDATA")?;
    let dir = PathBuf::from(local).join("darner").join("shader-replace").join(env!("DARNER_BUILD"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    write_files(&dir, list::FILES)?;
    Ok(dir)
}

/// Each file into `dir`, unless the one there already holds the same bytes.
/// Its size is not enough: the folder is named by the build name only, which
/// builds with other replacements share (in `build.rs`, every build with no
/// release tag behind it is `DEFAULT_BUILD_NAME`, and uncommitted changes keep
/// the name), and a changed replacement can keep its size.
fn write_files(dir: &Path, files: &[(&str, &[u8])]) -> Result<(), String> {
    for (name, bytes) in files {
        let to = dir.join(name);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        if std::fs::read(&to).is_ok_and(|have| have == *bytes) {
            continue;
        }
        let part = to.with_extension("part");
        std::fs::write(&part, bytes).map_err(|e| format!("{}: {e}", part.display()))?;
        std::fs::rename(&part, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_the_same_size_with_other_bytes_is_written_again() {
        let dir = std::env::temp_dir().join(format!("darner-unpack-test-{}", std::process::id()));
        let name = "0123456789abcdef.compute.dxil";
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(name), b"old!").unwrap();
        let written = write_files(&dir, &[(name, b"new!".as_slice())]);
        let read = std::fs::read(dir.join(name));
        let _ = std::fs::remove_dir_all(&dir);
        written.unwrap();
        assert_eq!(read.unwrap(), b"new!");
    }
}
