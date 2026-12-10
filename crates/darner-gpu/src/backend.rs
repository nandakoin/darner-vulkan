//! Which host GPU back end runs this process: `DARNER_BACKEND`.
//!
//! The port keeps the D3D12 back end exactly as it was and adds a Vulkan one
//! beside it, so that the two can be compared on the same build and the
//! player can go back with one environment variable. This module is the whole
//! of the switch: one function, read once, no state.
//!
//! ```text
//! DARNER_BACKEND=vulkan    the Vulkan host
//! DARNER_BACKEND=d3d12     the D3D12 host (the default)
//! DARNER_BACKEND=<other>   the default, with a warning naming what was asked
//! ```
//!
//! **Why the default is D3D12.** The Vulkan back end is not finished: it has
//! a device, memory, command buffers, timeline semaphores, a swapchain, the
//! barrier translator and the descriptor model, but no draw path and no
//! shaders yet. A build that defaulted to Vulkan would therefore refuse to
//! run the game at all. The default flips only when the Vulkan path can draw
//! a frame, and the report that records that will say so.
//!
//! **Why not a `cfg`.** A `cfg` would mean two builds to compare, and the
//! comparison that matters (D3D12 vs Vulkan on the same title, same frame,
//! same machine) is much easier on one binary. The `vulkan` Cargo feature
//! decides whether the code is *compiled in*; this variable decides which one
//! *runs*.
//!
//! **A build without the feature.** `DARNER_BACKEND=vulkan` on a build made
//! without `--features vulkan` cannot be honoured, and says so rather than
//! silently running D3D12: a silent fallback would make an A/B measurement
//! look like a Vulkan result when it was a D3D12 one.

/// The host back end a run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// The D3D12 host (`crate::host`). The default.
    D3d12,
    /// The Vulkan host (`crate::vulkan`).
    Vulkan,
}

impl Backend {
    /// The name this back end answers to in `DARNER_BACKEND` and in the log.
    pub fn name(self) -> &'static str {
        match self {
            Backend::D3d12 => "d3d12",
            Backend::Vulkan => "vulkan",
        }
    }
}

/// The back end `DARNER_BACKEND` asks for, read once.
///
/// Unset, empty, or unrecognised is [`Backend::D3d12`]; an unrecognised value
/// is reported so that a typo (`DARNER_BACKEND=vulakn`) is visible instead of
/// quietly benchmarking the wrong back end.
pub fn requested() -> Backend {
    let Ok(raw) = std::env::var("DARNER_BACKEND") else {
        return Backend::D3d12;
    };
    let wanted = raw.trim().to_ascii_lowercase();
    match wanted.as_str() {
        "" | "d3d12" => Backend::D3d12,
        "vulkan" | "vk" => Backend::Vulkan,
        other => {
            tracing::warn!(
                value = other,
                "DARNER_BACKEND is not a known back end (d3d12, vulkan); using d3d12"
            );
            Backend::D3d12
        }
    }
}

/// The back end this run can actually use, and whether the request had to be
/// refused.
///
/// A `vulkan` request on a build without the feature, or on a machine where
/// the Vulkan runtime cannot come up, is **refused rather than downgraded**:
/// see the module docs. The caller is expected to stop with the reason, not to
/// carry on in D3D12.
pub fn resolve(requested: Backend) -> Result<Backend, &'static str> {
    match requested {
        Backend::D3d12 => Ok(Backend::D3d12),
        Backend::Vulkan => {
            if cfg!(feature = "vulkan") {
                Ok(Backend::Vulkan)
            } else {
                Err("this build was made without the `vulkan` feature")
            }
        }
    }
}

/// The back end this run uses, after checking the request against the build.
///
/// This is what `crate::host::host` asks. A refused request is an error the
/// caller turns into its own "no device" path with the reason in it.
pub fn active() -> Result<Backend, &'static str> {
    resolve(requested())
}

/// Whether the Vulkan host runs in **bring-up** mode: `DARNER_VULKAN_BRINGUP=1`.
///
/// Bring-up is how the real game is made to boot far enough to show a cleared
/// frame, which is milestone M0 of the port. In this mode a guest call the
/// Vulkan host cannot answer is **counted and skipped**, loudly, instead of
/// stopping: the guest keeps going, and the list of what it asked for becomes
/// the work list. Every frame carries its coverage numbers, so a picture from
/// a bring-up run cannot be mistaken for the game working.
///
/// This is **not** a silent fallback to D3D12. Nothing is served by the D3D12
/// path: the call is not performed at all, and it is counted as *not
/// performed*. The default without this variable is still the named refusal,
/// because a run that silently did less than asked would be worse than one
/// that stopped.
///
/// Read once, like the back end itself: a mode that changed mid-run would make
/// the coverage numbers mean two different things.
pub fn bringup() -> bool {
    static BRINGUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BRINGUP.get_or_init(|| {
        let asked = std::env::var("DARNER_VULKAN_BRINGUP")
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                v == "1" || v == "true" || v == "yes"
            })
            .unwrap_or(false);
        if asked && !cfg!(feature = "vulkan") {
            tracing::warn!(
                "DARNER_VULKAN_BRINGUP is set but this build has no `vulkan` feature, so there is nothing to bring up"
            );
        }
        asked
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unset or unknown value is D3D12, and a known one is honoured. The
    /// environment is process-wide, so each case sets and clears it.
    #[test]
    fn the_default_is_d3d12_and_known_names_are_read() {
        // SAFETY: this test owns the variable for its duration; the other
        // tests in this module do not read it.
        unsafe {
            std::env::remove_var("DARNER_BACKEND");
            assert_eq!(requested(), Backend::D3d12);

            std::env::set_var("DARNER_BACKEND", "vulkan");
            assert_eq!(requested(), Backend::Vulkan);

            std::env::set_var("DARNER_BACKEND", "VULKAN");
            assert_eq!(requested(), Backend::Vulkan, "case does not matter");

            std::env::set_var("DARNER_BACKEND", "  d3d12  ");
            assert_eq!(requested(), Backend::D3d12, "whitespace does not matter");

            std::env::set_var("DARNER_BACKEND", "vulakn");
            assert_eq!(requested(), Backend::D3d12, "a typo falls back, and warns");

            std::env::remove_var("DARNER_BACKEND");
        }
    }

    /// A Vulkan request is only honoured by a build that has the feature, and
    /// is refused (not downgraded) otherwise.
    #[test]
    fn a_vulkan_request_is_refused_rather_than_downgraded() {
        assert_eq!(resolve(Backend::D3d12), Ok(Backend::D3d12));
        if cfg!(feature = "vulkan") {
            assert_eq!(resolve(Backend::Vulkan), Ok(Backend::Vulkan));
        } else {
            assert!(
                resolve(Backend::Vulkan).is_err(),
                "a build without the feature must refuse, not silently run D3D12"
            );
        }
    }

    /// Bring-up is off unless asked for, and only an affirmative value asks.
    /// It is read once, so the test cannot change it after the fact: it
    /// asserts the *unset* state, which is the state a normal run is in.
    #[test]
    fn bring_up_is_off_unless_asked_for() {
        if std::env::var_os("DARNER_VULKAN_BRINGUP").is_some() {
            // A developer running the suite with the variable set: the
            // assertion would be about their environment, not the code.
            return;
        }
        assert!(
            !bringup(),
            "a run that did not ask for bring-up must not do it: skipping guest calls silently is exactly the \
             fallback the port refuses"
        );
    }
}
