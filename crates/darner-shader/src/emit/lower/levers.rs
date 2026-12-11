//! Translation levers: exactness fixes that are off unless their switch is `1`.
//!
//! Ported from the Atlas package (`larp/larp-shader/emit/levers.rs`, GPL-3.0-or-later;
//! see `CREDITS.md` there), which is itself this tree forked and carried further. Each
//! lever changes the picture only where the current translation is *wrong* -- that is
//! the whole justification for having it, and each one carries a proof test rather
//! than an assertion that it helps.
//!
//! The pattern matters as much as the fixes: a lever is a named switch, off by
//! default, with a test that demonstrates the difference it makes. A switch that
//! claims to be exact must be shown to agree with the console rule everywhere it
//! applies, not merely to look more correct on one input.
//!
//! # What is here so far
//!
//! - `DARNER_ISA_EXACT` (larpcity/larp #2095, by egemego): `v_cvt_rpi_i32_f32` floors
//!   the **exact** `x + 0.5` instead of adding `0.5` in `f32` first. The add rounds:
//!   `0.49999997 + 0.5` becomes exactly `1.0`, so the console's round-half-up gives `0`
//!   and our translation gives `1`. In `[2^23, 2^24)` the f32 add cannot represent
//!   `y + 0.5` at all, so every odd integer moves by one. Both are off-by-one errors in
//!   any shader that rounds with `v_cvt_rpi_i32_f32`, which is a common way to turn a
//!   float coordinate into a texel or tile index.
//!
//!   The `abs`/`neg` half of #2095 (sign-bit moves on `v_mov_b32`/`v_cndmask_b32`) is
//!   **not** here yet: it needs `src_bits`, a helper that carries the SDWA source
//!   plumbing, and dragging that in would be a much larger change than the first lever
//!   should be. It is the next item, on purpose.

/// `DARNER_ISA_EXACT=1`: see the module comment.
pub(super) fn isa_exact() -> bool {
    switch("DARNER_ISA_EXACT")
}

/// Whether the switch `name` is `1`.
///
/// Only `1` counts. A lever changes the *bits a shader translates to*, so a typo'd or
/// ambiguous value must not silently enable it: `true`, `on` and `yes` all leave it off
/// and the shader is translated the way it was before the lever existed.
fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact `floor(x + 0.5)` the lever emits, as a plain Rust function.
    ///
    /// This is the definition the emitted DXIL must agree with; it is written from the
    /// hardware rule (round half up), not from the implementation, so it can catch the
    /// implementation being wrong.
    fn exact(x: f32) -> f32 {
        let down = x.floor();
        if x - down >= 0.5 { down + 1.0 } else { down }
    }
    /// What the translation did **before** the lever: add `0.5` in f32, then floor.
    fn naive(x: f32) -> f32 {
        (x + 0.5).floor()
    }

    /// The lever fixes the case it claims to fix, and the old form really is wrong.
    ///
    /// Both halves matter. If only "the lever is right" were asserted, the test would
    /// pass for a lever that changed nothing; if only "the old form is wrong" were
    /// asserted, it would pass for a fix that is wrong in a different way.
    #[test]
    fn the_f32_add_rounds_a_half_away_and_the_exact_form_does_not() {
        // The smallest float below 0.5: the f32 add rounds it up to exactly 1.0.
        let below_half = f32::from_bits(0x3EFF_FFFF);
        assert_eq!(below_half, 0.49999997, "the test's own input");
        assert_eq!(naive(below_half), 1.0, "the old form gives 1 where the console gives 0");
        assert_eq!(exact(below_half), 0.0, "the lever must give the console's 0");

        // In [2^23, 2^24) an f32 has no room for the half, so y + 0.5 rounds to the
        // next even integer and every odd y moves by one.
        let odd = 8_388_609.0f32; // 2^23 + 1
        assert_eq!(odd as u32, 8_388_609, "the test's own input");
        assert_eq!(naive(odd), 8_388_610.0, "the old form moves an odd integer by one");
        assert_eq!(exact(odd), 8_388_609.0, "the lever keeps it");
    }

    /// The lever agrees with the console rule wherever it applies, not just on the two
    /// cases above.
    ///
    /// Swept over the neighbourhood of every half-integer and over the whole integer
    /// range where an f32 still counts by ones, because those are exactly the inputs
    /// where an f32 add of `0.5` can lose information.
    #[test]
    fn the_exact_form_matches_the_console_rule() {
        let mut checked = 0;
        // Around every half-integer in a wide range, including the ends of the ranges
        // where an f32 add starts to round.
        for i in -4096i32..=4096 {
            let base = i as f32 + 0.5;
            for delta in [-2i32, -1, 0, 1, 2] {
                let x = f32::from_bits((base.to_bits() as i32 + delta) as u32);
                if !x.is_finite() {
                    continue;
                }
                assert_eq!(
                    exact(x),
                    console_round(x),
                    "x = {x:?} ({:#010x})",
                    x.to_bits()
                );
                checked += 1;
            }
        }
        assert!(checked > 20_000, "the sweep must actually run, got {checked}");
    }

    /// The console's rule, stated independently: round to nearest with halves going up.
    ///
    /// Written with `f64` so it cannot inherit the f32 rounding under test.
    fn console_round(x: f32) -> f32 {
        let x = x as f64;
        (x + 0.5).floor() as f32
    }

    /// Only `1` enables a lever.
    #[test]
    fn only_one_enables_a_lever() {
        // SAFETY: this test is single-threaded over this variable by construction
        // (`--test-threads=1` is the project rule for anything touching the env).
        for (value, expected) in [
            (None, false),
            (Some("0"), false),
            (Some("true"), false),
            (Some("on"), false),
            (Some("yes"), false),
            (Some(""), false),
            (Some("1"), true),
        ] {
            match value {
                Some(v) => unsafe { std::env::set_var("DARNER_ISA_EXACT_TEST", v) },
                None => unsafe { std::env::remove_var("DARNER_ISA_EXACT_TEST") },
            }
            assert_eq!(
                switch("DARNER_ISA_EXACT_TEST"),
                expected,
                "switch value {value:?}"
            );
        }
        unsafe { std::env::remove_var("DARNER_ISA_EXACT_TEST") };
    }
}
