//! The title's 16-bit range allocator: its free lists made safe from two
//! workers at once (#571's endless walk, #437's crash at `+0xad533c`).
//!
//! The allocator keeps 20-byte nodes in one array, linked by 16-bit indexes,
//! with two reserved list heads at the top of the array (`capacity-2` and
//! `capacity-1`, set by its init). Two defects:
//!
//! - **The slot ensure races.** `slot_ensure(this, size, slot)` (`+0xBC0380`,
//!   one caller at `+0x82CD41`) reads a slot's two sizes outside the
//!   allocator's lock, then frees and allocates through helpers that each
//!   take the lock themselves. Two workers can both pass the size test on
//!   one slot and both rewrite a live node: a list takes a cycle (a walker
//!   spins for good: #571's freeze) or a link becomes -1.
//! - **-1 counts as a free node.** `is_free_node` (`+0xAD52D0`) says "free"
//!   for any index at or above the watermark that is neither head, so
//!   `0xFFFF` passes. The merge after it (`+0xAD52F0`) reads the link with
//!   `movsx`, scales it by the node's 20 bytes and writes at `+0xAD533C`,
//!   far outside the array (#437's and #571's `0xc0000005`).
//!
//! The fixes: the slot ensure runs whole under the allocator's own lock (a
//! recursive critical section, so the helpers' own lock and unlock nest),
//! and the head check's `je` becomes `jbe`: every index from the lower head
//! up (both heads, -1 and anything out of range) is "not free", and every
//! legal index means what it did.
//!
//! Ported from Victory-xmem's `crates/victory-loader/src/range_allocator.rs`
//! (VIctory PR #466 by vMohammad24, GPL-3.0-or-later), by way of GIMZZY's
//! larp build (2.0.0, `apps/larp/src/hooks.rs`): the same two fixes at the
//! same sites. Only for the one build the sites were read from; any other
//! build is left alone, and every site's bytes are compared before a write.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// A line of the run's report, as `run.rs` prints its others.
macro_rules! say {
    ($($t:tt)*) => {
        println!("range allocator: {}", format_args!($($t)*))
    };
}

/// The build the sites below were read from (`native_1440p::RETAIL_BUILD`).
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `slot_ensure`: `push rsi; push rdi; push rbp; push rbx; sub rsp, 28h;
/// mov ebp, [r8+4]; mov rdi, r8` (whole instructions, none RIP-relative,
/// none branched into: `.pdata` `0xBC0380..0xBC0442`).
const SLOT_ENSURE: usize = 0xBC_0380;
const SLOT_ENSURE_ENTRY: &[u8] = &[
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x41, 0x8B, 0x68, 0x04, 0x4C, 0x89, 0xC7,
];
/// The allocator's recursive critical section: the object, its lock (which
/// counts its owner's re-entries) and its unlock.
const LOCK_OBJECT: usize = 0x76B_8E70;
const LOCK: usize = 0x4B40;
const UNLOCK: usize = 0x4D9_DAB0;
/// `is_free_node`'s head check: `cmp word [head_a], cx; je short +0Ah`.
const HEAD_CHECK: usize = 0xAD_52DB;
const HEAD_CHECK_OLD: &[u8] = &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x74, 0x0A];
const HEAD_CHECK_NEW: &[u8] = &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x76, 0x0A];
/// The allocator's globals: the node array's capacity (u32), the free-range
/// watermark (u16) and the two list heads (u16).
const CAPACITY: usize = 0x908_F01C;
const WATERMARK: usize = 0x908_F02E;
const HEAD_A: usize = 0x908_F030;
const HEAD_B: usize = 0x908_F032;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static LOGGED: AtomicBool = AtomicBool::new(false);

type SlotEnsure = unsafe extern "system" fn(usize, u32, usize) -> usize;
type Lock = unsafe extern "system" fn(usize);

const WITHOUT: &str = "the range allocator's race and its -1 write stay as they are (#571, #437)";

/// Places both fixes in the title image at `base`, if it is [`BUILD`].
/// Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        say!("not this build's sites; {WITHOUT}");
        return;
    }
    BASE.store(base, Ordering::Relaxed);
    // SAFETY: the sites are for this exact image (its hash), mapped at
    // `base`; the displaced bytes are whole instructions with no
    // RIP-relative operand and no branch into them, compared before the
    // write; no title code runs yet.
    match unsafe {
        darner_loader::detour(
            base + SLOT_ENSURE,
            SLOT_ENSURE_ENTRY,
            &[],
            slot_ensure_locked as *const () as usize,
            &ORIGINAL,
        )
    } {
        Ok(()) => say!("the slot ensure runs under the allocator's lock"),
        Err(e) => say!("slot ensure at title+{SLOT_ENSURE:#x} not placed: {e}; {WITHOUT}"),
    }
    // SAFETY: as above; the patch compares the bytes it replaces, as many.
    match unsafe { darner_loader::patch(base + HEAD_CHECK, HEAD_CHECK_OLD, HEAD_CHECK_NEW) } {
        Ok(()) => say!("the free-node check refuses the -1 link"),
        Err(e) => say!("free-node check at title+{HEAD_CHECK:#x} not patched: {e}; {WITHOUT}"),
    }
}

/// In place of `slot_ensure`: the title's own body, its four helper calls
/// and its tail call as one step under the allocator's lock.
unsafe extern "system" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    let base = BASE.load(Ordering::Relaxed);
    geometry_once(base);
    // SAFETY: the title's own lock, unlock and body (stored before the
    // detour was placed), with the arguments it was called with. The lock
    // is recursive, so the helpers' own lock and unlock nest inside it.
    unsafe {
        let lock = std::mem::transmute::<usize, Lock>(base + LOCK);
        let unlock = std::mem::transmute::<usize, Lock>(base + UNLOCK);
        let original = std::mem::transmute::<usize, SlotEnsure>(ORIGINAL.load(Ordering::Acquire));
        lock(base + LOCK_OBJECT);
        let out = original(this, size, slot);
        unlock(base + LOCK_OBJECT);
        out
    }
}

/// Says once what the allocator's globals hold, so a log shows the heads
/// are the init's top pair (`capacity-2`, `capacity-1`) that the `jbe`
/// relies on.
fn geometry_once(base: usize) {
    if LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    // SAFETY: the title's globals in its mapped image, read as it writes
    // them (a u32 and three u16s).
    let (capacity, watermark, head_a, head_b) = unsafe {
        (
            ((base + CAPACITY) as *const u32).read_volatile(),
            ((base + WATERMARK) as *const u16).read_volatile(),
            ((base + HEAD_A) as *const u16).read_volatile(),
            ((base + HEAD_B) as *const u16).read_volatile(),
        )
    };
    let top_pair = heads_are_the_top_pair(capacity, head_a, head_b);
    say!("{capacity} nodes, watermark {watermark}, list heads {head_a} and {head_b} (the top pair: {top_pair})");
}

/// The heads are the array's last two nodes, as the init sets them.
fn heads_are_the_top_pair(capacity: u32, head_a: u16, head_b: u16) -> bool {
    capacity >= 2 && u32::from(head_a) == capacity - 2 && u32::from(head_b) == capacity - 1
}

/// `is_free_node` before and after the patch, from its code (`+0xAD52D0`):
/// `index < watermark` is not free; then the head check; then `index !=
/// head_b`.
#[cfg(test)]
fn is_free(index: u16, watermark: u16, head_a: u16, head_b: u16, patched: bool) -> bool {
    if watermark > index {
        return false;
    }
    if if patched { head_a <= index } else { head_a == index } {
        return false;
    }
    index != head_b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_head_check_changes_one_byte_je_to_jbe() {
        assert_eq!(HEAD_CHECK_OLD.len(), HEAD_CHECK_NEW.len());
        assert_eq!((HEAD_CHECK_OLD[7], HEAD_CHECK_NEW[7]), (0x74, 0x76), "je short, jbe short");
        let changed = HEAD_CHECK_OLD.iter().zip(HEAD_CHECK_NEW).filter(|(a, b)| a != b).count();
        assert_eq!(changed, 1, "the compare and the target stay");
        // The compare reads head A: the RIP-relative displacement from the
        // instruction's end.
        let disp = i32::from_le_bytes(HEAD_CHECK_OLD[3..7].try_into().unwrap());
        assert_eq!((HEAD_CHECK as i64 + 7 + i64::from(disp)) as usize, HEAD_A);
    }

    #[test]
    fn the_slot_ensure_entry_fits_a_detour() {
        assert!((5..=19).contains(&SLOT_ENSURE_ENTRY.len()));
        assert_eq!(SLOT_ENSURE_ENTRY.len(), 15, "seven whole instructions");
    }

    #[test]
    fn the_globals_sit_as_the_init_writes_them() {
        assert_eq!(WATERMARK, CAPACITY + 0x12);
        assert_eq!((HEAD_A, HEAD_B), (CAPACITY + 0x14, CAPACITY + 0x16));
        assert!(heads_are_the_top_pair(4096, 4094, 4095));
        assert!(!heads_are_the_top_pair(4096, 4094, 4096));
    }

    /// -1 was free and is not; every index below the heads means what it did.
    #[test]
    fn minus_one_is_no_longer_free_and_nothing_else_changes() {
        let (watermark, head_a, head_b) = (100u16, 4094u16, 4095u16);
        assert!(is_free(0xFFFF, watermark, head_a, head_b, false), "the defect");
        assert!(!is_free(0xFFFF, watermark, head_a, head_b, true));
        for index in 0..head_a {
            assert_eq!(
                is_free(index, watermark, head_a, head_b, false),
                is_free(index, watermark, head_a, head_b, true),
                "index {index}"
            );
        }
        for index in head_a..=u16::MAX {
            assert!(!is_free(index, watermark, head_a, head_b, true), "index {index}");
        }
    }
}
