//! What the guest called, and how much of it the Vulkan host actually did.
//!
//! The bring-up rule is that **a frame carries its own coverage numbers**: a
//! picture of a cleared colour with `0 draws translated` cannot be read as
//! "the port works", where the same picture with no caption easily can. A
//! caption is written by hand and drifts; these numbers are counted at the
//! call site and cannot.
//!
//! So this is two things at once:
//!
//! * the **work list** — every guest entry point that arrives and is not
//!   implemented is named and counted, in the order it first arrived, which
//!   is what the title does at boot and therefore what to do next;
//! * the **honesty mechanism** — the same counters render the status line
//!   ([`Coverage::line`]) that every frame shows.
//!
//! Nothing here needs a device, so it is tested on a bare runner.
//!
//! # Why a lock, and why it is affordable
//!
//! A call site names itself with a `&'static str` and the registry maps it to
//! a slot on first use. That map is behind a `RwLock`: the lookups are
//! read-mostly, and only the *first* sighting of a name takes the write lock.
//! The counters themselves are `AtomicU64`, so once a name is registered a
//! call costs one read-lock and two relaxed increments.
//!
//! This is deliberately not a lock-free table. A lock-free one needs a
//! `static` array written through raw pointers, and the first version of this
//! file did exactly that — writing `&'static str` into a `static` slot and
//! then publishing it with a `Release` store. It is *probably* sound, but
//! "probably sound" is the class of reasoning that produced the `0x16`
//! opcode typo and the `VARIABLE_DESCRIPTOR_COUNT` segfault. Counting guest
//! calls is not a per-pixel path; a read lock is affordable, and a counter
//! that might be wrong is worse than a counter that is slow.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

/// One counted entry point.
#[derive(Debug)]
struct Counted {
    /// The name the call site gave itself.
    name: &'static str,
    /// How many times it arrived.
    seen: AtomicU64,
    /// How many of those the Vulkan host actually performed.
    done: AtomicU64,
}

/// The counters, by name, plus the order names were first seen in (which is
/// the order the title makes its calls, and so the useful order for a work
/// list).
#[derive(Default)]
struct Registry {
    by_name: HashMap<&'static str, usize>,
    /// Indexed by slot; `by_name` points into this.
    entries: Vec<Counted>,
}

static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();

fn registry() -> &'static RwLock<Registry> {
    REGISTRY.get_or_init(|| RwLock::new(Registry::default()))
}

/// The slot for `name`, adding it if it is new.
fn slot(name: &'static str) -> usize {
    // Read-mostly: an already-counted name costs a read lock.
    if let Some(index) = registry()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .by_name
        .get(name)
        .copied()
    {
        return index;
    }
    let mut held = registry().write().unwrap_or_else(|e| e.into_inner());
    if let Some(index) = held.by_name.get(name).copied() {
        return index;
    }
    let index = held.entries.len();
    held.entries.push(Counted {
        name,
        seen: AtomicU64::new(0),
        done: AtomicU64::new(0),
    });
    held.by_name.insert(name, index);
    index
}

/// Counts one arrival of `name` that the host **performed**.
pub(crate) fn did(name: &'static str) {
    let index = slot(name);
    let held = registry().read().unwrap_or_else(|e| e.into_inner());
    let counted = &held.entries[index];
    counted.seen.fetch_add(1, Ordering::Relaxed);
    counted.done.fetch_add(1, Ordering::Relaxed);
}

/// Counts one arrival of `name` that the host **did not** perform: a call the
/// Vulkan path has no answer for yet. It is still counted as seen, so the
/// coverage number tells the truth about how much of the title is being
/// ignored.
pub(crate) fn skipped(name: &'static str) {
    let index = slot(name);
    let held = registry().read().unwrap_or_else(|e| e.into_inner());
    held.entries[index].seen.fetch_add(1, Ordering::Relaxed);
}

/// One entry point's numbers, for the status line and the work list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub name: &'static str,
    pub seen: u64,
    pub done: u64,
}

impl Row {
    /// Whether the host did none of these.
    pub(crate) fn untouched(&self) -> bool {
        self.done == 0
    }
}

/// Everything counted so far, in the order the entry points were first seen.
pub(crate) fn rows() -> Vec<Row> {
    let held = registry().read().unwrap_or_else(|e| e.into_inner());
    held.entries
        .iter()
        .map(|counted| Row {
            name: counted.name,
            seen: counted.seen.load(Ordering::Relaxed),
            done: counted.done.load(Ordering::Relaxed),
        })
        .collect()
}

/// A one-line dump of all named counters with non-zero counts, sorted by
/// count descending. For Claude's 0520 order: resource/map/fence/descriptor
/// counters alongside the command histogram.
pub(crate) fn all_named() -> String {
    let mut rs = rows();
    rs.retain(|r| r.seen > 0);
    rs.sort_by(|a, b| b.seen.cmp(&a.seen));
    rs.iter()
        .map(|r| format!("{}={}", r.name, r.seen))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The numbers a frame shows: how many entry points were touched and how many
/// were actually performed, over the counts of calls.
///
/// Two ratios, because they answer different questions: *how many kinds of
/// call* the host answers (breadth), and *how many calls* it performs
/// (weight). A host that answers `Present` and nothing else has 100 % weight
/// on one call and almost no breadth, and saying only one of the two would
/// mislead in opposite directions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Coverage {
    /// Entry points that arrived at least once.
    pub kinds_seen: usize,
    /// Of those, entry points the host performed at least once.
    pub kinds_done: usize,
    /// Calls that arrived.
    pub calls_seen: u64,
    /// Calls the host performed.
    pub calls_done: u64,
}

impl Coverage {
    /// Reads the counters.
    pub(crate) fn read() -> Coverage {
        let mut coverage = Coverage::default();
        for row in rows() {
            if row.seen > 0 {
                coverage.kinds_seen += 1;
                coverage.calls_seen += row.seen;
                if row.done > 0 {
                    coverage.kinds_done += 1;
                }
                coverage.calls_done += row.done;
            }
        }
        coverage
    }

    /// The status line every frame carries, and every screenshot.
    ///
    /// It names the gate it is reporting on and what is still missing, so a
    /// reader cannot mistake the numbers for a verdict. The wording is fixed
    /// here rather than at each call site so it cannot drift.
    pub(crate) fn line(&self) -> String {
        format!(
            "VULKAN BRING-UP  |  guest calls performed: {} / {} kinds, {} / {} calls  |  \
             draws translated: 0  |  frame matches D3D12: not compared  |  next gate: M0 clear",
            self.kinds_done, self.kinds_seen, self.calls_done, self.calls_seen
        )
    }

    /// The entry points that arrived and were **not** performed, most-called
    /// first: the work list, longest pole at the top.
    pub(crate) fn unimplemented(&self) -> Vec<Row> {
        let mut rows: Vec<Row> = rows()
            .into_iter()
            .filter(Row::untouched)
            .filter(|r| r.seen > 0)
            .collect();
        rows.sort_by(|a, b| b.seen.cmp(&a.seen).then_with(|| a.name.cmp(b.name)));
        rows
    }
}

/// The work list as one log line, most-called first. Written once so the
/// wording cannot drift between the places that log it.
pub(crate) fn log_work_list() {
    let coverage = Coverage::read();
    let list = coverage.unimplemented();
    if list.is_empty() {
        tracing::info!("{}", coverage.line());
        return;
    }
    let named: Vec<String> = list
        .iter()
        .take(20)
        .map(|r| format!("{} x{}", r.name, r.seen))
        .collect();
    tracing::info!(
        "{}; not performed, most-called first: {}{}",
        coverage.line(),
        named.join(", "),
        if list.len() > 20 {
            format!(" (+{} more)", list.len() - 20)
        } else {
            String::new()
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters are process-wide, so a test asserts on its own name's
    /// numbers, never on totals: the other tests in this binary count into the
    /// same registry.
    fn counts(name: &'static str) -> (u64, u64) {
        let row = rows()
            .into_iter()
            .find(|r| r.name == name)
            .expect("the call was counted");
        (row.seen, row.done)
    }

    /// A performed call counts as both seen and done.
    #[test]
    fn a_performed_call_is_seen_and_done() {
        const NAME: &str = "test::a_performed_call_is_seen_and_done";
        did(NAME);
        did(NAME);
        assert_eq!(counts(NAME), (2, 2));
    }

    /// A skipped call is seen and **not** done. This is the distinction the
    /// honesty of the whole line rests on: a call the host ignored must not
    /// improve the "performed" number.
    #[test]
    fn a_skipped_call_is_seen_but_not_done() {
        const NAME: &str = "test::a_skipped_call_is_seen_but_not_done";
        skipped(NAME);
        skipped(NAME);
        skipped(NAME);
        assert_eq!(counts(NAME), (3, 0));
    }

    /// One name gets one row however many times it is counted.
    #[test]
    fn one_name_is_one_row() {
        const NAME: &str = "test::one_name_is_one_row";
        for _ in 0..50 {
            did(NAME);
        }
        let matching = rows().into_iter().filter(|r| r.name == NAME).count();
        assert_eq!(matching, 1, "one entry point must be one row");
    }

    /// Breadth and weight are different numbers, and both are reported: a host
    /// that answers one call a thousand times has high weight and almost no
    /// breadth, and either number alone would mislead.
    ///
    /// Asserted on this test's own rows, not on process-wide totals: the other
    /// tests in this binary count into the same registry, so a `before`/`after`
    /// pair taken around other threads' work is a race, not a measurement.
    /// (The first version of this test did exactly that and failed only when
    /// run beside the others.)
    #[test]
    fn coverage_counts_kinds_and_calls_separately() {
        const A: &str = "test::coverage_counts_kinds_and_calls_separately_a";
        const B: &str = "test::coverage_counts_kinds_and_calls_separately_b";
        for _ in 0..10 {
            did(A);
        }
        skipped(B);
        // A kind is "done" if any of its calls were performed; B's only call
        // was ignored, so B counts towards breadth and not towards weight.
        let coverage = Coverage::read();
        let (a_seen, a_done) = counts(A);
        let (b_seen, b_done) = counts(B);
        assert_eq!((a_seen, a_done), (10, 10));
        assert_eq!((b_seen, b_done), (1, 0));
        // The totals include every other test's rows, so only the relation is
        // asserted: breadth is never more than the calls performed.
        assert!(coverage.kinds_done <= coverage.kinds_seen);
        assert!(coverage.calls_done <= coverage.calls_seen);
        assert!(
            coverage.kinds_seen >= 2 && coverage.kinds_done >= 1,
            "both of this test's kinds must be in the totals: {coverage:?}"
        );
    }

    /// The line names the gate and says the frame is not compared, so the
    /// numbers cannot be read as "it works".
    #[test]
    fn the_line_names_its_gate_and_what_is_missing() {
        let line = Coverage {
            kinds_seen: 412,
            kinds_done: 87,
            calls_seen: 9_000,
            calls_done: 1_200,
        }
        .line();
        assert!(line.contains("VULKAN BRING-UP"), "{line}");
        assert!(line.contains("87 / 412 kinds"), "{line}");
        assert!(line.contains("1200 / 9000 calls"), "{line}");
        assert!(line.contains("draws translated: 0"), "{line}");
        assert!(line.contains("not compared"), "{line}");
        assert!(line.contains("next gate: M0"), "{line}");
    }

    /// The work list holds exactly the entry points that arrived and were not
    /// performed, and puts the most-called first.
    #[test]
    fn the_work_list_is_what_arrived_and_was_ignored_most_called_first() {
        const MANY: &str = "test::work_list_many";
        const FEW: &str = "test::work_list_few";
        const DONE: &str = "test::work_list_done";
        for _ in 0..5 {
            skipped(MANY);
        }
        skipped(FEW);
        did(DONE);
        let list = Coverage::read().unimplemented();
        let names: Vec<&str> = list.iter().map(|r| r.name).collect();
        let many = names.iter().position(|n| *n == MANY).expect("many is listed");
        let few = names.iter().position(|n| *n == FEW).expect("few is listed");
        assert!(many < few, "the most-called entry point comes first: {names:?}");
        assert!(!names.contains(&DONE), "a performed call is not on the work list");
    }

    /// Counting is safe from many threads at once, and exact: a lost update
    /// would show here. The slot is shared, so this exercises the lock too.
    #[test]
    fn counting_from_many_threads_loses_nothing() {
        const NAME: &str = "test::counting_from_many_threads_loses_nothing";
        let (before, _) = counts_opt(NAME).unwrap_or((0, 0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..1_000 {
                        did(NAME);
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("a counting thread");
        }
        let (after, done) = counts(NAME);
        assert_eq!(after - before, 8_000, "every increment must land");
        assert_eq!(done, after, "every one of them was performed");
    }

    /// Two threads naming the *same* new entry point at once register it once.
    /// A duplicate row would double-count that entry point's weight.
    #[test]
    fn a_name_first_seen_by_two_threads_at_once_is_one_row() {
        const NAME: &str = "test::a_name_first_seen_by_two_threads_at_once_is_one_row";
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    did(NAME);
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("a counting thread");
        }
        let matching = rows().into_iter().filter(|r| r.name == NAME).count();
        assert_eq!(matching, 1, "four threads racing to register one name made one row");
        assert_eq!(counts(NAME), (4, 4));
    }

    fn counts_opt(name: &'static str) -> Option<(u64, u64)> {
        rows()
            .into_iter()
            .find(|r| r.name == name)
            .map(|r| (r.seen, r.done))
    }
}
