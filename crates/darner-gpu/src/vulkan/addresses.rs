//! Guest GPU virtual addresses to host buffers: the interval map the root
//! descriptors need.
//!
//! D3D12 gives every buffer a **GPU virtual address** (`GetGPUVirtualAddress`)
//! and the title passes those addresses, not handles, wherever it binds:
//! `SetGraphicsRootConstantBufferView`, `Set*RootShaderResourceView`,
//! `Set*RootUnorderedAccessView`, `IASetVertexBuffers`, `IASetIndexBuffer`,
//! `ExecuteIndirect`, and `CopyBufferRegion`. The D3D12 host hands them
//! straight to the driver; there is no such thing on Vulkan.
//!
//! A Vulkan device address is **whatever the driver assigned**, so a guest
//! address is not one. The two spaces are unrelated and only coincide by
//! accident. This module keeps the map from one to the other:
//!
//! * [`Addresses::add`] records `guest range -> (buffer, host device address,
//!   size)` when a buffer is created.
//! * [`Addresses::resolve`] turns a guest address into the host device address
//!   to put in a push constant: `host_base + (guest - guest_base)`.
//! * [`Addresses::range`] turns one into `(buffer, offset)` for the places
//!   that take a buffer and an offset rather than a pointer: vertex and index
//!   views, indirect arguments, copies.
//!
//! A guest address that falls in no range is a **named refusal**, never a zero
//! or a silent null: a wrong pointer in a shader reads someone else's memory
//! and produces a corrupted frame that is far harder to find than a stop.
//!
//! Addresses are 64-bit and ranges never overlap — D3D12's allocator does not
//! hand out overlapping virtual ranges — so a range whose end overflows is
//! refused at [`Addresses::add`] rather than wrapped.

use std::collections::BTreeMap;

/// One buffer's guest address range and where it really lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    /// The guest address the range starts at (`GetGPUVirtualAddress`).
    pub guest: u64,
    /// The host device address of the same byte
    /// (`vkGetBufferDeviceAddress`).
    pub host: u64,
    /// How many bytes the range covers.
    pub size: u64,
    /// The buffer, as the caller names it.
    pub buffer: u64,
}

impl Entry {
    /// The first guest address past this range. Exact, because `add` refuses a
    /// range whose end would overflow.
    fn end(&self) -> u64 {
        self.guest + self.size
    }

    /// Whether `guest` falls inside this range.
    fn holds(&self, guest: u64) -> bool {
        guest >= self.guest && guest < self.end()
    }
}

/// Why an address could not be resolved. Every arm is a refusal the caller
/// turns into a stop with the reason in it; none is recoverable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No range holds the address. The title named memory the host has no
    /// buffer for: a resource never created, or a range never added.
    Unknown { guest: u64 },
    /// A range holds the address but not `len` bytes of it: the read or write
    /// runs off the end of the buffer.
    PastEnd { guest: u64, len: u64, end: u64 },
    /// The range starts at 0, which is D3D12's "no address" and never a real
    /// buffer.
    Null,
}

/// The guest-address ranges, ordered so a lookup is a binary search.
#[derive(Default)]
pub(crate) struct Addresses {
    /// Keyed by the guest start; ranges do not overlap.
    ranges: BTreeMap<u64, Entry>,
}

impl Addresses {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records a buffer's guest range.
    ///
    /// Refused, with the reason, when it cannot be held exactly: a null range,
    /// an empty one, a range overlapping one already added, or one whose end
    /// would overflow `u64`. Returns whether it was added, so a caller that
    /// wants to stop can; the reason is logged here either way, because every
    /// caller would word it the same.
    pub(crate) fn add(&mut self, entry: Entry) -> bool {
        if entry.guest == 0 {
            tracing::error!(
                "vulkan: a buffer at guest address 0 cannot be tracked: 0 is D3D12's no-address, so a view naming \
                 it would be indistinguishable from an unbound one; buffer {}",
                entry.buffer
            );
            return false;
        }
        if entry.size == 0 {
            tracing::error!(
                "vulkan: a buffer with an empty guest range cannot be tracked: buffer {} at guest {:#x}",
                entry.buffer,
                entry.guest
            );
            return false;
        }
        if entry.guest.checked_add(entry.size).is_none() {
            tracing::error!(
                "vulkan: a buffer's guest range runs past the end of the address space: buffer {} at guest {:#x}, \
                 {} bytes",
                entry.buffer,
                entry.guest,
                entry.size
            );
            return false;
        }
        // The range it would sit in, and the one after it: with non-overlapping
        // ranges it is enough to check the range that starts at or before this
        // one, and the next, which is the first that could start inside it.
        if let Some((_, before)) = self.ranges.range(..=entry.guest).next_back()
            && before.end() > entry.guest
        {
            tracing::error!(
                "vulkan: a buffer's guest range overlaps one already tracked: buffer {} at guest {:#x}, {} bytes, \
                 starts inside buffer {}'s range {:#x}..{:#x}",
                entry.buffer,
                entry.guest,
                entry.size,
                before.buffer,
                before.guest,
                before.end()
            );
            return false;
        }
        if let Some((_, after)) = self.ranges.range(entry.guest..).next()
            && after.guest < entry.guest + entry.size
        {
            tracing::error!(
                "vulkan: a buffer's guest range covers one already tracked: buffer {} at guest {:#x}, {} bytes, \
                 covers buffer {}'s range {:#x}..{:#x}",
                entry.buffer,
                entry.guest,
                entry.size,
                after.buffer,
                after.guest,
                after.end()
            );
            return false;
        }
        self.ranges.insert(entry.guest, entry);
        true
    }

    /// Forgets a buffer's range, when its resource is destroyed. Returns
    /// whether one was there, so a double removal can be noticed.
    pub(crate) fn remove(&mut self, guest: u64) -> bool {
        self.ranges.remove(&guest).is_some()
    }

    /// The entry holding `guest`, if any.
    pub(crate) fn entry(&self, guest: u64) -> Option<Entry> {
        // The last range starting at or before the address is the only one
        // that can hold it, ranges being disjoint.
        let (_, entry) = self.ranges.range(..=guest).next_back()?;
        entry.holds(guest).then_some(*entry)
    }

    /// The host device address for a guest address, which is what a root
    /// descriptor's push constant carries.
    pub(crate) fn resolve(&self, guest: u64) -> Result<u64, Miss> {
        let entry = self.entry(guest).ok_or(Miss::Unknown { guest })?;
        // Checked at `add`, so the subtraction cannot go negative and the
        // addition cannot overflow.
        Ok(entry.host + (guest - entry.guest))
    }

    /// The host device address for `len` bytes at a guest address, refusing
    /// when the span runs past the end of the buffer it starts in.
    ///
    /// A root descriptor covers a range the title names with a size, and a
    /// size that runs off the end is a mistake worth stopping for: the shader
    /// would read past its buffer into whatever the driver put next.
    pub(crate) fn resolve_span(&self, guest: u64, len: u64) -> Result<u64, Miss> {
        let entry = self.entry(guest).ok_or(Miss::Unknown { guest })?;
        if len > entry.end() - guest {
            return Err(Miss::PastEnd {
                guest,
                len,
                end: entry.end(),
            });
        }
        Ok(entry.host + (guest - entry.guest))
    }

    /// The buffer and offset for a guest address, for the places that bind a
    /// buffer and an offset rather than a pointer: vertex and index views,
    /// indirect arguments, copies.
    pub(crate) fn range(&self, guest: u64) -> Result<(u64, u64), Miss> {
        let entry = self.entry(guest).ok_or(Miss::Unknown { guest })?;
        Ok((entry.buffer, guest - entry.guest))
    }

    /// The buffer and offset for `len` bytes, refusing when the span runs past
    /// the end of the buffer.
    pub(crate) fn range_span(&self, guest: u64, len: u64) -> Result<(u64, u64), Miss> {
        let entry = self.entry(guest).ok_or(Miss::Unknown { guest })?;
        if len > entry.end() - guest {
            return Err(Miss::PastEnd {
                guest,
                len,
                end: entry.end(),
            });
        }
        Ok((entry.buffer, guest - entry.guest))
    }

    /// How many ranges are tracked.
    pub(crate) fn len(&self) -> usize {
        self.ranges.len()
    }
}

impl Miss {
    /// The refusal, in words a log can carry: what was asked for and what was
    /// there.
    pub(crate) fn reason(&self) -> String {
        match *self {
            Miss::Unknown { guest } => {
                format!("no buffer at guest address {guest:#x}: the title named memory the host has none for")
            }
            Miss::PastEnd { guest, len, end } => format!(
                "{len} bytes from guest address {guest:#x} runs past the end of its buffer at {end:#x}: {} bytes too \
                 many",
                guest.saturating_add(len).saturating_sub(end)
            ),
            Miss::Null => "guest address 0 is D3D12's no-address, not a buffer".to_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(guest: u64, host: u64, size: u64, buffer: u64) -> Entry {
        Entry {
            guest,
            host,
            size,
            buffer,
        }
    }

    /// A guest address resolves to the host address at the same offset, which
    /// is the whole point: the two spaces are unrelated and must be mapped,
    /// never passed through.
    #[test]
    fn a_guest_address_resolves_at_its_offset_into_the_host_address() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x1000, 0x7fff_0000, 0x400, 1)));
        assert_eq!(a.resolve(0x1000), Ok(0x7fff_0000));
        assert_eq!(a.resolve(0x1100), Ok(0x7fff_0100));
        // The last byte is inside.
        assert_eq!(a.resolve(0x13ff), Ok(0x7fff_03ff));
        // One past the end is not.
        assert_eq!(a.resolve(0x1400), Err(Miss::Unknown { guest: 0x1400 }));
    }

    /// The host address is *not* the guest address. A pass-through would pass
    /// this test only by coincidence, so it uses values that cannot coincide.
    #[test]
    fn the_host_address_is_not_the_guest_address() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x1_0000_0000, 0x20_0000_0000, 0x1000, 7)));
        let host = a.resolve(0x1_0000_0000).expect("inside");
        assert_ne!(host, 0x1_0000_0000, "the guest address must never be handed through");
        assert_eq!(host, 0x20_0000_0000);
    }

    /// A buffer-and-offset lookup gives the buffer and how far in the address
    /// is, which is what vertex, index, indirect and copy sites need.
    #[test]
    fn a_buffer_and_offset_come_out_for_the_sites_that_take_them() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x2000, 0x9000, 0x800, 42)));
        assert_eq!(a.range(0x2000), Ok((42, 0)));
        assert_eq!(a.range(0x2100), Ok((42, 0x100)));
    }

    /// A span that fits resolves; one that runs past the buffer's end is
    /// refused, naming how far past. Reading past a buffer into whatever the
    /// driver put next is a corrupted frame, not a crash.
    #[test]
    fn a_span_past_the_end_of_its_buffer_is_refused() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x3000, 0xa000, 0x100, 5)));
        assert_eq!(a.resolve_span(0x3080, 0x80), Ok(0xa080), "exactly to the end fits");
        assert_eq!(
            a.resolve_span(0x3080, 0x81),
            Err(Miss::PastEnd {
                guest: 0x3080,
                len: 0x81,
                end: 0x3100
            })
        );
        let why = a.resolve_span(0x3080, 0x81).unwrap_err().reason();
        assert!(why.contains("1 bytes too many"), "{why}");
    }

    /// Ranges do not overlap, and both ways round are refused: a new range
    /// inside an old one, and a new one that covers an old one.
    #[test]
    fn overlapping_ranges_are_refused_both_ways() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x1000, 0x1, 0x100, 1)));
        assert!(!a.add(entry(0x1050, 0x2, 0x10, 2)), "inside an existing range");
        assert!(!a.add(entry(0x0f00, 0x3, 0x300, 3)), "covering an existing range");
        assert_eq!(a.len(), 1, "a refused range is not recorded");
    }

    /// The address 0 is D3D12's no-address and is refused, so a view naming it
    /// stays distinguishable from a view that is unbound.
    #[test]
    fn a_null_range_is_refused() {
        let mut a = Addresses::new();
        assert!(!a.add(entry(0, 0x1, 0x100, 1)));
        assert_eq!(a.len(), 0);
    }

    /// An empty range and a range that would overflow the address space are
    /// both refused, so `end()` is always exact and every later subtraction is
    /// safe.
    #[test]
    fn an_empty_or_overflowing_range_is_refused() {
        let mut a = Addresses::new();
        assert!(!a.add(entry(0x1000, 0x1, 0, 1)), "empty");
        assert!(!a.add(entry(u64::MAX - 8, 0x1, 0x100, 2)), "overflow");
        assert_eq!(a.len(), 0);
        // A range whose last byte is `u64::MAX` is fine: its end is `2^64`,
        // which cannot be named, so the check is that the *sum* does not
        // overflow -- and for a range ending at the top it does. What is
        // allowed is a range ending at `u64::MAX` as its last byte, whose
        // `guest + size` is `u64::MAX + 1` and so is refused: the map holds
        // ranges whose end address is nameable. A range ending one byte
        // below the top is the closest that fits.
        assert!(a.add(entry(u64::MAX - 0x100, 0x1, 0x100, 3)));
        assert_eq!(a.resolve(u64::MAX - 1), Ok(0x100));
        assert_eq!(a.resolve(u64::MAX), Err(Miss::Unknown { guest: u64::MAX }));
    }

    /// Adjacent ranges are not an overlap: one ends exactly where the next
    /// begins.
    #[test]
    fn adjacent_ranges_are_allowed() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x1000, 0x10, 0x100, 1)));
        assert!(a.add(entry(0x1100, 0x20, 0x100, 2)));
        assert_eq!(a.resolve(0x10ff), Ok(0x10f), "the last byte of the first");
        assert_eq!(a.resolve(0x1100), Ok(0x20), "the first byte of the second");
    }

    /// Removing a range makes its addresses unknown again, and removing it
    /// twice says so.
    #[test]
    fn a_removed_range_stops_resolving() {
        let mut a = Addresses::new();
        assert!(a.add(entry(0x1000, 0x1, 0x100, 1)));
        assert!(a.remove(0x1000));
        assert_eq!(a.resolve(0x1000), Err(Miss::Unknown { guest: 0x1000 }));
        assert!(!a.remove(0x1000), "a second removal finds nothing");
    }

    /// Every miss says what was asked for, so a stop names the address rather
    /// than just "an error".
    #[test]
    fn every_miss_names_the_address_that_failed() {
        let a = Addresses::new();
        let why = a.resolve(0xdead_beef).unwrap_err().reason();
        assert!(why.contains("0xdeadbeef"), "{why}");
    }

    /// Lookups stay correct across many ranges, which is the state a running
    /// title is in: the binary search must not depend on insertion order.
    #[test]
    fn many_ranges_resolve_regardless_of_insertion_order() {
        let mut a = Addresses::new();
        // Odd addresses first, then the even ones interleaved among them.
        for i in (0..64u64).rev() {
            let guest = 0x10_0000 + i * 0x1000;
            assert!(a.add(entry(guest, 0x80_0000 + i * 0x1000, 0x1000, i)));
        }
        assert_eq!(a.len(), 64);
        for i in 0..64u64 {
            let guest = 0x10_0000 + i * 0x1000;
            assert_eq!(a.resolve(guest), Ok(0x80_0000 + i * 0x1000), "range {i}");
            assert_eq!(a.range(guest + 0xfff), Ok((i, 0xfff)), "range {i} at its end");
        }
    }
}
