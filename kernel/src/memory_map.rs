#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct MemoryMapEntry {
    pub base: u64,
    pub length: u64,
    pub kind: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryMapSummary {
    pub entries: usize,
    pub usable_regions: usize,
    pub usable_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryMapError {
    Empty,
    TooManyEntries,
    ZeroLength,
    AddressOverflow,
    OverlappingRegions,
    /// Defensive: unreachable for disjoint intervals with checked endpoints.
    UsableBytesOverflow,
    NoUsableMemory,
}

pub const MAX_MEMORY_MAP_ENTRIES: usize = 1024;
pub const LIMINE_MEMMAP_USABLE: u64 = 0;

pub fn validate(entries: &[MemoryMapEntry]) -> Result<MemoryMapSummary, MemoryMapError> {
    if entries.is_empty() {
        return Err(MemoryMapError::Empty);
    }
    if entries.len() > MAX_MEMORY_MAP_ENTRIES {
        return Err(MemoryMapError::TooManyEntries);
    }

    let mut usable_regions = 0usize;
    let mut usable_bytes = 0u64;
    for (index, entry) in entries.iter().enumerate() {
        if entry.length == 0 {
            return Err(MemoryMapError::ZeroLength);
        }
        let end = entry
            .base
            .checked_add(entry.length)
            .ok_or(MemoryMapError::AddressOverflow)?;
        for other in &entries[..index] {
            let other_end = other
                .base
                .checked_add(other.length)
                .ok_or(MemoryMapError::AddressOverflow)?;
            if entry.base < other_end && other.base < end {
                return Err(MemoryMapError::OverlappingRegions);
            }
        }
        if entry.kind == LIMINE_MEMMAP_USABLE {
            usable_regions = usable_regions
                .checked_add(1)
                .ok_or(MemoryMapError::UsableBytesOverflow)?;
            usable_bytes = usable_bytes
                .checked_add(entry.length)
                .ok_or(MemoryMapError::UsableBytesOverflow)?;
        }
    }
    if usable_bytes == 0 {
        return Err(MemoryMapError::NoUsableMemory);
    }

    Ok(MemoryMapSummary {
        entries: entries.len(),
        usable_regions,
        usable_bytes,
    })
}

/// Exercises valid and adversarial map cases inside the booted kernel image.
pub fn self_test() -> bool {
    static TOO_MANY_ENTRIES: [MemoryMapEntry; MAX_MEMORY_MAP_ENTRIES + 1] = [MemoryMapEntry {
        base: 0,
        length: 1,
        kind: LIMINE_MEMMAP_USABLE,
    };
        MAX_MEMORY_MAP_ENTRIES + 1];
    let valid = [
        MemoryMapEntry {
            base: 0,
            length: 0x1000,
            kind: 1,
        },
        MemoryMapEntry {
            base: 0x1000,
            length: 0x2000,
            kind: LIMINE_MEMMAP_USABLE,
        },
    ];
    let overlap = [
        MemoryMapEntry {
            base: 0x1000,
            length: 0x3000,
            kind: LIMINE_MEMMAP_USABLE,
        },
        MemoryMapEntry {
            base: 0x2000,
            length: 0x1000,
            kind: 1,
        },
    ];
    let overflow = [MemoryMapEntry {
        base: u64::MAX - 7,
        length: 8,
        kind: 1,
    }];
    let zero_length = [MemoryMapEntry {
        base: 0,
        length: 0,
        kind: LIMINE_MEMMAP_USABLE,
    }];
    let no_usable = [MemoryMapEntry {
        base: 0,
        length: 0x1000,
        kind: 1,
    }];
    // These individually well-formed usable extents overlap. The overlap
    // check runs before aggregation, so this cannot exercise sum overflow.
    let overlapping_usable = [
        MemoryMapEntry {
            base: 0,
            length: u64::MAX,
            kind: LIMINE_MEMMAP_USABLE,
        },
        MemoryMapEntry {
            base: 0,
            length: 1,
            kind: LIMINE_MEMMAP_USABLE,
        },
    ];
    validate(&valid)
        == Ok(MemoryMapSummary {
            entries: 2,
            usable_regions: 1,
            usable_bytes: 0x2000,
        })
        && validate(&[]).err() == Some(MemoryMapError::Empty)
        && validate(&TOO_MANY_ENTRIES).err() == Some(MemoryMapError::TooManyEntries)
        && validate(&zero_length).err() == Some(MemoryMapError::ZeroLength)
        && validate(&overlap).err() == Some(MemoryMapError::OverlappingRegions)
        && validate(&overflow).err() == Some(MemoryMapError::AddressOverflow)
        && validate(&no_usable).err() == Some(MemoryMapError::NoUsableMemory)
        && validate(&overlapping_usable).err() == Some(MemoryMapError::OverlappingRegions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_only_usable_regions() {
        let entries = [
            MemoryMapEntry {
                base: 0,
                length: 0x1000,
                kind: 1,
            },
            MemoryMapEntry {
                base: 0x1000,
                length: 0x8000,
                kind: LIMINE_MEMMAP_USABLE,
            },
            MemoryMapEntry {
                base: 0x9000,
                length: 0x2000,
                kind: 5,
            },
        ];
        assert_eq!(
            validate(&entries),
            Ok(MemoryMapSummary {
                entries: 3,
                usable_regions: 1,
                usable_bytes: 0x8000
            })
        );
    }

    #[test]
    fn rejects_empty_map() {
        assert_eq!(validate(&[]), Err(MemoryMapError::Empty));
    }

    #[test]
    fn rejects_zero_sized_region() {
        let entries = [MemoryMapEntry {
            base: 0,
            length: 0,
            kind: LIMINE_MEMMAP_USABLE,
        }];
        assert_eq!(validate(&entries), Err(MemoryMapError::ZeroLength));
    }

    #[test]
    fn rejects_wrapping_region() {
        let entries = [MemoryMapEntry {
            base: u64::MAX - 7,
            length: 8,
            kind: 1,
        }];
        assert_eq!(validate(&entries), Err(MemoryMapError::AddressOverflow));
    }

    #[test]
    fn rejects_overlapping_regions_even_when_types_differ() {
        let entries = [
            MemoryMapEntry {
                base: 0x1000,
                length: 0x3000,
                kind: LIMINE_MEMMAP_USABLE,
            },
            MemoryMapEntry {
                base: 0x2000,
                length: 0x1000,
                kind: 1,
            },
        ];
        assert_eq!(validate(&entries), Err(MemoryMapError::OverlappingRegions));
    }

    #[test]
    fn rejects_no_usable_region() {
        let entries = [MemoryMapEntry {
            base: 0,
            length: 4096,
            kind: 1,
        }];
        assert_eq!(validate(&entries), Err(MemoryMapError::NoUsableMemory));
    }

    #[test]
    fn rejects_too_many_entries() {
        let entry = MemoryMapEntry {
            base: 0,
            length: 1,
            kind: LIMINE_MEMMAP_USABLE,
        };
        let entries = [entry; MAX_MEMORY_MAP_ENTRIES + 1];
        assert_eq!(validate(&entries), Err(MemoryMapError::TooManyEntries));
    }

    #[test]
    fn rejects_overlapping_usable_regions_before_total_accumulation() {
        let entries = [
            MemoryMapEntry {
                base: 0,
                length: u64::MAX,
                kind: LIMINE_MEMMAP_USABLE,
            },
            MemoryMapEntry {
                base: 0,
                length: 1,
                kind: LIMINE_MEMMAP_USABLE,
            },
        ];
        assert_eq!(validate(&entries), Err(MemoryMapError::OverlappingRegions));
    }
}
