use crate::memory_map::{MemoryMapEntry, LIMINE_MEMMAP_USABLE};

pub const PAGE_SIZE: u64 = 4096;
pub const MIN_ALLOCATABLE_PHYSICAL: u64 = 0x10_0000;
pub const MAX_TRACKED_FRAMES: usize = 65_536;

const EMPTY: u16 = 0;
const ALLOCATED: u16 = 1;
const FREE: u16 = 2;
const NO_SLOT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AllocError {
    NoUsableFrames,
    AddressOverflow,
    MetadataExhausted,
    NotAllocated,
    AlreadyReleased,
    ReferenceOverflow,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct FrameRecord {
    physical: u64,
    next_free: u32,
    references: u16,
    state: u16,
}

impl FrameRecord {
    pub const EMPTY: Self = Self {
        physical: 0,
        next_free: NO_SLOT,
        references: 0,
        state: EMPTY,
    };
}

pub struct FrameAllocator<'map, 'records> {
    entries: &'map [MemoryMapEntry],
    records: &'records mut [FrameRecord],
    record_count: usize,
    free_head: u32,
    index: usize,
    next_frame: u64,
}

impl<'map, 'records> FrameAllocator<'map, 'records> {
    pub fn new(entries: &'map [MemoryMapEntry], records: &'records mut [FrameRecord]) -> Self {
        Self {
            entries,
            records,
            record_count: 0,
            free_head: NO_SLOT,
            index: 0,
            next_frame: 0,
        }
    }

    /// Returns a 4-KiB physical frame with one owned reference.
    pub fn allocate(&mut self) -> Result<u64, AllocError> {
        if self.free_head != NO_SLOT {
            let slot = self.free_head as usize;
            let record = &mut self.records[slot];
            self.free_head = record.next_free;
            record.next_free = NO_SLOT;
            record.references = 1;
            record.state = ALLOCATED;
            return Ok(record.physical);
        }

        if self.record_count >= self.records.len() {
            return Err(AllocError::MetadataExhausted);
        }

        while self.index < self.entries.len() {
            let entry = self.entries[self.index];
            if entry.kind != LIMINE_MEMMAP_USABLE {
                self.index += 1;
                self.next_frame = 0;
                continue;
            }

            let region_end = entry
                .base
                .checked_add(entry.length)
                .ok_or(AllocError::AddressOverflow)?;
            let aligned_start = match entry.base.checked_add(PAGE_SIZE - 1) {
                Some(value) => value & !(PAGE_SIZE - 1),
                None => {
                    self.index += 1;
                    self.next_frame = 0;
                    continue;
                }
            };
            let candidate = if self.next_frame == 0 {
                aligned_start.max(MIN_ALLOCATABLE_PHYSICAL)
            } else {
                self.next_frame
            };
            let aligned_end = region_end & !(PAGE_SIZE - 1);

            if candidate
                .checked_add(PAGE_SIZE)
                .is_some_and(|end| end <= aligned_end)
            {
                let slot = self.record_count;
                self.records[slot] = FrameRecord {
                    physical: candidate,
                    next_free: NO_SLOT,
                    references: 1,
                    state: ALLOCATED,
                };
                self.record_count += 1;
                self.next_frame = candidate + PAGE_SIZE;
                return Ok(candidate);
            }

            self.index += 1;
            self.next_frame = 0;
        }
        Err(AllocError::NoUsableFrames)
    }

    pub fn owns_allocated_frame(&self, physical_address: u64) -> bool {
        self.find_record(physical_address).is_some_and(|slot| {
            self.records[slot].state == ALLOCATED && self.records[slot].references > 0
        })
    }

    pub fn reference_count(&self, physical_address: u64) -> Result<u16, AllocError> {
        let slot = self
            .find_record(physical_address)
            .ok_or(AllocError::NotAllocated)?;
        let record = self.records[slot];
        if record.state != ALLOCATED || record.references == 0 {
            return Err(AllocError::AlreadyReleased);
        }
        Ok(record.references)
    }

    pub fn retain(&mut self, physical_address: u64) -> Result<u16, AllocError> {
        let slot = self
            .find_record(physical_address)
            .ok_or(AllocError::NotAllocated)?;
        let record = &mut self.records[slot];
        if record.state != ALLOCATED || record.references == 0 {
            return Err(AllocError::AlreadyReleased);
        }
        record.references = record
            .references
            .checked_add(1)
            .ok_or(AllocError::ReferenceOverflow)?;
        Ok(record.references)
    }

    /// Drops one owner. At zero, the frame goes onto the reuse list.
    pub fn release(&mut self, physical_address: u64) -> Result<u16, AllocError> {
        let slot = self
            .find_record(physical_address)
            .ok_or(AllocError::NotAllocated)?;
        let record = &mut self.records[slot];
        if record.state != ALLOCATED || record.references == 0 {
            return Err(AllocError::AlreadyReleased);
        }
        record.references -= 1;
        if record.references == 0 {
            record.state = FREE;
            record.next_free = self.free_head;
            self.free_head = slot as u32;
        }
        Ok(record.references)
    }

    fn find_record(&self, physical_address: u64) -> Option<usize> {
        if physical_address & (PAGE_SIZE - 1) != 0 {
            return None;
        }
        self.records[..self.record_count]
            .iter()
            .position(|record| record.physical == physical_address)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_aligned_distinct_frames_and_skips_reserved_regions() {
        let entries = [
            MemoryMapEntry {
                base: 0x1000,
                length: 0x2000,
                kind: LIMINE_MEMMAP_USABLE,
            },
            MemoryMapEntry {
                base: 0x3000,
                length: 0x1000,
                kind: 1,
            },
            MemoryMapEntry {
                base: MIN_ALLOCATABLE_PHYSICAL,
                length: 0x3000,
                kind: LIMINE_MEMMAP_USABLE,
            },
        ];
        let mut records = [FrameRecord::EMPTY; 8];
        let mut allocator = FrameAllocator::new(&entries, &mut records);
        assert_eq!(allocator.allocate(), Ok(MIN_ALLOCATABLE_PHYSICAL));
        assert_eq!(
            allocator.allocate(),
            Ok(MIN_ALLOCATABLE_PHYSICAL + PAGE_SIZE)
        );
        assert_eq!(
            allocator.allocate(),
            Ok(MIN_ALLOCATABLE_PHYSICAL + 2 * PAGE_SIZE)
        );
        assert_eq!(allocator.allocate(), Err(AllocError::NoUsableFrames));
        assert!(allocator.owns_allocated_frame(MIN_ALLOCATABLE_PHYSICAL));
        assert!(!allocator.owns_allocated_frame(0x2000));
    }

    #[test]
    fn reference_lifecycle_reuses_only_after_last_release() {
        let entries = [MemoryMapEntry {
            base: MIN_ALLOCATABLE_PHYSICAL,
            length: PAGE_SIZE * 2,
            kind: LIMINE_MEMMAP_USABLE,
        }];
        let mut records = [FrameRecord::EMPTY; 4];
        let mut allocator = FrameAllocator::new(&entries, &mut records);
        let frame = allocator.allocate().unwrap();
        assert_eq!(allocator.retain(frame), Ok(2));
        assert_eq!(allocator.release(frame), Ok(1));
        assert!(allocator.owns_allocated_frame(frame));
        assert_eq!(allocator.release(frame), Ok(0));
        assert!(!allocator.owns_allocated_frame(frame));
        assert_eq!(allocator.release(frame), Err(AllocError::AlreadyReleased));
        assert_eq!(allocator.allocate(), Ok(frame));
        assert_eq!(allocator.reference_count(frame), Ok(1));
    }

    #[test]
    fn metadata_capacity_exhaustion_fails_closed() {
        let entries = [MemoryMapEntry {
            base: MIN_ALLOCATABLE_PHYSICAL,
            length: PAGE_SIZE * 2,
            kind: LIMINE_MEMMAP_USABLE,
        }];
        let mut records = [FrameRecord::EMPTY; 1];
        let mut allocator = FrameAllocator::new(&entries, &mut records);
        assert_eq!(allocator.allocate(), Ok(MIN_ALLOCATABLE_PHYSICAL));
        assert_eq!(allocator.allocate(), Err(AllocError::MetadataExhausted));
    }

    #[test]
    fn aligns_unaligned_usable_range_inward() {
        let entries = [MemoryMapEntry {
            base: 0x10_0001,
            length: 0x2fff,
            kind: LIMINE_MEMMAP_USABLE,
        }];
        let mut records = [FrameRecord::EMPTY; 2];
        let mut allocator = FrameAllocator::new(&entries, &mut records);
        assert_eq!(allocator.allocate(), Ok(0x10_1000));
        assert_eq!(allocator.allocate(), Err(AllocError::NoUsableFrames));
    }
}

/// Exercises allocation, reference transitions, double-release rejection and reuse.
pub fn self_test() -> bool {
    let entries = [MemoryMapEntry {
        base: MIN_ALLOCATABLE_PHYSICAL,
        length: PAGE_SIZE * 2,
        kind: LIMINE_MEMMAP_USABLE,
    }];
    let mut records = [FrameRecord::EMPTY; 4];
    let mut allocator = FrameAllocator::new(&entries, &mut records);
    let Ok(first) = allocator.allocate() else {
        return false;
    };
    let Ok(second) = allocator.allocate() else {
        return false;
    };
    if first != MIN_ALLOCATABLE_PHYSICAL || second != first + PAGE_SIZE {
        return false;
    }
    if allocator.retain(first) != Ok(2)
        || allocator.release(first) != Ok(1)
        || allocator.release(first) != Ok(0)
        || allocator.owns_allocated_frame(first)
        || allocator.release(first) != Err(AllocError::AlreadyReleased)
    {
        return false;
    }
    allocator.allocate() == Ok(first) && allocator.reference_count(first) == Ok(1)
}
