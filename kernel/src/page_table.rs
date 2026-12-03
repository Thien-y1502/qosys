use crate::sync::IrqSpinLock;
use crate::{
    allocate_boot_frame, boot_frame_is_allocated, boot_frame_reference_count, boot_frame_release,
    boot_frame_retain,
};

const ENTRY_PRESENT: u64 = 1 << 0;
const ENTRY_WRITABLE: u64 = 1 << 1;
const ENTRY_USER: u64 = 1 << 2;
const ENTRY_LARGE: u64 = 1 << 7;
const ENTRY_NO_EXECUTE: u64 = 1 << 63;
const ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;
const MAX_CLONED_TABLES: usize = 4096;

// Coarse lock for the currently single owned kernel page-table root. The lock
// order is page-table mutation -> frame allocator; callers must not invert it.
static PAGE_TABLE_MUTATION_LOCK: IrqSpinLock<()> = IrqSpinLock::new(());

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PageTableError {
    AddressOverflow,
    MisalignedTable,
    MissingEntry,
    InvalidLargePage,
    TooManyTables,
    OutOfFrames,
    AlreadyMapped,
    NotMapped,
    NonCanonicalAddress,
    UnalignedAddress,
    NonExecutableUnsupported,
    LargePageConflict,
    UserMappingUnsupported,
    PermissionConflict,
    PhysicalAddressOutOfRange,
    WritableExecutable,
    UnownedFrame,
    FrameLifecycle,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MapFlags {
    pub writable: bool,
    pub user: bool,
    pub executable: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CloneReport {
    pub old_root: u64,
    pub new_root: u64,
    pub table_count: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Mapping {
    pub physical_page: u64,
    pub writable: bool,
    pub user: bool,
    pub executable: bool,
    pub write_through: bool,
    pub cache_disable: bool,
}

unsafe fn hhdm_pointer<T>(
    physical_address: u64,
    hhdm_offset: u64,
) -> Result<*mut T, PageTableError> {
    let virtual_address = hhdm_offset
        .checked_add(physical_address)
        .ok_or(PageTableError::AddressOverflow)?;
    Ok(virtual_address as *mut T)
}

/// Frees only page-table frames in a cloned hierarchy. Leaf mappings are shared.
unsafe fn release_cloned_table_tree(
    table_physical: u64,
    level: u8,
    hhdm_offset: u64,
) -> Result<usize, PageTableError> {
    if level == 0 || table_physical & 0xfff != 0 {
        return Err(PageTableError::MisalignedTable);
    }
    let entries = hhdm_pointer::<u64>(table_physical, hhdm_offset)? as *const u64;
    let mut released = 0usize;
    for index in 0..512usize {
        let entry = entries.add(index).read_volatile();
        if entry & ENTRY_PRESENT == 0 {
            continue;
        }
        let large_page = entry & ENTRY_LARGE != 0;
        if level == 4 && large_page {
            // This helper is also used to unwind a failed clone. A malformed
            // level-4 large bit has no child table owned by this clone.
            continue;
        }
        let is_leaf = level == 1 || (large_page && (level == 2 || level == 3));
        if !is_leaf {
            released += release_cloned_table_tree(entry & ADDRESS_MASK, level - 1, hhdm_offset)?;
        }
    }
    boot_frame_release(table_physical).map_err(|_| PageTableError::FrameLifecycle)?;
    Ok(released + 1)
}

unsafe fn clone_table(
    old_physical: u64,
    level: u8,
    hhdm_offset: u64,
    cloned_tables: &mut usize,
) -> Result<u64, PageTableError> {
    if level == 0 || old_physical & 0xfff != 0 {
        return Err(PageTableError::MisalignedTable);
    }
    if *cloned_tables >= MAX_CLONED_TABLES {
        return Err(PageTableError::TooManyTables);
    }
    *cloned_tables += 1;

    let new_physical = allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames)?;
    let old_entries = match hhdm_pointer::<u64>(old_physical, hhdm_offset) {
        Ok(pointer) => pointer as *const u64,
        Err(error) => {
            let _ = boot_frame_release(new_physical);
            return Err(error);
        }
    };
    let new_entries = match hhdm_pointer::<u64>(new_physical, hhdm_offset) {
        Ok(pointer) => pointer,
        Err(error) => {
            let _ = boot_frame_release(new_physical);
            return Err(error);
        }
    };
    core::ptr::write_bytes(new_entries, 0, 512);

    for index in 0..512usize {
        let entry = old_entries.add(index).read_volatile();
        if entry & ENTRY_PRESENT == 0 {
            continue;
        }

        let large_page = entry & ENTRY_LARGE != 0;
        if level == 4 && large_page {
            let _ = release_cloned_table_tree(new_physical, level, hhdm_offset);
            return Err(PageTableError::InvalidLargePage);
        }
        let is_leaf = level == 1 || (large_page && (level == 2 || level == 3));
        let cloned_entry = if is_leaf {
            entry
        } else {
            let child_physical = entry & ADDRESS_MASK;
            let cloned_child =
                match clone_table(child_physical, level - 1, hhdm_offset, cloned_tables) {
                    Ok(child) => child,
                    Err(error) => {
                        let _ = release_cloned_table_tree(new_physical, level, hhdm_offset);
                        return Err(error);
                    }
                };
            (entry & !ADDRESS_MASK) | cloned_child
        };
        new_entries.add(index).write_volatile(cloned_entry);
    }

    Ok(new_physical)
}

/// Deep-copies the bootloader's active four-level paging hierarchy.
/// Existing leaf mappings and effective permissions are preserved exactly.
pub unsafe fn clone_active_root(hhdm_offset: u64) -> Result<CloneReport, PageTableError> {
    let cr4: u64;
    let old_cr3: u64;
    core::arch::asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    core::arch::asm!("mov {}, cr3", out(reg) old_cr3, options(nomem, nostack, preserves_flags));
    if cr4 & (1 << 12) != 0 {
        return Err(PageTableError::InvalidLargePage);
    }
    let old_root = old_cr3 & ADDRESS_MASK;
    clone_root(old_root, hhdm_offset)
}

/// Deep-copies a specified four-level root without activating the new root.
/// Leaf physical mappings and permissions are copied; page-table frames are
/// newly allocated. This is a bring-up primitive, not a complete VM lifecycle.
pub unsafe fn clone_root(old_root: u64, hhdm_offset: u64) -> Result<CloneReport, PageTableError> {
    if old_root & 0xfff != 0 {
        return Err(PageTableError::MisalignedTable);
    }
    let mut table_count = 0;
    let new_root = clone_table(old_root, 4, hhdm_offset, &mut table_count)?;
    Ok(CloneReport {
        old_root,
        new_root,
        table_count,
    })
}

/// Destroy a root returned by `clone_root`. Caller must unmap managed user
/// leaves first and must not destroy the currently active CR3.
pub unsafe fn destroy_cloned_root(
    physical_root: u64,
    hhdm_offset: u64,
) -> Result<usize, PageTableError> {
    if physical_root == active_root() {
        return Err(PageTableError::PermissionConflict);
    }
    release_cloned_table_tree(physical_root, 4, hhdm_offset)
}

pub unsafe fn activate_root(physical_root: u64) {
    core::arch::asm!("mov cr3, {}", in(reg) physical_root, options(nostack, preserves_flags));
}

pub unsafe fn active_root() -> u64 {
    let cr3: u64;
    core::arch::asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
    cr3 & ADDRESS_MASK
}

pub unsafe fn lookup(
    root_physical: u64,
    virtual_address: u64,
    hhdm_offset: u64,
) -> Result<Mapping, PageTableError> {
    let _guard = PAGE_TABLE_MUTATION_LOCK.lock();
    lookup_locked(root_physical, virtual_address, hhdm_offset)
}

unsafe fn lookup_locked(
    root_physical: u64,
    virtual_address: u64,
    hhdm_offset: u64,
) -> Result<Mapping, PageTableError> {
    let mut table_physical = root_physical;
    let mut writable = true;
    let mut user = true;
    let mut executable = true;

    for level in (1u8..=4).rev() {
        if table_physical & 0xfff != 0 {
            return Err(PageTableError::MisalignedTable);
        }
        let shift = 12 + 9 * (level as u32 - 1);
        let index = ((virtual_address >> shift) & 0x1ff) as usize;
        let entries = hhdm_pointer::<u64>(table_physical, hhdm_offset)? as *const u64;
        let entry = entries.add(index).read_volatile();
        if entry & ENTRY_PRESENT == 0 {
            return Err(PageTableError::MissingEntry);
        }
        writable &= entry & ENTRY_WRITABLE != 0;
        user &= entry & ENTRY_USER != 0;
        executable &= entry & ENTRY_NO_EXECUTE == 0;

        let large_page = entry & ENTRY_LARGE != 0;
        if level == 4 && large_page {
            return Err(PageTableError::InvalidLargePage);
        }
        let is_leaf = level == 1 || (large_page && (level == 2 || level == 3));
        if is_leaf {
            let page_shift = if level == 3 {
                30
            } else if level == 2 {
                21
            } else {
                12
            };
            let page_mask = (1u64 << page_shift) - 1;
            let physical_address =
                (entry & ADDRESS_MASK & !page_mask) | (virtual_address & page_mask);
            return Ok(Mapping {
                physical_page: physical_address & !(0xfff),
                writable,
                user,
                executable,
                write_through: entry & (1 << 3) != 0,
                cache_disable: entry & (1 << 4) != 0,
            });
        }

        table_physical = entry & ADDRESS_MASK;
    }

    Err(PageTableError::MissingEntry)
}

pub unsafe fn preserved_mapping(
    old_root: u64,
    new_root: u64,
    virtual_address: u64,
    hhdm_offset: u64,
) -> bool {
    let _guard = PAGE_TABLE_MUTATION_LOCK.lock();
    match (
        lookup_locked(old_root, virtual_address, hhdm_offset),
        lookup_locked(new_root, virtual_address, hhdm_offset),
    ) {
        (Ok(old), Ok(new)) => old == new,
        _ => false,
    }
}

fn canonical_48(address: u64) -> bool {
    let upper = address >> 48;
    if address & (1 << 47) == 0 {
        upper == 0
    } else {
        upper == 0xffff
    }
}

/// Maps one 4-KiB page and gives the page table one reference to its leaf frame.
/// Newly allocated intermediate tables are reclaimed if construction fails.
pub unsafe fn map_page(
    root_physical: u64,
    virtual_address: u64,
    physical_address: u64,
    hhdm_offset: u64,
    flags: MapFlags,
) -> Result<(), PageTableError> {
    map_page_with_allocator(
        root_physical,
        virtual_address,
        physical_address,
        hhdm_offset,
        flags,
        &mut || allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames),
    )
}

/// Maps a device MMIO page as supervisor writable, NX, and uncached. Unlike
/// `map_page`, it does not retain or release the physical address as RAM.
/// The caller must validate that the physical address belongs to a device.
pub unsafe fn map_mmio_page(
    root_physical: u64,
    virtual_address: u64,
    physical_address: u64,
    hhdm_offset: u64,
) -> Result<(), PageTableError> {
    let _guard = PAGE_TABLE_MUTATION_LOCK.lock();
    map_page_with_allocator_locked(
        root_physical,
        virtual_address,
        physical_address,
        hhdm_offset,
        MapFlags {
            writable: true,
            user: false,
            executable: false,
        },
        &mut || allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames),
        false,
    )
}

unsafe fn map_page_with_allocator<F>(
    root_physical: u64,
    virtual_address: u64,
    physical_address: u64,
    hhdm_offset: u64,
    flags: MapFlags,
    allocate_table_frame: &mut F,
) -> Result<(), PageTableError>
where
    F: FnMut() -> Result<u64, PageTableError>,
{
    let _guard = PAGE_TABLE_MUTATION_LOCK.lock();
    map_page_with_allocator_locked(
        root_physical,
        virtual_address,
        physical_address,
        hhdm_offset,
        flags,
        allocate_table_frame,
        true,
    )
}

unsafe fn map_page_with_allocator_locked<F>(
    root_physical: u64,
    virtual_address: u64,
    physical_address: u64,
    hhdm_offset: u64,
    flags: MapFlags,
    allocate_table_frame: &mut F,
    managed_leaf_frame: bool,
) -> Result<(), PageTableError>
where
    F: FnMut() -> Result<u64, PageTableError>,
{
    if !canonical_48(virtual_address) {
        return Err(PageTableError::NonCanonicalAddress);
    }
    if virtual_address & 0xfff != 0 || physical_address & 0xfff != 0 {
        return Err(PageTableError::UnalignedAddress);
    }
    if physical_address & !ADDRESS_MASK != 0 {
        return Err(PageTableError::PhysicalAddressOutOfRange);
    }
    if flags.user && virtual_address & (1 << 47) != 0 {
        return Err(PageTableError::NonCanonicalAddress);
    }
    if flags.writable && flags.executable {
        return Err(PageTableError::WritableExecutable);
    }
    if managed_leaf_frame && !boot_frame_is_allocated(physical_address) {
        return Err(PageTableError::UnownedFrame);
    }
    if !flags.executable && !nx_enabled() {
        return Err(PageTableError::NonExecutableUnsupported);
    }

    let indices = [
        ((virtual_address >> 39) & 0x1ff) as usize,
        ((virtual_address >> 30) & 0x1ff) as usize,
        ((virtual_address >> 21) & 0x1ff) as usize,
        ((virtual_address >> 12) & 0x1ff) as usize,
    ];

    let mut table_physical = root_physical;
    let mut missing_level = 0u8;
    for level in (2u8..=4).rev() {
        let entries = hhdm_pointer::<u64>(table_physical, hhdm_offset)?;
        let slot = entries.add(indices[(4 - level) as usize]);
        let entry = slot.read_volatile();
        if entry & ENTRY_PRESENT == 0 {
            missing_level = level;
            break;
        }
        if entry & ENTRY_LARGE != 0 {
            return Err(PageTableError::LargePageConflict);
        }
        if flags.user && entry & ENTRY_USER == 0 {
            // Never broaden an existing supervisor subtree as a side effect
            // of a user mapping. User roots must reserve a user-enabled path.
            return Err(PageTableError::UserMappingUnsupported);
        }
        if flags.user && flags.writable && entry & ENTRY_WRITABLE == 0 {
            return Err(PageTableError::PermissionConflict);
        }
        table_physical = entry & ADDRESS_MASK;
    }

    if missing_level == 0 {
        let entries = hhdm_pointer::<u64>(table_physical, hhdm_offset)?;
        let leaf = entries.add(indices[3]).read_volatile();
        if leaf & ENTRY_PRESENT != 0 {
            return Err(PageTableError::AlreadyMapped);
        }
    }

    let mut new_tables = [0u64; 3];
    let required = if missing_level == 0 {
        0
    } else {
        (missing_level - 1) as usize
    };
    let mut allocated = 0usize;
    for physical in new_tables.iter_mut().take(required) {
        match allocate_table_frame() {
            Ok(frame) => *physical = frame,
            Err(error) => {
                release_new_tables(&new_tables, allocated)?;
                return Err(error);
            }
        }
        allocated += 1;
        match hhdm_pointer::<u64>(*physical, hhdm_offset) {
            Ok(table) => core::ptr::write_bytes(table, 0, 512),
            Err(error) => {
                release_new_tables(&new_tables, allocated)?;
                return Err(error);
            }
        }
    }

    if managed_leaf_frame && boot_frame_retain(physical_address).is_err() {
        release_new_tables(&new_tables, allocated)?;
        return Err(PageTableError::FrameLifecycle);
    }

    if missing_level != 0 {
        table_physical = root_physical;
        let mut allocation_index = 0usize;
        for level in (2u8..=missing_level).rev() {
            let entries = match hhdm_pointer::<u64>(table_physical, hhdm_offset) {
                Ok(entries) => entries,
                Err(error) => {
                    if managed_leaf_frame {
                        let _ = boot_frame_release(physical_address);
                    }
                    release_new_tables(&new_tables, allocated)?;
                    return Err(error);
                }
            };
            let slot = entries.add(indices[(4 - level) as usize]);
            let child_physical = new_tables[allocation_index];
            allocation_index += 1;
            let mut parent = child_physical | ENTRY_PRESENT | ENTRY_WRITABLE;
            if flags.user {
                parent |= ENTRY_USER;
            }
            slot.write_volatile(parent);
            table_physical = child_physical;
        }
    }

    let leaf_entries = match hhdm_pointer::<u64>(table_physical, hhdm_offset) {
        Ok(entries) => entries,
        Err(error) => {
            if missing_level != 0 {
                let mut parent_physical = root_physical;
                for level in (2u8..=missing_level).rev() {
                    let parent = hhdm_pointer::<u64>(parent_physical, hhdm_offset)?;
                    parent.add(indices[(4 - level) as usize]).write_volatile(0);
                    parent_physical = new_tables[(4 - level) as usize];
                }
            }
            if managed_leaf_frame {
                let _ = boot_frame_release(physical_address);
            }
            release_new_tables(&new_tables, allocated)?;
            return Err(error);
        }
    };
    let mut leaf = physical_address | ENTRY_PRESENT;
    if flags.writable {
        leaf |= ENTRY_WRITABLE;
    }
    if flags.user {
        leaf |= ENTRY_USER;
    }
    if !flags.executable {
        leaf |= ENTRY_NO_EXECUTE;
    }
    if !managed_leaf_frame {
        leaf |= (1 << 3) | (1 << 4); // PWT | PCD for device MMIO.
    }
    leaf_entries.add(indices[3]).write_volatile(leaf);
    core::arch::asm!("invlpg [{}]", in(reg) virtual_address, options(nostack, preserves_flags));
    match lookup_locked(root_physical, virtual_address, hhdm_offset) {
        Ok(mapping)
            if mapping.writable == flags.writable
                && mapping.user == flags.user
                && mapping.executable == flags.executable => {}
        _ => {
            leaf_entries.add(indices[3]).write_volatile(0);
            core::arch::asm!("invlpg [{}]", in(reg) virtual_address, options(nostack, preserves_flags));
            if missing_level != 0 {
                let mut parent_physical = root_physical;
                for level in (2u8..=missing_level).rev() {
                    let parent = hhdm_pointer::<u64>(parent_physical, hhdm_offset)?;
                    parent.add(indices[(4 - level) as usize]).write_volatile(0);
                    parent_physical = new_tables[(4 - level) as usize];
                }
            }
            if managed_leaf_frame {
                let _ = boot_frame_release(physical_address);
            }
            release_new_tables(&new_tables, allocated)?;
            return Err(PageTableError::PermissionConflict);
        }
    }
    Ok(())
}

unsafe fn release_new_tables(tables: &[u64; 3], count: usize) -> Result<(), PageTableError> {
    for physical in tables.iter().take(count).rev() {
        boot_frame_release(*physical).map_err(|_| PageTableError::FrameLifecycle)?;
    }
    Ok(())
}

/// Removes one managed 4-KiB leaf, invalidates the local TLB, releases the
/// mapping reference, and reclaims empty managed intermediate tables.
pub unsafe fn unmap_page(
    root_physical: u64,
    virtual_address: u64,
    hhdm_offset: u64,
) -> Result<u64, PageTableError> {
    let _guard = PAGE_TABLE_MUTATION_LOCK.lock();
    unmap_page_locked(root_physical, virtual_address, hhdm_offset)
}

unsafe fn unmap_page_locked(
    root_physical: u64,
    virtual_address: u64,
    hhdm_offset: u64,
) -> Result<u64, PageTableError> {
    if !canonical_48(virtual_address) {
        return Err(PageTableError::NonCanonicalAddress);
    }
    if virtual_address & 0xfff != 0 {
        return Err(PageTableError::UnalignedAddress);
    }
    let indices = [
        ((virtual_address >> 39) & 0x1ff) as usize,
        ((virtual_address >> 30) & 0x1ff) as usize,
        ((virtual_address >> 21) & 0x1ff) as usize,
        ((virtual_address >> 12) & 0x1ff) as usize,
    ];
    let mut table_physical = root_physical;
    let mut parents = [0u64; 3];
    let mut tables = [0u64; 3];
    for level in (2u8..=4).rev() {
        let entries = hhdm_pointer::<u64>(table_physical, hhdm_offset)? as *const u64;
        let index = (4 - level) as usize;
        parents[index] = table_physical;
        let entry = entries.add(indices[index]).read_volatile();
        if entry & ENTRY_PRESENT == 0 {
            return Err(PageTableError::NotMapped);
        }
        if entry & ENTRY_LARGE != 0 {
            return Err(PageTableError::LargePageConflict);
        }
        table_physical = entry & ADDRESS_MASK;
        tables[index] = table_physical;
    }
    let entries = hhdm_pointer::<u64>(table_physical, hhdm_offset)?;
    let slot = entries.add(indices[3]);
    let leaf = slot.read_volatile();
    if leaf & ENTRY_PRESENT == 0 {
        return Err(PageTableError::NotMapped);
    }
    let physical = leaf & ADDRESS_MASK;
    if !boot_frame_is_allocated(physical) || boot_frame_reference_count(physical).is_none() {
        return Err(PageTableError::FrameLifecycle);
    }
    slot.write_volatile(0);
    core::arch::asm!("invlpg [{}]", in(reg) virtual_address, options(nostack, preserves_flags));
    boot_frame_release(physical).map_err(|_| PageTableError::FrameLifecycle)?;

    for index in (0..3).rev() {
        let child = hhdm_pointer::<u64>(tables[index], hhdm_offset)? as *const u64;
        let empty =
            (0..512usize).all(|entry| child.add(entry).read_volatile() & ENTRY_PRESENT == 0);
        if !empty {
            break;
        }
        if !boot_frame_is_allocated(tables[index]) {
            return Err(PageTableError::FrameLifecycle);
        }
        let parent = hhdm_pointer::<u64>(parents[index], hhdm_offset)?;
        parent.add(indices[index]).write_volatile(0);
        boot_frame_release(tables[index]).map_err(|_| PageTableError::FrameLifecycle)?;
    }
    Ok(physical)
}

unsafe fn nx_enabled() -> bool {
    let low: u32;
    let high: u32;
    core::arch::asm!(
        "rdmsr",
        in("ecx") 0xc000_0080u32,
        out("eax") low,
        out("edx") high,
        options(nomem, nostack, preserves_flags)
    );
    let efer = ((high as u64) << 32) | low as u64;
    efer & (1 << 11) != 0
}

pub unsafe fn mutation_self_test(
    root_physical: u64,
    hhdm_offset: u64,
) -> Result<(u64, u64), PageTableError> {
    const TEST_VIRTUAL: u64 = 0x0000_4000_0000_0000;
    let initial = lookup(root_physical, TEST_VIRTUAL, hhdm_offset);
    if initial != Err(PageTableError::MissingEntry) {
        return Err(PageTableError::AlreadyMapped);
    }
    let flags = MapFlags {
        writable: true,
        user: false,
        executable: false,
    };
    if map_page(root_physical, TEST_VIRTUAL, 0x1001, hhdm_offset, flags)
        != Err(PageTableError::UnalignedAddress)
    {
        return Err(PageTableError::PermissionConflict);
    }
    if map_page(root_physical, TEST_VIRTUAL, 0x2000, hhdm_offset, flags)
        != Err(PageTableError::UnownedFrame)
    {
        return Err(PageTableError::UnownedFrame);
    }
    if map_page(root_physical, 1 << 48, 0x2000, hhdm_offset, flags)
        != Err(PageTableError::NonCanonicalAddress)
        || map_page(root_physical, TEST_VIRTUAL, 1 << 52, hhdm_offset, flags)
            != Err(PageTableError::PhysicalAddressOutOfRange)
        || map_page(
            root_physical,
            TEST_VIRTUAL,
            0x2000,
            hhdm_offset,
            MapFlags {
                user: true,
                ..flags
            },
        ) != Err(PageTableError::UnownedFrame)
        || map_page(
            root_physical,
            TEST_VIRTUAL,
            0x2000,
            hhdm_offset,
            MapFlags {
                executable: true,
                ..flags
            },
        ) != Err(PageTableError::WritableExecutable)
    {
        return Err(PageTableError::PermissionConflict);
    }

    let physical = allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames)?;
    for fail_after in 0..=2usize {
        let rollback_virtual = TEST_VIRTUAL + ((fail_after as u64 + 1) << 39);
        let mut allocated_frames = [0u64; 3];
        let mut allocated_count = 0usize;
        let outcome = map_page_with_allocator(
            root_physical,
            rollback_virtual,
            physical,
            hhdm_offset,
            flags,
            &mut || {
                if allocated_count == fail_after {
                    return Err(PageTableError::OutOfFrames);
                }
                let frame = allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames)?;
                allocated_frames[allocated_count] = frame;
                allocated_count += 1;
                Ok(frame)
            },
        );
        if outcome != Err(PageTableError::OutOfFrames)
            || allocated_count != fail_after
            || lookup(root_physical, rollback_virtual, hhdm_offset)
                != Err(PageTableError::MissingEntry)
            || allocated_frames[..allocated_count]
                .iter()
                .any(|frame| boot_frame_is_allocated(*frame))
        {
            let _ = boot_frame_release(physical);
            return Err(PageTableError::FrameLifecycle);
        }
        let mut reused_frames = [0u64; 3];
        for index in 0..allocated_count {
            let reused = allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames)?;
            if reused != allocated_frames[index] {
                let _ = boot_frame_release(physical);
                return Err(PageTableError::FrameLifecycle);
            }
            reused_frames[index] = reused;
        }
        for reused in reused_frames.iter().take(allocated_count).rev() {
            boot_frame_release(*reused).map_err(|_| PageTableError::FrameLifecycle)?;
        }
    }
    map_page(root_physical, TEST_VIRTUAL, physical, hhdm_offset, flags)?;
    if boot_frame_reference_count(physical) != Some(2) {
        let _ = unmap_page(root_physical, TEST_VIRTUAL, hhdm_offset);
        return Err(PageTableError::FrameLifecycle);
    }
    let mapping = lookup(root_physical, TEST_VIRTUAL, hhdm_offset)?;
    if mapping.physical_page != physical || !mapping.writable || mapping.user || mapping.executable
    {
        let _ = unmap_page(root_physical, TEST_VIRTUAL, hhdm_offset);
        return Err(PageTableError::PermissionConflict);
    }
    if map_page(root_physical, TEST_VIRTUAL, physical, hhdm_offset, flags)
        != Err(PageTableError::AlreadyMapped)
    {
        let _ = unmap_page(root_physical, TEST_VIRTUAL, hhdm_offset);
        return Err(PageTableError::AlreadyMapped);
    }

    let marker = 0x514f_5359_535f_564d_u64;
    let mapped_pointer = TEST_VIRTUAL as *mut u64;
    mapped_pointer.write_volatile(marker);
    let hhdm_alias = hhdm_pointer::<u64>(physical, hhdm_offset)?;
    if hhdm_alias.read_volatile() != marker {
        let _ = unmap_page(root_physical, TEST_VIRTUAL, hhdm_offset);
        return Err(PageTableError::PermissionConflict);
    }

    let unmapped_physical = unmap_page(root_physical, TEST_VIRTUAL, hhdm_offset)?;
    if unmapped_physical != physical
        || lookup(root_physical, TEST_VIRTUAL, hhdm_offset) != Err(PageTableError::MissingEntry)
        || unmap_page(root_physical, TEST_VIRTUAL, hhdm_offset) != Err(PageTableError::NotMapped)
        || boot_frame_reference_count(physical) != Some(1)
    {
        return Err(PageTableError::PermissionConflict);
    }
    boot_frame_release(physical).map_err(|_| PageTableError::FrameLifecycle)?;
    if boot_frame_is_allocated(physical)
        || allocate_boot_frame().map_err(|_| PageTableError::OutOfFrames)? != physical
    {
        return Err(PageTableError::FrameLifecycle);
    }
    Ok((TEST_VIRTUAL, physical))
}
