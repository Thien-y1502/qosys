//! ACPI HPET discovery and a bounded polling-clock smoke for x86-64.

const ACPI_SDT_HEADER_SIZE: usize = 36;
const ACPI_MAX_TABLE_BYTES: usize = 1 << 20;
const HPET_TABLE_SIZE: usize = 56;
const HPET_MMIO_VIRTUAL: u64 = 0xffff_ff00_0000_1000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HpetError {
    BadRsdp,
    BadRootTable,
    MissingHpetTable,
    BadHpetTable,
    UnsupportedAddressSpace,
    InvalidHpetAddress,
    MmioMapFailed,
    InvalidCapabilities,
    CounterDidNotAdvance,
    ConversionOverflow,
    CleanupFailed,
}

pub struct HpetClock {
    registers: *mut u64,
    frequency_period_fs: u32,
    initial_counter: u64,
    is_64_bit: bool,
    original_config: u64,
    enabled_by_us: bool,
}

// SAFETY: `HPET_MMIO_VIRTUAL` resides in kernel-only PML4 slot 510 cloned into
// all process roots, and all access is serialized through `ACTIVE_HPET`.
unsafe impl Send for HpetClock {}

static ACTIVE_HPET: crate::sync::IrqSpinLock<Option<HpetClock>> =
    crate::sync::IrqSpinLock::new(None);

pub fn install_active_hpet(clock: HpetClock) {
    *ACTIVE_HPET.lock() = Some(clock);
}

pub fn take_active_hpet() -> Option<HpetClock> {
    ACTIVE_HPET.lock().take()
}

pub fn read_clock_ticks_and_frequency() -> Option<(u64, u64)> {
    let guard = ACTIVE_HPET.lock();
    let clock = guard.as_ref()?;
    let counter_register = unsafe { clock.registers.add(0xf0 / 8) };
    let current = unsafe { read_counter(counter_register, clock.is_64_bit) };
    let ticks = counter_delta(current, clock.initial_counter, clock.is_64_bit);
    let frequency_hz = (1_000_000_000_000_000_u128 / clock.frequency_period_fs as u128) as u64;
    Some((ticks, frequency_hz))
}

pub fn now_ns() -> Option<u64> {
    let guard = ACTIVE_HPET.lock();
    let clock = guard.as_ref()?;
    clock.now_ns().ok()
}

impl HpetClock {
    /// Discover and map the ACPI-described HPET, enabling only its main
    /// counter if firmware left it stopped. Limine guarantees ACPI table
    /// mappings under the requested base revision; pointers are still
    /// structurally and checksum validated before use.
    pub unsafe fn discover(
        rsdp_virtual: u64,
        hhdm_offset: u64,
        root_physical: u64,
    ) -> Result<Self, HpetError> {
        let hpet_physical = locate_hpet_physical(rsdp_virtual, hhdm_offset)?;
        if hpet_physical == 0 || hpet_physical & 0x7 != 0 {
            return Err(HpetError::InvalidHpetAddress);
        }
        let physical_page = hpet_physical & !0xfff;
        let register_offset = hpet_physical & 0xfff;
        crate::page_table::map_mmio_page(
            root_physical,
            HPET_MMIO_VIRTUAL,
            physical_page,
            hhdm_offset,
        )
        .map_err(|_| HpetError::MmioMapFailed)?;
        if register_offset + 0xf8 > 0x1000 {
            let second_physical = physical_page
                .checked_add(0x1000)
                .ok_or(HpetError::InvalidHpetAddress)?;
            crate::page_table::map_mmio_page(
                root_physical,
                HPET_MMIO_VIRTUAL + 0x1000,
                second_physical,
                hhdm_offset,
            )
            .map_err(|_| HpetError::MmioMapFailed)?;
        }
        let mapping = crate::page_table::lookup(root_physical, HPET_MMIO_VIRTUAL, hhdm_offset)
            .map_err(|_| HpetError::MmioMapFailed)?;
        if mapping.physical_page != physical_page
            || !mapping.writable
            || mapping.user
            || mapping.executable
            || !mapping.write_through
            || !mapping.cache_disable
        {
            return Err(HpetError::MmioMapFailed);
        }

        let registers = (HPET_MMIO_VIRTUAL + register_offset) as *mut u64;
        let capabilities = registers.read_volatile();
        let frequency_period_fs = (capabilities >> 32) as u32;
        let is_64_bit = capabilities & (1 << 13) != 0;
        let revision = capabilities as u8;
        if revision == 0 || frequency_period_fs == 0 || frequency_period_fs > 100_000_000 {
            return Err(HpetError::InvalidCapabilities);
        }

        // HPET general configuration is at byte offset 0x10; main counter is
        // at 0xf0. Enable only the counter, preserving all other config bits.
        let config = registers.add(0x10 / 8).read_volatile();
        let enabled_by_us = config & 1 == 0;
        if enabled_by_us {
            registers.add(0x10 / 8).write_volatile(config | 1);
        }
        let enabled_config = registers.add(0x10 / 8).read_volatile();
        if enabled_config & 1 == 0 {
            if enabled_by_us {
                registers.add(0x10 / 8).write_volatile(config & !1);
            }
            return Err(HpetError::InvalidCapabilities);
        }
        let counter_register = registers.add(0xf0 / 8);
        let initial_counter = read_counter(counter_register, is_64_bit);

        Ok(Self {
            registers,
            frequency_period_fs,
            initial_counter,
            is_64_bit,
            original_config: config,
            enabled_by_us,
        })
    }

    pub fn now_ns(&self) -> Result<u64, HpetError> {
        let counter_register = unsafe { self.registers.add(0xf0 / 8) };
        let current = unsafe { read_counter(counter_register, self.is_64_bit) };
        let delta = counter_delta(current, self.initial_counter, self.is_64_bit);
        ticks_to_nanoseconds(delta, self.frequency_period_fs)
    }

    pub fn period_fs(&self) -> u32 {
        self.frequency_period_fs
    }

    pub fn counter_width_bits(&self) -> u32 {
        if self.is_64_bit {
            64
        } else {
            32
        }
    }

    /// Return the device to its prior main-counter enable state when this is a
    /// bring-up smoke; HPET comparators and interrupt routing are untouched.
    pub unsafe fn cleanup(self) -> Result<(), HpetError> {
        if self.enabled_by_us {
            self.registers
                .add(0x10 / 8)
                .write_volatile(self.original_config & !1);
        }
        let enabled_after_cleanup = self.registers.add(0x10 / 8).read_volatile() & 1;
        if enabled_after_cleanup != (self.original_config & 1) {
            return Err(HpetError::CleanupFailed);
        }
        Ok(())
    }
}

pub fn smoke(clock: &HpetClock) -> Result<(u64, u64), HpetError> {
    let first = clock.now_ns()?;
    for _ in 0..200_000 {
        core::hint::spin_loop();
    }
    let second = clock.now_ns()?;
    if second <= first {
        return Err(HpetError::CounterDidNotAdvance);
    }
    Ok((first, second))
}

/// Deterministic arithmetic and byte-validation checks executed by the boot
/// self-check path. These do not touch ACPI firmware memory or HPET hardware.
pub fn self_test() -> bool {
    if counter_delta(5, 0xffff_fffe, false) != 7
        || counter_delta(1, u64::MAX - 1, true) != 3
        || counter_delta(105, 100, true) != 5
        || ticks_to_nanoseconds(100, 10_000_000) != Ok(1_000)
        || ticks_to_nanoseconds(1, 0) != Err(HpetError::InvalidCapabilities)
        || ticks_to_nanoseconds(1, 100_000_001) != Err(HpetError::InvalidCapabilities)
        || ticks_to_nanoseconds(u64::MAX, 100_000_000) != Err(HpetError::ConversionOverflow)
        || !is_canonical(0x0000_7fff_ffff_ffff)
        || !is_canonical(0xffff_8000_0000_0000)
        || is_canonical(0x0000_8000_0000_0000)
    {
        return false;
    }

    let mut rsdp_prefix = [0_u8; 20];
    rsdp_prefix[..8].copy_from_slice(b"RSD PTR ");
    let prefix_sum = rsdp_prefix
        .iter()
        .fold(0_u8, |sum, byte| sum.wrapping_add(*byte));
    rsdp_prefix[8] = 0_u8.wrapping_sub(prefix_sum);
    unsafe {
        if !matches_bytes(rsdp_prefix.as_ptr(), b"RSD PTR ")
            || !checksum_valid(rsdp_prefix.as_ptr(), rsdp_prefix.len())
            || checksum_valid(rsdp_prefix.as_ptr(), 0)
            || checksum_valid(rsdp_prefix.as_ptr(), ACPI_MAX_TABLE_BYTES + 1)
        {
            return false;
        }
    }
    let mut invalid_signature = rsdp_prefix;
    invalid_signature[0] = b'X';
    if unsafe { matches_bytes(invalid_signature.as_ptr(), b"RSD PTR ") } {
        return false;
    }
    rsdp_prefix[8] ^= 1;
    if unsafe { checksum_valid(rsdp_prefix.as_ptr(), rsdp_prefix.len()) } {
        return false;
    }

    parser_self_test()
}

/// Exercise the real ACPI pointer parser against isolated synthetic RSDP,
/// RSDT/XSDT, and HPET byte layouts. The fixture uses a test HHDM offset so
/// 32-bit RSDT physical pointers still resolve to this kernel buffer.
fn parser_self_test() -> bool {
    const ROOT_OFFSET: usize = 64;
    const HPET_OFFSET: usize = 128;
    const ROOT_PHYSICAL: u64 = 0x10_0040;
    const HPET_PHYSICAL: u64 = 0x10_0080;
    const EXPECTED_HPET: u64 = 0xfed0_0000;

    let mut bytes = [0_u8; 256];
    let base = bytes.as_mut_ptr() as u64;
    let Some(hhdm_offset) = base.checked_sub(0x10_0000) else {
        return false;
    };

    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Ok(EXPECTED_HPET) {
        return false;
    }

    // Legacy revision-1 RSDP + RSDT path exercises the 32-bit root entry.
    build_fixture(&mut bytes, 0, ROOT_PHYSICAL, HPET_PHYSICAL);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Ok(EXPECTED_HPET) {
        return false;
    }

    // Reject the base signature/checksum before following any physical table.
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[0] = b'X';
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRsdp) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[8] ^= 1;
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRsdp) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    unsafe { write_u32(bytes.as_mut_ptr(), 20, 35) };
    set_checksum(&mut bytes, 0, 20, 8);
    set_checksum(&mut bytes, 0, 36, 32);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRsdp) {
        return false;
    }

    // Root signature, entry-width divisibility, checksum and address failures.
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[ROOT_OFFSET] = b'R';
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRootTable) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    unsafe { write_u32(bytes.as_mut_ptr(), ROOT_OFFSET + 4, 43) };
    set_checksum(&mut bytes, ROOT_OFFSET, 43, ROOT_OFFSET + 9);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRootTable) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[ROOT_OFFSET + 9] ^= 1;
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRootTable) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    unsafe { write_u64(bytes.as_mut_ptr(), 24, u64::MAX) };
    set_checksum(&mut bytes, 0, 36, 32);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadRootTable) {
        return false;
    }

    // A valid root with no HPET entry is distinct from a malformed HPET table.
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[HPET_OFFSET] = b'X';
    set_checksum(&mut bytes, HPET_OFFSET, HPET_TABLE_SIZE, HPET_OFFSET + 9);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::MissingHpetTable) {
        return false;
    }

    // HPET length/checksum and GAS address-space failures.
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    unsafe {
        write_u32(
            bytes.as_mut_ptr(),
            HPET_OFFSET + 4,
            (HPET_TABLE_SIZE - 1) as u32,
        )
    };
    set_checksum(
        &mut bytes,
        HPET_OFFSET,
        HPET_TABLE_SIZE - 1,
        HPET_OFFSET + 9,
    );
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadHpetTable) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[HPET_OFFSET + 9] ^= 1;
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::BadHpetTable) {
        return false;
    }
    build_fixture(&mut bytes, 2, ROOT_PHYSICAL, HPET_PHYSICAL);
    bytes[HPET_OFFSET + 40] = 1;
    set_checksum(&mut bytes, HPET_OFFSET, HPET_TABLE_SIZE, HPET_OFFSET + 9);
    if unsafe { locate_hpet_physical(base, hhdm_offset) } != Err(HpetError::UnsupportedAddressSpace)
    {
        return false;
    }

    true
}

fn build_fixture(bytes: &mut [u8; 256], revision: u8, root_physical: u64, hpet_physical: u64) {
    const ROOT_OFFSET: usize = 64;
    const HPET_OFFSET: usize = 128;
    bytes.fill(0);
    bytes[..8].copy_from_slice(b"RSD PTR ");
    bytes[15] = revision;
    unsafe {
        if revision >= 2 {
            write_u32(bytes.as_mut_ptr(), 20, 36);
            write_u64(bytes.as_mut_ptr(), 24, root_physical);
        } else {
            write_u32(bytes.as_mut_ptr(), 16, root_physical as u32);
        }
        bytes[ROOT_OFFSET..ROOT_OFFSET + 4].copy_from_slice(if revision >= 2 {
            b"XSDT"
        } else {
            b"RSDT"
        });
        let entry_width = if revision >= 2 { 8 } else { 4 };
        write_u32(
            bytes.as_mut_ptr(),
            ROOT_OFFSET + 4,
            (ACPI_SDT_HEADER_SIZE + entry_width) as u32,
        );
        if revision >= 2 {
            write_u64(
                bytes.as_mut_ptr(),
                ROOT_OFFSET + ACPI_SDT_HEADER_SIZE,
                hpet_physical,
            );
        } else {
            write_u32(
                bytes.as_mut_ptr(),
                ROOT_OFFSET + ACPI_SDT_HEADER_SIZE,
                hpet_physical as u32,
            );
        }
        bytes[HPET_OFFSET..HPET_OFFSET + 4].copy_from_slice(b"HPET");
        write_u32(bytes.as_mut_ptr(), HPET_OFFSET + 4, HPET_TABLE_SIZE as u32);
        write_u64(bytes.as_mut_ptr(), HPET_OFFSET + 44, 0xfed0_0000);
    }
    if revision >= 2 {
        set_checksum(bytes, 0, 20, 8);
        set_checksum(bytes, 0, 36, 32);
    } else {
        set_checksum(bytes, 0, 20, 8);
    }
    set_checksum(
        bytes,
        ROOT_OFFSET,
        ACPI_SDT_HEADER_SIZE + if revision >= 2 { 8 } else { 4 },
        ROOT_OFFSET + 9,
    );
    set_checksum(bytes, HPET_OFFSET, HPET_TABLE_SIZE, HPET_OFFSET + 9);
}

fn set_checksum(bytes: &mut [u8; 256], start: usize, length: usize, checksum_offset: usize) {
    bytes[checksum_offset] = 0;
    let sum = bytes[start..start + length]
        .iter()
        .fold(0_u8, |sum, byte| sum.wrapping_add(*byte));
    bytes[checksum_offset] = 0_u8.wrapping_sub(sum);
}

fn counter_delta(current: u64, initial: u64, is_64_bit: bool) -> u64 {
    if is_64_bit {
        current.wrapping_sub(initial)
    } else {
        ((current as u32).wrapping_sub(initial as u32)) as u64
    }
}

fn ticks_to_nanoseconds(ticks: u64, period_fs: u32) -> Result<u64, HpetError> {
    if period_fs == 0 || period_fs > 100_000_000 {
        return Err(HpetError::InvalidCapabilities);
    }
    let nanoseconds = (ticks as u128) * (period_fs as u128) / 1_000_000_u128;
    u64::try_from(nanoseconds).map_err(|_| HpetError::ConversionOverflow)
}

unsafe fn read_counter(register: *mut u64, is_64_bit: bool) -> u64 {
    let value = register.read_volatile();
    if is_64_bit {
        value
    } else {
        value as u32 as u64
    }
}

unsafe fn locate_hpet_physical(rsdp_virtual: u64, hhdm_offset: u64) -> Result<u64, HpetError> {
    if rsdp_virtual == 0 || !is_canonical(rsdp_virtual) {
        return Err(HpetError::BadRsdp);
    }
    let rsdp = rsdp_virtual as *const u8;
    if !matches_bytes(rsdp, b"RSD PTR ") || !checksum_valid(rsdp, 20) {
        return Err(HpetError::BadRsdp);
    }
    let revision = rsdp.add(15).read();
    let (root_physical, entry_width, expected_signature) = if revision >= 2 {
        let length = read_u32(rsdp, 20) as usize;
        if !(36..=4096).contains(&length) || !checksum_valid(rsdp, length) {
            return Err(HpetError::BadRsdp);
        }
        let xsdt = read_u64(rsdp, 24);
        if xsdt != 0 {
            (xsdt, 8_usize, b"XSDT")
        } else {
            (read_u32(rsdp, 16) as u64, 4_usize, b"RSDT")
        }
    } else {
        (read_u32(rsdp, 16) as u64, 4_usize, b"RSDT")
    };
    if root_physical == 0 {
        return Err(HpetError::BadRootTable);
    }
    let root_virtual = root_physical
        .checked_add(hhdm_offset)
        .filter(|address| is_canonical(*address))
        .ok_or(HpetError::BadRootTable)? as *const u8;
    if !matches_bytes(root_virtual, expected_signature) {
        return Err(HpetError::BadRootTable);
    }
    let root_length = read_u32(root_virtual, 4) as usize;
    if root_length < ACPI_SDT_HEADER_SIZE
        || root_length > ACPI_MAX_TABLE_BYTES
        || (root_length - ACPI_SDT_HEADER_SIZE) % entry_width != 0
        || !checksum_valid(root_virtual, root_length)
    {
        return Err(HpetError::BadRootTable);
    }

    let entry_count = (root_length - ACPI_SDT_HEADER_SIZE) / entry_width;
    for index in 0..entry_count {
        let entry = root_virtual.add(ACPI_SDT_HEADER_SIZE + index * entry_width);
        let table_physical = if entry_width == 8 {
            entry.cast::<u64>().read_unaligned()
        } else {
            entry.cast::<u32>().read_unaligned() as u64
        };
        if table_physical == 0 {
            continue;
        }
        let Some(table_virtual_address) = table_physical
            .checked_add(hhdm_offset)
            .filter(|address| is_canonical(*address))
        else {
            continue;
        };
        let table = table_virtual_address as *const u8;
        if !matches_bytes(table, b"HPET") {
            continue;
        }
        let table_length = read_u32(table, 4) as usize;
        if table_length < HPET_TABLE_SIZE
            || table_length > ACPI_MAX_TABLE_BYTES
            || !checksum_valid(table, table_length)
        {
            return Err(HpetError::BadHpetTable);
        }
        // HPET GAS begins at table byte 40; ACPI address-space ID 0 is system
        // memory. The GAS 64-bit address field begins at table byte 44.
        if table.add(40).read() != 0 {
            return Err(HpetError::UnsupportedAddressSpace);
        }
        return Ok(read_u64(table, 44));
    }
    Err(HpetError::MissingHpetTable)
}

unsafe fn checksum_valid(pointer: *const u8, length: usize) -> bool {
    if length == 0 || length > ACPI_MAX_TABLE_BYTES {
        return false;
    }
    let mut sum = 0_u8;
    for index in 0..length {
        sum = sum.wrapping_add(pointer.add(index).read());
    }
    sum == 0
}

unsafe fn matches_bytes(pointer: *const u8, expected: &[u8]) -> bool {
    for (index, byte) in expected.iter().enumerate() {
        if pointer.add(index).read() != *byte {
            return false;
        }
    }
    true
}

unsafe fn read_u32(pointer: *const u8, offset: usize) -> u32 {
    pointer.add(offset).cast::<u32>().read_unaligned()
}

unsafe fn read_u64(pointer: *const u8, offset: usize) -> u64 {
    pointer.add(offset).cast::<u64>().read_unaligned()
}

unsafe fn write_u32(pointer: *mut u8, offset: usize, value: u32) {
    pointer.add(offset).cast::<u32>().write_unaligned(value)
}

unsafe fn write_u64(pointer: *mut u8, offset: usize, value: u64) {
    pointer.add(offset).cast::<u64>().write_unaligned(value)
}

fn is_canonical(address: u64) -> bool {
    let upper = address >> 48;
    let sign = (address >> 47) & 1;
    if sign == 0 {
        upper == 0
    } else {
        upper == 0xffff
    }
}
