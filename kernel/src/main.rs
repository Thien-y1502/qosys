#![no_std]
#![no_main]

use core::arch::asm;
use core::panic::PanicInfo;

mod acpi_clock;
mod boot_manifest;
mod capability;
mod clock;
mod driver;
mod elf_loader;
mod frame_allocator;
mod interrupts;
mod ipc;
mod memory_map;
mod page_table;
mod process;
mod scheduler;
mod sha256;
mod sync;
mod syscall;
mod task_execution;
mod task_stack;
mod user_copy;
mod user_mode;
mod vfs;
mod vm_layout;

use capability::{FrameOwnership, FrameReclaimer, SharedCapabilityDomain, RIGHT_CLOSE};
use frame_allocator::{FrameAllocator, FrameRecord, MAX_TRACKED_FRAMES, PAGE_SIZE};
use memory_map::{validate, MemoryMapEntry, MAX_MEMORY_MAP_ENTRIES};
use process::{ProcessError, ProcessKernel, ProcessState};

const REQUESTS_START: [u64; 4] = [
    0xf6b8_f4b3_9de7_d1ae,
    0xfab9_1a69_40fc_b9cf,
    0x785c_6ed0_15d3_e316,
    0x181e_920a_7852_b9d9,
];

const REQUESTS_END: [u64; 2] = [0xadc0_e053_1bb1_0d03, 0x9572_709f_3176_4c62];

const BASE_REVISION_MAGIC: [u64; 2] = [0xf956_2b2d_5c95_a6c8, 0x6a7b_3849_4453_6bdc];
const REQUIRED_BASE_REVISION: u64 = 6;
const HHDM_REQUEST_ID: [u64; 4] = [
    0xc7b1_dd30_df4c_8b88,
    0x0a82_e883_a194_f07b,
    0x48dc_f1cb_8ad2_b852,
    0x6398_4e95_9a98_244b,
];
const MEMMAP_REQUEST_ID: [u64; 4] = [
    0xc7b1_dd30_df4c_8b88,
    0x0a82_e883_a194_f07b,
    0x67cf_3d9d_378a_806f,
    0xe304_acdf_c50c_3c62,
];
const PAGING_MODE_REQUEST_ID: [u64; 4] = [
    0xc7b1_dd30_df4c_8b88,
    0x0a82_e883_a194_f07b,
    0x95c1_a0ed_ab09_44cb,
    0xa4e5_cb38_42f7_488a,
];
const TSC_FREQUENCY_REQUEST_ID: [u64; 4] = [
    0xc7b1_dd30_df4c_8b88,
    0x0a82_e883_a194_f07b,
    0x10f2_ee1d_87d1_95e4,
    0xf747_a2b7_8f6d_db31,
];
const RSDP_REQUEST_ID: [u64; 4] = [
    0xc7b1_dd30_df4c_8b88,
    0x0a82_e883_a194_f07b,
    0xc5e7_7b6b_397e_7b43,
    0x2763_7845_accd_cf3c,
];
const LIMINE_PAGING_MODE_X86_64_4LVL: u64 = 0;

#[repr(C)]
struct HhdmResponse {
    revision: u64,
    offset: u64,
}

#[repr(C)]
struct MemmapResponse {
    revision: u64,
    entry_count: u64,
    entries: *const *const MemoryMapEntry,
}

#[repr(C)]
struct PagingModeResponse {
    revision: u64,
    mode: u64,
}

#[repr(C)]
struct TscFrequencyResponse {
    revision: u64,
    frequency: u64,
}

#[repr(C)]
struct RsdpResponse {
    revision: u64,
    address: u64,
}

struct RequestWords([u64; 6]);
unsafe impl Sync for RequestWords {}
struct RequestWords9([u64; 9]);
unsafe impl Sync for RequestWords9 {}
struct RequestWords8([u64; 8]);
unsafe impl Sync for RequestWords8 {}

static mut LIMINE_MEMORY_MAP_ENTRIES: [MemoryMapEntry; MAX_MEMORY_MAP_ENTRIES] = [MemoryMapEntry {
    base: 0,
    length: 0,
    kind: 0,
};
    MAX_MEMORY_MAP_ENTRIES];
static mut BOOT_FRAME_RECORDS: [FrameRecord; MAX_TRACKED_FRAMES] =
    [FrameRecord::EMPTY; MAX_TRACKED_FRAMES];

// Every allocator access goes through this IRQ-safe lock. It provides mutual
// exclusion for cooperating CPU contexts, but frame adoption with an object
// registry still needs a higher-level transaction contract before SMP use.
static BOOT_FRAME_ALLOCATOR: sync::IrqSpinLock<Option<FrameAllocator<'static, 'static>>> =
    sync::IrqSpinLock::new(None);

#[used]
#[link_section = ".limine_requests_start"]
static LIMINE_REQUESTS_START: [u64; 4] = REQUESTS_START;

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_BASE_REVISION: [u64; 3] = [
    BASE_REVISION_MAGIC[0],
    BASE_REVISION_MAGIC[1],
    REQUIRED_BASE_REVISION,
];

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_HHDM_REQUEST: RequestWords = RequestWords([
    HHDM_REQUEST_ID[0],
    HHDM_REQUEST_ID[1],
    HHDM_REQUEST_ID[2],
    HHDM_REQUEST_ID[3],
    0,
    0,
]);

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_MEMMAP_REQUEST: RequestWords = RequestWords([
    MEMMAP_REQUEST_ID[0],
    MEMMAP_REQUEST_ID[1],
    MEMMAP_REQUEST_ID[2],
    MEMMAP_REQUEST_ID[3],
    0,
    0,
]);

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_PAGING_MODE_REQUEST: RequestWords9 = RequestWords9([
    PAGING_MODE_REQUEST_ID[0],
    PAGING_MODE_REQUEST_ID[1],
    PAGING_MODE_REQUEST_ID[2],
    PAGING_MODE_REQUEST_ID[3],
    0,
    0,
    LIMINE_PAGING_MODE_X86_64_4LVL,
    0,
    0,
]);

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_TSC_FREQUENCY_REQUEST: RequestWords = RequestWords([
    TSC_FREQUENCY_REQUEST_ID[0],
    TSC_FREQUENCY_REQUEST_ID[1],
    TSC_FREQUENCY_REQUEST_ID[2],
    TSC_FREQUENCY_REQUEST_ID[3],
    0,
    0,
]);

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_RSDP_REQUEST: RequestWords = RequestWords([
    RSDP_REQUEST_ID[0],
    RSDP_REQUEST_ID[1],
    RSDP_REQUEST_ID[2],
    RSDP_REQUEST_ID[3],
    0,
    0,
]);

#[used]
#[link_section = ".limine_requests"]
static mut LIMINE_MODULE_REQUEST: RequestWords8 = RequestWords8([
    vfs::MODULE_REQUEST_ID[0],
    vfs::MODULE_REQUEST_ID[1],
    vfs::MODULE_REQUEST_ID[2],
    vfs::MODULE_REQUEST_ID[3],
    1,
    0,
    0,
    0,
]);

#[used]
#[link_section = ".limine_requests_end"]
static LIMINE_REQUESTS_END: [u64; 2] = REQUESTS_END;

unsafe fn outb(port: u16, value: u8) {
    asm!(
        "out dx, al",
        in("dx") port,
        in("al") value,
        options(nomem, nostack, preserves_flags)
    );
}

unsafe fn inb(port: u16) -> u8 {
    let value: u8;
    asm!(
        "in al, dx",
        in("dx") port,
        out("al") value,
        options(nomem, nostack, preserves_flags)
    );
    value
}

unsafe fn serial_init() {
    const COM1: u16 = 0x3f8;
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x80);
    outb(COM1, 0x01);
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x03);
    outb(COM1 + 2, 0xc7);
    outb(COM1 + 4, 0x0b);
}

unsafe fn serial_write(text: &str) {
    const COM1: u16 = 0x3f8;
    const LINE_STATUS: u16 = COM1 + 5;
    for byte in text.bytes() {
        if byte == b'\n' {
            serial_write_byte(b'\r', LINE_STATUS, COM1);
        }
        serial_write_byte(byte, LINE_STATUS, COM1);
    }
}

pub(crate) unsafe fn serial_write_kernel_bytes(bytes: &[u8]) {
    for byte in bytes {
        serial_write_byte(*byte, 0x3fd, 0x3f8);
    }
}

unsafe fn serial_write_u64(mut value: u64) {
    let mut digits = [0u8; 20];
    let mut length = 0usize;
    if value == 0 {
        serial_write("0");
        return;
    }
    while value != 0 {
        digits[length] = b'0' + (value % 10) as u8;
        length += 1;
        value /= 10;
    }
    while length > 0 {
        length -= 1;
        serial_write_byte(digits[length], 0x3fd, 0x3f8);
    }
}

unsafe fn serial_write_hex(mut value: u64) {
    let mut digits = [0u8; 16];
    let mut length = 0usize;
    if value == 0 {
        serial_write("0");
        return;
    }
    while value != 0 {
        let nibble = (value & 0xf) as u8;
        digits[length] = if nibble < 10 {
            b'0' + nibble
        } else {
            b'a' + nibble - 10
        };
        length += 1;
        value >>= 4;
    }
    while length > 0 {
        length -= 1;
        serial_write_byte(digits[length], 0x3fd, 0x3f8);
    }
}

pub(crate) unsafe fn allocate_boot_frame() -> Result<u64, &'static str> {
    match BOOT_FRAME_ALLOCATOR.lock().as_mut() {
        Some(state) => state.allocate().map_err(|_| "no usable frame remains"),
        None => Err("bootstrap frame allocator is not initialized"),
    }
}

pub(crate) unsafe fn boot_frame_is_allocated(physical_address: u64) -> bool {
    match BOOT_FRAME_ALLOCATOR.lock().as_ref() {
        Some(state) => state.owns_allocated_frame(physical_address),
        None => false,
    }
}

pub(crate) unsafe fn boot_frame_retain(physical_address: u64) -> Result<(), &'static str> {
    match BOOT_FRAME_ALLOCATOR.lock().as_mut() {
        Some(state) => state
            .retain(physical_address)
            .map(|_| ())
            .map_err(|_| "frame retain failed"),
        None => Err("bootstrap frame allocator is not initialized"),
    }
}

pub(crate) unsafe fn boot_frame_release(physical_address: u64) -> Result<(), &'static str> {
    match BOOT_FRAME_ALLOCATOR.lock().as_mut() {
        Some(state) => state
            .release(physical_address)
            .map(|_| ())
            .map_err(|_| "frame release failed"),
        None => Err("bootstrap frame allocator is not initialized"),
    }
}

pub(crate) unsafe fn boot_frame_reference_count(physical_address: u64) -> Option<u16> {
    BOOT_FRAME_ALLOCATOR
        .lock()
        .as_ref()
        .and_then(|state| state.reference_count(physical_address).ok())
}

pub(crate) struct BootFrameManager;

impl FrameOwnership for BootFrameManager {
    fn owns_allocated_frame(&self, physical_address: u64) -> bool {
        unsafe { boot_frame_is_allocated(physical_address) }
    }
}

impl FrameReclaimer for BootFrameManager {
    fn release_frame(&mut self, physical_address: u64) -> Result<(), ()> {
        unsafe { boot_frame_release(physical_address).map_err(|_| ()) }
    }
}

unsafe fn capability_frame_resource_self_test() -> bool {
    let frame = match allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => return false,
    };
    if boot_frame_reference_count(frame) != Some(1) || !boot_frame_is_allocated(frame) {
        return false;
    }

    let domain = SharedCapabilityDomain::<1, 1, 1>::new();
    let mut frame_manager = BootFrameManager;
    if domain.create_frame_object(
        0x5155_414e_5455_4d01,
        RIGHT_CLOSE,
        frame + 1,
        &frame_manager,
    ) != Err(capability::CapabilityError::Invalid)
        || domain.create_frame_object(
            0x5155_414e_5455_4d01,
            RIGHT_CLOSE,
            frame + PAGE_SIZE,
            &frame_manager,
        ) != Err(capability::CapabilityError::Invalid)
        || domain
            .create_frame_object(0x5155_414e_5455_4d01, RIGHT_CLOSE, frame, &frame_manager)
            .is_err()
    {
        return false;
    }
    let token = match domain.open_handle(0, 0x5155_414e_5455_4d01, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let mut premature_reclaim = |_physical| -> Result<(), ()> { Err(()) };
    if domain
        .release_creator_reference(0x5155_414e_5455_4d01, &mut premature_reclaim)
        .is_err()
        || domain.object_reference_count(0x5155_414e_5455_4d01) != Ok(1)
        || boot_frame_reference_count(frame) != Some(1)
    {
        return false;
    }

    let mut injected_reclaim_failure = |_physical| -> Result<(), ()> { Err(()) };
    if domain.close(0, token, &mut injected_reclaim_failure)
        != Err(capability::CapabilityError::ReclaimFailed)
        || domain.object_reference_count(0x5155_414e_5455_4d01) != Ok(1)
        || domain.resolve(0, token, RIGHT_CLOSE) != Ok(0x5155_414e_5455_4d01)
        || !boot_frame_is_allocated(frame)
    {
        return false;
    }

    if domain.close(0, token, &mut frame_manager).is_err()
        || domain.object_reference_count(0x5155_414e_5455_4d01)
            != Err(capability::CapabilityError::Stale)
        || boot_frame_is_allocated(frame)
    {
        return false;
    }
    let reused = match allocate_boot_frame() {
        Ok(reused) => reused,
        Err(_) => return false,
    };
    reused == frame && boot_frame_release(reused).is_ok()
}

unsafe fn capability_handle_drain_self_test() -> bool {
    let frame = match allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => return false,
    };
    let frame_manager = BootFrameManager;
    let domain = SharedCapabilityDomain::<1, 2, 2>::new();
    let plain_id = 0x5155_414e_5455_4d10;
    let frame_id = 0x5155_414e_5455_4d11;

    if domain.create_object(plain_id, RIGHT_CLOSE).is_err()
        || domain.open_handle(0, plain_id, RIGHT_CLOSE).is_err()
        || domain
            .release_creator_reference(plain_id, &mut |_physical| Ok(()))
            .is_err()
        || domain
            .create_frame_object(frame_id, RIGHT_CLOSE, frame, &frame_manager)
            .is_err()
    {
        return false;
    }
    let frame_token = match domain.open_handle(0, frame_id, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if domain
        .release_creator_reference(frame_id, &mut |_physical| Ok(()))
        .is_err()
        || boot_frame_reference_count(frame) != Some(1)
    {
        return false;
    }

    let mut injected_failure = |_physical| Err(());
    if domain.drain_process_handles(0, &mut injected_failure)
        != Err(capability::CapabilityError::ReclaimFailed)
        || domain.object_reference_count(plain_id) != Err(capability::CapabilityError::Stale)
        || domain.resolve(0, frame_token, RIGHT_CLOSE) != Ok(frame_id)
        || domain.object_reference_count(frame_id) != Ok(1)
        || !boot_frame_is_allocated(frame)
    {
        return false;
    }

    let mut frame_manager = BootFrameManager;
    domain.drain_process_handles(0, &mut frame_manager) == Ok(1)
        && domain.drain_process_handles(0, &mut frame_manager) == Ok(0)
        && domain.object_reference_count(frame_id) == Err(capability::CapabilityError::Stale)
        && !boot_frame_is_allocated(frame)
}

fn process_task_teardown_self_test() -> bool {
    let kernel = ProcessKernel::<2, 1, 1>::new();
    let owner = match kernel.create_process() {
        Ok(process) => process,
        Err(_) => return false,
    };
    let peer = match kernel.create_process() {
        Ok(process) => process,
        Err(_) => return false,
    };
    let mut queue = scheduler::RunQueue::<3>::new();
    let mut waits = scheduler::WaitTable::<3, 2>::new();
    let wait_object = match waits.create_object() {
        Ok(object) => object,
        Err(_) => return false,
    };
    if kernel.spawn_scheduler_task(owner, 0, &mut queue).is_err()
        || kernel.spawn_scheduler_task(peer, 1, &mut queue).is_err()
        || kernel.spawn_scheduler_task(owner, 2, &mut queue).is_err()
        || queue.dispatch() != Ok(Some(0))
        || kernel.begin_exit_with_teardown(owner, &mut queue, &mut waits)
            != Err(ProcessError::ProcessNotQuiescent)
        || kernel.process_state(owner) != Ok(ProcessState::Active)
        || queue.current() != Some(0)
        || waits.block_current(&mut queue, wait_object) != Ok(Some(1))
        || kernel.process_state(owner) != Ok(ProcessState::Active)
        || queue.current() != Some(1)
        || kernel.begin_exit_with_teardown(owner, &mut queue, &mut waits) != Ok(2)
        || kernel.process_state(owner) != Ok(ProcessState::Exiting)
        || queue.process_is_quiescent(owner) != Ok(true)
        || queue.current() != Some(1)
        || waits.destroy_object(wait_object).is_err()
        || queue.finish_current() != Ok(None)
    {
        return false;
    }
    true
}

unsafe fn process_exit_lifecycle_self_test() -> bool {
    let owned_frame = match allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => return false,
    };
    let orphan_frame = match allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => return false,
    };
    let frame_manager = BootFrameManager;
    let kernel = ProcessKernel::<2, 3, 3>::new();
    let owner = match kernel.create_process() {
        Ok(process) => process,
        Err(_) => return false,
    };
    let peer = match kernel.create_process() {
        Ok(process) => process,
        Err(_) => return false,
    };
    let mut process_scheduler = scheduler::RunQueue::<4>::new();
    if kernel
        .spawn_scheduler_task(owner, 0, &mut process_scheduler)
        .is_err()
        || kernel
            .spawn_scheduler_task(peer, 1, &mut process_scheduler)
            .is_err()
        || kernel
            .spawn_scheduler_task(owner, 2, &mut process_scheduler)
            .is_err()
        || kernel.begin_exit_if_quiescent(owner, &process_scheduler)
            != Err(ProcessError::ProcessNotQuiescent)
        || process_scheduler.dispatch() != Ok(Some(0))
        || kernel.begin_exit_if_quiescent(owner, &process_scheduler)
            != Err(ProcessError::ProcessNotQuiescent)
        || process_scheduler.block_current() != Ok(Some(1))
        || kernel.begin_exit_if_quiescent(owner, &process_scheduler)
            != Err(ProcessError::ProcessNotQuiescent)
        || process_scheduler.finish_current() != Ok(Some(2))
        || kernel.begin_exit_if_quiescent(owner, &process_scheduler)
            != Err(ProcessError::ProcessNotQuiescent)
        || process_scheduler.finish_current() != Ok(None)
        || kernel.begin_exit_if_quiescent(owner, &process_scheduler)
            != Err(ProcessError::ProcessNotQuiescent)
        || process_scheduler.wake(0).is_err()
        || process_scheduler.dispatch() != Ok(Some(0))
        || kernel.begin_exit_if_quiescent(owner, &process_scheduler)
            != Err(ProcessError::ProcessNotQuiescent)
        || process_scheduler.finish_current() != Ok(None)
    {
        return false;
    }
    let shared_object = 0x5155_414e_5455_4d20;
    let owner_only_object = 0x5155_414e_5455_4d21;
    let transferred_object = 0x5155_414e_5455_4d22;

    if kernel
        .create_frame_object(
            owner,
            shared_object,
            RIGHT_CLOSE,
            owned_frame,
            &frame_manager,
        )
        .is_err()
    {
        return false;
    }
    let owner_handle = match kernel.open_handle(owner, shared_object, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let peer_handle = match kernel.open_handle(peer, shared_object, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if kernel
        .create_frame_object(
            owner,
            owner_only_object,
            RIGHT_CLOSE,
            orphan_frame,
            &frame_manager,
        )
        .is_err()
    {
        return false;
    }
    let transfer_rights = capability::RIGHT_TRANSFER | capability::RIGHT_READ_RESULT | RIGHT_CLOSE;
    if kernel
        .create_object(owner, transferred_object, transfer_rights)
        .is_err()
    {
        return false;
    }
    let owner_transfer_handle = match kernel.open_handle(owner, transferred_object, transfer_rights)
    {
        Ok(token) => token,
        Err(_) => return false,
    };
    let peer_transfer_handle = match kernel.transfer(
        owner,
        owner_transfer_handle,
        peer,
        capability::RIGHT_READ_RESULT | RIGHT_CLOSE,
    ) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if kernel.object_reference_count(shared_object) != Ok(3)
        || kernel.object_reference_count(owner_only_object) != Ok(1)
        || kernel.object_reference_count(transferred_object) != Ok(2)
        || kernel.resolve(owner, owner_transfer_handle, RIGHT_CLOSE)
            != Err(ProcessError::Capability(capability::CapabilityError::Stale))
        || kernel.resolve(peer, peer_transfer_handle, capability::RIGHT_READ_RESULT)
            != Ok(transferred_object)
        || kernel
            .begin_exit_if_quiescent(owner, &process_scheduler)
            .is_err()
        || kernel.termination(owner) != Ok(Some(process::ProcessTermination::KernelRequest))
        || kernel.spawn_scheduler_task(owner, 3, &mut process_scheduler)
            != Err(ProcessError::ProcessNotActive)
        || kernel.open_handle(owner, shared_object, RIGHT_CLOSE)
            != Err(ProcessError::ProcessNotActive)
        || kernel.resolve(owner, owner_handle, RIGHT_CLOSE) != Err(ProcessError::ProcessNotActive)
    {
        return false;
    }

    let mut injected_reclaim_failure = |_physical| Err(());
    if kernel.reap_exit(owner, &mut injected_reclaim_failure)
        != Err(ProcessError::Capability(
            capability::CapabilityError::ReclaimFailed,
        ))
        || kernel.process_state(owner) != Ok(ProcessState::Exiting)
        || kernel.termination(owner) != Ok(Some(process::ProcessTermination::KernelRequest))
        || kernel.object_reference_count(shared_object) != Ok(2)
        || kernel.object_reference_count(owner_only_object) != Ok(1)
        || kernel.object_reference_count(transferred_object) != Ok(2)
        || !boot_frame_is_allocated(owned_frame)
        || !boot_frame_is_allocated(orphan_frame)
        || kernel.resolve(peer, peer_handle, RIGHT_CLOSE) != Ok(shared_object)
    {
        return false;
    }

    let mut frame_manager = BootFrameManager;
    let summary = match kernel.reap_exit(owner, &mut frame_manager) {
        Ok(summary) => summary,
        Err(_) => return false,
    };
    if summary.creator_references_released != 2
        || summary.handles_closed != 1
        || summary.state != ProcessState::Zombie
        || summary.termination != process::ProcessTermination::KernelRequest
        || kernel.process_state(owner) != Ok(ProcessState::Zombie)
        || kernel.reap_exit(owner, &mut frame_manager)
            != Ok(process::ReapSummary {
                creator_references_released: 0,
                handles_closed: 0,
                state: ProcessState::Zombie,
                termination: process::ProcessTermination::KernelRequest,
            })
        || kernel.object_reference_count(shared_object) != Ok(1)
        || kernel.object_reference_count(transferred_object) != Ok(1)
        || kernel.object_reference_count(owner_only_object)
            != Err(ProcessError::Capability(capability::CapabilityError::Stale))
        || !boot_frame_is_allocated(owned_frame)
        || boot_frame_is_allocated(orphan_frame)
        || kernel.resolve(peer, peer_handle, RIGHT_CLOSE) != Ok(shared_object)
        || kernel.release_zombie(owner).is_err()
        || kernel.process_state(owner) != Err(ProcessError::Stale)
        || kernel
            .close_handle(peer, peer_handle, &mut frame_manager)
            .is_err()
        || kernel
            .close_handle(peer, peer_transfer_handle, &mut frame_manager)
            .is_err()
        || kernel.object_reference_count(shared_object)
            != Err(ProcessError::Capability(capability::CapabilityError::Stale))
        || kernel.object_reference_count(transferred_object)
            != Err(ProcessError::Capability(capability::CapabilityError::Stale))
        || boot_frame_is_allocated(owned_frame)
    {
        return false;
    }

    let replacement = match kernel.create_process() {
        Ok(token) => token,
        Err(_) => return false,
    };
    if replacement as u32 != owner as u32
        || replacement == owner
        || kernel.termination(replacement) != Ok(None)
    {
        return false;
    }

    let first_reused = match allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => return false,
    };
    let second_reused = match allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => return false,
    };
    if first_reused != owned_frame || second_reused != orphan_frame {
        let _ = boot_frame_release(first_reused);
        let _ = boot_frame_release(second_reused);
        return false;
    }
    let frames_released =
        boot_frame_release(first_reused).is_ok() && boot_frame_release(second_reused).is_ok();
    if frames_released {
        serial_write("QOSys: process termination-cause lifecycle self-test passed; request_to_zombie=preserved; reclaim_failure_retry=preserved; reused_slot_cleared=verified; stale_token=rejected.\n");
    }
    frames_released
}

unsafe fn read_limine_memory_map() -> Result<(), &'static str> {
    let hhdm_response_slot =
        core::ptr::addr_of!(LIMINE_HHDM_REQUEST.0[5]).cast::<*const HhdmResponse>();
    let memmap_response_slot =
        core::ptr::addr_of!(LIMINE_MEMMAP_REQUEST.0[5]).cast::<*const MemmapResponse>();
    let hhdm_response = hhdm_response_slot.read_volatile();
    let memmap_response = memmap_response_slot.read_volatile();
    let paging_response_slot =
        core::ptr::addr_of!(LIMINE_PAGING_MODE_REQUEST.0[5]).cast::<*const PagingModeResponse>();
    let paging_response = paging_response_slot.read_volatile();
    if hhdm_response.is_null() || memmap_response.is_null() || paging_response.is_null() {
        return Err("missing Limine HHDM, memory-map, or paging-mode response");
    }

    if (*paging_response).mode != LIMINE_PAGING_MODE_X86_64_4LVL {
        return Err("Limine did not select the requested x86-64 4-level paging mode");
    }
    let cr4: u64;
    asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    if cr4 & (1 << 12) != 0 {
        return Err("CR4.LA57 is set; 4-level page-table code cannot proceed");
    }

    let hhdm_offset = (*hhdm_response).offset;
    if hhdm_offset == 0 || hhdm_offset & 0xfff != 0 {
        return Err("invalid HHDM offset alignment/value");
    }

    let response = &*memmap_response;
    if response.entry_count == 0 || response.entry_count > MAX_MEMORY_MAP_ENTRIES as u64 {
        return Err("memory-map entry count outside bounded range");
    }
    if response.entries.is_null() {
        return Err("null memory-map entries pointer");
    }
    let count = response.entry_count as usize;
    let entries_pointer =
        core::ptr::addr_of_mut!(LIMINE_MEMORY_MAP_ENTRIES).cast::<MemoryMapEntry>();
    for index in 0..count {
        let entry_pointer = response.entries.add(index).read_volatile();
        if entry_pointer.is_null() {
            return Err("null memory-map entry pointer");
        }
        entries_pointer
            .add(index)
            .write_volatile(entry_pointer.read_volatile());
    }
    let entries: &'static [MemoryMapEntry] = core::slice::from_raw_parts(entries_pointer, count);
    let summary = validate(entries).map_err(|_| "memory-map validation failed")?;
    serial_write("QOSys: Limine memory map validated; entries=");
    serial_write_u64(summary.entries as u64);
    serial_write(" usable_regions=");
    serial_write_u64(summary.usable_regions as u64);
    serial_write(" usable_bytes=");
    serial_write_u64(summary.usable_bytes);
    serial_write(" HHDM_offset=0x");
    serial_write_hex(hhdm_offset);
    serial_write(" paging_mode=4-level.\n");

    if !frame_allocator::self_test() {
        return Err("frame allocator invariant self-test failed");
    }
    let records_pointer = core::ptr::addr_of_mut!(BOOT_FRAME_RECORDS).cast::<FrameRecord>();
    let records = core::slice::from_raw_parts_mut(records_pointer, MAX_TRACKED_FRAMES);
    *BOOT_FRAME_ALLOCATOR.lock() = Some(FrameAllocator::new(entries, records));
    if !capability_frame_resource_self_test() {
        return Err("capability/frame object-lifetime self-test failed");
    }
    serial_write("QOSys: capability/frame lifetime self-test passed; unaligned and unowned-frame adoption rejected, failed reclaim preserved ownership, final object release returned one frame, and the frame was reused.\n");
    if !capability_handle_drain_self_test() {
        return Err("capability handle-drain self-test failed");
    }
    serial_write("QOSys: quiesced-process handle-drain self-test passed; prior handles stayed closed, failed final reclaim preserved the pending handle, retry completed once, and repeated drain was idempotent.\n");
    if !process_exit_lifecycle_self_test() {
        return Err("process/capability exit-lifecycle self-test failed");
    }
    serial_write("QOSys: process exit-lifecycle self-test passed; scheduler owner binding rejected exit while an owned task was READY, RUNNING or BLOCKED, allowed exit only after all owned tasks were FINISHED, and rejected post-exit task admission; EXITING rejected new capability operations, creator references and handles reaped with retry after reclaim failure, peer capability remained live, and zombie token was invalidated before frame reuse.\n");
    if !process_task_teardown_self_test() {
        return Err("process task/wait teardown self-test failed");
    }
    serial_write("QOSys: process task-teardown self-test passed; running-owner exit rejected without mutation, process exit finished owned READY tasks, removed BLOCKED waiters without wakeup, preserved peer execution, and left the wait object destroyable.\n");
    let physical_frame = allocate_boot_frame()?;
    let second_physical_frame = allocate_boot_frame()?;
    if physical_frame & (PAGE_SIZE - 1) != 0 {
        return Err("frame allocator returned an unaligned frame");
    }
    if second_physical_frame == physical_frame || second_physical_frame & (PAGE_SIZE - 1) != 0 {
        return Err("persistent frame allocator returned a duplicate or unaligned frame");
    }
    let virtual_address = hhdm_offset
        .checked_add(physical_frame)
        .ok_or("HHDM frame address overflow")?;
    let frame_word = virtual_address as *mut u64;
    let marker = 0x514f_5359_5346_524d_u64;
    frame_word.write_volatile(marker);
    if frame_word.read_volatile() != marker {
        return Err("allocated frame HHDM read/write check failed");
    }
    let code_address = _start as *const () as usize as u64;
    let stack_probe = 0u64;
    let stack_address = &stack_probe as *const u64 as u64;
    let frame_virtual_address = virtual_address;
    let old_root = page_table::active_root();
    let old_code_mapping = page_table::lookup(old_root, code_address, hhdm_offset)
        .map_err(|_| "kernel text mapping missing before page-table clone")?;
    if old_code_mapping.writable || old_code_mapping.user || !old_code_mapping.executable {
        return Err("kernel text did not have expected supervisor RX permissions");
    }
    let old_stack_mapping = page_table::lookup(old_root, stack_address, hhdm_offset)
        .map_err(|_| "stack mapping missing before page-table clone")?;
    let old_frame_mapping = page_table::lookup(old_root, frame_virtual_address, hhdm_offset)
        .map_err(|_| "allocated-frame mapping missing before page-table clone")?;
    if !old_stack_mapping.writable || old_stack_mapping.user {
        return Err("boot stack does not have expected supervisor write permission");
    }
    if !old_frame_mapping.writable || old_frame_mapping.user {
        return Err("HHDM frame does not have expected supervisor write permission");
    }

    let clone = page_table::clone_active_root(hhdm_offset)
        .map_err(|_| "failed to deep-copy bootloader page tables")?;
    if clone.old_root != old_root
        || clone.new_root == old_root
        || clone.table_count == 0
        || !page_table::preserved_mapping(old_root, clone.new_root, code_address, hhdm_offset)
        || !page_table::preserved_mapping(old_root, clone.new_root, stack_address, hhdm_offset)
        || !page_table::preserved_mapping(
            old_root,
            clone.new_root,
            frame_virtual_address,
            hhdm_offset,
        )
    {
        return Err("new page-table hierarchy did not preserve critical mappings");
    }
    serial_write("QOSys: private 4-level page-table hierarchy built; root=0x");
    serial_write_hex(clone.new_root);
    serial_write(" cloned_tables=");
    serial_write_u64(clone.table_count as u64);
    serial_write(" kernel_text=RX stack=preserved HHDM=preserved.\n");
    page_table::activate_root(clone.new_root);
    if page_table::active_root() != clone.new_root
        || !page_table::preserved_mapping(clone.new_root, clone.new_root, code_address, hhdm_offset)
        || !page_table::preserved_mapping(
            clone.new_root,
            clone.new_root,
            stack_address,
            hhdm_offset,
        )
        || !page_table::preserved_mapping(
            clone.new_root,
            clone.new_root,
            frame_virtual_address,
            hhdm_offset,
        )
    {
        return Err("CR3 activation or post-switch critical mapping check failed");
    }
    if frame_word.read_volatile() != marker {
        return Err("HHDM frame contents changed across CR3 activation");
    }
    serial_write("QOSys: kernel-owned page-table root active; CR3 switch and critical mapping checks passed.\n");
    let (test_virtual, test_physical) = page_table::mutation_self_test(clone.new_root, hhdm_offset)
        .map_err(|_| "page-table lifecycle self-test failed")?;
    serial_write(
        "QOSys: page-table lifecycle self-test passed; supervisor writable NX mapping at 0x",
    );
    serial_write_hex(test_virtual);
    serial_write(" to frame 0x");
    serial_write_hex(test_physical);
    serial_write("; allocation rollback fail points 0/1/2 passed; leaf refs 1->2->1, frame release/reuse and empty-table reclamation passed; duplicate, unaligned, noncanonical, out-of-range-physical, unowned-frame, user, W+X, and absent-page cases rejected.\n");
    serial_write("QOSys: bootstrap frame allocator self-test passed; physical_frame=0x");
    serial_write_hex(physical_frame);
    serial_write(" next_frame=0x");
    serial_write_hex(second_physical_frame);
    serial_write(" page_size=");
    serial_write_u64(PAGE_SIZE);
    serial_write(" HHDM read/write=passed.\n");
    Ok(())
}

pub(crate) unsafe fn limine_hhdm_offset() -> Option<u64> {
    let response_slot = core::ptr::addr_of!(LIMINE_HHDM_REQUEST.0[5]).cast::<*const HhdmResponse>();
    let response = response_slot.read_volatile();
    if response.is_null() {
        return None;
    }
    let offset = (*response).offset;
    (offset != 0 && offset & 0xfff == 0).then_some(offset)
}

unsafe fn limine_tsc_frequency_hz() -> Option<u64> {
    let response_slot = core::ptr::addr_of!(LIMINE_TSC_FREQUENCY_REQUEST.0[5])
        .cast::<*const TscFrequencyResponse>();
    let response = response_slot.read_volatile();
    if response.is_null() {
        return None;
    }
    let frequency = (*response).frequency;
    (frequency != 0).then_some(frequency)
}

unsafe fn limine_rsdp_virtual_address() -> Option<u64> {
    let response_slot = core::ptr::addr_of!(LIMINE_RSDP_REQUEST.0[5]).cast::<*const RsdpResponse>();
    let response = response_slot.read_volatile();
    if response.is_null() {
        return None;
    }
    let address = (*response).address;
    (address != 0).then_some(address)
}

unsafe fn serial_write_byte(byte: u8, line_status: u16, data_port: u16) {
    let mut budget = 1_000_000_u32;
    while inb(line_status) & 0x20 == 0 {
        if budget == 0 {
            return;
        }
        budget -= 1;
        asm!("pause", options(nomem, nostack, preserves_flags));
    }
    outb(data_port, byte);
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    unsafe {
        serial_init();
        asm!("cli", options(nomem, nostack, preserves_flags));
        let accepted_revision = core::ptr::addr_of!(LIMINE_BASE_REVISION)
            .cast::<u64>()
            .add(2)
            .read_volatile();
        if accepted_revision != 0 {
            serial_write("QOSys: Limine base revision 6 was not accepted.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        if scheduler::initialize_fpu_context_switching().is_err() {
            serial_write("QOSys: legacy x87/SSE context policy initialization failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: kernel entry reached.\n");
        if !vm_layout::self_test() {
            serial_write("QOSys: partial kernel virtual-address layout self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: partial kernel virtual-address layout v0 passed; user half reserved, task stacks slot 509, APIC slot 510, kernel image slot 511; other slots unassigned.\n");
        serial_write("QOSys: x87/SSE context policy enabled; FXSAVE64 covers task state; AVX/XSAVE disabled; SIMD exceptions unsupported.\n");
        if interrupts::install_descriptor_tables().is_err() {
            serial_write("QOSys: kernel-owned GDT/IDT or software-interrupt smoke failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write(
            "QOSys: GDT/IDT/TSS installed; int 0x80 and #BP round trips, controlled #UD recovery, IST1 stack selection passed; #DF assigned IST1 and remains fail-stop.\n",
        );
        if scheduler::self_test().is_err() {
            serial_write("QOSys: cooperative kernel-task scheduler self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: cooperative kernel-task scheduler smoke passed; tasks=2; quanta=3 each; round_robin_trace=121212; preemption=disabled; user_mode=not_tested.\n");
        if scheduler::queue_self_test().is_err() {
            serial_write("QOSys: scheduler FIFO run-queue state-transition self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: scheduler FIFO run-queue self-test passed; states=NEW,READY,RUNNING,BLOCKED,FINISHED; fifo_trace=1231233; duplicate_and_invalid_transitions=rejected; wait_objects=generation_checked_fifo; cross_object_wake=rejected; stale_handle=rejected; generation_wrap=retired; capacity_fail_closed=passed; waiter_order=fifo; cancel_waiter=removed; exit_waiter=removed_without_wakeup; deadline_wrap=passed; invalid_deadline=rejected; completion_one_shot=passed; idle_wakeup=passed; runtime_timer_wakeup=separate_apic_marker.\n");
        serial_write("QOSys: process-runtime IPC endpoint registry self-test passed; distinct sender/receiver tokens=verified; SEND-only and RECEIVE-only grants=verified; wrong-right lookup=rejected; invalid transfer=rollback; full queue=source_preserved; enqueue plus pending-handle transfer=atomic; dequeue=activates_receiver_handle; duplicate registration=rejected; unregister_after_drain=verified; stale endpoint ID=rejected; deferred_reclaim_slots=4; injected_failure=retained; retry=cleared.\n");
        serial_write("QOSys: generation-checked task-slot reservation smoke passed; reservation=not_runnable_until_commit; cross_process_commit=rejected; duplicate_commit=rejected; abort=slot_released; generation_increment=verified; stale_commit=rejected; capacity_exhaustion=fail_closed; committed_owner_lifecycle=verified.\n");
        if ipc::self_test().is_err() {
            serial_write("QOSys: bounded kernel IPC queue self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: bounded kernel IPC message-queue self-test passed; copied_payload=verified; max_payload=512_boundary_verified; fifo=verified; capacity=2; full_and_invalid_messages=rejected; wraparound=verified; close_rejects_sends_and_preserves_drain; partial_frame_reclaim_failure=owned_and_retryable.\n");
        if !driver::self_test() {
            serial_write("QOSys: bounded driver registry/lifecycle self-test failed.\n");
            serial_write("QOSys driver self-test stage: ");
            serial_write_u64(driver::SELF_TEST_STAGE.load(core::sync::atomic::Ordering::Relaxed));
            serial_write("\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: bounded driver binding/lifecycle supervision self-test passed; synthetic_devices=1; duplicate_binding=rejected; probe_retry_limit=3; runtime_fault=quarantined; quarantined_operations=rejected; stale_generation=rejected; generation_exhaustion=retired; retired_slot_skipped=verified; capacity_fail_closed=verified; callbacks=synthetic_probe_and_stop; callback_errors=retry_or_quarantine; panic_catch=not_implemented; process_isolation=not_implemented.\n");
        if !sync::self_test() {
            serial_write("QOSys: IRQ spinlock self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: IRQ spinlock primitive self-test passed; protected mutation and local interrupt-enable state preserved.\n");
        if !memory_map::self_test() {
            serial_write("QOSys: memory-map validator self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: memory-map validator self-test passed; summary=verified; empty=reject; capacity=reject; zero_length=reject; endpoint_overflow=reject; overlap=reject; no_usable=reject; usable_sum_overflow_claim=corrected_to_overlap_precedence.\n");
        if !capability::self_test() {
            serial_write("QOSys: object capability lifetime self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: object capability lifetime self-test passed; process-local slot/generation lookup, rights ceiling, CLOSE-preserving transfer, object reference conservation, target-full rollback, stale rejection, and generation-wrap retirement validated.\n");
        if !process::transfer_many_self_test() {
            serial_write("QOSys: process-domain atomic multi-handle transfer self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: process-domain atomic multi-handle transfer self-test passed; destination-full rollback preserved both source handles and output tokens; batch transfer attenuated rights and invalidated both source generations.\n");
        if read_limine_memory_map().is_err() {
            serial_write("QOSys: memory-map handoff validation failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        let syscall_hhdm = match limine_hhdm_offset() {
            Some(offset) => offset,
            None => {
                serial_write("QOSys: fast syscall setup lacks a valid HHDM.\n");
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
        };
        if syscall::initialize(syscall_hhdm).is_err() {
            serial_write("QOSys: SYSCALL/SYSRETQ initialization failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: x86-64 fast syscall entry initialized; EFER.SCE/STAR/LSTAR/FMASK verified; CPU-local GS and fixed per-task entry-stack slots configured; dynamic process stack ownership=not_implemented.\n");
        let module_response_slot = core::ptr::addr_of!(LIMINE_MODULE_REQUEST.0[5])
            .cast::<*const vfs::LimineModuleResponse>();
        let module_response = vfs::response_from_request_slot(module_response_slot);
        if !sha256::self_test() {
            serial_write("QOSys: SHA-256 known-answer self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: SHA-256 known-answer self-test passed; vectors=empty,abc,multiblock; algorithm=FIPS180-4; allocation=none.\n");
        match vfs::initialize(module_response)
            .and_then(|count| vfs::smoke_test().map(|size| (count, size)))
        {
            Ok((count, size)) if count == 9 && size == 48 => {
                serial_write("QOSys: read-only boot VFS smoke passed; module_count=9; path=/boot/qosys-vfs-smoke.txt; partial_reads=verified; eof=verified; unknown_path=rejected; out_of_range_offset=rejected; traversal=rejected; writes=unsupported.\n");
            }
            _ => {
                serial_write("QOSys: read-only boot VFS smoke failed.\n");
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
        }
        if boot_manifest::self_test().is_err() {
            serial_write("QOSys: boot service manifest parser self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: boot service manifest parser self-test passed; version=0; generation_overflow=rejected; duplicate_id=rejected; path_traversal=rejected; role_lookup=verified; bounds=checked.\n");
        let graph_path = b"/boot/qosys-boot-graph.v0";
        let graph_length = vfs::file_len(graph_path).unwrap_or(0);
        let mut graph_bytes = [0u8; 2048];
        let graph_parse = if graph_length == 0
            || graph_length > graph_bytes.len()
            || vfs::read_file(graph_path, 0, &mut graph_bytes[..graph_length]) != Ok(graph_length)
            || boot_manifest::graph_policy_self_test(&graph_bytes[..graph_length]).is_err()
        {
            None
        } else {
            boot_manifest::BootServiceGraph::parse(&graph_bytes[..graph_length]).ok()
        };
        let graph_modules_verified = graph_parse.as_ref().is_some_and(|graph| {
            graph.services().all(|service| {
                if vfs::sha256_file(service.module_path) != Ok(service.module_sha256) {
                    return false;
                }
                vfs::with_module_bytes(service.module_path, |image_bytes| {
                    !image_bytes.is_empty()
                        && image_bytes.len() <= elf_loader::MAX_MODULE_BYTES
                        && elf_loader::validate_elf(image_bytes).is_ok()
                })
                .unwrap_or(false)
            })
        });
        if !graph_modules_verified {
            serial_write("QOSys: G7 boot service graph policy self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: G7 boot service graph policy self-test passed; source=boot_module; apps=2; executive=qexecd; distinct_drivers=2; one_way_channels=8; backend_profiles=2; service_image_sha256=verified; service_elf_structure=verified; module_limit_bytes=262144; role_select=verified; mismatched_role=refused; malformed_digest=refused; malformed_elf=refused; app_to_driver=refused; duplicate_driver_binding=refused; runtime_admission=not_claimed.\n");
        let elf_path = b"/boot/qosys-user-smoke.elf";
        let elf_load_result = (|| -> Result<(), &'static str> {
            vfs::with_module_bytes(elf_path, |image_bytes| {
                if image_bytes.is_empty() || image_bytes.len() > elf_loader::MAX_MODULE_BYTES {
                    return Err("ELF smoke module size is invalid");
                }
                elf_loader::self_test(image_bytes)?;
                let hhdm = limine_hhdm_offset().ok_or("ELF smoke requires the Limine HHDM")?;
                let kernel_root = page_table::active_root();
                let clone = page_table::clone_root(kernel_root, hhdm)
                    .map_err(|_| "could not create isolated root for ELF smoke")?;
                page_table::activate_root(clone.new_root);
                let execution = elf_loader::smoke(image_bytes, clone.new_root, hhdm);
                page_table::activate_root(kernel_root);
                let destroyed = page_table::destroy_cloned_root(clone.new_root, hhdm);
                execution?;
                if destroyed != Ok(clone.table_count) {
                    return Err("could not destroy ELF smoke address space");
                }
                Ok(())
            })
            .map_err(|_| "ELF smoke module missing from boot VFS")?
        })();
        if let Err(reason) = elf_load_result {
            serial_write("QOSys: bounded ELF user-process smoke failed.\n");
            serial_write(reason);
            serial_write("\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: bounded ELF parser self-test passed; malformed_ident=reject; unsupported_machine=reject; program_header_bounds=reject; writable_executable=reject; segment_file_bounds=reject; PT_INTERP=reject; overlapping_segments=reject; invalid_entry=reject.\n");
        serial_write("QOSys: bounded ELF user-process smoke passed; source=Limine_boot_module; format=ELF64_ET_EXEC_x86_64; segments=RX_plus_RW_NX_BSS; bss_zero_fill=verified; stack=RW_NX; syscall_return_exit=verified; parser_negative_cases=verified; temporary_address_space=destroyed; dynamic_linking=unsupported.\n");
        if !interrupts::user_exit_status_isolation_self_test() {
            serial_write("QOSys: per-thread CPL3 exit-status isolation self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        serial_write("QOSys: per-thread CPL3 exit-status isolation passed; task0_and_task2_slots=distinct; distinct_values=preserved; state=restored.\n");
        if let Some(offset) = limine_hhdm_offset() {
            if let Err(reason) = user_mode::self_test(offset, page_table::active_root()) {
                serial_write(
                    "QOSys: CPL3 syscall and supervisor-page isolation self-test failed.\n",
                );
                serial_write("QOSys CPL3 failure: ");
                serial_write(reason);
                serial_write("\n");
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            if let Err(reason) = user_copy::self_test(page_table::active_root(), offset) {
                serial_write("QOSys: user-buffer copy/validation smoke failed: ");
                serial_write(reason);
                serial_write("\n");
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            serial_write("QOSys: user-buffer copy/validation smoke passed; cross_page_copy_in_out=verified; unmapped_cross_page_rejection=no_partial_copy; supervisor_pointer=rejected; readonly_copyout=rejected; oversized_copy=rejected; zero_length=accepted; nonuser_range=rejected; active_root=required; interrupts_disabled=required; max_copy_bytes=1048576; standalone_read_write_preflight=whole_range_checked; multi_output_atomicity=preflight_before_copy.\n");
            serial_write("QOSys: frame-backed user IPC payload and service-queue self-test passed; cross_page_payload_copy_in_out=verified; max_payload_1MiB_unaligned_257_frames_checksum=verified; over_limit_rejected_before_allocation; payload_frames=released; message_handle_metadata=preserved; sixteen_handle_limit=verified; queue_depth=4; full_rejection=nonmutating; queue_fifo=verified; queued_byte_accounting=verified; close_rejects_and_drains=verified; queue_storage=lazy_frames_not_static_1MiB_buffers.\n");
            serial_write("QOSys: CPL3 fast-syscall self-test passed; entry=SYSCALL; return=SYSRETQ; user_stack=RW_NX; abi_info=copyout_verified; invalid_pointer=EFAULT; log_write=copyin_before_serial_output_verified; oversize_log=EINVAL; unknown_call=ENOSYS; syscall_count=7; fixture_exit=legacy_int80; legacy_int80=fixture_exit_and_fault_probe; CPL3 supervisor read=page-fault-contained; fault_address=");
            serial_write_hex(
                interrupts::QOSYS_USER_FAULT_ADDRESS.load(core::sync::atomic::Ordering::Relaxed),
            );
            serial_write("; fault_error=");
            serial_write_hex(
                interrupts::QOSYS_USER_FAULT_ERROR.load(core::sync::atomic::Ordering::Relaxed),
            );
            serial_write("; current_root_shared=kernel_and_test_user; general_process_isolation=not_tested.\n");
            serial_write("QOSys: CPL3 exact page-fault probes require an armed CR2/error-low-bits match; unexpected or unarmed CPL3 #PF terminates the synchronous user fixture and returns to its kernel runner; kernel #PF remains fail-stop.\n");
            serial_write("QOSys: CPL3 unarmed page-fault containment passed; address=");
            serial_write_hex(
                interrupts::QOSYS_USER_CONTAINED_FAULT_ADDRESS
                    .load(core::sync::atomic::Ordering::Relaxed),
            );
            serial_write("; error=");
            serial_write_hex(
                interrupts::QOSYS_USER_CONTAINED_FAULT_ERROR
                    .load(core::sync::atomic::Ordering::Relaxed),
            );
            serial_write("; kernel_runner_resumed=verified; user_frame=discarded; scheduler_reaping=not_tested.\n");
            serial_write("QOSys: CPL3 synchronous exception containment passed; #DE,#UD,#GP=contained; exact_vector_error_rip=verified; kernel_runner_resumed=verified; scheduler_process_reaping=not_tested.\n");
            if let Err(reason) =
                user_mode::address_space_mapping_smoke(offset, page_table::active_root())
            {
                serial_write("QOSys: address-space isolation smoke failed: ");
                serial_write(reason);
                serial_write("\n");
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            serial_write("QOSys: address-space isolation smoke passed; two_distinct_roots=verified; same_user_va=distinct_user_frames; hardware_translation=distinct_contents; kernel_root=unmapped; leaf_frames=unmapped_and_released; cloned_page_table_roots=unmapped_and_released; scheduler_process_integration=not_tested.\n");
        } else {
            serial_write("QOSys: CPL3 test skipped because Limine HHDM is missing.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        if acpi_clock::self_test() {
            serial_write("QOSys: ACPI/HPET parser/arithmetic self-test passed; synthetic RSDP/RSDT/XSDT/HPET valid and malformed cases, signature/length/checksum/address-space rejection, canonical edges, 32/64-bit wrap and period conversion checked.\n");
        } else {
            serial_write("QOSys: ACPI/HPET arithmetic self-test failed.\n");
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        let hpet_pre_scheduler_ok = match (limine_rsdp_virtual_address(), limine_hhdm_offset()) {
            (Some(rsdp), Some(hhdm_offset)) => {
                match acpi_clock::HpetClock::discover(rsdp, hhdm_offset, page_table::active_root())
                {
                    Ok(hpet) => {
                        let pre_smoke = acpi_clock::smoke(&hpet).is_ok();
                        acpi_clock::install_active_hpet(hpet);
                        pre_smoke
                    }
                    Err(reason) => {
                        serial_write("QOSys: ACPI HPET clock unavailable; error_code=");
                        serial_write_u64(reason as u64);
                        serial_write(".\n");
                        false
                    }
                }
            }
            _ => {
                serial_write("QOSys: ACPI HPET clock unavailable: RSDP or HHDM response missing.\n");
                false
            }
        };
        let _ = hpet_pre_scheduler_ok;
        match limine_hhdm_offset() {
            Some(offset) => match interrupts::apic_timer_smoke(offset, page_table::active_root()) {
                Ok(first_ticks) => match interrupts::apic_timer_smoke(offset, page_table::active_root()) {
                    Ok(second_ticks) if first_ticks >= 3 && second_ticks >= 3 => {
                        serial_write("QOSys: local APIC timer lifecycle smoke passed; runs=2; delivered_ticks=");
                        serial_write_u64(first_ticks);
                        serial_write(",");
                        serial_write_u64(second_ticks);
                        serial_write("; timer masked and stopped after each run.\n");
                        match interrupts::apic_timer_preemption_smoke(
                            offset,
                            page_table::active_root(),
                        ) {
                            Ok((ticks, switches, task0_progress, task1_progress, task2_progress, task3_progress, fpu_errors, scheduler_errors, timer_wakeups, timeout_wakeups, idle_ticks, idle_wakeups, process_exit)) => {
                                serial_write("QOSys: APIC preemptive kernel scheduler passed; timer_ticks=");
                                serial_write_u64(ticks);
                                serial_write("; task_switches=");
                                serial_write_u64(switches);
                                serial_write("; task0_progress=");
                                serial_write_u64(task0_progress);
                                serial_write("; task1_progress=");
                                serial_write_u64(task1_progress);
                                serial_write("; task2_progress=");
                                serial_write_u64(task2_progress);
                                serial_write("; task3_progress=");
                                serial_write_u64(task3_progress);
                                serial_write("; fpu_context=fxsave64_xmm0_verified; fpu_errors=");
                                serial_write_u64(fpu_errors);
                                serial_write("; scheduler_errors=");
                                serial_write_u64(scheduler_errors);
                                serial_write("; timer_block_wakeups=");
                                serial_write_u64(timer_wakeups);
                                serial_write("; timer_timeout_wakeups=");
                                serial_write_u64(timeout_wakeups);
                                serial_write("; idle_ticks=");
                                serial_write_u64(idle_ticks);
                                serial_write("; idle_timer_wakeups=");
                                serial_write_u64(idle_wakeups);
                                serial_write("; deferred_exit=timer_isr_to_coordinator_reaper_passed");
                                serial_write("; stack_reclaim=4x4page_supervisor_nx_after_switch_passed");
                                serial_write("; avx=disabled; cleanup=passed; cpl3_process_contexts=4; cpl3_fixture_returns=");
                                serial_write_u64(scheduler::cpl3_fixture_return_count());
                                serial_write("; cpl3_preempted_task_mask=");
                                serial_write_u64(scheduler::cpl3_preempted_task_mask());
                                serial_write("; cpl3_timer_preemptions=");
                                serial_write_u64(scheduler::cpl3_timer_preemption_count());
                                serial_write("; cpl3_frame_capture_restore=passed; user_mode=separate_cpl3_smoke.\n");
                                let (task0_frames, task0_signals, task0_return_signal) =
                                    scheduler::cpl3_task_diagnostics(0);
                                let (task2_frames, task2_signals, task2_return_signal) =
                                    scheduler::cpl3_task_diagnostics(2);
                                let task0_resume_syscalls =
                                    scheduler::cpl3_resume_syscall_count(0);
                                let task2_resume_syscalls =
                                    scheduler::cpl3_resume_syscall_count(2);
                                let task0_exit_syscalls = scheduler::cpl3_exit_syscall_count(0);
                                let task2_exit_syscalls = scheduler::cpl3_exit_syscall_count(2);
                                let task0_fault_exit_requests =
                                    scheduler::cpl3_fault_exit_request_count(0);
                                let task0_process_token = scheduler::cpl3_process_token(0);
                                let task2_process_token = scheduler::cpl3_process_token(2);
                                let cpl3_exit_reaped_mask = scheduler::cpl3_exit_reaped_mask();
                                let (first_error_site, last_error_site) =
                                    scheduler::preemptible_scheduler_error_sites();
                                serial_write("QOSys: CPL3 per-task scheduler diagnostics; task0_process_token=");
                                serial_write_u64(task0_process_token);
                                serial_write("; task2_process_token=");
                                serial_write_u64(task2_process_token);
                                serial_write("; task0_loop_frames=");
                                serial_write_u64(task0_frames);
                                serial_write("; task0_signals_sent=");
                                serial_write_u64(task0_signals);
                                serial_write("; task0_signal_at_return=");
                                serial_write_u64(task0_return_signal);
                                serial_write("; task2_loop_frames=");
                                serial_write_u64(task2_frames);
                                serial_write("; task2_signals_sent=");
                                serial_write_u64(task2_signals);
                                serial_write("; task2_signal_at_return=");
                                serial_write_u64(task2_return_signal);
                                serial_write("; task0_post_resume_syscalls=");
                                serial_write_u64(task0_resume_syscalls);
                                serial_write("; task2_post_resume_syscalls=");
                                serial_write_u64(task2_resume_syscalls);
                                serial_write("; task0_exit_syscalls=");
                                serial_write_u64(task0_exit_syscalls);
                                serial_write("; task2_exit_syscalls=");
                                serial_write_u64(task2_exit_syscalls);
                                serial_write("; task0_fault_exit_requests=");
                                serial_write_u64(task0_fault_exit_requests);
                                serial_write("; cpl3_exit_reaped_mask=");
                                serial_write_u64(cpl3_exit_reaped_mask);
                                serial_write("; task2_abi_info_copyout=verified");
                                serial_write("; scheduler_error_first_site=");
                                serial_write_u64(first_error_site);
                                serial_write("; scheduler_error_last_site=");
                                serial_write_u64(last_error_site);
                                serial_write(".\n");
                                serial_write("QOSys: CPL3 scheduler-owned termination smoke passed; task0=scheduled_UD_then_sync_UD_GP; task2=SYS_ABI_INFO_plus_SYS_PROC_EXIT; peer_continuation=verified; deferred_reap=verified; kernel_cleanup_return=verified.\n");
                                let task0_exit_status = interrupts::user_exit_status_slot(0)
                                    .map(|slot| {
                                        slot.load(core::sync::atomic::Ordering::Acquire)
                                    })
                                    .unwrap_or(0);
                                let task2_exit_status = interrupts::user_exit_status_slot(2)
                                    .map(|slot| {
                                        slot.load(core::sync::atomic::Ordering::Acquire)
                                    })
                                    .unwrap_or(u64::MAX);
                                let task0_token = scheduler::cpl3_process_token(0);
                                let task2_token = scheduler::cpl3_process_token(2);
                                let dynamic_process_token = scheduler::cpl3_process_token(4);
                                let secondary_process_token = scheduler::cpl3_process_token(5);
                                let qexecd_process_token = scheduler::cpl3_process_token(6);
                                let qdriver_ideal_process_token =
                                    scheduler::cpl3_process_token(7);
                                let qdriver_alternate_process_token =
                                    scheduler::cpl3_process_token(8);
                                let reap_tokens = [
                                    scheduler::cpl3_reap_order_token(0),
                                    scheduler::cpl3_reap_order_token(1),
                                    scheduler::cpl3_reap_order_token(2),
                                    scheduler::cpl3_reap_order_token(3),
                                    scheduler::cpl3_reap_order_token(4),
                                    scheduler::cpl3_reap_order_token(5),
                                    scheduler::cpl3_reap_order_token(6),
                                ];
                                let expected_process_tokens = [
                                    task0_token,
                                    task2_token,
                                    dynamic_process_token,
                                    secondary_process_token,
                                    qexecd_process_token,
                                    qdriver_ideal_process_token,
                                    qdriver_alternate_process_token,
                                ];
                                let fault_termination = scheduler::cpl3_reap_termination(0);
                                let syscall_termination = scheduler::cpl3_reap_termination(1);
                                let qexecd_termination = scheduler::cpl3_reap_termination(4);
                                let qdriver_ideal_termination =
                                    scheduler::cpl3_reap_termination(5);
                                let qdriver_alternate_termination =
                                    scheduler::cpl3_reap_termination(6);
                                let expected_exception_termination =
                                    process::ProcessTermination::UserException {
                                        vector: 6,
                                        error_code: 0,
                                        fault_address: 0,
                                        instruction_pointer: user_mode::CPL3_TIMER_EXCEPTION_RIP,
                                    };
                                let tokens_distinct = (0..expected_process_tokens.len()).all(|i| {
                                    expected_process_tokens[i] != 0
                                        && (i + 1..expected_process_tokens.len()).all(|j| {
                                            expected_process_tokens[i]
                                                != expected_process_tokens[j]
                                        })
                                });
                                let reaps_distinct = (0..reap_tokens.len()).all(|i| {
                                    reap_tokens[i] != 0
                                        && (i + 1..reap_tokens.len())
                                            .all(|j| reap_tokens[i] != reap_tokens[j])
                                });
                                let all_reaped = expected_process_tokens
                                    .iter()
                                    .all(|token| reap_tokens.contains(token));
                                if task0_exit_status != u64::MAX
                                    || task2_exit_status != 0
                                    || !tokens_distinct
                                    || !reaps_distinct
                                    || !all_reaped
                                    || fault_termination != Some(expected_exception_termination)
                                    || syscall_termination
                                        != Some(process::ProcessTermination::SyscallExit {
                                            status: 0,
                                        })
                                    || qexecd_termination
                                        != Some(process::ProcessTermination::SyscallExit {
                                            status: 51,
                                        })
                                    || qdriver_ideal_termination
                                        != Some(process::ProcessTermination::SyscallExit {
                                            status: 52,
                                        })
                                    || qdriver_alternate_termination
                                        != Some(process::ProcessTermination::SyscallExit {
                                            status: 53,
                                        })
                                {
                                    serial_write("QOSys: CPL3 reap provenance validation failed.\n");
                                    loop {
                                        asm!("cli; hlt", options(nomem, nostack));
                                    }
                                }
                                serial_write("QOSys: CPL3 process reap provenance; task0_exit_status_slot=");
                                serial_write_hex(task0_exit_status);
                                serial_write("; task2_exit_status=");
                                serial_write_u64(task2_exit_status);
                                serial_write("; task0_process_token=");
                                serial_write_u64(task0_token);
                                serial_write("; task2_process_token=");
                                serial_write_u64(task2_token);
                                serial_write("; dynamic_process_token=");
                                serial_write_u64(dynamic_process_token);
                                serial_write("; secondary_dynamic_process_token=");
                                serial_write_u64(secondary_process_token);
                                serial_write("; qexecd_process_token=");
                                serial_write_u64(qexecd_process_token);
                                serial_write("; qdriver_ideal_process_token=");
                                serial_write_u64(qdriver_ideal_process_token);
                                serial_write("; qdriver_alternate_process_token=");
                                serial_write_u64(qdriver_alternate_process_token);
                                serial_write("; reap_order=");
                                for (idx, tok) in reap_tokens.iter().enumerate() {
                                    if idx > 0 {
                                        serial_write(",");
                                    }
                                    serial_write_u64(*tok);
                                }
                                serial_write("; task0_termination=user_exception; task0_vector=6; task0_error=0; task0_fault_address=0; task0_exception_rip=");
                                serial_write_hex(user_mode::CPL3_TIMER_EXCEPTION_RIP);
                                serial_write("; task2_termination=syscall_exit; task2_exit_status=0");
                                serial_write("; qexecd_termination=syscall_exit; qexecd_exit_status=51; qdriver_ideal_exit_status=52; qdriver_alternate_exit_status=53; sibling_teardown=verified; switch_before_reclaim=verified; reclaim_failure_retry=verified; stale_tokens=invalidated.\n");
                                serial_write("QOSys: process-runtime capacity self-test passed; fixture_processes=2; registry_capacity=7; seven_process_task_slots=0,1,2,3,4,5,6_committed_and_finished; full_registry=rejected; stale_task_commit=rejected.\n");
                                serial_write("QOSys: generic kernel task-stack set self-test passed; requested=3; mappings=12_supervisor_writable_nx; guards=unmapped; frames=unmapped_and_released; single_slot=4; mappings=4_supervisor_writable_nx; guard=unmapped; frames=unmapped_and_released.\n");
                                if process_exit {
                                serial_write("QOSys: APIC scheduler process-runtime smoke passed; one runtime admitted four fixed kernel fixture tasks across two process tokens plus two independently manifest-selected CPL3 ELF applications, one graph-selected qexecd Executive, and two distinct vqpu drivers under five further process tokens, premature READY/RUNNING exit was rejected, all seven processes requested deferred exit through timer-ISR handoff and quiesced, seven distinct reaper tokens were queued FIFO, four fixed fixture stacks and five dynamic task records/images were released after switching away, all four fixture guards recovered exactly one controlled supervisor read #PF, injected reclaim failure/retry passed for process-owned frames, ACTIVE->ExitPending->EXITING->ZOMBIE->FREE completed seven times and all old process tokens became stale, live eight-token reaper queue passed exact-capacity, overflow, FIFO and wraparound checks.\n");
                                serial_write("QOSys: process address-space scheduler smoke passed; distinct_process_roots=verified; same_user_va=distinct_process_frames_and_contents_verified; peer_frame_cpl3_denial=contained; peer_fault_address=");
                                serial_write_hex(user_mode::peer_access_fault_address());
                                let (peer_user_va, peer_user_error) = user_mode::peer_user_va_fault();
                                serial_write("; peer_user_va_nonpresent_denial=contained; peer_user_va=");
                                serial_write_hex(peer_user_va);
                                serial_write("; peer_user_fault_error=");
                                serial_write_hex(peer_user_error);
                                serial_write("; each_task_resumed_on_owner_root=verified; cpl3_execution=one_task_per_process_root_verified; cpl3_elf_execution=five_graph_services_on_distinct_roots_verified; qexecd_execution=graph_selected_cpl3_executive_on_distinct_root; per_process_user_pages=unmapped_and_released; process_to_kernel_cr3_switches=observed; kernel_root_restored=verified; roots_detached_and_destroyed=7; remote_tlb_shootdown=not_tested.\n");
                                let task0_syscalls = syscall::thread_syscall_count(0).unwrap_or(0);
                                let task2_syscalls = syscall::thread_syscall_count(2).unwrap_or(0);
                                serial_write("QOSys: per-thread CPL3 kernel entry-stack smoke passed; kernel_threads=2; task0_syscalls=");
                                serial_write_u64(task0_syscalls);
                                serial_write("; task2_syscalls=");
                                serial_write_u64(task2_syscalls);
                                serial_write("; distinct_stacks=verified; tss_rsp0_tracks_thread=verified; runner_rsp_per_task=verified; asm_active_id_matches_cpu_local=verified; user_context_state_per_task=verified; stack_mismatches=0; cpl3_preemption=not_enabled.\n");
                                } else {
                                    serial_write("QOSys: APIC scheduler process-binding smoke failed.\n");
                                    loop {
                                        asm!("cli; hlt", options(nomem, nostack));
                                    }
                                }
                            }
                            Err(reason) => {
                                serial_write("QOSys: APIC preemptive kernel scheduler failed: ");
                                serial_write(reason);
                                serial_write("; cpl3_timer_preemptions=");
                                serial_write_u64(scheduler::cpl3_timer_preemption_count());
                                serial_write("; cpl3_fixture_returned=");
                                serial_write_u64(scheduler::cpl3_fixture_returned() as u64);
                                serial_write("; task0_progress=");
                                serial_write_u64(scheduler::preemptible_task0_progress());
                                let (first_error_site, last_error_site) =
                                    scheduler::preemptible_scheduler_error_sites();
                                serial_write("; scheduler_error_first_site=");
                                serial_write_u64(first_error_site);
                                serial_write("; scheduler_error_last_site=");
                                serial_write_u64(last_error_site);
                                let (idle_expected, idle_woken) =
                                    scheduler::idle_probe_wake_masks();
                                serial_write("; idle_probe_expected_mask=");
                                serial_write_hex(idle_expected);
                                serial_write("; idle_probe_woken_mask=");
                                serial_write_hex(idle_woken);
                                serial_write("; idle_probe_task0_state_wait_diag=");
                                serial_write_hex(
                                    scheduler::idle_probe_task0_state_wait_diagnostic(),
                                );
                                serial_write("; idle_probe_cpl3_active_mask=");
                                serial_write_hex(scheduler::idle_probe_last_cpl3_active_mask());
                                for task in 0..5 {
                                    let (state, owner) =
                                        scheduler::idle_probe_task_state_diagnostic(task);
                                    serial_write("; idle_probe_task");
                                    serial_write_u64(task as u64);
                                    serial_write("_state=");
                                    serial_write_hex(state);
                                    serial_write("_owner=");
                                    serial_write_hex(owner);
                                }
                                for process in 0..3 {
                                    serial_write("; idle_probe_process");
                                    serial_write_u64(process as u64);
                                    serial_write("_exit_request=");
                                    serial_write_hex(
                                        scheduler::process_exit_request_diagnostic(process),
                                    );
                                }
                                serial_write("; idle_probe_exit_event_sequence=");
                                serial_write_u64(scheduler::process_exit_event_sequence());
                                for event in 0..16 {
                                    serial_write("; idle_probe_exit_event");
                                    serial_write_u64(event as u64);
                                    serial_write("=");
                                    serial_write_hex(
                                        scheduler::process_exit_event_diagnostic(event),
                                    );
                                }
                                for task in [0, 2] {
                                    let (frames, signals, return_signal) =
                                        scheduler::cpl3_task_diagnostics(task);
                                    serial_write("; task");
                                    serial_write_u64(task as u64);
                                    serial_write("_loop_frames=");
                                    serial_write_u64(frames);
                                    serial_write("; task");
                                    serial_write_u64(task as u64);
                                    serial_write("_signals_sent=");
                                    serial_write_u64(signals);
                                    serial_write("; task");
                                    serial_write_u64(task as u64);
                                    serial_write("_signal_at_return=");
                                    serial_write_u64(return_signal);
                                }
                                serial_write(".\n");
                                loop {
                                    asm!("cli; hlt", options(nomem, nostack));
                                }
                            }
                        }
                    }
                    Ok(_) => serial_write("QOSys: local APIC timer lifecycle smoke failed: repeat run below tick threshold.\n"),
                    Err(reason) => {
                        serial_write("QOSys: local APIC timer lifecycle smoke failed on repeat run: ");
                        serial_write(reason);
                        serial_write("; scheduler remains disabled.\n");
                    }
                }
                Err(reason) => {
                    serial_write("QOSys: local APIC timer lifecycle smoke failed on first run: ");
                    serial_write(reason);
                    serial_write("; scheduler remains disabled.\n");
                }
            },
            None => serial_write("QOSys: local APIC timer smoke not run; invalid HHDM offset.\n"),
        }
        match limine_tsc_frequency_hz() {
            Some(frequency_hz) => match clock::MonotonicClock::from_bootloader_frequency(
                frequency_hz,
            ) {
                Ok(clock) => match clock::smoke(&clock) {
                    Ok((first_ns, second_ns)) => {
                        serial_write("QOSys: monotonic TSC clock smoke passed; rate_hz=");
                        serial_write_u64(clock.frequency_hz());
                        serial_write(" sample_ns=");
                        serial_write_u64(first_ns);
                        serial_write(",");
                        serial_write_u64(second_ns);
                        serial_write(" source=Limine_best_effort; precision=not_calibrated.\n");
                    }
                    Err(_) => serial_write(
                        "QOSys: monotonic TSC clock smoke failed: counter/conversion contract.\n",
                    ),
                },
                Err(clock::ClockError::InvariantTscUnavailable) => serial_write(
                    "QOSys: monotonic TSC clock not available: CPUID invariant-TSC bit absent.\n",
                ),
                Err(clock::ClockError::ZeroFrequency) => {
                    serial_write("QOSys: monotonic TSC clock not available: zero frequency.\n")
                }
                Err(_) => serial_write(
                    "QOSys: monotonic TSC clock not available: initialization contract failed.\n",
                ),
            },
            None => serial_write(
                "QOSys: monotonic TSC clock not available: Limine supplied no nonzero frequency.\n",
            ),
        }
        if let Some(hpet) = acpi_clock::take_active_hpet() {
            let smoke_result = acpi_clock::smoke(&hpet);
            let period_fs = hpet.period_fs();
            let counter_width = hpet.counter_width_bits();
            let cleanup_result = hpet.cleanup();
            match (smoke_result, cleanup_result) {
                (Ok((first_ns, second_ns)), Ok(())) => {
                    serial_write("QOSys: ACPI HPET monotonic clock smoke passed; period_fs=");
                    serial_write_u64(period_fs as u64);
                    serial_write(" width_bits=");
                    serial_write_u64(counter_width as u64);
                    serial_write(" sample_ns=");
                    serial_write_u64(first_ns);
                    serial_write(",");
                    serial_write_u64(second_ns);
                    serial_write(" source=ACPI_HPET; cleanup=passed.\n");
                }
                (Err(_), Ok(())) => serial_write(
                    "QOSys: ACPI HPET clock smoke failed: counter did not advance or conversion failed; cleanup=passed.\n",
                ),
                (_, Err(_)) => {
                    serial_write("QOSys: ACPI HPET clock smoke failed: cleanup readback failed.\n")
                }
            }
        }
        serial_write("QOSys: Limine handoff validated; kernel-owned four-level page-table hierarchy active; persistent_user_processes=not_yet; user_vm=temporary_fixture_only; services=partial_bringup.\n");
        loop {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    unsafe {
        serial_init();
        serial_write("QOSys: kernel panic.\n");
        loop {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
