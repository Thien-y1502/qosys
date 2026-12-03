//! Partial x86-64 kernel virtual-address layout v0.
//!
//! This records partial reservations for the kernel image, Limine HHDM, APIC
//! MMIO window, and bounded kernel-task stacks. It is not an address-space
//! manager.

pub const USER_CANONICAL_START: u64 = 0x0000_0000_0000_0000;
pub const USER_CANONICAL_END_EXCLUSIVE: u64 = 0x0000_8000_0000_0000;
pub const TASK_STACK_PML4_SLOT: u16 = 509;
pub const APIC_MMIO_PML4_SLOT: u16 = 510;
pub const KERNEL_IMAGE_PML4_SLOT: u16 = 511;

pub const APIC_MMIO_BASE: u64 = 0xffff_ff00_0000_0000;
pub const PAGE_SIZE: u64 = 4096;
pub const TASK_STACK_SIZE: u64 = 16 * 1024;
pub const TASK_STACK_STRIDE: u64 = TASK_STACK_SIZE + PAGE_SIZE;
// Leave the first page in slot 509 for task 0's unmapped lower guard.
pub const TASK_STACK_BASE: u64 = 0xffff_fe80_0000_1000;
pub const APIC_TASK_COUNT: usize = 2;
/// Bounded virtual reservation capacity for future kernel tasks.
pub const TASK_STACK_CAPACITY: usize = 16;

fn pml4_slot(address: u64) -> u16 {
    ((address >> 39) & 0x1ff) as u16
}

fn canonical_48(address: u64) -> bool {
    let upper = address >> 48;
    if address & (1 << 47) == 0 {
        upper == 0
    } else {
        upper == 0xffff
    }
}

pub fn task_stack_base(task: usize) -> Option<u64> {
    if task >= TASK_STACK_CAPACITY {
        return None;
    }
    TASK_STACK_BASE.checked_add(task as u64 * TASK_STACK_STRIDE)
}

pub fn task_stack_guard(task: usize) -> Option<u64> {
    task_stack_base(task)?.checked_sub(PAGE_SIZE)
}

/// Validate the fixed reservations and ensure the stack+guard extent stays in
/// its assigned PML4 slot and outside the APIC and kernel-image slots.
pub fn validate_v0() -> bool {
    let Some(first_guard) = task_stack_guard(0) else {
        return false;
    };
    let Some(last_base) = task_stack_base(TASK_STACK_CAPACITY - 1) else {
        return false;
    };
    let Some(stack_end) = last_base.checked_add(TASK_STACK_SIZE) else {
        return false;
    };
    let user_start = USER_CANONICAL_START;
    let user_end = USER_CANONICAL_END_EXCLUSIVE - 1;
    canonical_48(user_start)
        && canonical_48(user_end)
        && first_guard & (PAGE_SIZE - 1) == 0
        && TASK_STACK_BASE & (PAGE_SIZE - 1) == 0
        && APIC_MMIO_BASE & (PAGE_SIZE - 1) == 0
        && pml4_slot(first_guard) == TASK_STACK_PML4_SLOT
        && pml4_slot(stack_end - 1) == TASK_STACK_PML4_SLOT
        && pml4_slot(APIC_MMIO_BASE) == APIC_MMIO_PML4_SLOT
        && pml4_slot(0xffff_ffff_8000_0000) == KERNEL_IMAGE_PML4_SLOT
        && TASK_STACK_PML4_SLOT != APIC_MMIO_PML4_SLOT
        && APIC_MMIO_PML4_SLOT != KERNEL_IMAGE_PML4_SLOT
        && task_stack_guard(TASK_STACK_CAPACITY).is_none()
        && TASK_STACK_BASE >= USER_CANONICAL_END_EXCLUSIVE
}

pub fn self_test() -> bool {
    validate_v0()
        && task_stack_base(0) == Some(TASK_STACK_BASE)
        && task_stack_guard(0) == Some(TASK_STACK_BASE - PAGE_SIZE)
        && task_stack_base(1) == Some(TASK_STACK_BASE + TASK_STACK_STRIDE)
        && task_stack_guard(1) == Some(TASK_STACK_BASE + TASK_STACK_SIZE)
        && task_stack_base(APIC_TASK_COUNT)
            == Some(TASK_STACK_BASE + APIC_TASK_COUNT as u64 * TASK_STACK_STRIDE)
        && task_stack_base(TASK_STACK_CAPACITY).is_none()
}
