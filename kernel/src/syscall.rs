//! First native fast-syscall slice for qosys.sys.v0.
//!
//! The entry mechanism is architectural SYSCALL/SYSRETQ. A single-core
//! bring-up fixture selects fixed per-scheduled-task kernel entry stacks and
//! matching TSS.RSP0 values. Dynamic stack ownership, scheduler-owned CPL3
//! contexts/preemption, process-exit integration, IPC syscalls and a calibrated
//! clock service remain incomplete.

use core::arch::x86_64::__cpuid;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::user_copy::{copy_from_user, copy_to_user};

const IA32_EFER: u32 = 0xc000_0080;
const IA32_STAR: u32 = 0xc000_0081;
const IA32_LSTAR: u32 = 0xc000_0082;
const IA32_FMASK: u32 = 0xc000_0084;
const IA32_GS_BASE: u32 = 0xc000_0101;
const IA32_KERNEL_GS_BASE: u32 = 0xc000_0102;
const EFER_SCE: u64 = 1;
const MAX_LOG_BYTES: usize = 4096;
const ENOSYS: i64 = 3;
const EINVAL: i64 = 1;
const EFAULT: i64 = 2;
const ENOTSUP: i64 = 7;
const SCHEDULED_KERNEL_THREAD_CAPACITY: usize = crate::vm_layout::TASK_STACK_CAPACITY;
const BOOTSTRAP_THREAD_ID: usize = SCHEDULED_KERNEL_THREAD_CAPACITY;
const ENTRY_STACK_COUNT: usize = SCHEDULED_KERNEL_THREAD_CAPACITY + 1;
const ENTRY_STACK_BYTES: usize = 48 * 1024;

#[repr(C)]
struct SyscallCpuLocal {
    user_rsp: u64,
    syscall_stack_top: u64,
    in_user_context: u64,
    active_thread_id: u64,
}

#[repr(C, align(16))]
struct SyscallStack([u8; ENTRY_STACK_BYTES]);

static mut CPU_LOCAL: SyscallCpuLocal = SyscallCpuLocal {
    user_rsp: 0,
    syscall_stack_top: 0,
    in_user_context: 0,
    active_thread_id: BOOTSTRAP_THREAD_ID as u64,
};
/// Assembly-visible selector for per-thread CPL3 runner/exit frames. It is
/// changed only alongside the active entry stack with local interrupts off.
#[no_mangle]
static mut QOSYS_ACTIVE_THREAD_ID: u64 = BOOTSTRAP_THREAD_ID as u64;
static mut SYSCALL_STACKS: [SyscallStack; ENTRY_STACK_COUNT] =
    [const { SyscallStack([0; ENTRY_STACK_BYTES]) }; ENTRY_STACK_COUNT];
static HHDM_OFFSET: AtomicU64 = AtomicU64::new(0);
pub static FAST_SYSCALL_COUNT: AtomicU64 = AtomicU64::new(0);
pub static USER_LOG_SYSCALL_COUNT: AtomicU64 = AtomicU64::new(0);
// SYSCALL entry classification belongs to the scheduled thread. The CPU-local
// copy below is selected on each context switch for the assembly fast path.
static THREAD_USER_CONTEXT: [AtomicU64; ENTRY_STACK_COUNT] =
    [const { AtomicU64::new(0) }; ENTRY_STACK_COUNT];
static FAST_SYSCALL_THREAD_COUNTS: [AtomicU64; ENTRY_STACK_COUNT] =
    [const { AtomicU64::new(0) }; ENTRY_STACK_COUNT];
static STALE_HANDLE_CLOSE_THREAD_COUNTS: [AtomicU64; ENTRY_STACK_COUNT] =
    [const { AtomicU64::new(0) }; ENTRY_STACK_COUNT];
static ENTRY_STACK_MISMATCHES: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
pub(crate) struct FastSyscallFrame {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    r11: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    rdi: u64,
    rsi: u64,
    rbp: u64,
    rdx: u64,
    rcx: u64,
    rbx: u64,
    rax: u64,
}

unsafe fn write_msr(msr: u32, value: u64) {
    core::arch::asm!(
        "wrmsr",
        in("ecx") msr,
        in("eax") value as u32,
        in("edx") (value >> 32) as u32,
        options(nomem, nostack, preserves_flags)
    );
}

unsafe fn read_msr(msr: u32) -> u64 {
    let low: u32;
    let high: u32;
    core::arch::asm!(
        "rdmsr",
        in("ecx") msr,
        out("eax") low,
        out("edx") high,
        options(nomem, nostack, preserves_flags)
    );
    ((high as u64) << 32) | low as u64
}

/// Install the x86-64 fast entry. Called with IF=0 after the kernel GDT and
/// user descriptors are loaded, before any CPL3 code executes.
pub unsafe fn initialize(hhdm_offset: u64) -> Result<(), &'static str> {
    let flags: u64;
    core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
    if flags & (1 << 9) != 0 || hhdm_offset == 0 || hhdm_offset & 0xfff != 0 {
        return Err("fast syscall setup requires IF=0 and a valid HHDM offset");
    }
    let maximum = __cpuid(0x8000_0000).eax;
    if maximum < 0x8000_0001 || __cpuid(0x8000_0001).edx & (1 << 11) == 0 {
        return Err("processor does not advertise SYSCALL/SYSRET support");
    }

    let local = core::ptr::addr_of_mut!(CPU_LOCAL);
    let stack = core::ptr::addr_of_mut!(SYSCALL_STACKS[BOOTSTRAP_THREAD_ID]);
    let stack_top = (*stack).0.as_mut_ptr().add((*stack).0.len()) as u64;
    (*local).user_rsp = 0;
    (*local).syscall_stack_top = stack_top & !0xf;
    (*local).in_user_context = 0;
    (*local).active_thread_id = BOOTSTRAP_THREAD_ID as u64;
    QOSYS_ACTIVE_THREAD_ID = BOOTSTRAP_THREAD_ID as u64;
    crate::interrupts::set_privilege_stack_top((*local).syscall_stack_top)?;
    HHDM_OFFSET.store(hhdm_offset, Ordering::Release);

    let efer = read_msr(IA32_EFER);
    write_msr(IA32_EFER, efer | EFER_SCE);
    // Kernel CS=0x08, SS=0x10; user CS=0x23, SS=0x1b.
    // SYSRET derives user selectors from STAR[63:48] as base+16/base+8.
    write_msr(IA32_STAR, (0x13_u64 << 48) | (0x08_u64 << 32));
    write_msr(IA32_LSTAR, qosys_fast_syscall_entry as *const () as u64);
    // Clear TF, IF and DF on entry. SYSRET returns with reserved bit 1 only
    // in this bring-up slice; user interrupt delivery is not yet enabled.
    let fmask = (1 << 8) | (1 << 9) | (1 << 10);
    write_msr(IA32_FMASK, fmask);
    write_msr(IA32_GS_BASE, 0);
    write_msr(IA32_KERNEL_GS_BASE, local as u64);
    if read_msr(IA32_EFER) & EFER_SCE == 0
        || read_msr(IA32_LSTAR) != qosys_fast_syscall_entry as *const () as u64
        || read_msr(IA32_STAR) != (0x13_u64 << 48) | (0x08_u64 << 32)
        || read_msr(IA32_FMASK) != fmask
        || read_msr(IA32_GS_BASE) != 0
        || read_msr(IA32_KERNEL_GS_BASE) != local as u64
    {
        return Err("fast syscall MSR readback mismatch");
    }
    Ok(())
}

/// Select the private kernel entry stack used by SYSCALL and TSS.RSP0 for a
/// scheduled kernel thread. This is single-core bring-up state; callers must
/// switch it with local interrupts disabled and must not reclaim the stack.
pub(crate) unsafe fn activate_thread_entry_stack(thread_id: usize) -> Result<(), &'static str> {
    let flags: u64;
    core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
    if flags & (1 << 9) != 0 || thread_id >= SCHEDULED_KERNEL_THREAD_CAPACITY {
        return Err("thread entry-stack activation requires IF=0 and a valid thread id");
    }
    let stack = core::ptr::addr_of_mut!(SYSCALL_STACKS[thread_id]);
    let stack_top = (*stack).0.as_mut_ptr().add((*stack).0.len()) as u64 & !0xf;
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).syscall_stack_top = stack_top;
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).active_thread_id = thread_id as u64;
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).in_user_context =
        THREAD_USER_CONTEXT[thread_id].load(Ordering::Acquire);
    QOSYS_ACTIVE_THREAD_ID = thread_id as u64;
    crate::interrupts::set_privilege_stack_top(stack_top)?;
    Ok(())
}

pub(crate) unsafe fn activate_bootstrap_entry_stack() -> Result<(), &'static str> {
    let flags: u64;
    core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
    if flags & (1 << 9) != 0 {
        return Err("bootstrap entry-stack activation requires IF=0");
    }
    let stack = core::ptr::addr_of_mut!(SYSCALL_STACKS[BOOTSTRAP_THREAD_ID]);
    let stack_top = (*stack).0.as_mut_ptr().add((*stack).0.len()) as u64 & !0xf;
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).syscall_stack_top = stack_top;
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).active_thread_id = BOOTSTRAP_THREAD_ID as u64;
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).in_user_context =
        THREAD_USER_CONTEXT[BOOTSTRAP_THREAD_ID].load(Ordering::Acquire);
    QOSYS_ACTIVE_THREAD_ID = BOOTSTRAP_THREAD_ID as u64;
    crate::interrupts::set_privilege_stack_top(stack_top)?;
    Ok(())
}

pub(crate) fn thread_entry_stack_top(thread_id: usize) -> Option<u64> {
    if thread_id >= ENTRY_STACK_COUNT {
        return None;
    }
    unsafe {
        let stack = core::ptr::addr_of_mut!(SYSCALL_STACKS[thread_id]);
        Some((*stack).0.as_mut_ptr().add((*stack).0.len()) as u64 & !0xf)
    }
}

pub(crate) fn active_thread_id() -> usize {
    unsafe { core::ptr::addr_of!(QOSYS_ACTIVE_THREAD_ID).read_volatile() as usize }
}

pub(crate) fn thread_syscall_count(thread_id: usize) -> Option<u64> {
    FAST_SYSCALL_THREAD_COUNTS
        .get(thread_id)
        .map(|count| count.load(Ordering::Acquire))
}

pub(crate) fn stale_handle_close_count(thread_id: usize) -> Option<u64> {
    STALE_HANDLE_CLOSE_THREAD_COUNTS
        .get(thread_id)
        .map(|count| count.load(Ordering::Acquire))
}

pub(crate) fn thread_entry_contract_passes(
    first_user_thread: usize,
    second_user_thread: usize,
) -> bool {
    let Some(first_stack) = thread_entry_stack_top(first_user_thread) else {
        return false;
    };
    let Some(second_stack) = thread_entry_stack_top(second_user_thread) else {
        return false;
    };
    let Some(bootstrap_stack) = thread_entry_stack_top(BOOTSTRAP_THREAD_ID) else {
        return false;
    };
    let active = unsafe { (*core::ptr::addr_of!(CPU_LOCAL)).active_thread_id } as usize;
    let active_asm = unsafe { core::ptr::addr_of!(QOSYS_ACTIVE_THREAD_ID).read() as usize };
    let first_runner_rsp = unsafe {
        core::ptr::addr_of!(crate::interrupts::QOSYS_USER_KERNEL_RSP)
            .cast::<u64>()
            .add(first_user_thread)
            .read()
    };
    let second_runner_rsp = unsafe {
        core::ptr::addr_of!(crate::interrupts::QOSYS_USER_KERNEL_RSP)
            .cast::<u64>()
            .add(second_user_thread)
            .read()
    };
    let first_task_stack = crate::vm_layout::task_stack_base(first_user_thread);
    let second_task_stack = crate::vm_layout::task_stack_base(second_user_thread);
    let runner_rsp_owned = match (first_task_stack, second_task_stack) {
        (Some(first_base), Some(second_base)) => {
            let first_end = first_base + crate::vm_layout::TASK_STACK_SIZE;
            let second_end = second_base + crate::vm_layout::TASK_STACK_SIZE;
            first_runner_rsp > first_base
                && first_runner_rsp < first_end
                && second_runner_rsp > second_base
                && second_runner_rsp < second_end
                && first_runner_rsp != second_runner_rsp
        }
        _ => false,
    };
    first_stack != second_stack
        && first_stack != bootstrap_stack
        && second_stack != bootstrap_stack
        && thread_syscall_count(first_user_thread).unwrap_or(0) > 0
        && thread_syscall_count(second_user_thread).unwrap_or(0) > 0
        && ENTRY_STACK_MISMATCHES.load(Ordering::Acquire) == 0
        && active == BOOTSTRAP_THREAD_ID
        && active_asm == active
        && runner_rsp_owned
        && unsafe { thread_user_context_slots_pass(first_user_thread, second_user_thread) }
        && crate::interrupts::privilege_stack_top() == bootstrap_stack
}

unsafe fn thread_user_context_slots_pass(first_thread: usize, second_thread: usize) -> bool {
    let flags: u64;
    core::arch::asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
    if flags & (1 << 9) != 0
        || first_thread >= SCHEDULED_KERNEL_THREAD_CAPACITY
        || second_thread >= SCHEDULED_KERNEL_THREAD_CAPACITY
        || first_thread == second_thread
        || active_thread_id() != BOOTSTRAP_THREAD_ID
    {
        return false;
    }

    let first = &THREAD_USER_CONTEXT[first_thread];
    let second = &THREAD_USER_CONTEXT[second_thread];
    let first_original = first.load(Ordering::Acquire);
    let second_original = second.load(Ordering::Acquire);
    let passed = (|| {
        first.store(1, Ordering::Release);
        second.store(0, Ordering::Release);
        activate_thread_entry_stack(first_thread).ok()?;
        let first_selected_user = (*core::ptr::addr_of!(CPU_LOCAL)).in_user_context == 1;

        activate_thread_entry_stack(second_thread).ok()?;
        let second_selected_kernel = (*core::ptr::addr_of!(CPU_LOCAL)).in_user_context == 0;

        second.store(1, Ordering::Release);
        activate_thread_entry_stack(second_thread).ok()?;
        let second_selected_user = (*core::ptr::addr_of!(CPU_LOCAL)).in_user_context == 1;

        activate_thread_entry_stack(first_thread).ok()?;
        let first_restored_user = (*core::ptr::addr_of!(CPU_LOCAL)).in_user_context == 1;
        Some(
            first_selected_user
                && second_selected_kernel
                && second_selected_user
                && first_restored_user,
        )
    })()
    .unwrap_or(false);

    first.store(first_original, Ordering::Release);
    second.store(second_original, Ordering::Release);
    let bootstrap_restored =
        activate_bootstrap_entry_stack().is_ok() && active_thread_id() == BOOTSTRAP_THREAD_ID;
    passed && bootstrap_restored
}

pub(crate) unsafe fn mark_user_context() {
    let thread_id = active_thread_id();
    if let Some(context) = THREAD_USER_CONTEXT.get(thread_id) {
        context.store(1, Ordering::Release);
        (*core::ptr::addr_of_mut!(CPU_LOCAL)).in_user_context = 1;
    } else {
        (*core::ptr::addr_of_mut!(CPU_LOCAL)).in_user_context = 0;
    }
}

pub(crate) unsafe fn clear_user_context() {
    let thread_id = active_thread_id();
    if let Some(context) = THREAD_USER_CONTEXT.get(thread_id) {
        context.store(0, Ordering::Release);
    }
    (*core::ptr::addr_of_mut!(CPU_LOCAL)).in_user_context = 0;
}

fn write_u16(output: &mut [u8], offset: usize, value: u16) {
    output[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn write_u32(output: &mut [u8], offset: usize, value: u32) {
    output[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(output: &mut [u8], offset: usize, value: u64) {
    output[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn errno(code: i64) -> u64 {
    (-code) as u64
}

#[inline(never)]
unsafe fn dispatch_sys_log_write(root: u64, hhdm: u64, user_ptr: u64, length: u64) -> u64 {
    if length > MAX_LOG_BYTES as u64 {
        return errno(EINVAL);
    }
    let mut buffer = [0u8; MAX_LOG_BYTES];
    match copy_from_user(root, hhdm, user_ptr, &mut buffer[..length as usize]) {
        Ok(()) => {
            crate::serial_write_kernel_bytes(&buffer[..length as usize]);
            USER_LOG_SYSCALL_COUNT.fetch_add(1, Ordering::Relaxed);
            0
        }
        Err(_) => errno(EFAULT),
    }
}

/// Fast-entry dispatcher. The assembly frame is private to this entry and its
/// exact push order is mirrored by `FastSyscallFrame`.
#[no_mangle]
pub unsafe extern "C" fn qosys_fast_syscall_dispatch(frame: *mut FastSyscallFrame) -> u64 {
    let frame = &mut *frame;
    FAST_SYSCALL_COUNT.fetch_add(1, Ordering::Relaxed);
    let thread_id = (*core::ptr::addr_of!(CPU_LOCAL)).active_thread_id as usize;
    if thread_id >= ENTRY_STACK_COUNT
        || (*core::ptr::addr_of!(CPU_LOCAL)).syscall_stack_top
            != crate::interrupts::privilege_stack_top()
    {
        ENTRY_STACK_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    } else {
        FAST_SYSCALL_THREAD_COUNTS[thread_id].fetch_add(1, Ordering::Relaxed);
    }
    let root = crate::page_table::active_root();
    let hhdm = HHDM_OFFSET.load(Ordering::Acquire);
    let syscall_number = frame.rax;
    crate::scheduler::trace_g7_syscall_progress(thread_id, syscall_number, 0, 0);
    let result = match frame.rax {
        // SYS_ABI_INFO: fixed little-endian wire layout, never native struct ABI.
        1 => {
            let mut info = [0u8; 24];
            write_u32(&mut info, 0, 24);
            write_u16(&mut info, 4, 0);
            write_u16(&mut info, 6, 0);
            write_u32(&mut info, 8, 1 << 20);
            write_u32(&mut info, 12, 16);
            write_u64(&mut info, 16, 0);
            match copy_to_user(root, hhdm, frame.rdi, &info) {
                Ok(()) => 0,
                Err(_) => errno(EFAULT),
            }
        }
        // SYS_LOG_WRITE: copy all bytes before emitting any byte to COM1.
        2 => dispatch_sys_log_write(root, hhdm, frame.rdi, frame.rsi),
        // In this bounded bring-up fixture, SYS_PROC_EXIT enters the process
        // exit-pending state. The task returns only to its kernel cleanup path;
        // the APIC scheduler completes teardown after the next task switch.
        3 => {
            if frame.rdi > u32::MAX as u64 {
                frame.rax = errno(EINVAL) as u64;
                return 0;
            }
            let Some(exit_status) = crate::interrupts::user_exit_status_slot(active_thread_id())
            else {
                frame.rax = errno(ENOTSUP) as u64;
                return 0;
            };
            if !crate::scheduler::request_cpl3_exit_from_syscall(
                active_thread_id(),
                frame.rdi as u32,
            ) {
                frame.rax = errno(ENOTSUP) as u64;
                return 0;
            }
            exit_status.store(frame.rdi as u32 as u64, Ordering::Relaxed);
            frame.rax = 0;
            return 1;
        }
        // SYS_HANDLE_CLOSE: the runtime derives process ownership from the
        // active scheduler task and validates the handle's CLOSE right.
        4 => {
            match crate::scheduler::cpl3_close_handle_from_syscall(active_thread_id(), frame.rdi) {
                Ok(()) => 0,
                Err(error) => {
                    if error == 6 {
                        STALE_HANDLE_CLOSE_THREAD_COUNTS[thread_id].fetch_add(1, Ordering::AcqRel);
                    }
                    errno(error)
                }
            }
        }
        // SYS_IPC_SEND: the scheduler derives the sender process from the
        // active task; payload and transfer descriptors are copied before the
        // runtime performs its failure-atomic queue/capability transaction.
        5 => match crate::scheduler::cpl3_ipc_send_from_syscall(
            active_thread_id(),
            frame.rdi,
            frame.rsi,
            frame.rdx,
            frame.r10,
            frame.r8,
            root,
            hhdm,
        ) {
            Ok(()) => 0,
            Err(error) => errno(error),
        },
        // SYS_IPC_RECV supports poll (R9=0), indefinite blocking (R9=u64::MAX),
        // and monotonic HPET-backed relative timeout waits (0 < R9 < 2^63).
        // RDX/R10 carry the ABI's secondary results on both success and ENOSPC.
        6 => match crate::scheduler::cpl3_ipc_recv_from_syscall(
            active_thread_id(),
            frame.rdi,
            frame.rsi,
            frame.rdx,
            frame.r10,
            frame.r8,
            frame.r9,
            root,
            hhdm,
        ) {
            Ok((payload_bytes, received_handles)) => {
                frame.rdx = payload_bytes;
                frame.r10 = received_handles;
                0
            }
            Err((error, required_bytes, required_handles)) => {
                if error == 8 {
                    frame.rdx = required_bytes;
                    frame.r10 = required_handles;
                }
                errno(error)
            }
        },
        // SYS_HANDLE_TRANSFER atomically moves a caller-owned handle to the
        // requested active process, attenuating authority and rotating the
        // sender's handle generation. The runtime checks TRANSFER authority.
        7 => match crate::scheduler::cpl3_transfer_handle_from_syscall(
            active_thread_id(),
            frame.rdi,
            frame.rsi,
            frame.rdx,
        ) {
            Ok(new_handle) => {
                frame.rdx = new_handle;
                0
            }
            Err(error) => errno(error),
        },
        // SYS_CLOCK_READ: return 24-byte ClockInfoV0 for clock_id 0 or 1 from HPET.
        8 => {
            if frame.rdi != 0 && frame.rdi != 1 {
                errno(EINVAL)
            } else if let Some((ticks, frequency_hz)) =
                crate::acpi_clock::read_clock_ticks_and_frequency()
            {
                let mut info = [0u8; 24];
                write_u32(&mut info, 0, frame.rdi as u32);
                write_u32(&mut info, 4, 0);
                write_u64(&mut info, 8, ticks);
                write_u64(&mut info, 16, frequency_hz);
                match copy_to_user(root, hhdm, frame.rsi, &info) {
                    Ok(()) => 0,
                    Err(_) => errno(EFAULT),
                }
            } else {
                errno(ENOTSUP)
            }
        }
        _ => errno(ENOSYS),
    };
    crate::scheduler::trace_g7_syscall_progress(thread_id, syscall_number, 1, result);
    // SYSCALL saves the caller's RFLAGS in R11. Allow only IF to survive
    // SYSRET, and only for the scheduler-owned CPL3 path that has an APIC
    // interrupt frame and a task runner to resume. All other v0 calls return
    // with interrupts, TF and DF cleared.
    frame.r11 =
        if frame.r11 & (1 << 9) != 0 && crate::scheduler::cpl3_syscall_may_restore_if(thread_id) {
            2 | (1 << 9)
        } else {
            2
        };
    frame.rax = result;
    0
}

unsafe extern "C" {
    fn qosys_fast_syscall_entry();
}
