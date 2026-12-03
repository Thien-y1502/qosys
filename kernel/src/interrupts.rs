use core::arch::{asm, global_asm};
use core::sync::atomic::{AtomicU64, Ordering};

const IDT_ENTRIES: usize = 256;
const TIMER_VECTOR: usize = 32;
const BREAKPOINT_VECTOR: usize = 3;
const INVALID_OPCODE_VECTOR: usize = 6;
const PAGE_FAULT_VECTOR: usize = 14;
const SOFTWARE_TEST_VECTOR: usize = 128;
const IST_TEST_VECTOR: usize = 129;
const TSS_SELECTOR: u16 = 0x28;
const USER_RUNNER_CONTEXT_SLOTS: usize = crate::vm_layout::TASK_STACK_CAPACITY + 1;
// Dedicated bring-up window (PML4 slot 510), kept outside Limine's HHDM and
// the kernel image slot. This address must enter the eventual VM layout spec.
const APIC_MMIO_VIRTUAL: u64 = crate::vm_layout::APIC_MMIO_BASE;
#[no_mangle]
pub static QOSYS_TIMER_TICKS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_SOFTWARE_INTERRUPTS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_APIC_EOI_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_BREAKPOINT_TESTS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_INVALID_OPCODE_RECOVERIES: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_IST_TESTS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_IST_OBSERVED_RSP: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_GUARD_FAULT_EXPECTED_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_GUARD_FAULT_RESUME_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_GUARD_FAULT_RECOVERIES: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_SYSCALLS: AtomicU64 = AtomicU64::new(0);
static QOSYS_USER_EXIT_STATUS: [AtomicU64; USER_RUNNER_CONTEXT_SLOTS] =
    [const { AtomicU64::new(u64::MAX) }; USER_RUNNER_CONTEXT_SLOTS];
#[no_mangle]
pub static QOSYS_USER_FAULT_COUNT: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_FAULT_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_FAULT_ERROR: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_CONTAINED_FAULT_COUNT: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_CONTAINED_FAULT_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_CONTAINED_FAULT_ERROR: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_CONTAINED_FAULT_RIP: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_EXCEPTION_COUNT: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_EXCEPTION_VECTOR: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_EXCEPTION_ERROR: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_USER_EXCEPTION_RIP: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_USER_FAULT_EXPECTED_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_USER_FAULT_EXPECTED_ERROR_BITS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_USER_FAULT_ARMED: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub(crate) static mut QOSYS_USER_KERNEL_RSP: [u64; USER_RUNNER_CONTEXT_SLOTS] =
    [0; USER_RUNNER_CONTEXT_SLOTS];
#[no_mangle]
static mut QOSYS_USER_INTERRUPT_RSP: [u64; USER_RUNNER_CONTEXT_SLOTS] =
    [0; USER_RUNNER_CONTEXT_SLOTS];
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_low: u16,
    selector: u16,
    ist: u8,
    attributes: u8,
    offset_mid: u16,
    offset_high: u32,
    reserved: u32,
}

impl IdtEntry {
    const MISSING: Self = Self {
        offset_low: 0,
        selector: 0,
        ist: 0,
        attributes: 0,
        offset_mid: 0,
        offset_high: 0,
        reserved: 0,
    };

    fn interrupt_gate(handler: u64, selector: u16) -> Self {
        Self::interrupt_gate_with_ist(handler, selector, 0)
    }

    fn interrupt_gate_with_ist(handler: u64, selector: u16, ist: u8) -> Self {
        Self {
            offset_low: handler as u16,
            selector,
            ist: ist & 0x7,
            attributes: 0x8e,
            offset_mid: (handler >> 16) as u16,
            offset_high: (handler >> 32) as u32,
            reserved: 0,
        }
    }

    fn user_interrupt_gate(handler: u64, selector: u16) -> Self {
        Self {
            offset_low: handler as u16,
            selector,
            ist: 0,
            attributes: 0xee,
            offset_mid: (handler >> 16) as u16,
            offset_high: (handler >> 32) as u32,
            reserved: 0,
        }
    }
}

#[repr(C, packed)]
struct DescriptorTablePointer {
    limit: u16,
    base: u64,
}

#[repr(C, packed)]
struct TaskStateSegment {
    reserved0: u32,
    rsp: [u64; 3],
    reserved1: u64,
    ist: [u64; 7],
    reserved2: u64,
    reserved3: u16,
    iomap_base: u16,
}
const _: () = assert!(core::mem::size_of::<TaskStateSegment>() == 104);

#[repr(align(16))]
#[allow(dead_code)]
struct InterruptStack([u8; 4096]);
#[used]
#[link_section = ".bss"]
static mut DOUBLE_FAULT_STACK: InterruptStack = InterruptStack([0; 4096]);
#[used]
#[link_section = ".bss"]
static mut PRIVILEGE_STACK: InterruptStack = InterruptStack([0; 4096]);
#[used]
#[link_section = ".data"]
static mut TSS: TaskStateSegment = TaskStateSegment {
    reserved0: 0,
    rsp: [0; 3],
    reserved1: 0,
    ist: [0; 7],
    reserved2: 0,
    reserved3: 0,
    iomap_base: core::mem::size_of::<TaskStateSegment>() as u16,
};
// LTR marks the TSS descriptor busy, so the GDT must be writable.
#[used]
#[link_section = ".data"]
static mut GDT: [u64; 7] = [
    0,
    0x00af_9b00_0000_ffff,
    0x00cf_9300_0000_ffff,
    0x00cf_f200_0000_ffff,
    0x00af_fa00_0000_ffff,
    0,
    0,
];
#[used]
#[link_section = ".data"]
static mut IDT: [IdtEntry; IDT_ENTRIES] = [IdtEntry::MISSING; IDT_ENTRIES];
#[used]
#[link_section = ".data"]
static mut IDT_POINTER: DescriptorTablePointer = DescriptorTablePointer {
    limit: (core::mem::size_of::<[IdtEntry; IDT_ENTRIES]>() - 1) as u16,
    base: 0,
};

global_asm!(
    ".global qosys_unhandled_interrupt",
    "qosys_unhandled_interrupt:",
    "cli",
    "2:",
    "hlt",
    "jmp 2b",
    ".global qosys_timer_interrupt",
    "qosys_timer_interrupt:",
    "cld",
    "push rax",
    "push rbx",
    "push rcx",
    "push rdx",
    "push rbp",
    "push rsi",
    "push rdi",
    "push r8",
    "push r9",
    "push r10",
    "push r11",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    // Common tick accounting and EOI use only GPRs. If scheduling is active,
    // the legacy x87/SSE image is saved before calling Rust dispatch below.
    "lock inc qword ptr [rip + QOSYS_TIMER_TICKS]",
    "mov rdx, qword ptr [rip + QOSYS_APIC_EOI_ADDRESS]",
    "mov dword ptr [rdx], 0",
    "cmp qword ptr [rip + QOSYS_PREEMPTIVE_ACTIVE], 0",
    "je .Lqosys_timer_restore_current",
    // Save the interrupted task's legacy x87/SSE state before Rust dispatch.
    "mov rdx, qword ptr [rip + QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS]",
    "fxsave64 [rdx]",
    // Keep the interrupted task's full saved frame intact while calling the
    // single-core scheduler with a System V aligned temporary call frame.
    "mov r12, rsp",
    "and rsp, -16",
    "mov rdi, r12",
    "call qosys_preemptive_timer_dispatch",
    "mov rsp, r12",
    // The dispatcher points this at the selected task or saved coordinator.
    "mov rdx, qword ptr [rip + QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS]",
    "fxrstor64 [rdx]",
    "mov r13, rax",
    // Bit 2 requests an address-space transition. Install the destination
    // stack first: it may be absent from the current process root.
    "test r13, 4",
    "jz .Lqosys_timer_restore_select",
    "and r13, -5",
    "mov rsp, r13",
    "mov rax, qword ptr [rip + QOSYS_PREEMPTIBLE_NEXT_ROOT]",
    "test rax, rax",
    "jz qosys_unhandled_interrupt",
    "mov cr3, rax",
    "mov r13, rsp",
    ".Lqosys_timer_restore_select:",
    "test r13, 1",
    "jnz .Lqosys_timer_restore_iret",
    "test r13, 2",
    "jnz .Lqosys_timer_restore_task_sti",
    "and r13, -4",
    "mov rsp, r13",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
    ".Lqosys_timer_restore_task_sti:",
    "and r13, -4",
    "mov rsp, r13",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "sti",
    "ret",
    ".Lqosys_timer_restore_iret:",
    "and r13, -4",
    "mov rsp, r13",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "pop rbp",
    "pop rdx",
    "pop rcx",
    "pop rbx",
    "pop rax",
    "iretq",
    ".Lqosys_timer_restore_current:",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "pop rbp",
    "pop rdx",
    "pop rcx",
    "pop rbx",
    "pop rax",
    "iretq",
    ".global qosys_breakpoint_interrupt",
    "qosys_breakpoint_interrupt:",
    "cld",
    "push rax",
    "lock inc qword ptr [rip + QOSYS_BREAKPOINT_TESTS]",
    "pop rax",
    "iretq",
    ".global qosys_user_divide_error_interrupt",
    "qosys_user_divide_error_interrupt:",
    // #DE has no hardware error code: RIP, CS, RFLAGS, RSP, SS.
    "mov rax, qword ptr [rsp + 8]",
    "and rax, 3",
    "cmp rax, 3",
    "jne qosys_unhandled_interrupt",
    "mov rax, qword ptr [rsp]",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_RIP], rax",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_ERROR], 0",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_VECTOR], 0",
    "lock inc qword ptr [rip + QOSYS_USER_EXCEPTION_COUNT]",
    "jmp qosys_user_mode_resume",
    ".global qosys_invalid_opcode_test_interrupt",
    "qosys_invalid_opcode_test_interrupt:",
    // #UD in the synchronous CPL3 fixture discards that user frame and returns
    // to its kernel runner. Kernel #UD retains the narrow UD2 self-test fixup.
    "push rax",
    "mov rax, qword ptr [rsp + 16]",
    "and rax, 3",
    "cmp rax, 3",
    "jne .Lqosys_kernel_invalid_opcode",
    "mov rax, qword ptr [rsp + 8]",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_RIP], rax",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_ERROR], 0",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_VECTOR], 6",
    "lock inc qword ptr [rip + QOSYS_USER_EXCEPTION_COUNT]",
    "jmp qosys_user_mode_resume",
    ".Lqosys_kernel_invalid_opcode:",
    "pop rax",
    // #UD has no error code. Advance exactly over the controlled UD2.
    "add qword ptr [rsp], 2",
    "lock inc qword ptr [rip + QOSYS_INVALID_OPCODE_RECOVERIES]",
    "iretq",
    ".global qosys_user_general_protection_interrupt",
    "qosys_user_general_protection_interrupt:",
    // #GP pushes an error code before the privilege-transition frame.
    "mov rax, qword ptr [rsp + 16]",
    "and rax, 3",
    "cmp rax, 3",
    "jne qosys_unhandled_interrupt",
    "mov rax, qword ptr [rsp + 8]",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_RIP], rax",
    "mov rax, qword ptr [rsp]",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_ERROR], rax",
    "mov qword ptr [rip + QOSYS_USER_EXCEPTION_VECTOR], 13",
    "lock inc qword ptr [rip + QOSYS_USER_EXCEPTION_COUNT]",
    "jmp qosys_user_mode_resume",
    ".global qosys_ist_test_interrupt",
    "qosys_ist_test_interrupt:",
    "cld",
    "push rax",
    "mov rax, rsp",
    "mov qword ptr [rip + QOSYS_IST_OBSERVED_RSP], rax",
    "lock inc qword ptr [rip + QOSYS_IST_TESTS]",
    "pop rax",
    "iretq",
    ".global qosys_guard_page_fault_probe",
    "qosys_guard_page_fault_probe:",
    "mov qword ptr [rip + QOSYS_GUARD_FAULT_EXPECTED_ADDRESS], rdi",
    "lea rax, [rip + .Lqosys_guard_fault_resume]",
    "mov qword ptr [rip + QOSYS_GUARD_FAULT_RESUME_ADDRESS], rax",
    "mov rax, qword ptr [rdi]",
    ".Lqosys_guard_fault_resume:",
    "ret",
    ".global qosys_user_mode_enter",
    "qosys_user_mode_enter:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov rax, qword ptr [rip + QOSYS_ACTIVE_THREAD_ID]",
    "shl rax, 3",
    "lea rcx, [rip + QOSYS_USER_KERNEL_RSP]",
    "mov qword ptr [rcx + rax], rsp",
    "push 0x1b",
    "push rsi",
    "pushfq",
    "pop rax",
    // All user entries clear IOPL, TF and DF. IF is opt-in only for the
    // scheduler-owned CPL3 timer-preemption smoke.
    "and rax, 0xffffffffffffc9ff",
    "test rdx, rdx",
    "jz 9f",
    "or rax, 0x200",
    "9:",
    "push rax",
    "push 0x23",
    "push rdi",
    "iretq",
    ".global qosys_user_mode_resume",
    "qosys_user_mode_resume:",
    // Returning from CPL3 can leave data selectors null because the user
    // descriptors are not valid at CPL0. Restore the kernel selectors before
    // returning into Rust code.
    "mov ax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov fs, ax",
    "mov gs, ax",
    "mov rax, qword ptr [rip + QOSYS_ACTIVE_THREAD_ID]",
    "shl rax, 3",
    "lea rcx, [rip + QOSYS_USER_KERNEL_RSP]",
    "mov rsp, qword ptr [rcx + rax]",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
    ".global qosys_user_syscall_exit_resume",
    "qosys_user_syscall_exit_resume:",
    // The int-0x80 fixture records a complete interrupt frame and restores
    // its callee-saved kernel registers before runner resume.
    "mov rdx, qword ptr [rip + QOSYS_ACTIVE_THREAD_ID]",
    "shl rdx, 3",
    "lea rcx, [rip + QOSYS_USER_INTERRUPT_RSP]",
    "mov rax, qword ptr [rcx + rdx]",
    "mov rbx, qword ptr [rax + 104]",
    "mov rbp, qword ptr [rax + 80]",
    "mov r13, qword ptr [rax + 16]",
    "mov r14, qword ptr [rax + 8]",
    "mov r15, qword ptr [rax]",
    "mov r12, qword ptr [rax + 24]",
    "jmp qosys_user_mode_resume",
    ".global qosys_user_syscall_interrupt",
    "qosys_user_syscall_interrupt:",
    "cld",
    "push rax",
    "push rbx",
    "push rcx",
    "push rdx",
    "push rbp",
    "push rsi",
    "push rdi",
    "push r8",
    "push r9",
    "push r10",
    "push r11",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov r12, rsp",
    "and rsp, -16",
    "mov rdi, r12",
    "call qosys_user_syscall_dispatch",
    "mov rsp, r12",
    "test rax, rax",
    "jnz .Lqosys_user_syscall_exit",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "pop rbp",
    "pop rdx",
    "pop rcx",
    "pop rbx",
    "pop rax",
    "iretq",
    ".Lqosys_user_syscall_exit:",
    // This controlled self-test exits by abandoning the user interrupt frame
    // and restoring the saved kernel call stack. Production task exit needs a
    // scheduler-owned context switch and does not use this trampoline.
    "mov rax, qword ptr [rip + QOSYS_ACTIVE_THREAD_ID]",
    "shl rax, 3",
    "lea rcx, [rip + QOSYS_USER_INTERRUPT_RSP]",
    "mov qword ptr [rcx + rax], rsp",
    "jmp qosys_user_syscall_exit_resume",
    ".global qosys_fast_syscall_entry",
    "qosys_fast_syscall_entry:",
    // SYSCALL installs kernel CS before branching and does not switch RSP.
    // The per-context flag distinguishes user calls; SWAPGS selects entry data.
    // Save user RSP on this thread's private syscall stack and restore GS_BASE=0
    // immediately so voluntary blocking switches inside syscalls preserve the
    // kernel GS invariant across all threads and timer interrupts.
    "swapgs",
    "cmp qword ptr gs:[16], 1",
    "jne .Lqosys_fast_syscall_bad_gs",
    "mov qword ptr gs:[16], 0",
    "mov qword ptr gs:[0], rsp",
    "mov rsp, qword ptr gs:[8]",
    "push qword ptr gs:[0]",
    "swapgs",
    "cld",
    "push rax",
    "push rbx",
    "push rcx",
    "push rdx",
    "push rbp",
    "push rsi",
    "push rdi",
    "push r8",
    "push r9",
    "push r10",
    "push r11",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov r12, rsp",
    "and rsp, -16",
    "mov rdi, r12",
    "call qosys_fast_syscall_dispatch",
    "mov rsp, r12",
    "test rax, rax",
    "jnz qosys_fast_syscall_exit_resume",
    // RCX is the user continuation; R11 contains only IF when the dispatcher
    // admitted scheduler-owned CPL3 preemption, otherwise the sanitized v0=2.
    "mov rcx, qword ptr [rsp + 96]",
    "mov r11, qword ptr [rsp + 32]",
    "mov rbx, qword ptr [rsp + 104]",
    "mov rbp, qword ptr [rsp + 80]",
    "mov rdx, qword ptr [rsp + 88]",
    "mov rsi, qword ptr [rsp + 72]",
    "mov rdi, qword ptr [rsp + 64]",
    "mov r8, qword ptr [rsp + 56]",
    "mov r9, qword ptr [rsp + 48]",
    "mov r10, qword ptr [rsp + 40]",
    "mov r13, qword ptr [rsp + 16]",
    "mov r14, qword ptr [rsp + 8]",
    "mov r15, qword ptr [rsp]",
    "mov rax, qword ptr [rsp + 112]",
    "mov r12, qword ptr [rsp + 24]",
    "swapgs",
    "mov qword ptr gs:[16], 1",
    "mov rsp, qword ptr [rsp + 120]",
    "swapgs",
    "sysretq",
    ".global qosys_fast_syscall_exit_resume",
    "qosys_fast_syscall_exit_resume:",
    "mov rax, qword ptr [rip + QOSYS_ACTIVE_THREAD_ID]",
    "shl rax, 3",
    "lea rcx, [rip + QOSYS_USER_KERNEL_RSP]",
    "mov rsp, qword ptr [rcx + rax]",
    "jmp qosys_user_mode_resume",
    ".Lqosys_fast_syscall_bad_gs:",
    "swapgs",
    "cli",
    ".Lqosys_fast_syscall_bad_gs_halt:",
    "hlt",
    "jmp .Lqosys_fast_syscall_bad_gs_halt",
    ".global qosys_guard_page_fault_test_interrupt",
    "qosys_guard_page_fault_test_interrupt:",
    "push rax",
    "test qword ptr [rsp + 24], 3",
    "jnz .Lqosys_user_page_fault",
    // Ring-0 guard probe: exact armed non-present read only.
    "mov rax, cr2",
    "cmp rax, qword ptr [rip + QOSYS_GUARD_FAULT_EXPECTED_ADDRESS]",
    "jne qosys_unhandled_interrupt",
    "cmp qword ptr [rsp + 8], 0",
    "jne qosys_unhandled_interrupt",
    "mov rax, qword ptr [rip + QOSYS_GUARD_FAULT_RESUME_ADDRESS]",
    "test rax, rax",
    "jz qosys_unhandled_interrupt",
    "mov qword ptr [rsp + 16], rax",
    "lock inc qword ptr [rip + QOSYS_GUARD_FAULT_RECOVERIES]",
    "pop rax",
    "add rsp, 8",
    "iretq",
    ".Lqosys_user_page_fault:",
    // Only an explicitly armed, exact-address, matching-low-bits CPL3 probe
    // may return to its kernel test runner. Other user page faults fail-stop.
    "cmp qword ptr [rip + QOSYS_USER_FAULT_ARMED], 1",
    "jne .Lqosys_user_fault_contain",
    "mov rax, cr2",
    "cmp rax, qword ptr [rip + QOSYS_USER_FAULT_EXPECTED_ADDRESS]",
    "jne .Lqosys_user_fault_contain",
    "mov rax, qword ptr [rsp + 8]",
    "and rax, 7",
    "cmp rax, qword ptr [rip + QOSYS_USER_FAULT_EXPECTED_ERROR_BITS]",
    "jne .Lqosys_user_fault_contain",
    "mov qword ptr [rip + QOSYS_USER_FAULT_ARMED], 0",
    "mov rax, cr2",
    "mov qword ptr [rip + QOSYS_USER_FAULT_ADDRESS], rax",
    "mov rax, qword ptr [rsp + 8]",
    "mov qword ptr [rip + QOSYS_USER_FAULT_ERROR], rax",
    "lock inc qword ptr [rip + QOSYS_USER_FAULT_COUNT]",
    "jmp qosys_user_mode_resume",
    ".Lqosys_user_fault_contain:",
    // An unexpected/mismatched CPL3 #PF terminates the current synchronous
    // user fixture and returns to its saved kernel runner. Kernel #PFs never
    // reach this branch because the CPL check above selected the ring-3 path.
    "mov qword ptr [rip + QOSYS_USER_FAULT_ARMED], 0",
    "mov rax, cr2",
    "mov qword ptr [rip + QOSYS_USER_CONTAINED_FAULT_ADDRESS], rax",
    "mov rax, qword ptr [rsp + 8]",
    "mov qword ptr [rip + QOSYS_USER_CONTAINED_FAULT_ERROR], rax",
    "mov rax, qword ptr [rsp + 16]",
    "mov qword ptr [rip + QOSYS_USER_CONTAINED_FAULT_RIP], rax",
    "lock inc qword ptr [rip + QOSYS_USER_CONTAINED_FAULT_COUNT]",
    "jmp qosys_user_mode_resume",
);

unsafe extern "C" {
    fn qosys_unhandled_interrupt();
    fn qosys_timer_interrupt();
    fn qosys_user_syscall_interrupt();
    fn qosys_breakpoint_interrupt();
    fn qosys_user_divide_error_interrupt();
    fn qosys_invalid_opcode_test_interrupt();
    fn qosys_user_general_protection_interrupt();
    fn qosys_ist_test_interrupt();
    fn qosys_guard_page_fault_test_interrupt();
    fn qosys_guard_page_fault_probe(address: u64);
    fn qosys_user_mode_enter(user_rip: u64, user_rsp: u64, user_interrupts: u64);
}

pub(crate) unsafe fn enter_user_mode(user_rip: u64, user_rsp: u64) {
    unsafe {
        crate::syscall::mark_user_context();
        qosys_user_mode_enter(user_rip, user_rsp, 0);
        crate::syscall::clear_user_context();
    }
}

/// Enter CPL3 with maskable interrupts enabled. Only the bounded scheduler
/// preemption fixture may use this; production user return is not implemented.
pub(crate) unsafe fn enter_user_mode_preemptible(user_rip: u64, user_rsp: u64) {
    unsafe {
        crate::syscall::mark_user_context();
        qosys_user_mode_enter(user_rip, user_rsp, 1);
        crate::syscall::clear_user_context();
    }
}

pub(crate) fn arm_user_page_fault(address: u64, error_low_bits: u64) -> Result<(), &'static str> {
    if error_low_bits > 7 || QOSYS_USER_FAULT_ARMED.load(Ordering::Acquire) != 0 {
        return Err("user page-fault probe is invalid or another probe remains armed");
    }
    QOSYS_USER_FAULT_EXPECTED_ADDRESS.store(address, Ordering::Relaxed);
    QOSYS_USER_FAULT_EXPECTED_ERROR_BITS.store(error_low_bits, Ordering::Relaxed);
    QOSYS_USER_FAULT_ARMED.store(1, Ordering::Release);
    Ok(())
}

pub(crate) fn user_page_fault_probe_disarmed() -> bool {
    QOSYS_USER_FAULT_ARMED.load(Ordering::Acquire) == 0
}

pub(crate) fn user_exit_status_slot(thread_id: usize) -> Option<&'static AtomicU64> {
    QOSYS_USER_EXIT_STATUS.get(thread_id)
}

pub(crate) fn user_exit_status_address(thread_id: usize) -> Option<u64> {
    QOSYS_USER_EXIT_STATUS
        .get(thread_id)
        .map(|slot| slot as *const AtomicU64 as u64)
}

pub(crate) fn user_exit_status_isolation_self_test() -> bool {
    let Some(first) = user_exit_status_slot(0) else {
        return false;
    };
    let Some(second) = user_exit_status_slot(2) else {
        return false;
    };
    let first_original = first.load(Ordering::Relaxed);
    let second_original = second.load(Ordering::Relaxed);
    first.store(0x5153_0001, Ordering::Relaxed);
    second.store(0x5153_0002, Ordering::Relaxed);
    let isolated = first.load(Ordering::Relaxed) == 0x5153_0001
        && second.load(Ordering::Relaxed) == 0x5153_0002;
    first.store(first_original, Ordering::Relaxed);
    second.store(second_original, Ordering::Relaxed);
    isolated
}

#[no_mangle]
pub extern "C" fn qosys_user_syscall_dispatch(saved_registers: u64) -> u64 {
    // GPR push frame is r15..rax (15 words), followed by RIP, CS and RFLAGS.
    // On CPL3 entry the processor additionally pushed RSP and SS.
    unsafe {
        let registers = saved_registers as *mut u64;
        let saved_cs = registers.add(16).read();
        if saved_cs & 3 == 0 {
            QOSYS_SOFTWARE_INTERRUPTS.fetch_add(1, Ordering::Relaxed);
            return 0;
        }
        let Some(exit_status) = user_exit_status_slot(crate::syscall::active_thread_id()) else {
            return 1;
        };
        if saved_cs != 0x23 {
            exit_status.store(u64::MAX - 1, Ordering::Relaxed);
            return 1;
        }
        let number = registers.add(14).read();
        match number {
            1 => {
                QOSYS_USER_SYSCALLS.fetch_add(1, Ordering::Relaxed);
                registers.add(14).write(0x514f_5359);
                0
            }
            2 => {
                exit_status.store(0, Ordering::Relaxed);
                1
            }
            3 => {
                exit_status.store(3, Ordering::Relaxed);
                1
            }
            _ => {
                exit_status.store(number, Ordering::Relaxed);
                1
            }
        }
    }
}

/// Recover one deliberately triggered supervisor read from an unmapped guard
/// page. All unexpected #PFs still enter the fail-stop handler.
pub unsafe fn guard_page_fault_self_test(address: u64) -> Result<(), &'static str> {
    let flags: u64;
    asm!("pushfq", "pop {}", out(reg) flags, options(nomem));
    if flags & (1 << 9) != 0 {
        return Err("guard-page fault probe requires interrupts disabled");
    }
    QOSYS_GUARD_FAULT_RECOVERIES.store(0, Ordering::Relaxed);
    QOSYS_GUARD_FAULT_EXPECTED_ADDRESS.store(0, Ordering::Relaxed);
    QOSYS_GUARD_FAULT_RESUME_ADDRESS.store(0, Ordering::Relaxed);
    qosys_guard_page_fault_probe(address);
    if QOSYS_GUARD_FAULT_RECOVERIES.load(Ordering::Relaxed) != 1
        || QOSYS_GUARD_FAULT_EXPECTED_ADDRESS.load(Ordering::Relaxed) != address
        || QOSYS_GUARD_FAULT_RESUME_ADDRESS.load(Ordering::Relaxed) == 0
    {
        return Err("controlled guard-page #PF did not recover exactly once");
    }
    Ok(())
}

fn tss_descriptor(base: u64, limit: u32) -> (u64, u64) {
    let low = (limit as u64 & 0xffff)
        | ((base & 0x00ff_ffff) << 16)
        | (0x89_u64 << 40)
        | (((limit as u64 >> 16) & 0x0f) << 48)
        | (((base >> 24) & 0xff) << 56);
    (low, base >> 32)
}

/// Install kernel-owned segmentation and interrupt descriptor tables and
/// verify an IDT software-interrupt round trip before enabling devices.
pub unsafe fn install_descriptor_tables() -> Result<(), &'static str> {
    let tss_address = core::ptr::addr_of!(TSS) as u64;
    let tss_limit = (core::mem::size_of::<TaskStateSegment>() - 1) as u32;
    let (tss_low, tss_high) = tss_descriptor(tss_address, tss_limit);
    core::ptr::addr_of_mut!(TSS.rsp[0]).write_unaligned(
        core::ptr::addr_of!(PRIVILEGE_STACK) as u64 + core::mem::size_of::<InterruptStack>() as u64,
    );
    core::ptr::addr_of_mut!(TSS.ist[0]).write_unaligned(
        core::ptr::addr_of!(DOUBLE_FAULT_STACK) as u64
            + core::mem::size_of::<InterruptStack>() as u64,
    );
    core::ptr::addr_of_mut!(GDT[5]).write(tss_low);
    core::ptr::addr_of_mut!(GDT[6]).write(tss_high);
    let gdt_pointer = DescriptorTablePointer {
        limit: (core::mem::size_of::<[u64; 7]>() - 1) as u16,
        base: core::ptr::addr_of!(GDT) as u64,
    };
    asm!("lgdt [{}]", in(reg) &gdt_pointer, options(readonly, nostack, preserves_flags));
    // Reload CS and the data selectors so no future interrupt depends on
    // Limine's bootloader-reclaimable GDT.
    asm!(
        "push 0x08",
        "lea rax, [rip + 2f]",
        "push rax",
        "retfq",
        "2:",
        "mov ax, 0x10",
        "mov ds, ax",
        "mov es, ax",
        "mov ss, ax",
        "mov fs, ax",
        "mov gs, ax",
        out("rax") _,
        options(preserves_flags)
    );
    asm!("ltr ax", in("ax") TSS_SELECTOR, options(nomem, nostack, preserves_flags));

    let idt = core::ptr::addr_of_mut!(IDT);
    for entry in &mut *idt {
        *entry =
            IdtEntry::interrupt_gate(qosys_unhandled_interrupt as *const () as usize as u64, 0x08);
    }
    (*idt)[TIMER_VECTOR] =
        IdtEntry::interrupt_gate(qosys_timer_interrupt as *const () as usize as u64, 0x08);
    (*idt)[0] = IdtEntry::interrupt_gate(
        qosys_user_divide_error_interrupt as *const () as usize as u64,
        0x08,
    );
    (*idt)[SOFTWARE_TEST_VECTOR] = IdtEntry::user_interrupt_gate(
        qosys_user_syscall_interrupt as *const () as usize as u64,
        0x08,
    );
    (*idt)[BREAKPOINT_VECTOR] = IdtEntry::interrupt_gate(
        qosys_breakpoint_interrupt as *const () as usize as u64,
        0x08,
    );
    (*idt)[INVALID_OPCODE_VECTOR] = IdtEntry::interrupt_gate(
        qosys_invalid_opcode_test_interrupt as *const () as usize as u64,
        0x08,
    );
    (*idt)[13] = IdtEntry::interrupt_gate(
        qosys_user_general_protection_interrupt as *const () as usize as u64,
        0x08,
    );
    (*idt)[PAGE_FAULT_VECTOR] = IdtEntry::interrupt_gate(
        qosys_guard_page_fault_test_interrupt as *const () as usize as u64,
        0x08,
    );
    // Double fault remains fail-stop; IST1 only guarantees a dedicated entry stack.
    (*idt)[8] = IdtEntry::interrupt_gate_with_ist(
        qosys_unhandled_interrupt as *const () as usize as u64,
        0x08,
        1,
    );
    (*idt)[IST_TEST_VECTOR] = IdtEntry::interrupt_gate_with_ist(
        qosys_ist_test_interrupt as *const () as usize as u64,
        0x08,
        1,
    );
    core::ptr::addr_of_mut!(IDT_POINTER.base).write_unaligned(idt as u64);
    let idt_pointer = core::ptr::addr_of!(IDT_POINTER);
    asm!("lidt [{}]", in(reg) idt_pointer, options(readonly, nostack, preserves_flags));

    QOSYS_SOFTWARE_INTERRUPTS.store(0, Ordering::Relaxed);
    asm!("int 0x80", options(nomem, nostack));
    if QOSYS_SOFTWARE_INTERRUPTS.load(Ordering::Relaxed) != 1 {
        return Err("IDT software-interrupt round trip failed");
    }
    QOSYS_BREAKPOINT_TESTS.store(0, Ordering::Relaxed);
    asm!("int3", options(nomem, nostack));
    if QOSYS_BREAKPOINT_TESTS.load(Ordering::Relaxed) != 1 {
        return Err("breakpoint exception round trip failed");
    }
    QOSYS_INVALID_OPCODE_RECOVERIES.store(0, Ordering::Relaxed);
    asm!("ud2", options(nomem, nostack));
    if QOSYS_INVALID_OPCODE_RECOVERIES.load(Ordering::Relaxed) != 1 {
        return Err("controlled invalid-opcode recovery failed");
    }
    QOSYS_IST_TESTS.store(0, Ordering::Relaxed);
    QOSYS_IST_OBSERVED_RSP.store(0, Ordering::Relaxed);
    asm!("int 0x81", options(nomem, nostack));
    let observed_rsp = QOSYS_IST_OBSERVED_RSP.load(Ordering::Relaxed);
    let stack_start = core::ptr::addr_of!(DOUBLE_FAULT_STACK) as u64;
    let stack_end = stack_start + core::mem::size_of::<InterruptStack>() as u64;
    if QOSYS_IST_TESTS.load(Ordering::Relaxed) != 1
        || observed_rsp < stack_start
        || observed_rsp >= stack_end
    {
        return Err("IST stack selection round trip failed");
    }
    Ok(())
}

/// Arm the Limine-initialised xAPIC local timer and verify three periodic
/// interrupts. This is a QEMU bring-up check, not a calibrated clock.
/// Point TSS.RSP0 at the current thread's bounded kernel entry stack.
///
/// # Safety
/// The address must be the aligned top of a mapped supervisor writable/NX
/// stack that remains owned for as long as the thread can enter from CPL3.
pub(crate) unsafe fn set_privilege_stack_top(stack_top: u64) -> Result<(), &'static str> {
    let flags: u64;
    asm!("pushfq; pop {}", out(reg) flags, options(nomem, preserves_flags));
    if flags & (1 << 9) != 0 || stack_top == 0 || stack_top & 0xf != 0 {
        return Err("TSS.RSP0 update requires IF=0 and a nonzero 16-byte-aligned stack top");
    }
    core::ptr::addr_of_mut!(TSS.rsp[0]).write_unaligned(stack_top);
    if core::ptr::addr_of!(TSS.rsp[0]).read_unaligned() != stack_top {
        return Err("TSS.RSP0 readback mismatch");
    }
    Ok(())
}

pub(crate) fn privilege_stack_top() -> u64 {
    unsafe { core::ptr::addr_of!(TSS.rsp[0]).read_unaligned() }
}

pub unsafe fn apic_timer_smoke(hhdm_offset: u64, root_physical: u64) -> Result<u64, &'static str> {
    const IA32_APIC_BASE: u32 = 0x1b;
    const APIC_ENABLE: u64 = 1 << 11;
    const X2APIC_ENABLE: u64 = 1 << 10;
    let low: u32;
    let high: u32;
    asm!("rdmsr", in("ecx") IA32_APIC_BASE, out("eax") low, out("edx") high, options(nomem, nostack, preserves_flags));
    let apic_base_msr = ((high as u64) << 32) | low as u64;
    if apic_base_msr & X2APIC_ENABLE != 0 {
        return Err(
            "Limine handed off with x2APIC enabled; xAPIC MMIO smoke does not support that mode",
        );
    }
    if apic_base_msr & APIC_ENABLE == 0 {
        return Err("local APIC is not enabled at handoff");
    }
    let apic_physical = apic_base_msr & 0x000f_ffff_ffff_f000;
    let apic_virtual = APIC_MMIO_VIRTUAL;
    if apic_virtual & 0xfff != 0 {
        return Err("invalid APIC MMIO virtual address");
    }
    let mapping = match crate::page_table::lookup(root_physical, apic_virtual, hhdm_offset) {
        Ok(mapping) => mapping,
        Err(crate::page_table::PageTableError::MissingEntry) => {
            crate::page_table::map_mmio_page(
                root_physical,
                apic_virtual,
                apic_physical,
                hhdm_offset,
            )
            .map_err(|error| match error {
                crate::page_table::PageTableError::AddressOverflow => {
                    "APIC MMIO map failed: address overflow"
                }
                crate::page_table::PageTableError::MisalignedTable => {
                    "APIC MMIO map failed: misaligned page-table frame"
                }
                crate::page_table::PageTableError::OutOfFrames => {
                    "APIC MMIO map failed: page-table frame allocation exhausted"
                }
                crate::page_table::PageTableError::AlreadyMapped => {
                    "APIC MMIO map failed: target virtual page already mapped"
                }
                crate::page_table::PageTableError::NonCanonicalAddress => {
                    "APIC MMIO map failed: noncanonical virtual address"
                }
                crate::page_table::PageTableError::UnalignedAddress => {
                    "APIC MMIO map failed: unaligned address"
                }
                crate::page_table::PageTableError::PhysicalAddressOutOfRange => {
                    "APIC MMIO map failed: physical address out of range"
                }
                crate::page_table::PageTableError::NonExecutableUnsupported => {
                    "APIC MMIO map failed: NX is not enabled"
                }
                crate::page_table::PageTableError::LargePageConflict => {
                    "APIC MMIO map failed: existing large-page conflict"
                }
                crate::page_table::PageTableError::PermissionConflict => {
                    "APIC MMIO map failed: effective page permissions did not match"
                }
                crate::page_table::PageTableError::FrameLifecycle => {
                    "APIC MMIO map failed: page-table frame lifetime invariant"
                }
                crate::page_table::PageTableError::InvalidLargePage => {
                    "APIC MMIO map failed: invalid large-page entry"
                }
                _ => "APIC MMIO map failed: page-table consistency check",
            })?;
            crate::page_table::lookup(root_physical, apic_virtual, hhdm_offset)
                .map_err(|_| "APIC MMIO mapping was not visible after installation")?
        }
        Err(_) => return Err("APIC MMIO address could not be resolved in the active root"),
    };
    if mapping.physical_page != apic_physical
        || !mapping.writable
        || mapping.user
        || mapping.executable
        || !mapping.write_through
        || !mapping.cache_disable
    {
        return Err("local APIC MMIO mapping has unexpected physical address or permissions");
    }

    // Keep APIC programming atomic with respect to local interrupts, then
    // restore the caller's IF state on every exit from the active probe.
    let incoming_rflags: u64;
    asm!("pushfq; pop {}", out(reg) incoming_rflags, options(preserves_flags));
    asm!("cli", options(nomem, nostack));

    let apic = apic_virtual as *mut u32;
    const APIC_SVR: usize = 0x0f0 / 4;
    const APIC_LVT_TIMER: usize = 0x320 / 4;
    const APIC_TIMER_DIVIDE: usize = 0x3e0 / 4;
    const APIC_TIMER_INITIAL: usize = 0x380 / 4;
    const APIC_EOI: usize = 0x0b0 / 4;

    // Limine promises the APIC is software-enabled and masks its LVT entries.
    // Fail closed if that handoff state is not present; this probe owns and
    // leaves the local timer masked/stopped when it returns.
    let svr = apic.add(APIC_SVR).read_volatile();
    let previous_lvt = apic.add(APIC_LVT_TIMER).read_volatile();
    let previous_divide = apic.add(APIC_TIMER_DIVIDE).read_volatile();
    if svr & (1 << 8) == 0 {
        if incoming_rflags & (1 << 9) != 0 {
            asm!("sti", options(nomem, nostack));
        }
        return Err("local APIC software-enable handoff state is absent");
    }
    if previous_lvt & (1 << 16) == 0 {
        if incoming_rflags & (1 << 9) != 0 {
            asm!("sti", options(nomem, nostack));
        }
        return Err("local APIC timer handoff state is unexpectedly unmasked");
    }
    let previous_eoi_address = QOSYS_APIC_EOI_ADDRESS.load(Ordering::Acquire);
    QOSYS_APIC_EOI_ADDRESS.store(apic_virtual + (APIC_EOI * 4) as u64, Ordering::Release);
    QOSYS_TIMER_TICKS.store(0, Ordering::Relaxed);
    apic.add(APIC_TIMER_DIVIDE).write_volatile(0x3);
    apic.add(APIC_LVT_TIMER)
        .write_volatile(TIMER_VECTOR as u32 | (1 << 17));
    apic.add(APIC_TIMER_INITIAL).write_volatile(1_000_000);

    let mut budget = 100_000_000_u32;
    while QOSYS_TIMER_TICKS.load(Ordering::Relaxed) < 3 && budget != 0 {
        asm!("sti; pause", options(nomem, nostack));
        budget -= 1;
    }
    asm!("cli", options(nomem, nostack));
    apic.add(APIC_TIMER_INITIAL).write_volatile(0);
    apic.add(APIC_LVT_TIMER)
        .write_volatile(previous_lvt | (1 << 16));
    apic.add(APIC_TIMER_DIVIDE).write_volatile(previous_divide);
    QOSYS_APIC_EOI_ADDRESS.store(previous_eoi_address, Ordering::Release);
    let ticks = QOSYS_TIMER_TICKS.load(Ordering::Relaxed);
    let timer_is_masked = apic.add(APIC_LVT_TIMER).read_volatile() & (1 << 16) != 0;
    let timer_is_stopped = apic.add(APIC_TIMER_INITIAL).read_volatile() == 0;
    let divide_restored = apic.add(APIC_TIMER_DIVIDE).read_volatile() == previous_divide;
    if incoming_rflags & (1 << 9) != 0 {
        asm!("sti", options(nomem, nostack));
    }
    if ticks < 3 || !timer_is_masked || !timer_is_stopped || !divide_restored {
        return Err("local APIC timer delivery or cleanup read-back failed");
    }
    Ok(ticks)
}

/// Exercise APIC preemption, two event waiters, and timer wake from the idle loop.
/// This remains a single-core kernel-task smoke, not a user-process scheduler.
pub unsafe fn apic_timer_preemption_smoke(
    hhdm_offset: u64,
    root_physical: u64,
) -> Result<
    (
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
        bool,
    ),
    &'static str,
> {
    const IA32_APIC_BASE: u32 = 0x1b;
    const APIC_ENABLE: u64 = 1 << 11;
    const X2APIC_ENABLE: u64 = 1 << 10;
    const APIC_LVT_TIMER: usize = 0x320 / 4;
    const APIC_TIMER_DIVIDE: usize = 0x3e0 / 4;
    const APIC_TIMER_INITIAL: usize = 0x380 / 4;
    const APIC_EOI: usize = 0x0b0 / 4;

    let saved_flags: u64;
    asm!("pushfq; pop {}", out(reg) saved_flags, options(preserves_flags));
    if saved_flags & (1 << 9) != 0 {
        return Err("APIC preemption smoke requires IF=0 at entry");
    }

    let low: u32;
    let high: u32;
    asm!("rdmsr", in("ecx") IA32_APIC_BASE, out("eax") low, out("edx") high, options(nomem, nostack, preserves_flags));
    let apic_base_msr = ((high as u64) << 32) | low as u64;
    if apic_base_msr & X2APIC_ENABLE != 0 || apic_base_msr & APIC_ENABLE == 0 {
        return Err("APIC preemption smoke requires enabled xAPIC mode");
    }
    let apic_physical = apic_base_msr & 0x000f_ffff_ffff_f000;
    let mapping = crate::page_table::lookup(root_physical, APIC_MMIO_VIRTUAL, hhdm_offset)
        .map_err(|_| "APIC preemption MMIO mapping is unavailable")?;
    if mapping.physical_page != apic_physical
        || !mapping.writable
        || mapping.user
        || mapping.executable
        || !mapping.write_through
        || !mapping.cache_disable
    {
        return Err("APIC preemption MMIO mapping permissions are invalid");
    }

    let apic = APIC_MMIO_VIRTUAL as *mut u32;
    let previous_lvt = apic.add(APIC_LVT_TIMER).read_volatile();
    let previous_divide = apic.add(APIC_TIMER_DIVIDE).read_volatile();
    let previous_initial = apic.add(APIC_TIMER_INITIAL).read_volatile();
    if previous_lvt & (1 << 16) == 0 || previous_initial != 0 {
        return Err("APIC timer is not in the expected masked/stopped handoff state");
    }

    let previous_eoi_address = QOSYS_APIC_EOI_ADDRESS.load(Ordering::Acquire);
    QOSYS_APIC_EOI_ADDRESS.store(APIC_MMIO_VIRTUAL + (APIC_EOI * 4) as u64, Ordering::Release);
    QOSYS_TIMER_TICKS.store(0, Ordering::Relaxed);
    crate::scheduler::QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
    apic.add(APIC_TIMER_DIVIDE).write_volatile(0x3);
    apic.add(APIC_LVT_TIMER)
        .write_volatile(TIMER_VECTOR as u32 | (1 << 17) | (1 << 16));
    // This is an uncalibrated tick source for the bounded scheduler fixture.
    apic.add(APIC_TIMER_INITIAL).write_volatile(1_000_000);
    apic.add(APIC_LVT_TIMER)
        .write_volatile(TIMER_VECTOR as u32 | (1 << 17));

    let scheduler_result = crate::scheduler::timer_preemption_smoke();
    asm!("cli", options(nomem, nostack));
    crate::scheduler::QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
    apic.add(APIC_TIMER_INITIAL).write_volatile(0);
    apic.add(APIC_LVT_TIMER)
        .write_volatile(previous_lvt | (1 << 16));
    apic.add(APIC_TIMER_DIVIDE).write_volatile(previous_divide);
    QOSYS_APIC_EOI_ADDRESS.store(previous_eoi_address, Ordering::Release);

    let masked = apic.add(APIC_LVT_TIMER).read_volatile() & (1 << 16) != 0;
    let stopped = apic.add(APIC_TIMER_INITIAL).read_volatile() == 0;
    let divided = apic.add(APIC_TIMER_DIVIDE).read_volatile() == previous_divide;
    let ticks = QOSYS_TIMER_TICKS.load(Ordering::Relaxed);
    if !masked || !stopped || !divided {
        return Err("APIC preemption timer cleanup read-back failed");
    }
    let (
        switches,
        progress0,
        progress1,
        progress2,
        progress3,
        fpu_errors,
        scheduler_errors,
        timer_wakeups,
        timeout_wakeups,
        idle_ticks,
        idle_wakeups,
        process_exit,
    ) = scheduler_result?;
    if ticks < 12
        || switches < 4
        || fpu_errors != 0
        || scheduler_errors != 0
        || timer_wakeups != 2
        || timeout_wakeups != 1
        || idle_ticks == 0
        || idle_wakeups != 1
    {
        return Err("APIC preemption smoke failed tick, switch, FPU, timer-wake or idle invariant");
    }
    if progress0 == 0 {
        return Err("APIC preemption smoke task 0 made no progress");
    }
    if progress1 == 0 {
        return Err("APIC preemption smoke task 1 made no progress");
    }
    if progress2 == 0 {
        return Err("APIC preemption smoke task 2 made no progress");
    }
    if progress3 == 0 {
        return Err("APIC preemption smoke task 3 made no progress");
    }
    Ok((
        ticks,
        switches,
        progress0,
        progress1,
        progress2,
        progress3,
        fpu_errors,
        scheduler_errors,
        timer_wakeups,
        timeout_wakeups,
        idle_ticks,
        idle_wakeups,
        process_exit,
    ))
}
