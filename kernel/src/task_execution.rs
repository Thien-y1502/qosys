//! Bounded, single-core ownership bundle for a prepared CPL3 task.
//!
//! Preparation does not publish a task to the run queue. The caller owns the
//! reservation until it either commits the fully prepared record or aborts
//! the record and then invalidates the reservation.

use core::arch::asm;

use crate::elf_loader::{self, LoadedImage, UserStack};
use crate::scheduler::TaskReservation;
use crate::sync::IrqSpinLock;
use crate::task_stack::TaskKernelStack;
use crate::vm_layout::{PAGE_SIZE, TASK_STACK_SIZE};

const USER_STACK_ARENA_TOP: u64 = 0x0000_7fff_ffff_f000;
pub(crate) const USER_STACK_PAGES: usize = crate::elf_loader::MAX_USER_STACK_PAGES;
const USER_STACK_STRIDE: u64 = (USER_STACK_PAGES as u64 + 1) * PAGE_SIZE;

#[repr(C, align(16))]
pub(crate) struct FpuState([u8; 512]);

impl FpuState {
    unsafe fn capture_current() -> Self {
        let mut state = Self([0; 512]);
        unsafe {
            asm!("fxsave64 [{}]", in(reg) state.0.as_mut_ptr(), options(nostack, preserves_flags))
        };
        state
    }
}

/// Process-owned ELF mappings. The process runtime separately owns `root`;
/// this object owns the image mappings attached to that root.
#[must_use = "dropping a mapped ProcessExecutionImage without unload leaks its ELF mappings"]
pub(crate) struct ProcessExecutionImage {
    process: u64,
    root: u64,
    image: LoadedImage,
}

impl ProcessExecutionImage {
    /// Load one process image into the process's active address space.
    ///
    /// # Safety
    /// The caller must have `root` active, IF disabled and exclusive VM
    /// mutation authority for the process.
    pub(crate) unsafe fn load(
        process: u64,
        root: u64,
        hhdm_offset: u64,
        bytes: &[u8],
    ) -> Result<Self, &'static str> {
        if process == 0 || unsafe { crate::page_table::active_root() } != root {
            return Err("process image requires its nonzero owner and active root");
        }
        let image = unsafe { elf_loader::load(bytes, root, hhdm_offset) }?;
        Ok(Self {
            process,
            root,
            image,
        })
    }

    pub(crate) fn process(&self) -> u64 {
        self.process
    }

    pub(crate) fn root(&self) -> u64 {
        self.root
    }

    pub(crate) fn entry(&self) -> u64 {
        self.image.entry()
    }

    pub(crate) fn remaining_page_count(&self) -> usize {
        self.image.remaining_page_count()
    }

    /// Unload only after all task records borrowing this process image have
    /// been aborted or reaped.
    pub(crate) unsafe fn unload(self, hhdm_offset: u64) -> Result<(), &'static str> {
        unsafe { self.image.unload(self.root, hhdm_offset) }
    }

    /// Retryable process-image teardown for the static task-record owner.
    ///
    /// # Safety
    /// The owning root must remain active and no task may execute from this
    /// image. Page-table mutation must be serialized.
    pub(crate) unsafe fn unload_retryable(
        &mut self,
        hhdm_offset: u64,
        fault: crate::elf_loader::ImageUnloadFault,
    ) -> Result<(), &'static str> {
        unsafe {
            self.image
                .unload_retryable_with_fault(self.root, hhdm_offset, fault)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PrepareFault {
    None,
    AfterUserStack,
    AfterKernelStack,
    AfterKernelStackMappedPage(usize),
    AfterInitialContext,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CleanupFault {
    None,
    AfterUserStackUnmap,
    AfterKernelStackFirstUnmap,
}

#[derive(Clone, Copy)]
pub(crate) struct InitialCpl3Context {
    pub(crate) instruction_pointer: u64,
    pub(crate) user_stack_pointer: u64,
    pub(crate) kernel_stack_top: u64,
    pub(crate) code_selector: u16,
    pub(crate) stack_selector: u16,
    pub(crate) rflags: u64,
}

/// Fully prepared but not yet runnable task resources. A record borrows its
/// process image so that the image/root cannot be unloaded while the task
/// retains user mappings; user and kernel stacks are task-owned.
#[must_use = "a prepared task must be committed or explicitly aborted"]
pub(crate) struct TaskExecutionRecord<'image> {
    reservation: TaskReservation,
    process_image: &'image ProcessExecutionImage,
    user_stack_page: u64,
    user_stack: UserStack,
    kernel_stack: TaskKernelStack,
    kernel_rsp: u64,
    fpu_state: FpuState,
    initial_context: InitialCpl3Context,
}

pub(crate) fn user_stack_page(slot: usize) -> Result<u64, &'static str> {
    let offset = (slot as u64)
        .checked_mul(USER_STACK_STRIDE)
        .ok_or("user stack slot arithmetic overflow")?;
    let slot_top = USER_STACK_ARENA_TOP
        .checked_sub(offset)
        .ok_or("user stack slot lies outside the reserved high user range")?;
    slot_top
        .checked_sub(USER_STACK_PAGES as u64 * PAGE_SIZE)
        .ok_or("user stack base lies outside the reserved high user range")
}

pub(crate) fn user_stack_guard(slot: usize) -> Result<u64, &'static str> {
    user_stack_page(slot)?
        .checked_sub(PAGE_SIZE)
        .ok_or("task user-stack guard address underflow")
}

unsafe fn release_user_stack(
    stack: &mut UserStack,
    root: u64,
    hhdm_offset: u64,
    fault: bool,
) -> Result<(), &'static str> {
    if stack.page() == 0 || stack.page_count() == 0 {
        return Ok(());
    }
    let mut frames = [0u64; USER_STACK_PAGES];
    let count = stack.page_count();
    for (index, slot) in frames.iter_mut().take(count).enumerate() {
        *slot = stack.frame_at(index).unwrap_or(0);
    }
    unsafe { stack.unload_retryable_with_fault(root, hhdm_offset, fault) }
        .map_err(|_| "task user-stack unmap failed; ownership retained for retry")?;
    for frame in frames.into_iter().take(count) {
        if frame != 0 && unsafe { crate::boot_frame_is_allocated(frame) } {
            return Err("task user-stack frame remained allocated after unmap");
        }
    }
    Ok(())
}

impl<'image> TaskExecutionRecord<'image> {
    /// Acquire task-private user/kernel stacks and context for an uncommitted
    /// generation-checked reservation. `fault` exposes deterministic
    /// post-acquisition rollback points for the live QEMU failure matrix.
    ///
    /// # Safety
    /// The process root must be active, IF disabled, and VM/scheduler mutation
    /// serialized on the single supported CPU.
    pub(crate) unsafe fn prepare(
        reservation: TaskReservation,
        process_image: &'image ProcessExecutionImage,
        hhdm_offset: u64,
        trampoline: u64,
        fault: PrepareFault,
    ) -> Result<Self, &'static str> {
        let root = process_image.root();
        let slot = reservation.slot();
        let flags: u64;
        unsafe { asm!("pushfq; pop {}", out(reg) flags, options(preserves_flags)) };
        if reservation.process() != process_image.process()
            || reservation.generation() == 0
            || unsafe { crate::page_table::active_root() } != root
            || flags & (1 << 9) != 0
            || slot >= crate::vm_layout::TASK_STACK_CAPACITY
        {
            return Err("task reservation, process image or execution context precondition failed");
        }

        let user_stack_page = user_stack_page(slot)?;
        let stack_guard = user_stack_guard(slot)?;
        if unsafe { crate::page_table::lookup(root, stack_guard, hhdm_offset) }
            != Err(crate::page_table::PageTableError::MissingEntry)
        {
            return Err("task user-stack guard page is already mapped");
        }
        let mut user_stack = unsafe {
            elf_loader::allocate_user_stack_pages(
                root,
                hhdm_offset,
                user_stack_page,
                USER_STACK_PAGES,
            )
        }?;
        if fault == PrepareFault::AfterUserStack {
            if unsafe { release_user_stack(&mut user_stack, root, hhdm_offset, false) }.is_err() {
                return Err("injected task preparation failure; user-stack rollback incomplete");
            }
            return Err("injected task preparation failure after user-stack acquisition");
        }

        let kernel_stack_result = match fault {
            PrepareFault::AfterKernelStackMappedPage(page) => unsafe {
                TaskKernelStack::allocate_with_fault(root, hhdm_offset, slot, Some(page))
            },
            _ => unsafe { TaskKernelStack::allocate(root, hhdm_offset, slot) },
        };
        let mut kernel_stack = match kernel_stack_result {
            Ok(stack) => stack,
            Err(_) => {
                if unsafe { release_user_stack(&mut user_stack, root, hhdm_offset, false) }.is_err()
                {
                    return Err("kernel-stack acquisition failed; user-stack rollback incomplete");
                }
                if matches!(fault, PrepareFault::AfterKernelStackMappedPage(_)) {
                    return Err(
                        "injected task preparation failure after kernel-stack page mapping",
                    );
                }
                return Err("could not acquire task-owned kernel stack");
            }
        };
        let kernel_rsp = match unsafe { kernel_stack.initialize_switch_frame(trampoline) } {
            Ok(rsp) => rsp,
            Err(_) => {
                let user_released =
                    unsafe { release_user_stack(&mut user_stack, root, hhdm_offset, false) }
                        .is_ok();
                let kernel_released =
                    unsafe { kernel_stack.release_unowned_retryable(root, hhdm_offset) }.is_ok();
                if !user_released || !kernel_released {
                    return Err("initial task context failed; stack rollback incomplete");
                }
                return Err("could not initialize task kernel switch frame");
            }
        };
        if fault == PrepareFault::AfterKernelStack {
            let user_released =
                unsafe { release_user_stack(&mut user_stack, root, hhdm_offset, false) }.is_ok();
            let kernel_released =
                unsafe { kernel_stack.release_unowned_retryable(root, hhdm_offset) }.is_ok();
            if !user_released || !kernel_released {
                return Err("injected task preparation failure; stack rollback incomplete");
            }
            return Err("injected task preparation failure after kernel-stack acquisition");
        }

        let fpu_state = unsafe { FpuState::capture_current() };
        let initial_context = InitialCpl3Context {
            instruction_pointer: process_image.entry(),
            user_stack_pointer: user_stack.stack_pointer(),
            kernel_stack_top: kernel_stack.top(),
            code_selector: 0x23,
            stack_selector: 0x1b,
            rflags: 0x202,
        };
        let record = Self {
            reservation,
            process_image,
            user_stack_page,
            user_stack,
            kernel_stack,
            kernel_rsp,
            fpu_state,
            initial_context,
        };
        if fault == PrepareFault::AfterInitialContext {
            let mut record = record;
            if unsafe { record.abort_retryable(hhdm_offset) }.is_err() {
                return Err("injected task preparation failure; context rollback incomplete");
            }
            return Err("injected task preparation failure after initial-context construction");
        }
        Ok(record)
    }

    pub(crate) fn reservation(&self) -> TaskReservation {
        self.reservation
    }

    pub(crate) fn process(&self) -> u64 {
        self.process_image.process()
    }

    pub(crate) fn user_stack_page(&self) -> u64 {
        self.user_stack_page
    }

    pub(crate) fn user_stack_frames(
        &self,
        hhdm_offset: u64,
    ) -> Result<[u64; USER_STACK_PAGES], &'static str> {
        let mut frames = [0u64; USER_STACK_PAGES];
        for (index, slot) in frames.iter_mut().enumerate() {
            let page = self.user_stack_page + index as u64 * PAGE_SIZE;
            *slot = unsafe {
                crate::page_table::lookup(self.process_image.root(), page, hhdm_offset)
                    .map(|mapping| mapping.physical_page)
                    .map_err(|_| "prepared task user-stack mapping is missing")?
            };
        }
        Ok(frames)
    }

    pub(crate) fn user_stack_frame(&self, hhdm_offset: u64) -> Result<u64, &'static str> {
        Ok(self.user_stack_frames(hhdm_offset)?[0])
    }

    pub(crate) fn kernel_stack(&self) -> &TaskKernelStack {
        &self.kernel_stack
    }

    pub(crate) fn kernel_rsp(&self) -> u64 {
        self.kernel_rsp
    }

    /// Initialize the scheduler's saved kernel stack pointer and FPU image
    /// before the corresponding reservation is published as runnable.
    pub(crate) fn install_initial_scheduler_context(
        &self,
        kernel_rsp: &mut u64,
        fpu_state: &mut [u8; 512],
    ) -> InitialCpl3Context {
        *kernel_rsp = self.kernel_rsp;
        fpu_state.copy_from_slice(&self.fpu_state.0);
        self.initial_context
    }

    pub(crate) fn scheduler_fpu_state_matches(&self, fpu_state: &[u8; 512]) -> bool {
        self.fpu_state.0 == *fpu_state
    }

    /// Copy the prepared FXSAVE64 image into scheduler-owned context storage
    /// before the task is published to the ready queue.
    pub(crate) fn initial_context(&self) -> InitialCpl3Context {
        self.initial_context
    }

    pub(crate) fn fpu_state_is_initialized(&self) -> bool {
        let control_word = u16::from_le_bytes([self.fpu_state.0[0], self.fpu_state.0[1]]);
        control_word != 0
    }

    fn resources_released(&self) -> bool {
        self.user_stack.page() == 0
            && self.kernel_stack.base() == 0
            && (0..crate::task_stack::STACK_PAGE_COUNT)
                .all(|page| self.kernel_stack.frame(page) == Some(0))
    }

    /// Retryable cleanup that keeps this record and any unreleased resource
    /// owners available to the caller when a teardown operation fails.
    ///
    /// # Safety
    /// The process root must remain active, local interrupts must be disabled,
    /// and no CPU may be executing this task or using its kernel stack.
    pub(crate) unsafe fn abort_retryable(&mut self, hhdm_offset: u64) -> Result<(), &'static str> {
        unsafe { self.release_owned_resources(hhdm_offset) }
    }

    /// Inject a one-shot post-unmap cleanup failure for the kernel smoke. The
    /// record remains borrowed and must be retried through `abort_retryable`.
    ///
    /// # Safety
    /// Same requirements as `abort_retryable`.
    pub(crate) unsafe fn abort_retryable_with_fault(
        &mut self,
        hhdm_offset: u64,
        fault: CleanupFault,
    ) -> Result<(), &'static str> {
        unsafe { self.release_owned_resources_with_fault(hhdm_offset, fault) }
    }

    unsafe fn release_owned_resources(&mut self, hhdm_offset: u64) -> Result<(), &'static str> {
        unsafe { self.release_owned_resources_with_fault(hhdm_offset, CleanupFault::None) }
    }

    unsafe fn release_owned_resources_with_fault(
        &mut self,
        hhdm_offset: u64,
        fault: CleanupFault,
    ) -> Result<(), &'static str> {
        let root = self.process_image.root();
        let user_released = unsafe {
            release_user_stack(
                &mut self.user_stack,
                root,
                hhdm_offset,
                fault == CleanupFault::AfterUserStackUnmap,
            )
        }
        .is_ok();
        let kernel_released = if fault == CleanupFault::AfterKernelStackFirstUnmap {
            unsafe {
                self.kernel_stack
                    .release_unowned_retryable_with_fault(root, hhdm_offset, true)
            }
        } else {
            unsafe {
                self.kernel_stack
                    .release_unowned_retryable(root, hhdm_offset)
            }
        }
        .is_ok();
        if !user_released || !kernel_released {
            return Err("task execution record could not release all owned stacks");
        }
        Ok(())
    }
}

/// Stable owner for process images and prepared/running task records. Both
/// arrays are fixed in place inside the global store: task records may borrow
/// an image slot for as long as the scheduler context is live, and teardown
/// removes the record before its owning image.
pub(crate) struct TaskExecutionRecordStore {
    images: [Option<ProcessExecutionImage>; crate::vm_layout::TASK_STACK_CAPACITY],
    records: [Option<TaskExecutionRecord<'static>>; crate::vm_layout::TASK_STACK_CAPACITY],
}

impl TaskExecutionRecordStore {
    const fn new() -> Self {
        Self {
            images: [const { None }; crate::vm_layout::TASK_STACK_CAPACITY],
            records: [const { None }; crate::vm_layout::TASK_STACK_CAPACITY],
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.images.iter().all(Option::is_none) && self.records.iter().all(Option::is_none)
    }

    pub(crate) fn install_image(
        &mut self,
        image: ProcessExecutionImage,
    ) -> Result<(), ProcessExecutionImage> {
        if self.image_for_process(image.process()).is_ok() {
            return Err(image);
        }
        let Some(slot) = self.images.iter_mut().find(|slot| slot.is_none()) else {
            return Err(image);
        };
        *slot = Some(image);
        Ok(())
    }

    pub(crate) fn image(&self) -> Result<&ProcessExecutionImage, &'static str> {
        let mut images = self.images.iter().filter_map(Option::as_ref);
        let image = images
            .next()
            .ok_or("task-record store has no process image")?;
        if images.next().is_some() {
            return Err("task-record store has multiple images; process token lookup required");
        }
        Ok(image)
    }

    pub(crate) fn image_for_process(
        &self,
        process: u64,
    ) -> Result<&ProcessExecutionImage, &'static str> {
        self.images
            .iter()
            .filter_map(Option::as_ref)
            .find(|image| image.process() == process)
            .ok_or("task-record store has no image for process")
    }

    pub(crate) fn remaining_image_pages(&self) -> Result<usize, &'static str> {
        Ok(self.image()?.remaining_page_count())
    }

    /// Store a prepared record whose borrow points into this globally static
    /// store. The caller must hold the store lock with local interrupts
    /// disabled, and must clear the record before moving or unloading image.
    ///
    /// # Safety
    /// `self` must be the one static `TASK_EXECUTION_RECORD_STORE`; its address
    /// must remain stable, and the record must be removed before the image.
    pub(crate) unsafe fn prepare_record(
        &mut self,
        reservation: TaskReservation,
        hhdm_offset: u64,
        trampoline: u64,
        fault: PrepareFault,
    ) -> Result<(), &'static str> {
        let slot = reservation.slot();
        if slot >= self.records.len() || self.records[slot].is_some() {
            return Err("task-record store already owns this task slot or slot is out of range");
        }
        let image_ptr = self
            .images
            .iter()
            .filter_map(Option::as_ref)
            .find(|image| image.process() == reservation.process())
            .ok_or("task-record store has no process image")?
            as *const ProcessExecutionImage;
        // SAFETY: guaranteed by the function contract and static store slot.
        let image: &'static ProcessExecutionImage = unsafe { &*image_ptr };
        let record = unsafe {
            TaskExecutionRecord::prepare(reservation, image, hhdm_offset, trampoline, fault)
        }?;
        self.records[slot] = Some(record);
        Ok(())
    }

    pub(crate) fn record(&self) -> Result<&TaskExecutionRecord<'static>, &'static str> {
        let mut records = self.records.iter().filter_map(Option::as_ref);
        let record = records
            .next()
            .ok_or("task-record store has no task record")?;
        if records.next().is_some() {
            return Err("task-record store has multiple records; task slot lookup required");
        }
        Ok(record)
    }

    pub(crate) fn record_for_slot(
        &self,
        slot: usize,
    ) -> Result<&TaskExecutionRecord<'static>, &'static str> {
        self.records
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or("task-record store has no record for task slot")
    }

    pub(crate) fn record_mut(&mut self) -> Result<&mut TaskExecutionRecord<'static>, &'static str> {
        let mut slots = self
            .records
            .iter()
            .enumerate()
            .filter_map(|(slot, record)| record.as_ref().map(|_| slot));
        let slot = slots.next().ok_or("task-record store has no task record")?;
        if slots.next().is_some() {
            return Err("task-record store has multiple records; task slot lookup required");
        }
        self.records[slot]
            .as_mut()
            .ok_or("task-record store record slot unexpectedly empty")
    }

    pub(crate) fn record_mut_for_slot(
        &mut self,
        slot: usize,
    ) -> Result<&mut TaskExecutionRecord<'static>, &'static str> {
        self.records
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or("task-record store has no record for task slot")
    }

    pub(crate) fn clear_released_record(&mut self) -> Result<(), &'static str> {
        let mut slots = self
            .records
            .iter()
            .enumerate()
            .filter_map(|(slot, record)| record.as_ref().map(|_| slot));
        let slot = slots.next().ok_or("task-record store has no task record")?;
        if slots.next().is_some() {
            return Err("task-record store has multiple records; task slot lookup required");
        }
        self.clear_released_record_for_slot(slot)
    }

    pub(crate) fn clear_released_record_for_slot(
        &mut self,
        slot: usize,
    ) -> Result<(), &'static str> {
        let Some(record) = self.records.get(slot).and_then(Option::as_ref) else {
            return Err("task-record store has no record for task slot");
        };
        if !record.resources_released() {
            return Err("task-record resources remain owned; record cannot be cleared");
        }
        self.records[slot] = None;
        Ok(())
    }

    /// Consume the image after the caller has completed all task cleanup and
    /// still has the owning process root active.
    ///
    /// # Safety
    /// No record may borrow the image and no task may be using its mappings.
    pub(crate) unsafe fn unload_image(&mut self, hhdm_offset: u64) -> Result<(), &'static str> {
        let process = self.image()?.process();
        unsafe { self.unload_image_for_process(process, hhdm_offset) }
    }

    /// # Safety
    /// Same requirements as `unload_image`.
    pub(crate) unsafe fn unload_image_with_fault(
        &mut self,
        hhdm_offset: u64,
        fault: crate::elf_loader::ImageUnloadFault,
    ) -> Result<(), &'static str> {
        let process = self.image()?.process();
        unsafe { self.unload_image_for_process_with_fault(process, hhdm_offset, fault) }
    }

    /// Unload one process image only after all records borrowing that image
    /// have been removed. Other process images and records remain in place.
    ///
    /// # Safety
    /// The owning root must be active and no task may execute from the image.
    pub(crate) unsafe fn unload_image_for_process(
        &mut self,
        process: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        unsafe {
            self.unload_image_for_process_with_fault(
                process,
                hhdm_offset,
                crate::elf_loader::ImageUnloadFault::None,
            )
        }
    }

    /// # Safety
    /// Same requirements as `unload_image_for_process`.
    pub(crate) unsafe fn unload_image_for_process_with_fault(
        &mut self,
        process: u64,
        hhdm_offset: u64,
        fault: crate::elf_loader::ImageUnloadFault,
    ) -> Result<(), &'static str> {
        if self
            .records
            .iter()
            .flatten()
            .any(|record| record.process() == process)
        {
            return Err("cannot unload process image while a task record borrows it");
        }
        let index = self
            .images
            .iter()
            .position(|image| {
                image
                    .as_ref()
                    .is_some_and(|image| image.process() == process)
            })
            .ok_or("task-record store has no image to unload for process")?;
        let image = self.images[index]
            .as_mut()
            .ok_or("task-record store process image slot unexpectedly empty")?;
        unsafe { image.unload_retryable(hhdm_offset, fault) }?;
        self.images[index] = None;
        Ok(())
    }
}

pub(crate) static TASK_EXECUTION_RECORD_STORE: IrqSpinLock<TaskExecutionRecordStore> =
    IrqSpinLock::new(TaskExecutionRecordStore::new());

const _: () = assert!(TASK_STACK_SIZE == 4 * PAGE_SIZE);
