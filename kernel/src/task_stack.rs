//! Bounded owner for supervisor-only kernel task stacks in the v0 VM layout.
//!
//! This module manages page mappings and initial allocator references. A
//! process may adopt the frames into capabilities; in that case the caller
//! must unmap after switching away and let the process reaper release them.

use crate::vm_layout::{self, PAGE_SIZE, TASK_STACK_SIZE};

pub(crate) const STACK_PAGE_COUNT: usize = (TASK_STACK_SIZE / PAGE_SIZE) as usize;
const _: () = assert!(TASK_STACK_SIZE % PAGE_SIZE == 0);

#[must_use = "dropping a mapped TaskStackSet without reaping it leaks its frames and mappings"]
pub(crate) struct TaskStackSet<const N: usize> {
    frames: [[u64; STACK_PAGE_COUNT]; N],
    bases: [u64; N],
}

/// One independently allocated task stack in its caller-selected VM slot.
#[must_use = "dropping a mapped TaskKernelStack without reaping it leaks its frames and mapping"]
pub(crate) struct TaskKernelStack(TaskStackSet<1>);

impl TaskKernelStack {
    /// Allocate one supervisor-writable/NX stack and its unmapped guard page.
    ///
    /// # Safety
    /// `root` must be the active page-table root; the caller must serialize VM
    /// mutation with local interrupts disabled and must not use this slot.
    pub(crate) unsafe fn allocate(
        root: u64,
        hhdm_offset: u64,
        slot: usize,
    ) -> Result<Self, &'static str> {
        Ok(Self(unsafe {
            TaskStackSet::allocate_at(root, hhdm_offset, slot)
        }?))
    }

    pub(crate) unsafe fn allocate_with_fault(
        root: u64,
        hhdm_offset: u64,
        slot: usize,
        fail_after_mapped_pages: Option<usize>,
    ) -> Result<Self, &'static str> {
        Ok(Self(unsafe {
            TaskStackSet::allocate_at_with_fault(root, hhdm_offset, slot, fail_after_mapped_pages)
        }?))
    }

    pub(crate) fn base(&self) -> u64 {
        self.0.bases[0]
    }

    pub(crate) fn top(&self) -> u64 {
        self.base() + TASK_STACK_SIZE
    }

    pub(crate) fn frame(&self, page: usize) -> Option<u64> {
        self.0.frame(0, page)
    }

    /// Build the initial frame consumed by `qosys_context_switch` at the top
    /// of this stack. The frame matches its restore order: r15, r14, r13, r12,
    /// rbp, rbx, then the return address.
    ///
    /// # Safety
    /// The stack must be mapped in the active root, exclusively owned by the
    /// caller, and not currently in use by a running task.
    pub(crate) unsafe fn initialize_switch_frame(
        &self,
        trampoline: u64,
    ) -> Result<u64, &'static str> {
        let frame_bytes = 7 * core::mem::size_of::<u64>() as u64;
        let top = self.top();
        let initial_rsp = top
            .checked_sub(frame_bytes)
            .ok_or("initial task context underflows its kernel stack")?;
        if trampoline == 0 || top & 0xf != 0 || initial_rsp >= top {
            return Err("initial task context has an invalid stack or trampoline");
        }
        let frame = initial_rsp as *mut u64;
        unsafe {
            for slot in 0..6 {
                frame.add(slot).write(0);
            }
            frame.add(6).write(trampoline);
        }
        Ok(initial_rsp)
    }

    /// Release only after the task has switched away from this stack.
    ///
    /// # Safety
    /// The root must remain active and no CPU may be executing on this stack.
    pub(crate) unsafe fn release_unowned(
        self,
        root: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        unsafe { self.0.release_unowned(root, hhdm_offset) }
    }

    /// Retryable task-stack release that leaves frame ownership in this
    /// object until the mapping and allocator references are gone.
    ///
    /// # Safety
    /// Same preconditions as `release_unowned`. The caller must retain this
    /// object and serialize retries so a partially released frame cannot be
    /// reallocated before the matching ownership state is reconciled.
    pub(crate) unsafe fn release_unowned_retryable(
        &mut self,
        root: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        unsafe { self.0.release_unowned_retryable(root, hhdm_offset) }
    }

    /// Self-test-only cleanup fault, raised after one stack mapping has been
    /// removed while its allocator owner reference is still retained.
    ///
    /// # Safety
    /// Same requirements as `release_unowned_retryable`.
    pub(crate) unsafe fn release_unowned_retryable_with_fault(
        &mut self,
        root: u64,
        hhdm_offset: u64,
        fail_after_first_unmap: bool,
    ) -> Result<(), &'static str> {
        unsafe {
            self.0
                .release_unowned_retryable_with_fault(root, hhdm_offset, fail_after_first_unmap)
        }
    }
}

impl<const N: usize> TaskStackSet<N> {
    pub(crate) fn frame(&self, task: usize, page: usize) -> Option<u64> {
        self.frames.get(task)?.get(page).copied()
    }

    pub(crate) fn base(&self, task: usize) -> Option<u64> {
        self.bases.get(task).copied()
    }

    pub(crate) fn into_parts(self) -> ([[u64; STACK_PAGE_COUNT]; N], [u64; N]) {
        (self.frames, self.bases)
    }

    /// Allocate and map N bounded supervisor-writable/NX stacks, leaving one
    /// unmapped lower guard page below each downward-growing stack.
    ///
    /// # Safety
    /// `root` must be the active page-table root because the pages are zeroed
    /// through their virtual addresses. The caller must run in the single-core
    /// kernel VM mutation context with local interrupts disabled, and no task
    /// may be using any stack index in the reservation during allocation.
    pub(crate) unsafe fn allocate(root: u64, hhdm_offset: u64) -> Result<Self, &'static str> {
        unsafe { Self::allocate_at(root, hhdm_offset, 0) }
    }

    /// Allocate `N` consecutive VM stack slots beginning at `first_slot`.
    ///
    /// # Safety
    /// Same requirements as `allocate`.
    pub(crate) unsafe fn allocate_at(
        root: u64,
        hhdm_offset: u64,
        first_slot: usize,
    ) -> Result<Self, &'static str> {
        unsafe { Self::allocate_at_with_fault(root, hhdm_offset, first_slot, None) }
    }

    /// Test-only partial-acquisition failure after one or more mapped stack
    /// pages. The helper verifies rollback against the exact acquired frames.
    ///
    /// # Safety
    /// Same requirements as `allocate_at`.
    pub(crate) unsafe fn allocate_at_with_fault(
        root: u64,
        hhdm_offset: u64,
        first_slot: usize,
        fail_after_mapped_pages: Option<usize>,
    ) -> Result<Self, &'static str> {
        if N == 0 || N > vm_layout::TASK_STACK_CAPACITY {
            return Err("task stack request exceeds the bounded VM reservation");
        }
        if first_slot
            .checked_add(N)
            .filter(|end| *end <= vm_layout::TASK_STACK_CAPACITY)
            .is_none()
        {
            return Err("task stack range exceeds the bounded VM reservation");
        }
        let mut set = Self {
            frames: [[0; STACK_PAGE_COUNT]; N],
            bases: [0; N],
        };
        for task in 0..N {
            let slot = first_slot + task;
            let Some(base) = vm_layout::task_stack_base(slot) else {
                if set.rollback(root, hhdm_offset).is_err() {
                    return Err("task-stack rollback failed after reservation error");
                }
                return Err("task stack virtual address is outside the reservation");
            };
            let Some(guard) = vm_layout::task_stack_guard(slot) else {
                if set.rollback(root, hhdm_offset).is_err() {
                    return Err("task-stack rollback failed after guard-address error");
                }
                return Err("task stack guard address underflow");
            };
            set.bases[task] = base;
            if crate::page_table::lookup(root, guard, hhdm_offset)
                != Err(crate::page_table::PageTableError::MissingEntry)
            {
                if set.rollback(root, hhdm_offset).is_err() {
                    return Err("task-stack rollback failed after mapped-guard collision");
                }
                return Err("task stack guard page was unexpectedly mapped");
            }
            for page in 0..STACK_PAGE_COUNT {
                let Some(address) = base.checked_add(page as u64 * PAGE_SIZE) else {
                    if set.rollback(root, hhdm_offset).is_err() {
                        return Err("task-stack rollback failed after address overflow");
                    }
                    return Err("task stack page address overflow");
                };
                if crate::page_table::lookup(root, address, hhdm_offset)
                    != Err(crate::page_table::PageTableError::MissingEntry)
                {
                    if set.rollback(root, hhdm_offset).is_err() {
                        return Err("task-stack rollback failed after virtual collision");
                    }
                    return Err("reserved task-stack virtual range is already mapped");
                }
                let frame = match crate::allocate_boot_frame() {
                    Ok(frame) => frame,
                    Err(_) => {
                        if set.rollback(root, hhdm_offset).is_err() {
                            return Err("task-stack rollback failed after frame exhaustion");
                        }
                        return Err("could not allocate a task-stack frame");
                    }
                };
                if crate::page_table::map_page(
                    root,
                    address,
                    frame,
                    hhdm_offset,
                    crate::page_table::MapFlags {
                        writable: true,
                        user: false,
                        executable: false,
                    },
                )
                .is_err()
                {
                    let _ = crate::boot_frame_release(frame);
                    if set.rollback(root, hhdm_offset).is_err() {
                        return Err("task-stack rollback failed after map failure");
                    }
                    return Err("could not map supervisor writable/NX task stack");
                }
                set.frames[task][page] = frame;
                core::ptr::write_bytes(address as *mut u8, 0, PAGE_SIZE as usize);
                let mapped_count = task * STACK_PAGE_COUNT + page + 1;
                if fail_after_mapped_pages == Some(mapped_count) {
                    let owned_frames = set.frames;
                    let owned_bases = set.bases;
                    if unsafe { set.rollback(root, hhdm_offset) }.is_err() {
                        return Err("injected task-stack allocation rollback incomplete");
                    }
                    for owned_task in 0..N {
                        for owned_page in 0..STACK_PAGE_COUNT {
                            let owned_frame = owned_frames[owned_task][owned_page];
                            if owned_frame == 0 {
                                continue;
                            }
                            let owned_address =
                                owned_bases[owned_task] + owned_page as u64 * PAGE_SIZE;
                            if crate::page_table::lookup(root, owned_address, hhdm_offset)
                                != Err(crate::page_table::PageTableError::MissingEntry)
                                || crate::boot_frame_is_allocated(owned_frame)
                            {
                                return Err(
                                    "injected task-stack rollback retained a mapping/frame",
                                );
                            }
                        }
                    }
                    return Err("injected task-stack allocation failure after mapped page");
                }
            }
        }
        for task in 0..N {
            let slot = first_slot + task;
            let guard =
                vm_layout::task_stack_guard(slot).ok_or("task stack guard address underflow")?;
            if crate::page_table::lookup(root, guard, hhdm_offset)
                != Err(crate::page_table::PageTableError::MissingEntry)
            {
                if set.rollback(root, hhdm_offset).is_err() {
                    return Err("task-stack rollback failed after post-map guard check");
                }
                return Err("task stack guard page did not remain unmapped");
            }
        }
        Ok(set)
    }

    /// Release a set whose frames have not been adopted by another owner.
    /// Preflight every mapping/reference before mutation, then unmap and drop
    /// the allocator's original reference. IF must remain disabled.
    ///
    /// # Safety
    /// No task may be executing on these stacks, the frames must not have been
    /// adopted or retained by another owner, `root` must be the active root,
    /// and the caller must prevent concurrent page-table mutation.
    pub(crate) unsafe fn release_unowned(
        self,
        root: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        for task in 0..N {
            for page in 0..STACK_PAGE_COUNT {
                let address = self.bases[task] + page as u64 * PAGE_SIZE;
                let mapping = crate::page_table::lookup(root, address, hhdm_offset)
                    .map_err(|_| "task-stack release preflight found a missing mapping")?;
                if mapping.physical_page != self.frames[task][page]
                    || mapping.user
                    || mapping.executable
                    || !mapping.writable
                    || crate::boot_frame_reference_count(self.frames[task][page]) != Some(2)
                {
                    return Err(
                        "task-stack release preflight found an ownership/permission mismatch",
                    );
                }
            }
        }
        for task in (0..N).rev() {
            for page in (0..STACK_PAGE_COUNT).rev() {
                let address = self.bases[task] + page as u64 * PAGE_SIZE;
                crate::page_table::unmap_page(root, address, hhdm_offset)
                    .map_err(|_| "task-stack unmap failed after successful preflight")?;
            }
        }
        for task in (0..N).rev() {
            for page in (0..STACK_PAGE_COUNT).rev() {
                let frame = self.frames[task][page];
                crate::boot_frame_release(frame)?;
                if crate::boot_frame_is_allocated(frame) {
                    return Err("task-stack frame remained allocated after final release");
                }
            }
        }
        for task in 0..N {
            for page in 0..STACK_PAGE_COUNT {
                let address = self.bases[task] + page as u64 * PAGE_SIZE;
                if crate::page_table::lookup(root, address, hhdm_offset)
                    != Err(crate::page_table::PageTableError::MissingEntry)
                {
                    return Err("task-stack mapping remained after release");
                }
            }
        }
        Ok(())
    }

    /// Release an unadopted stack set while retaining enough per-frame state
    /// to retry after a partial unmap or allocator-reference release.
    ///
    /// # Safety
    /// No task may be executing on these stacks; frames must not have been
    /// adopted or retained by another owner; `root` must remain active; and
    /// the caller must serialize page-table mutation and cleanup retries.
    pub(crate) unsafe fn release_unowned_retryable(
        &mut self,
        root: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        unsafe { self.release_unowned_retryable_with_fault(root, hhdm_offset, false) }
    }

    pub(crate) unsafe fn release_unowned_retryable_with_fault(
        &mut self,
        root: u64,
        hhdm_offset: u64,
        fail_after_first_unmap: bool,
    ) -> Result<(), &'static str> {
        for task in 0..N {
            for page in 0..STACK_PAGE_COUNT {
                let frame = self.frames[task][page];
                if frame == 0 {
                    continue;
                }
                let address = self.bases[task] + page as u64 * PAGE_SIZE;
                match unsafe { crate::page_table::lookup(root, address, hhdm_offset) } {
                    Ok(mapping)
                        if mapping.physical_page == frame
                            && !mapping.user
                            && !mapping.executable
                            && mapping.writable
                            && unsafe { crate::boot_frame_reference_count(frame) } == Some(2) => {}
                    Err(crate::page_table::PageTableError::MissingEntry)
                        if matches!(
                            unsafe { crate::boot_frame_reference_count(frame) },
                            Some(1 | 2)
                        ) => {}
                    _ => {
                        return Err(
                            "retryable task-stack preflight found an ownership/permission mismatch",
                        )
                    }
                }
            }
        }

        let mut unmaps = 0usize;
        for task in (0..N).rev() {
            for page in (0..STACK_PAGE_COUNT).rev() {
                let frame = self.frames[task][page];
                if frame == 0 {
                    continue;
                }
                let address = self.bases[task] + page as u64 * PAGE_SIZE;
                if unsafe { crate::page_table::lookup(root, address, hhdm_offset) }.is_ok() {
                    if unsafe { crate::page_table::unmap_page(root, address, hhdm_offset) }.is_ok()
                    {
                        unmaps += 1;
                        if fail_after_first_unmap && unmaps == 1 {
                            return Err("injected task-stack cleanup failure after first unmap");
                        }
                    }
                }
                if unsafe { crate::page_table::lookup(root, address, hhdm_offset) }
                    != Err(crate::page_table::PageTableError::MissingEntry)
                {
                    return Err("retryable task-stack unmap incomplete; ownership retained");
                }

                // unmap_page clears the leaf before releasing its mapping
                // reference. If that release failed, the missing leaf and
                // count of two let this owner finish the two known references.
                match unsafe { crate::boot_frame_reference_count(frame) } {
                    Some(2) => unsafe { crate::boot_frame_release(frame) }.map_err(|_| {
                        "task-stack mapping-reference release failed; retry required"
                    })?,
                    Some(1) => {}
                    None => {
                        self.frames[task][page] = 0;
                        continue;
                    }
                    _ => return Err("task-stack frame reference count is not retryable"),
                }
                if unsafe { crate::boot_frame_reference_count(frame) } == Some(1) {
                    unsafe { crate::boot_frame_release(frame) }
                        .map_err(|_| "task-stack owner-reference release failed; retry required")?;
                }
                if unsafe { crate::boot_frame_is_allocated(frame) } {
                    return Err("task-stack frame remains allocated; ownership retained for retry");
                }
                self.frames[task][page] = 0;
            }
        }
        for task in 0..N {
            if self.frames[task].iter().any(|frame| *frame != 0) {
                return Err("retryable task-stack cleanup retained a frame");
            }
            self.bases[task] = 0;
        }
        Ok(())
    }

    unsafe fn rollback(&mut self, root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
        for task in (0..N).rev() {
            let base = self.bases[task];
            if base == 0 {
                continue;
            }
            for page in (0..STACK_PAGE_COUNT).rev() {
                let frame = self.frames[task][page];
                if frame == 0 {
                    continue;
                }
                let address = base + page as u64 * PAGE_SIZE;
                match crate::page_table::lookup(root, address, hhdm_offset) {
                    Ok(_) => {
                        crate::page_table::unmap_page(root, address, hhdm_offset)
                            .map_err(|_| "task-stack rollback could not unmap a live frame")?;
                    }
                    Err(crate::page_table::PageTableError::MissingEntry) => {}
                    Err(_) => return Err("task-stack rollback could not inspect a frame mapping"),
                }
                crate::boot_frame_release(frame)
                    .map_err(|_| "task-stack rollback could not release an unmapped frame")?;
                self.frames[task][page] = 0;
            }
            self.bases[task] = 0;
        }
        Ok(())
    }
}
