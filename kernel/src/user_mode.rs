//! Bounded CPL3 bring-up test over a kernel-derived page-table root.
//!
//! This proves x86 privilege transfer and page permissions for one synthetic
//! user context. The scheduler smoke also invokes it from one kernel task in
//! each process-owned root. It is not a general process runtime or production ABI.

use core::arch::asm;

pub(crate) const USER_CODE: u64 = 0x0000_4000_0000_0000;
pub(crate) const USER_GUARD: u64 = USER_CODE + crate::vm_layout::PAGE_SIZE;
pub(crate) const CPL3_TIMER_EXCEPTION_RIP: u64 = USER_CODE + 41;
const USER_STACK: u64 = USER_CODE + 2 * crate::vm_layout::PAGE_SIZE;
const USER_TEST_DATA: u64 = USER_CODE + 3 * crate::vm_layout::PAGE_SIZE;
const USER_STACK_TOP: u64 = USER_STACK + crate::vm_layout::PAGE_SIZE;
const CPL3_TIMER_FIXTURE_LOOP_START: u64 = USER_CODE + 15;
const CPL3_TIMER_FIXTURE_LOOP_END: u64 = USER_CODE + 25;

static PEER_ACCESS_FAULT_ADDRESS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static PEER_USER_VA_FAULT_ADDRESS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
static PEER_USER_VA_FAULT_ERROR: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Verify two independently cloned roots translate one user VA to distinct
/// frames while preserving the kernel root. This is a page-table primitive
/// smoke only: roots are not process objects or scheduler contexts.
pub unsafe fn address_space_mapping_smoke(
    hhdm_offset: u64,
    kernel_root: u64,
) -> Result<(), &'static str> {
    if crate::page_table::lookup(kernel_root, USER_TEST_DATA, hhdm_offset)
        != Err(crate::page_table::PageTableError::MissingEntry)
    {
        return Err("kernel root already maps the user address-space probe VA");
    }
    let clone_a = crate::page_table::clone_root(kernel_root, hhdm_offset)
        .map_err(|_| "could not clone first test address space")?;
    let clone_b = match crate::page_table::clone_root(kernel_root, hhdm_offset) {
        Ok(clone) => clone,
        Err(_) => {
            let _ = crate::page_table::destroy_cloned_root(clone_a.new_root, hhdm_offset);
            return Err("could not clone second test address space");
        }
    };
    let root_a = clone_a.new_root;
    let root_b = clone_b.new_root;
    if root_a == root_b || root_a == kernel_root || root_b == kernel_root {
        let _ = crate::page_table::destroy_cloned_root(root_a, hhdm_offset);
        let _ = crate::page_table::destroy_cloned_root(root_b, hhdm_offset);
        return Err("address-space roots are not distinct");
    }
    let frame_a = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            let _ = crate::page_table::destroy_cloned_root(root_a, hhdm_offset);
            let _ = crate::page_table::destroy_cloned_root(root_b, hhdm_offset);
            return Err("no frame for address space A");
        }
    };
    let frame_b = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(frame_a)
                .map_err(|_| "could not release address-space A probe frame")?;
            let _ = crate::page_table::destroy_cloned_root(root_a, hhdm_offset);
            let _ = crate::page_table::destroy_cloned_root(root_b, hhdm_offset);
            return Err("no frame for address space B");
        }
    };
    let flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    if crate::page_table::map_page(root_a, USER_TEST_DATA, frame_a, hhdm_offset, flags).is_err() {
        crate::boot_frame_release(frame_b)
            .map_err(|_| "could not release address-space B probe frame")?;
        crate::boot_frame_release(frame_a)
            .map_err(|_| "could not release address-space A probe frame")?;
        let _ = crate::page_table::destroy_cloned_root(root_a, hhdm_offset);
        let _ = crate::page_table::destroy_cloned_root(root_b, hhdm_offset);
        return Err("could not map user probe in address space A");
    }
    if crate::page_table::map_page(root_b, USER_TEST_DATA, frame_b, hhdm_offset, flags).is_err() {
        let _ = crate::page_table::unmap_page(root_a, USER_TEST_DATA, hhdm_offset);
        crate::boot_frame_release(frame_b)
            .map_err(|_| "could not release address-space B probe frame")?;
        crate::boot_frame_release(frame_a)
            .map_err(|_| "could not release address-space A probe frame")?;
        let _ = crate::page_table::destroy_cloned_root(root_a, hhdm_offset);
        let _ = crate::page_table::destroy_cloned_root(root_b, hhdm_offset);
        return Err("could not map user probe in address space B");
    }

    let result = (|| {
        let map_a = crate::page_table::lookup(root_a, USER_TEST_DATA, hhdm_offset)
            .map_err(|_| "address-space A probe mapping missing")?;
        let map_b = crate::page_table::lookup(root_b, USER_TEST_DATA, hhdm_offset)
            .map_err(|_| "address-space B probe mapping missing")?;
        if map_a.physical_page != frame_a
            || map_b.physical_page != frame_b
            || map_a.physical_page == map_b.physical_page
            || !map_a.user
            || !map_b.user
            || !map_a.writable
            || !map_b.writable
            || map_a.executable
            || map_b.executable
            || crate::page_table::lookup(kernel_root, USER_TEST_DATA, hhdm_offset)
                != Err(crate::page_table::PageTableError::MissingEntry)
        {
            return Err("same user VA is not isolated across the three roots");
        }
        let pointer_a = hhdm_offset
            .checked_add(frame_a)
            .ok_or("address-space A HHDM overflow")? as *mut u8;
        let pointer_b = hhdm_offset
            .checked_add(frame_b)
            .ok_or("address-space B HHDM overflow")? as *mut u8;
        pointer_a.write_volatile(0xa1);
        pointer_b.write_volatile(0xb2);
        crate::page_table::activate_root(root_a);
        let observed_a = (USER_TEST_DATA as *const u8).read_volatile();
        crate::page_table::activate_root(root_b);
        let observed_b = (USER_TEST_DATA as *const u8).read_volatile();
        if observed_a != 0xa1 || observed_b != 0xb2 {
            return Err("same user VA did not resolve to each root's distinct contents");
        }
        Ok(())
    })();
    crate::page_table::activate_root(kernel_root);
    let release_a = crate::page_table::unmap_page(root_a, USER_TEST_DATA, hhdm_offset);
    let release_b = crate::page_table::unmap_page(root_b, USER_TEST_DATA, hhdm_offset);
    let destroy_a = crate::page_table::destroy_cloned_root(root_a, hhdm_offset);
    let destroy_b = crate::page_table::destroy_cloned_root(root_b, hhdm_offset);
    result?;
    if release_a != Ok(frame_a)
        || release_b != Ok(frame_b)
        || destroy_a != Ok(clone_a.table_count)
        || destroy_b != Ok(clone_b.table_count)
    {
        return Err("address-space probe root or leaf-frame cleanup failed");
    }
    crate::boot_frame_release(frame_a).map_err(|_| "could not release address-space A frame")?;
    crate::boot_frame_release(frame_b).map_err(|_| "could not release address-space B frame")?;
    Ok(())
}

/// Verify a same-VA user mapping resolves to distinct frames and contents in
/// the two live process-owned roots used by the scheduler fixture. The kernel
/// root must remain unmapped, and both temporary leaves/frames are released.
pub unsafe fn process_root_mapping_smoke(
    hhdm_offset: u64,
    kernel_root: u64,
    root_a: u64,
    root_b: u64,
) -> Result<u64, &'static str> {
    if kernel_root == 0
        || root_a == 0
        || root_b == 0
        || root_a == root_b
        || crate::page_table::active_root() != kernel_root
        || crate::page_table::lookup(kernel_root, USER_TEST_DATA, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
        || crate::page_table::lookup(root_a, USER_TEST_DATA, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
        || crate::page_table::lookup(root_b, USER_TEST_DATA, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
    {
        return Err("process-root mapping probe precondition failed");
    }

    let frame_a = crate::allocate_boot_frame().map_err(|_| "no frame for process root A")?;
    let frame_b = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(frame_a)
                .map_err(|_| "could not release process-root A probe frame")?;
            return Err("no frame for process root B");
        }
    };
    let flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    if crate::page_table::map_page(root_a, USER_TEST_DATA, frame_a, hhdm_offset, flags).is_err() {
        crate::boot_frame_release(frame_b)
            .map_err(|_| "could not release process-root B probe frame")?;
        crate::boot_frame_release(frame_a)
            .map_err(|_| "could not release process-root A probe frame")?;
        return Err("could not map process-root A user probe");
    }
    if crate::page_table::map_page(root_b, USER_TEST_DATA, frame_b, hhdm_offset, flags).is_err() {
        let unmapped_a = crate::page_table::unmap_page(root_a, USER_TEST_DATA, hhdm_offset);
        crate::boot_frame_release(frame_b)
            .map_err(|_| "could not release process-root B probe frame")?;
        crate::boot_frame_release(frame_a)
            .map_err(|_| "could not release process-root A probe frame")?;
        if unmapped_a != Ok(frame_a) {
            return Err("could not roll back process-root A probe mapping");
        }
        return Err("could not map process-root B user probe");
    }

    let result = (|| {
        let map_a = crate::page_table::lookup(root_a, USER_TEST_DATA, hhdm_offset)
            .map_err(|_| "process-root A user probe missing")?;
        let map_b = crate::page_table::lookup(root_b, USER_TEST_DATA, hhdm_offset)
            .map_err(|_| "process-root B user probe missing")?;
        if map_a.physical_page != frame_a
            || map_b.physical_page != frame_b
            || map_a.physical_page == map_b.physical_page
            || !map_a.user
            || !map_b.user
            || !map_a.writable
            || !map_b.writable
            || map_a.executable
            || map_b.executable
            || crate::page_table::lookup(kernel_root, USER_TEST_DATA, hhdm_offset)
                != Err(crate::page_table::PageTableError::MissingEntry)
        {
            return Err("process roots do not isolate the same user VA to distinct frames");
        }
        let pointer_a = hhdm_offset
            .checked_add(frame_a)
            .ok_or("process-root A HHDM overflow")? as *mut u8;
        let pointer_b = hhdm_offset
            .checked_add(frame_b)
            .ok_or("process-root B HHDM overflow")? as *mut u8;
        pointer_a.write_volatile(0x6a);
        pointer_b.write_volatile(0xb4);
        crate::page_table::activate_root(root_a);
        let observed_a = (USER_TEST_DATA as *const u8).read_volatile();
        crate::page_table::activate_root(root_b);
        let observed_b = (USER_TEST_DATA as *const u8).read_volatile();
        if observed_a != 0x6a || observed_b != 0xb4 {
            return Err("process-root same-VA hardware translation returned wrong contents");
        }
        let peer_address = hhdm_offset
            .checked_add(frame_b)
            .ok_or("peer frame HHDM address overflow")?;
        crate::page_table::activate_root(root_a);
        peer_frame_access_fault_smoke(root_a, hhdm_offset, peer_address, 0b101)?;
        PEER_ACCESS_FAULT_ADDRESS.store(peer_address, core::sync::atomic::Ordering::Release);
        Ok(())
    })();

    crate::page_table::activate_root(kernel_root);
    let release_a = crate::page_table::unmap_page(root_a, USER_TEST_DATA, hhdm_offset);
    let release_b = crate::page_table::unmap_page(root_b, USER_TEST_DATA, hhdm_offset);
    let free_a = release_a == Ok(frame_a) && crate::boot_frame_release(frame_a).is_ok();
    let free_b = release_b == Ok(frame_b) && crate::boot_frame_release(frame_b).is_ok();
    result?;
    if release_a != Ok(frame_a)
        || release_b != Ok(frame_b)
        || !free_a
        || !free_b
        || crate::page_table::lookup(kernel_root, USER_TEST_DATA, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
    {
        return Err("process-root user probe cleanup or kernel-root isolation failed");
    }
    Ok(PEER_ACCESS_FAULT_ADDRESS.load(core::sync::atomic::Ordering::Acquire))
}

pub fn peer_access_fault_address() -> u64 {
    PEER_ACCESS_FAULT_ADDRESS.load(core::sync::atomic::Ordering::Acquire)
}

/// Attempt a CPL3 read from a user VA mapped only in a second process root.
/// The peer page remains live during the access; the owner root must fault on
/// a non-present user translation, then both the mapping and frame are freed.
pub unsafe fn process_peer_user_va_fault_smoke(
    owner_root: u64,
    peer_root: u64,
    hhdm_offset: u64,
) -> Result<(u64, u64), &'static str> {
    const PEER_ONLY_USER_VA: u64 = USER_TEST_DATA + crate::vm_layout::PAGE_SIZE;
    if owner_root == peer_root
        || crate::page_table::lookup(owner_root, PEER_ONLY_USER_VA, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
        || crate::page_table::lookup(peer_root, PEER_ONLY_USER_VA, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
    {
        return Err("peer-only user VA is not initially absent from both roots");
    }
    let peer_frame = crate::allocate_boot_frame().map_err(|_| "no frame for peer-only user VA")?;
    let flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    if crate::page_table::map_page(peer_root, PEER_ONLY_USER_VA, peer_frame, hhdm_offset, flags)
        .is_err()
    {
        crate::boot_frame_release(peer_frame)
            .map_err(|_| "could not release failed peer-only user frame")?;
        return Err("could not map peer-only user VA in peer root");
    }
    let Some(peer_hhdm) = hhdm_offset.checked_add(peer_frame) else {
        let _ = crate::page_table::unmap_page(peer_root, PEER_ONLY_USER_VA, hhdm_offset);
        let _ = crate::boot_frame_release(peer_frame);
        return Err("peer-only user frame HHDM overflow");
    };
    let peer_pointer = peer_hhdm as *mut u8;
    peer_pointer.write_volatile(0xd7);

    let probe = peer_frame_access_fault_smoke(owner_root, hhdm_offset, PEER_ONLY_USER_VA, 0b100);
    let unmapped = crate::page_table::unmap_page(peer_root, PEER_ONLY_USER_VA, hhdm_offset);
    let released = unmapped == Ok(peer_frame) && crate::boot_frame_release(peer_frame).is_ok();
    let (fault_address, fault_error) = probe?;
    if !released || fault_address != PEER_ONLY_USER_VA || fault_error & 0b111 != 0b100 {
        return Err(
            "peer-only user VA access or cleanup did not match the expected non-present user #PF",
        );
    }
    PEER_USER_VA_FAULT_ADDRESS.store(fault_address, core::sync::atomic::Ordering::Release);
    PEER_USER_VA_FAULT_ERROR.store(fault_error, core::sync::atomic::Ordering::Release);
    Ok((fault_address, fault_error))
}

pub fn peer_user_va_fault() -> (u64, u64) {
    (
        PEER_USER_VA_FAULT_ADDRESS.load(core::sync::atomic::Ordering::Acquire),
        PEER_USER_VA_FAULT_ERROR.load(core::sync::atomic::Ordering::Acquire),
    )
}

unsafe fn peer_frame_access_fault_smoke(
    root: u64,
    hhdm_offset: u64,
    target_address: u64,
    expected_error_bits: u64,
) -> Result<(u64, u64), &'static str> {
    let flags: u64;
    asm!("pushfq; pop {}", out(reg) flags, options(preserves_flags));
    if flags & (1 << 9) != 0 || crate::page_table::active_root() != root {
        return Err("peer access probe requires IF=0 and the owner root active");
    }
    if crate::page_table::lookup(root, USER_CODE, hhdm_offset).is_ok()
        || crate::page_table::lookup(root, USER_STACK, hhdm_offset).is_ok()
    {
        return Err("peer access probe scratch pages are already mapped");
    }
    let code_frame = crate::allocate_boot_frame().map_err(|_| "no frame for peer probe code")?;
    let stack_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(code_frame)
                .map_err(|_| "could not release peer probe code frame")?;
            return Err("no frame for peer probe stack");
        }
    };
    let code_flags = crate::page_table::MapFlags {
        writable: false,
        user: true,
        executable: true,
    };
    let stack_flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    if crate::page_table::map_page(root, USER_CODE, code_frame, hhdm_offset, code_flags).is_err() {
        let _ = crate::boot_frame_release(stack_frame);
        let _ = crate::boot_frame_release(code_frame);
        return Err("could not map peer probe code");
    }
    if crate::page_table::map_page(root, USER_STACK, stack_frame, hhdm_offset, stack_flags).is_err()
    {
        let _ = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
        let _ = crate::boot_frame_release(stack_frame);
        let _ = crate::boot_frame_release(code_frame);
        return Err("could not map peer probe stack");
    }
    let mut program = [0x90u8; 24];
    program[0..2].copy_from_slice(&[0x48, 0xb8]);
    program[2..10].copy_from_slice(&target_address.to_le_bytes());
    program[10..13].copy_from_slice(&[0x48, 0x8b, 0x00]);
    program[13..18].copy_from_slice(&[0xb8, 0x03, 0x00, 0x00, 0x00]);
    program[18..20].copy_from_slice(&[0xcd, 0x80]);
    program[20..22].copy_from_slice(&[0xeb, 0xfe]);
    write_user_program(code_frame, hhdm_offset, &program)?;
    crate::interrupts::QOSYS_USER_FAULT_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
    crate::interrupts::QOSYS_USER_FAULT_ADDRESS.store(0, core::sync::atomic::Ordering::Relaxed);
    crate::interrupts::QOSYS_USER_FAULT_ERROR.store(0, core::sync::atomic::Ordering::Relaxed);
    if crate::interrupts::arm_user_page_fault(target_address, expected_error_bits).is_err() {
        let _ = crate::page_table::unmap_page(root, USER_STACK, hhdm_offset);
        let _ = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
        let _ = crate::boot_frame_release(stack_frame);
        let _ = crate::boot_frame_release(code_frame);
        return Err("could not arm exact CPL3 peer-access fault probe");
    }
    crate::interrupts::enter_user_mode(USER_CODE, USER_STACK_TOP - 16);
    let fault_count =
        crate::interrupts::QOSYS_USER_FAULT_COUNT.load(core::sync::atomic::Ordering::Relaxed);
    let fault_address =
        crate::interrupts::QOSYS_USER_FAULT_ADDRESS.load(core::sync::atomic::Ordering::Relaxed);
    let fault_error =
        crate::interrupts::QOSYS_USER_FAULT_ERROR.load(core::sync::atomic::Ordering::Relaxed);
    let stack = crate::page_table::unmap_page(root, USER_STACK, hhdm_offset);
    let code = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
    if stack != Ok(stack_frame) || code != Ok(code_frame) {
        return Err("peer access probe mapping cleanup failed");
    }
    crate::boot_frame_release(stack_frame).map_err(|_| "could not release peer probe stack")?;
    crate::boot_frame_release(code_frame).map_err(|_| "could not release peer probe code")?;
    if !crate::interrupts::user_page_fault_probe_disarmed()
        || fault_count != 1
        || fault_address != target_address
        || fault_error & 0b111 != expected_error_bits
    {
        return Err(
            "CPL3 peer read did not produce the expected page-fault address and access bits",
        );
    }
    Ok((fault_address, fault_error))
}

fn write_user_program(code_frame: u64, hhdm_offset: u64, bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() > crate::vm_layout::PAGE_SIZE as usize {
        return Err("user test program exceeds one page");
    }
    let destination = hhdm_offset
        .checked_add(code_frame)
        .ok_or("user code HHDM address overflow")? as *mut u8;
    unsafe {
        core::ptr::write_bytes(destination, 0x90, crate::vm_layout::PAGE_SIZE as usize);
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
    }
    Ok(())
}

pub(crate) fn is_cpl3_timer_fixture_loop_rip(rip: u64) -> bool {
    (CPL3_TIMER_FIXTURE_LOOP_START..CPL3_TIMER_FIXTURE_LOOP_END).contains(&rip)
}

fn build_cross_process_ipc_program(
    signal_address: u64,
    abi_info_address: u64,
    send_handle: u64,
    receive_handle: u64,
) -> Result<([u8; 512], usize), &'static str> {
    let mut program = [0x90_u8; 512];
    let mut cursor = 0usize;
    let mut rel32_fixups = [0usize; 12];
    let mut rel32_fixup_count = 0usize;
    macro_rules! emit {
        ($bytes:expr) => {{
            let bytes = $bytes;
            let end = cursor
                .checked_add(bytes.len())
                .ok_or("CPL3 cross-process IPC program length overflow")?;
            if end > program.len() {
                return Err("CPL3 cross-process IPC program exceeds its code buffer");
            }
            program[cursor..end].copy_from_slice(bytes);
            cursor = end;
        }};
    }
    macro_rules! emit_jne_failure {
        () => {{
            emit!(&[0x0f, 0x85, 0, 0, 0, 0]);
            rel32_fixups[rel32_fixup_count] = cursor - 4;
            rel32_fixup_count += 1;
        }};
    }

    // Keep the timer-loop instructions at the addresses classified by the
    // interrupt dispatcher for this CPL3 fixture.
    emit!(&[0x48, 0xbb]);
    emit!(&signal_address.to_le_bytes());
    emit!(&[0xb9]);
    emit!(&10_000_000_u32.to_le_bytes());
    let timer_loop = cursor;
    emit!(&[0x48, 0x83, 0x3b, 0x02]); // cmp qword ptr [rbx],2
    let timer_ready_branch = cursor + 1;
    emit!(&[0x73, 0]); // jae ready
    emit!(&[0xf3, 0x90, 0xff, 0xc9]); // pause; dec ecx
    let timer_loop_branch = cursor + 1;
    emit!(&[0x75, 0]); // jnz timer_loop
    emit!(&[
        0xb8, 0x03, 0, 0, 0, // SYS_PROC_EXIT
        0xbf, 0x01, 0, 0, 0, // status=1
        0x0f, 0x05, 0xeb, 0xfe, // syscall; remain contained if it returns
    ]);
    let ready = cursor;
    let ready_delta = ready as isize - (timer_ready_branch + 1) as isize;
    let loop_delta = timer_loop as isize - (timer_loop_branch + 1) as isize;
    if !(-128..=127).contains(&ready_delta) || !(-128..=127).contains(&loop_delta) {
        return Err("CPL3 timer-loop short branch exceeded rel8 range");
    }
    program[timer_ready_branch] = ready_delta as i8 as u8;
    program[timer_loop_branch] = loop_delta as i8 as u8;

    let payload_address = USER_STACK + 0x200;
    let receive_address = USER_STACK + 0x300;
    let handles_address = USER_STACK + 0x400;
    emit!(&[0x48, 0xbe]);
    emit!(&payload_address.to_le_bytes());
    emit!(&[0xc7, 0x06]);
    emit!(&0x5953_4f51_u32.to_le_bytes()); // QOSY
    emit!(&[0xb8, 0x05, 0, 0, 0, 0x48, 0xbf]); // SYS_IPC_SEND, handle
    emit!(&send_handle.to_le_bytes());
    emit!(&[0x48, 0xbe]);
    emit!(&payload_address.to_le_bytes());
    emit!(&[0xba, 4, 0, 0, 0, 0x45, 0x31, 0xd2, 0x45, 0x31, 0xc0]);
    emit!(&[0x0f, 0x05, 0x85, 0xc0]); // syscall; test eax,eax
    emit_jne_failure!();

    // A bounded poll lets the peer task run after this process publishes its
    // message. ENOSPC proves the queued message remains available unchanged.
    emit!(&[0x41, 0xbc]);
    emit!(&1_000_000_u32.to_le_bytes()); // r12d retry budget, preserved by SYSCALL
    let receive_retry = cursor;
    emit!(&[0xb8, 0x06, 0, 0, 0, 0x48, 0xbf]); // SYS_IPC_RECV
    emit!(&receive_handle.to_le_bytes());
    emit!(&[0x48, 0xbe]);
    emit!(&receive_address.to_le_bytes());
    emit!(&[0xba, 1, 0, 0, 0, 0x49, 0xba]); // one-byte capacity
    emit!(&handles_address.to_le_bytes());
    emit!(&[0x45, 0x31, 0xc0, 0x45, 0x31, 0xc9, 0x0f, 0x05]); // zero handles, poll
    emit!(&[0x48, 0x83, 0xf8, 0xf7]); // cmp rax,-EAGAIN
    let not_eagain_branch = cursor + 2;
    emit!(&[0x0f, 0x85, 0, 0, 0, 0]); // jne ENOSPC check
    emit!(&[0x41, 0xff, 0xcc]); // dec r12d
    let retry_branch = cursor + 2;
    emit!(&[0x0f, 0x85, 0, 0, 0, 0]); // jnz bounded retry
    let retry_exhausted_branch = cursor + 1;
    emit!(&[0xe9, 0, 0, 0, 0]); // jmp failure if peer never sends
    let enospc_check = cursor;
    emit!(&[0x48, 0x83, 0xf8, 0xf8]); // cmp rax,-ENOSPC
    emit_jne_failure!();
    emit!(&[0x83, 0xfa, 4]); // cmp edx,required length
    emit_jne_failure!();
    emit!(&[0x45, 0x85, 0xd2]); // test r10d,required handles
    emit_jne_failure!();
    let not_eagain_delta = enospc_check as isize - (not_eagain_branch + 4) as isize;
    let retry_delta = receive_retry as isize - (retry_branch + 4) as isize;
    if not_eagain_delta < i32::MIN as isize
        || not_eagain_delta > i32::MAX as isize
        || !(-128..=127).contains(&retry_delta)
    {
        return Err("CPL3 IPC receive retry branch exceeded its encoding range");
    }
    program[not_eagain_branch..not_eagain_branch + 4]
        .copy_from_slice(&(not_eagain_delta as i32).to_le_bytes());
    program[retry_branch..retry_branch + 4].copy_from_slice(&(retry_delta as i32).to_le_bytes());

    emit!(&[0xb8, 0x06, 0, 0, 0, 0x48, 0xbf]); // SYS_IPC_RECV exact retry
    emit!(&receive_handle.to_le_bytes());
    emit!(&[0x48, 0xbe]);
    emit!(&receive_address.to_le_bytes());
    emit!(&[0xba, 4, 0, 0, 0, 0x49, 0xba]);
    emit!(&handles_address.to_le_bytes());
    emit!(&[0x45, 0x31, 0xc0, 0x45, 0x31, 0xc9, 0x0f, 0x05, 0x85, 0xc0]);
    emit_jne_failure!();
    emit!(&[0x83, 0xfa, 4]);
    emit_jne_failure!();
    emit!(&[0x45, 0x85, 0xd2]);
    emit_jne_failure!();
    emit!(&[0x48, 0xbe]);
    emit!(&receive_address.to_le_bytes());
    emit!(&[0x8b, 0x06, 0x3d]);
    emit!(&0x5953_4f51_u32.to_le_bytes());
    emit_jne_failure!();

    emit!(&[0xb8, 0x01, 0, 0, 0, 0x48, 0xbf]); // SYS_ABI_INFO
    emit!(&abi_info_address.to_le_bytes());
    emit!(&[0x0f, 0x05, 0x85, 0xc0]);
    emit_jne_failure!();
    emit!(&[0xb8, 0x03, 0, 0, 0, 0x31, 0xff, 0x0f, 0x05, 0xeb, 0xfe]); // exit 0
    let failure = cursor;
    emit!(&[0xb8, 0x03, 0, 0, 0, 0xbf, 1, 0, 0, 0, 0x0f, 0x05, 0xeb, 0xfe]);
    let exhausted_delta = failure as isize - (retry_exhausted_branch + 4) as isize;
    if exhausted_delta < i32::MIN as isize || exhausted_delta > i32::MAX as isize {
        return Err("CPL3 IPC retry exhaustion branch exceeded rel32 range");
    }
    program[retry_exhausted_branch..retry_exhausted_branch + 4]
        .copy_from_slice(&(exhausted_delta as i32).to_le_bytes());
    let failure_delta = failure as isize;
    for displacement_at in rel32_fixups[..rel32_fixup_count].iter().copied() {
        let delta = failure_delta - (displacement_at + 4) as isize;
        if delta < i32::MIN as isize || delta > i32::MAX as isize {
            return Err("CPL3 IPC failure branch exceeded rel32 range");
        }
        program[displacement_at..displacement_at + 4]
            .copy_from_slice(&(delta as i32).to_le_bytes());
    }
    Ok((program, cursor))
}

/// Run a CPL3 signal-wait loop with IF=1 under the live APIC scheduler.
/// The timer dispatcher must capture and later restore its hardware frame; the
/// task 0 exercises scheduler-owned exception termination; task 2 exits by syscall.
pub(crate) unsafe fn scheduler_cpl3_timer_preemption_smoke(
    task: usize,
) -> Result<(), &'static str> {
    let saved_flags: u64;
    core::arch::asm!("pushfq; pop {}; cli", out(reg) saved_flags, options(nomem));
    if saved_flags & (1 << 9) != 0 || crate::page_table::active_root() == 0 {
        return Err("CPL3 preemption smoke requires an active process root and IF=0");
    }
    let root = crate::page_table::active_root();
    let hhdm_offset =
        crate::limine_hhdm_offset().ok_or("CPL3 preemption smoke could not read HHDM offset")?;
    let code_frame = crate::allocate_boot_frame().map_err(|_| "no frame for CPL3 loop code")?;
    let stack_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(code_frame)
                .map_err(|_| "could not release unused CPL3 loop code frame")?;
            return Err("no frame for CPL3 loop stack");
        }
    };
    let signal_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(stack_frame)
                .map_err(|_| "could not release unused CPL3 loop stack frame")?;
            crate::boot_frame_release(code_frame)
                .map_err(|_| "could not release unused CPL3 loop code frame")?;
            return Err("no frame for CPL3 timer signal");
        }
    };
    let signal_hhdm = match hhdm_offset.checked_add(signal_frame) {
        Some(address) => address,
        None => {
            crate::boot_frame_release(signal_frame)
                .map_err(|_| "could not release CPL3 signal frame after HHDM overflow")?;
            crate::boot_frame_release(stack_frame)
                .map_err(|_| "could not release CPL3 stack frame after HHDM overflow")?;
            crate::boot_frame_release(code_frame)
                .map_err(|_| "could not release CPL3 code frame after HHDM overflow")?;
            return Err("CPL3 timer signal HHDM address overflow");
        }
    };
    let code_flags = crate::page_table::MapFlags {
        writable: false,
        user: true,
        executable: true,
    };
    let stack_flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    let signal_flags = crate::page_table::MapFlags {
        writable: false,
        user: true,
        executable: false,
    };
    if crate::page_table::map_page(root, USER_CODE, code_frame, hhdm_offset, code_flags).is_err() {
        crate::boot_frame_release(signal_frame)
            .map_err(|_| "could not release CPL3 timer signal after code-map failure")?;
        crate::boot_frame_release(stack_frame)
            .map_err(|_| "could not release CPL3 loop stack after code-map failure")?;
        crate::boot_frame_release(code_frame)
            .map_err(|_| "could not release CPL3 loop code after map failure")?;
        return Err("could not map CPL3 loop code RX");
    }
    if crate::page_table::map_page(
        root,
        USER_TEST_DATA,
        signal_frame,
        hhdm_offset,
        signal_flags,
    )
    .is_err()
    {
        let _ = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
        crate::boot_frame_release(signal_frame)
            .map_err(|_| "could not release CPL3 timer signal after signal-map failure")?;
        crate::boot_frame_release(stack_frame)
            .map_err(|_| "could not release CPL3 loop stack after signal-map failure")?;
        crate::boot_frame_release(code_frame)
            .map_err(|_| "could not release CPL3 loop code after signal-map failure")?;
        return Err("could not map CPL3 timer signal R/NX");
    }
    if crate::page_table::map_page(root, USER_STACK, stack_frame, hhdm_offset, stack_flags).is_err()
    {
        let _ = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
        let _ = crate::page_table::unmap_page(root, USER_TEST_DATA, hhdm_offset);
        crate::boot_frame_release(signal_frame)
            .map_err(|_| "could not release CPL3 timer signal after stack-map failure")?;
        crate::boot_frame_release(stack_frame)
            .map_err(|_| "could not release CPL3 loop stack after map failure")?;
        crate::boot_frame_release(code_frame)
            .map_err(|_| "could not release CPL3 loop code after stack-map failure")?;
        return Err("could not map CPL3 loop stack RW/NX");
    }

    // Poll a dedicated user-readable, kernel-written flag until the APIC
    // dispatcher observes two CPL3 timer frames. Bound the user loop so a lost
    // timer/wakeup becomes an observable nonzero process exit instead of a
    // hung QEMU run. The bound is only a failure timeout; it is not evidence of
    // elapsed time or a scheduler deadline.
    let abi_info_address = USER_STACK + 0x100;
    let legacy_program = [
        0x48, 0xbb, 0, 0, 0, 0, 0, 0, 0, 0, // movabs rbx, signal
        0xb9, 0, 0, 0, 0, // mov ecx, bounded poll budget
        0x48, 0x83, 0x3b, 0x02, // cmp qword ptr [rbx], 2
        0x73, 0x14, // jae ready path
        0xf3, 0x90, // pause
        0xff, 0xc9, // dec ecx
        0x75, 0xf4, // jnz poll
        0xb8, 0x03, 0, 0, 0, // timeout: SYS_PROC_EXIT(1)
        0xbf, 0x01, 0, 0, 0, 0x0f, 0x05, 0xeb,
        0xfe, // remain contained if the exit syscall unexpectedly returns
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // ready: continue to ABI_INFO
        0xb8, 0x01, 0, 0, 0, 0x48, 0xbf, 0, 0, 0, 0, 0, 0, 0,
        0, // ABI_INFO pointer bytes 55..62
        0x0f, 0x05, 0x48, 0x85, 0xc0, 0x75, 0xe3, // retry ABI_INFO after a timer resume
        0xb8, 0x03, 0, 0, 0, 0x31, 0xff, 0x0f, 0x05, 0xeb, 0xfe,
    ];
    let mut program = [0x90_u8; 512];
    let legacy_program_len = legacy_program.len();
    program[..legacy_program_len].copy_from_slice(&legacy_program);
    let mut program_len = legacy_program_len;
    program[11..15].copy_from_slice(&10_000_000_u32.to_le_bytes());
    program[2..10].copy_from_slice(&USER_TEST_DATA.to_le_bytes());
    program[55..63].copy_from_slice(&abi_info_address.to_le_bytes());
    if task == 0 {
        // After the same two-frame timer wait, task 0 executes UD2. The exception
        // handler returns only to the saved kernel runner; this user stream
        // must never reach a syscall or continue afterward.
        program[20] = 0x14; // Signal-ready Jcc targets the exception payload at offset 41.
        program[41..program_len].fill(0x90);
        program[41..43].copy_from_slice(&[0x0f, 0x0b]); // UD2 raises #UD.
    } else if task == 2 {
        let (ipc_program, ipc_program_len) = build_cross_process_ipc_program(
            USER_TEST_DATA,
            abi_info_address,
            crate::scheduler::G7_FIXTURE_SEND_HANDLE,
            crate::scheduler::G7_FIXTURE_RECEIVE_HANDLE,
        )?;
        program = ipc_program;
        program_len = ipc_program_len;
    }
    core::ptr::write_volatile(signal_hhdm as *mut u64, 0);
    let result = (|| {
        write_user_program(code_frame, hhdm_offset, &program[..program_len])?;
        let syscall_count_before = crate::syscall::thread_syscall_count(task)
            .ok_or("CPL3 task has no fast-syscall counter")?;
        let owner_process_token = crate::scheduler::cpl3_process_token(task);
        let exit_status = crate::interrupts::user_exit_status_slot(task)
            .ok_or("CPL3 exit-status task index is invalid")?;
        exit_status.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_EXCEPTION_COUNT
            .store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_EXCEPTION_VECTOR
            .store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_EXCEPTION_ERROR
            .store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_EXCEPTION_RIP.store(0, core::sync::atomic::Ordering::Relaxed);
        crate::scheduler::set_cpl3_timer_flag_address(task, signal_hhdm)?;
        crate::interrupts::enter_user_mode_preemptible(USER_CODE, USER_STACK_TOP - 16);
        let signal_at_return = core::ptr::read_volatile(signal_hhdm as *const u64);
        crate::scheduler::record_cpl3_signal_at_fixture_return(task, signal_at_return);
        crate::scheduler::clear_cpl3_timer_flag_address(task);
        if task == 0 {
            let exception_count = crate::interrupts::QOSYS_USER_EXCEPTION_COUNT
                .load(core::sync::atomic::Ordering::Acquire);
            let exception_vector = crate::interrupts::QOSYS_USER_EXCEPTION_VECTOR
                .load(core::sync::atomic::Ordering::Acquire);
            let exception_error = crate::interrupts::QOSYS_USER_EXCEPTION_ERROR
                .load(core::sync::atomic::Ordering::Acquire);
            let exception_rip = crate::interrupts::QOSYS_USER_EXCEPTION_RIP
                .load(core::sync::atomic::Ordering::Acquire);
            let syscalls_after_de = crate::syscall::thread_syscall_count(task)
                .ok_or("faulting CPL3 task lost its fast-syscall counter")?;
            crate::serial_write("QOSys: scheduled CPL3 exception audit; count=");
            crate::serial_write_u64(exception_count);
            crate::serial_write("; vector=");
            crate::serial_write_u64(exception_vector);
            crate::serial_write("; error=");
            crate::serial_write_hex(exception_error);
            crate::serial_write("; RIP=");
            crate::serial_write_hex(exception_rip);
            crate::serial_write("; syscalls_before=");
            crate::serial_write_u64(syscall_count_before);
            crate::serial_write("; syscalls_after=");
            crate::serial_write_u64(syscalls_after_de);
            crate::serial_write("; exit_status=");
            crate::serial_write_hex(exit_status.load(core::sync::atomic::Ordering::Acquire));
            crate::serial_write(".\n");
            if exception_count != 1 {
                return Err("scheduled CPL3 task did not contain exactly one #UD");
            }
            if exception_vector != 6 || exception_error != 0 {
                return Err("scheduled CPL3 #UD vector/error did not match UD2");
            }
            if exception_rip != CPL3_TIMER_EXCEPTION_RIP {
                return Err("scheduled CPL3 #UD RIP did not match the frozen UD2 instruction");
            }
            if syscalls_after_de != syscall_count_before {
                return Err("faulting CPL3 task executed a fast syscall after the scheduled #UD");
            }
            // Re-enter CPL3 from the same scheduled task's saved kernel
            // continuation for two more synchronous exceptions. Each user
            // frame must be discarded and return to this task under its owner
            // root; the scheduled #UD remains the eventual exit cause.
            let invalid_opcode = [0x0f, 0x0b, 0xeb, 0xfe];
            synchronous_user_exception_probe(code_frame, hhdm_offset, &invalid_opcode, 6, 0)?;
            let noncanonical_read = [
                0x48, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x48, 0x8b, 0x00, 0xeb,
                0xfe,
            ];
            synchronous_user_exception_probe(code_frame, hhdm_offset, &noncanonical_read, 13, 10)?;
            if crate::page_table::active_root() != root
                || crate::scheduler::cpl3_process_token(task) != owner_process_token
            {
                return Err("CPL3 exception continuation changed task owner or process root");
            }
            let syscall_count_after = crate::syscall::thread_syscall_count(task)
                .ok_or("task 0 lost its fast-syscall counter after exception continuation")?;
            crate::serial_write("QOSys: scheduled CPL3 exception continuation passed; task0_vectors=6,6,13; errors=0,0,0; RIPs=");
            crate::serial_write_hex(exception_rip);
            crate::serial_write(",400000000000,40000000000a; return_to_same_kernel_continuation=verified; owner_process_root=preserved; syscall_count_before=");
            crate::serial_write_u64(syscall_count_before);
            crate::serial_write("; syscall_count_after=");
            crate::serial_write_u64(syscall_count_after);
            crate::serial_write("; termination_cause=first_scheduled_UD_preserved.\n");
            if syscall_count_after != syscall_count_before {
                return Err(
                    "CPL3 exception continuation sequence unexpectedly issued a fast syscall",
                );
            }
            if exit_status.load(core::sync::atomic::Ordering::Acquire) != u64::MAX {
                return Err("faulting CPL3 task wrote an exit status after the scheduled #UD");
            }
            if !crate::scheduler::request_cpl3_fault_exit(
                task,
                exception_vector as u8,
                exception_error,
                0,
                exception_rip,
            ) {
                return Err("scheduler rejected the contained CPL3 exception exit request");
            }
            return Ok(());
        }
        let observed_exit_status = exit_status.load(core::sync::atomic::Ordering::Acquire);
        if observed_exit_status != 0 {
            let syscall_count_after = crate::syscall::thread_syscall_count(task).unwrap_or(0);
            crate::serial_write("QOSys: CPL3 timer fixture exit mismatch; task=");
            crate::serial_write_u64(task as u64);
            crate::serial_write("; status=");
            crate::serial_write_u64(observed_exit_status);
            crate::serial_write("; signal_at_return=");
            crate::serial_write_u64(signal_at_return);
            crate::serial_write("; fast_syscall_delta=");
            crate::serial_write_u64(syscall_count_after.wrapping_sub(syscall_count_before));
            crate::serial_write(".\n");
            return Err("CPL3 preemption fixture did not exit with status zero");
        }
        let syscall_count_after = crate::syscall::thread_syscall_count(task)
            .ok_or("CPL3 resumed task lost its fast-syscall counter")?;
        if syscall_count_after < syscall_count_before.saturating_add(5) {
            return Err(
                "CPL3 peer task did not complete send, receive, ABI_INFO and exit syscalls",
            );
        }
        let stack_hhdm = hhdm_offset
            .checked_add(stack_frame)
            .ok_or("CPL3 stack HHDM address overflow after return")?;
        let abi_info_hhdm = stack_hhdm
            .checked_add(0x100)
            .ok_or("CPL3 ABI info address overflow after return")?;
        let abi_info = core::slice::from_raw_parts(abi_info_hhdm as *const u8, 24);
        if u32::from_le_bytes(abi_info[0..4].try_into().unwrap()) != 24
            || u16::from_le_bytes(abi_info[4..6].try_into().unwrap()) != 0
            || u16::from_le_bytes(abi_info[6..8].try_into().unwrap()) != 0
            || u32::from_le_bytes(abi_info[8..12].try_into().unwrap()) != (1 << 20)
            || u32::from_le_bytes(abi_info[12..16].try_into().unwrap()) != 16
            || u64::from_le_bytes(abi_info[16..24].try_into().unwrap()) != 0
        {
            return Err("CPL3 resumed fast syscall did not copy out the ABI contract");
        }
        crate::scheduler::record_cpl3_resume_syscall(task, 1);
        Ok(())
    })();

    let stack_unmap = crate::page_table::unmap_page(root, USER_STACK, hhdm_offset);
    let code_unmap = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
    let signal_unmap = crate::page_table::unmap_page(root, USER_TEST_DATA, hhdm_offset);
    crate::scheduler::clear_cpl3_timer_flag_address(task);
    if stack_unmap != Ok(stack_frame)
        || code_unmap != Ok(code_frame)
        || signal_unmap != Ok(signal_frame)
    {
        return Err("CPL3 preemption fixture mappings did not clean up");
    }
    crate::boot_frame_release(signal_frame)
        .map_err(|_| "could not release CPL3 timer signal frame")?;
    crate::boot_frame_release(stack_frame)
        .map_err(|_| "could not release CPL3 preemption stack frame")?;
    crate::boot_frame_release(code_frame)
        .map_err(|_| "could not release CPL3 preemption code frame")?;
    if saved_flags & (1 << 9) != 0 {
        core::arch::asm!("sti", options(nomem, nostack));
    }
    result
}

fn synchronous_user_exception_probe(
    code_frame: u64,
    hhdm_offset: u64,
    program: &[u8],
    expected_vector: u64,
    expected_rip_offset: u64,
) -> Result<(), &'static str> {
    write_user_program(code_frame, hhdm_offset, program)?;
    crate::interrupts::QOSYS_USER_EXCEPTION_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
    crate::interrupts::QOSYS_USER_EXCEPTION_VECTOR
        .store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    crate::interrupts::QOSYS_USER_EXCEPTION_ERROR
        .store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
    crate::interrupts::QOSYS_USER_EXCEPTION_RIP.store(0, core::sync::atomic::Ordering::Relaxed);
    unsafe { crate::interrupts::enter_user_mode(USER_CODE, USER_STACK_TOP - 16) };
    let count =
        crate::interrupts::QOSYS_USER_EXCEPTION_COUNT.load(core::sync::atomic::Ordering::Relaxed);
    let vector =
        crate::interrupts::QOSYS_USER_EXCEPTION_VECTOR.load(core::sync::atomic::Ordering::Relaxed);
    let error =
        crate::interrupts::QOSYS_USER_EXCEPTION_ERROR.load(core::sync::atomic::Ordering::Relaxed);
    let rip =
        crate::interrupts::QOSYS_USER_EXCEPTION_RIP.load(core::sync::atomic::Ordering::Relaxed);
    if count != 1
        || vector != expected_vector
        || error != 0
        || rip != USER_CODE + expected_rip_offset
    {
        return Err(
            "CPL3 synchronous exception did not match vector/error/RIP and return contract",
        );
    }
    Ok(())
}

unsafe fn release_test_pages(
    root: u64,
    hhdm_offset: u64,
    code_frame: u64,
    stack_frame: u64,
) -> Result<(), &'static str> {
    let stack = crate::page_table::unmap_page(root, USER_STACK, hhdm_offset)
        .map_err(|_| "could not unmap the user test stack")?;
    let code = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset)
        .map_err(|_| "could not unmap the user test code")?;
    if stack != stack_frame || code != code_frame {
        return Err("user test mappings returned unexpected physical frames");
    }
    crate::boot_frame_release(stack_frame).map_err(|_| "could not release user stack frame")?;
    crate::boot_frame_release(code_frame).map_err(|_| "could not release user code frame")?;
    Ok(())
}

/// Enter CPL3 twice on the supplied kernel-derived root: first execute a user
/// stack and return through a DPL3 syscall; then prove a CPL3 read of a
/// supervisor-only kernel page faults and returns to the kernel runner. The
/// caller must have IF=0 and the supplied root must be active.
pub unsafe fn self_test(hhdm_offset: u64, root: u64) -> Result<(), &'static str> {
    let flags: u64;
    asm!("pushfq; pop {}", out(reg) flags, options(preserves_flags));
    if flags & (1 << 9) != 0 {
        return Err("CPL3 bring-up test requires interrupts disabled");
    }
    if crate::page_table::active_root() != root {
        return Err("CPL3 bring-up root is not active");
    }
    if crate::page_table::lookup(root, USER_CODE, hhdm_offset)
        != Err(crate::page_table::PageTableError::MissingEntry)
        || crate::page_table::lookup(root, USER_GUARD, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
        || crate::page_table::lookup(root, USER_STACK, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
    {
        return Err("reserved user test pages were already mapped");
    }

    let code_frame = crate::allocate_boot_frame().map_err(|_| "no frame for user code")?;
    let stack_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(code_frame)
                .map_err(|_| "could not roll back the user code frame")?;
            return Err("no frame for user stack");
        }
    };
    let code_flags = crate::page_table::MapFlags {
        writable: false,
        user: true,
        executable: true,
    };
    let stack_flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    if crate::page_table::map_page(root, USER_CODE, code_frame, hhdm_offset, code_flags).is_err() {
        crate::boot_frame_release(stack_frame)
            .map_err(|_| "could not release the unused user stack frame")?;
        crate::boot_frame_release(code_frame)
            .map_err(|_| "could not release the rejected user code frame")?;
        return Err("could not map user code read-only and executable");
    }
    if crate::page_table::map_page(root, USER_STACK, stack_frame, hhdm_offset, stack_flags).is_err()
    {
        let _ = crate::page_table::unmap_page(root, USER_CODE, hhdm_offset);
        crate::boot_frame_release(stack_frame)
            .map_err(|_| "could not release the user stack after map failure")?;
        crate::boot_frame_release(code_frame)
            .map_err(|_| "could not release user code after map failure")?;
        return Err("could not map the user stack writable and NX");
    }

    let outcome = (|| {
        let code_mapping = crate::page_table::lookup(root, USER_CODE, hhdm_offset)
            .map_err(|_| "user code page-table lookup failed")?;
        let stack_mapping = crate::page_table::lookup(root, USER_STACK, hhdm_offset)
            .map_err(|_| "user stack page-table lookup failed")?;
        let kernel_probe =
            crate::interrupts::user_exit_status_address(crate::syscall::active_thread_id())
                .ok_or("current user exit-status slot is invalid")?;
        let kernel_mapping = crate::page_table::lookup(root, kernel_probe, hhdm_offset)
            .map_err(|_| "kernel protection probe mapping is missing")?;
        if code_mapping.physical_page != code_frame
            || !code_mapping.user
            || code_mapping.writable
            || !code_mapping.executable
            || stack_mapping.physical_page != stack_frame
            || !stack_mapping.user
            || !stack_mapping.writable
            || stack_mapping.executable
            || kernel_mapping.user
            || crate::page_table::lookup(root, USER_GUARD, hhdm_offset)
                != Err(crate::page_table::PageTableError::MissingEntry)
        {
            return Err("user/kernel code, stack or guard permissions mismatch");
        }

        // Exercise success, pointer/length/unknown-call errors, and logging
        // through SYSCALL/SYSRETQ. Keep this non-scheduler fixture's cleanup on
        // the dedicated test-only int 0x80 trampoline.
        const ABI_INFO_ADDRESS: u64 = USER_STACK + 0x400;
        const LOG_ADDRESS: u64 = USER_CODE + 256;
        const LOG_MESSAGE: &[u8] = b"QOSys ABI log smoke\n";
        let mut program = [0x90u8; 320];
        let mut cursor = 0usize;
        macro_rules! emit {
            ($bytes:expr) => {{
                let bytes = $bytes;
                program[cursor..cursor + bytes.len()].copy_from_slice(&bytes);
                cursor += bytes.len();
            }};
        }
        macro_rules! syscall_number {
            ($number:expr) => {
                emit!([0xb8, $number, 0, 0, 0]);
            };
        }
        macro_rules! syscall_instruction {
            () => {
                emit!([0x0f, 0x05]);
            };
        }
        macro_rules! expect_zero {
            () => {{
                emit!([0x48, 0x85, 0xc0]); // test rax,rax
                let branch = cursor;
                emit!([0x0f, 0x85, 0, 0, 0, 0]); // near jne failure
                branch
            }};
        }

        syscall_number!(1); // SYS_ABI_INFO
        emit!([0x48, 0xbf]);
        emit!(ABI_INFO_ADDRESS.to_le_bytes());
        syscall_instruction!();
        let abi_success_branch = expect_zero!();

        syscall_number!(1); // invalid user pointer must be EFAULT (-2)
        emit!([0x48, 0xbf]);
        emit!(u64::MAX.to_le_bytes());
        syscall_instruction!();
        emit!([0x48, 0x83, 0xf8, 0xfe]); // cmp rax,-2
        let fault_branch = cursor;
        emit!([0x0f, 0x85, 0, 0, 0, 0]);

        syscall_number!(2); // SYS_LOG_WRITE
        emit!([0x48, 0xbf]);
        emit!(LOG_ADDRESS.to_le_bytes());
        emit!([0xbe]);
        emit!((LOG_MESSAGE.len() as u32).to_le_bytes());
        syscall_instruction!();
        let log_success_branch = expect_zero!();

        syscall_number!(2); // oversize must be EINVAL (-1), before copy
        emit!([0x48, 0xbf]);
        emit!(LOG_ADDRESS.to_le_bytes());
        emit!([0xbe]);
        emit!(4097u32.to_le_bytes());
        syscall_instruction!();
        emit!([0x48, 0x83, 0xf8, 0xff]); // cmp rax,-1
        let length_branch = cursor;
        emit!([0x0f, 0x85, 0, 0, 0, 0]);

        syscall_number!(99); // unknown syscall must be ENOSYS (-3)
        syscall_instruction!();
        emit!([0x48, 0x83, 0xf8, 0xfd]); // cmp rax,-3
        let unknown_branch = cursor;
        emit!([0x0f, 0x85, 0, 0, 0, 0]);

        syscall_number!(3); // status wider than the ABI's u32 must be EINVAL (-1)
        emit!([0x48, 0xbf]);
        emit!((u32::MAX as u64 + 1).to_le_bytes());
        syscall_instruction!();
        emit!([0x48, 0x83, 0xf8, 0xff]); // cmp rax,-1
        let exit_width_branch = cursor;
        emit!([0x0f, 0x85, 0, 0, 0, 0]);

        syscall_number!(3); // a non-scheduler-owned caller must be ENOTSUP (-7)
        emit!([0x31, 0xff]);
        syscall_instruction!();
        emit!([0x48, 0x83, 0xf8, 0xf9]); // cmp rax,-7
        let exit_owner_branch = cursor;
        emit!([0x0f, 0x85, 0, 0, 0, 0]);

        syscall_number!(2); // legacy int 0x80 test-fixture success exit
        emit!([0x31, 0xff]); // status=0
        emit!([0xcd, 0x80]);
        emit!([0xeb, 0xfe]); // fail closed if exit returns

        let failure = cursor;
        syscall_number!(3);
        emit!([0xbf, 99, 0, 0, 0]); // nonzero failure status
        emit!([0xcd, 0x80]);
        emit!([0xeb, 0xfe]);
        let _program_end = cursor;
        for branch in [
            abi_success_branch,
            fault_branch,
            log_success_branch,
            length_branch,
            unknown_branch,
            exit_width_branch,
            exit_owner_branch,
        ] {
            let displacement = (failure as isize) - ((branch + 6) as isize);
            let Ok(displacement) = i32::try_from(displacement) else {
                return Err("fast-syscall self-test branch exceeded rel32 range");
            };
            program[branch + 2..branch + 6].copy_from_slice(&displacement.to_le_bytes());
        }
        program[256..256 + LOG_MESSAGE.len()].copy_from_slice(LOG_MESSAGE);
        write_user_program(code_frame, hhdm_offset, &program[..256 + LOG_MESSAGE.len()])?;
        let stack_bytes = hhdm_offset
            .checked_add(stack_frame)
            .ok_or("user stack HHDM address overflow")? as *mut u8;
        core::ptr::write_bytes(stack_bytes.add(0x400), 0, 24);
        crate::syscall::FAST_SYSCALL_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
        crate::syscall::USER_LOG_SYSCALL_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
        let exit_status =
            crate::interrupts::user_exit_status_slot(crate::syscall::active_thread_id())
                .ok_or("current user exit-status slot is invalid")?;
        exit_status.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::enter_user_mode(USER_CODE, USER_STACK_TOP - 16);
        let abi_info = core::slice::from_raw_parts(stack_bytes.add(0x400), 24);
        if crate::syscall::FAST_SYSCALL_COUNT.load(core::sync::atomic::Ordering::Relaxed) != 7 {
            return Err("CPL3 fast-syscall count mismatch after legacy int 0x80 fixture exit");
        }
        if crate::syscall::USER_LOG_SYSCALL_COUNT.load(core::sync::atomic::Ordering::Relaxed) != 1 {
            return Err("CPL3 log-write syscall count mismatch");
        }
        if abi_info
            != [
                24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ]
        {
            return Err("CPL3 SYS_ABI_INFO copyout mismatch");
        }
        if exit_status.load(core::sync::atomic::Ordering::Relaxed) != 0 {
            return Err("legacy int 0x80 fixture exit did not store status zero");
        }

        // The second user program reads a known supervisor-only kernel global.
        // Its CPL3 page fault must return to the kernel runner with U/S and
        // present bits set, and with CR2 equal to the attempted address.
        let mut fault_program = [0x90; 24];
        fault_program[0..2].copy_from_slice(&[0x48, 0xb8]);
        fault_program[2..10].copy_from_slice(&kernel_probe.to_le_bytes());
        fault_program[10..13].copy_from_slice(&[0x48, 0x8b, 0x00]);
        fault_program[13..18].copy_from_slice(&[0xb8, 0x03, 0x00, 0x00, 0x00]);
        fault_program[18..20].copy_from_slice(&[0xcd, 0x80]);
        fault_program[20..22].copy_from_slice(&[0xeb, 0xfe]);
        write_user_program(code_frame, hhdm_offset, &fault_program)?;
        crate::interrupts::QOSYS_USER_FAULT_COUNT.store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_FAULT_ADDRESS.store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_FAULT_ERROR.store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::arm_user_page_fault(kernel_probe, 0b101)?;
        crate::interrupts::enter_user_mode(USER_CODE, USER_STACK_TOP - 16);
        let fault_count =
            crate::interrupts::QOSYS_USER_FAULT_COUNT.load(core::sync::atomic::Ordering::Relaxed);
        let fault_address =
            crate::interrupts::QOSYS_USER_FAULT_ADDRESS.load(core::sync::atomic::Ordering::Relaxed);
        let fault_error =
            crate::interrupts::QOSYS_USER_FAULT_ERROR.load(core::sync::atomic::Ordering::Relaxed);
        if !crate::interrupts::user_page_fault_probe_disarmed() || fault_count != 1 {
            return Err("CPL3 supervisor read did not produce exactly one contained page fault");
        }
        if fault_address != kernel_probe {
            return Err("CPL3 page-fault CR2 did not match the supervisor probe address");
        }
        if fault_error & 0b101 != 0b101 {
            return Err("CPL3 page-fault error code lacked present and user-access bits");
        }

        // An unarmed non-present user-page read must terminate the synchronous
        // CPL3 fixture and return to this kernel runner rather than halt the
        // kernel. This is bounded fault containment, not scheduler reaping.
        let mut unarmed_fault_program = [0x90u8; 24];
        unarmed_fault_program[0..2].copy_from_slice(&[0x48, 0xb8]);
        unarmed_fault_program[2..10].copy_from_slice(&USER_GUARD.to_le_bytes());
        unarmed_fault_program[10..13].copy_from_slice(&[0x48, 0x8b, 0x00]);
        unarmed_fault_program[13..15].copy_from_slice(&[0xeb, 0xfe]);
        write_user_program(code_frame, hhdm_offset, &unarmed_fault_program[..15])?;
        crate::interrupts::QOSYS_USER_CONTAINED_FAULT_COUNT
            .store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_CONTAINED_FAULT_ADDRESS
            .store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::QOSYS_USER_CONTAINED_FAULT_ERROR
            .store(0, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::enter_user_mode(USER_CODE, USER_STACK_TOP - 16);
        let contained_count = crate::interrupts::QOSYS_USER_CONTAINED_FAULT_COUNT
            .load(core::sync::atomic::Ordering::Relaxed);
        let contained_address = crate::interrupts::QOSYS_USER_CONTAINED_FAULT_ADDRESS
            .load(core::sync::atomic::Ordering::Relaxed);
        let contained_error = crate::interrupts::QOSYS_USER_CONTAINED_FAULT_ERROR
            .load(core::sync::atomic::Ordering::Relaxed);
        if contained_count != 1
            || contained_address != USER_GUARD
            || contained_error & 7 != 4
            || !crate::interrupts::user_page_fault_probe_disarmed()
        {
            return Err(
                "unarmed CPL3 page fault did not terminate and return to its kernel runner",
            );
        }

        // Contain three architecturally distinct user exceptions. These remain
        // synchronous fixture returns; the scheduler does not own/reap them.
        let divide_by_zero = [0xb8, 1, 0, 0, 0, 0x31, 0xc9, 0xf7, 0xf1, 0xeb, 0xfe];
        synchronous_user_exception_probe(code_frame, hhdm_offset, &divide_by_zero, 0, 7)?;

        let invalid_opcode = [0x0f, 0x0b, 0xeb, 0xfe];
        synchronous_user_exception_probe(code_frame, hhdm_offset, &invalid_opcode, 6, 0)?;

        // LA57 is explicitly disabled in the selected x86-64 boot profile;
        // this address is therefore non-canonical and must raise #GP(0).
        let noncanonical_read = [
            0x48, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x48, 0x8b, 0x00, 0xeb,
            0xfe,
        ];
        synchronous_user_exception_probe(code_frame, hhdm_offset, &noncanonical_read, 13, 10)?;
        Ok(())
    })();

    let cleanup = release_test_pages(root, hhdm_offset, code_frame, stack_frame);
    outcome?;
    cleanup?;
    Ok(())
}
