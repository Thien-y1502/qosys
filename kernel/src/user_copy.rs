//! Bounded user-buffer validation and copy primitives for the future syscall ABI.
//!
//! This module is a single-core kernel primitive, not a syscall entry path.
//! Callers must run with local interrupts disabled and the target address space
//! active. The whole range is permission-checked before any bytes are copied.

use core::arch::asm;

use crate::vm_layout::{PAGE_SIZE, USER_CANONICAL_END_EXCLUSIVE};

pub const MAX_USER_COPY_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UserCopyError {
    InterruptsEnabled,
    AddressSpaceNotActive,
    RangeTooLarge,
    InvalidUserRange,
    AddressOverflow,
    Unmapped,
    SupervisorMapping,
    NotWritable,
    HhdmOverflow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Access {
    Read,
    Write,
}

fn check_context(root: u64) -> Result<(), UserCopyError> {
    let rflags: u64;
    unsafe { asm!("pushfq; pop {}", out(reg) rflags, options(nomem, preserves_flags)) };
    if rflags & (1 << 9) != 0 {
        return Err(UserCopyError::InterruptsEnabled);
    }
    if unsafe { crate::page_table::active_root() } != root {
        return Err(UserCopyError::AddressSpaceNotActive);
    }
    Ok(())
}

fn check_range(
    root: u64,
    hhdm_offset: u64,
    user_address: u64,
    length: usize,
    access: Access,
) -> Result<(), UserCopyError> {
    check_context(root)?;
    if length > MAX_USER_COPY_BYTES {
        return Err(UserCopyError::RangeTooLarge);
    }
    if user_address >= USER_CANONICAL_END_EXCLUSIVE {
        return Err(UserCopyError::InvalidUserRange);
    }
    if length == 0 {
        return Ok(());
    }
    let end = user_address
        .checked_add(length as u64)
        .ok_or(UserCopyError::AddressOverflow)?;
    if end > USER_CANONICAL_END_EXCLUSIVE {
        return Err(UserCopyError::InvalidUserRange);
    }

    let first_page = user_address & !(PAGE_SIZE - 1);
    let last_page = (end - 1) & !(PAGE_SIZE - 1);
    let mut page = first_page;
    loop {
        let mapping = unsafe { crate::page_table::lookup(root, page, hhdm_offset) }
            .map_err(|_| UserCopyError::Unmapped)?;
        if !mapping.user {
            return Err(UserCopyError::SupervisorMapping);
        }
        if access == Access::Write && (!mapping.writable || mapping.executable) {
            return Err(UserCopyError::NotWritable);
        }
        if page == last_page {
            break;
        }
        page = page
            .checked_add(PAGE_SIZE)
            .ok_or(UserCopyError::AddressOverflow)?;
    }
    Ok(())
}

/// Copy a fully validated user range into a kernel-owned slice.
pub fn copy_from_user(
    root: u64,
    hhdm_offset: u64,
    user_source: u64,
    kernel_destination: &mut [u8],
) -> Result<(), UserCopyError> {
    validate_user_read_range(root, hhdm_offset, user_source, kernel_destination.len())?;
    copy_checked_range(
        root,
        hhdm_offset,
        user_source,
        kernel_destination.as_mut_ptr(),
        kernel_destination.len(),
        Access::Read,
    )
}

/// Copy a kernel-owned slice to a fully validated writable user range.
pub fn copy_to_user(
    root: u64,
    hhdm_offset: u64,
    user_destination: u64,
    kernel_source: &[u8],
) -> Result<(), UserCopyError> {
    validate_user_write_range(root, hhdm_offset, user_destination, kernel_source.len())?;
    copy_checked_range(
        root,
        hhdm_offset,
        user_destination,
        kernel_source.as_ptr() as *mut u8,
        kernel_source.len(),
        Access::Write,
    )
}

/// Validate an entire user-readable range without copying it. IPC syscalls use
/// this to preflight every payload/handle buffer before committing dequeue or
/// handle-transfer state.
pub fn validate_user_read_range(
    root: u64,
    hhdm_offset: u64,
    user_source: u64,
    length: usize,
) -> Result<(), UserCopyError> {
    check_range(root, hhdm_offset, user_source, length, Access::Read)
}

/// Validate an entire user-writable range without copying it. Callers that
/// write multiple user outputs must validate all of them before copying any,
/// so a later invalid pointer cannot leave a partially committed result.
pub fn validate_user_write_range(
    root: u64,
    hhdm_offset: u64,
    user_destination: u64,
    length: usize,
) -> Result<(), UserCopyError> {
    check_range(root, hhdm_offset, user_destination, length, Access::Write)
}

fn copy_checked_range(
    root: u64,
    hhdm_offset: u64,
    mut user_address: u64,
    kernel_address: *mut u8,
    length: usize,
    access: Access,
) -> Result<(), UserCopyError> {
    let mut copied = 0usize;
    while copied < length {
        let mapping = unsafe { crate::page_table::lookup(root, user_address, hhdm_offset) }
            .map_err(|_| UserCopyError::Unmapped)?;
        let offset = user_address & (PAGE_SIZE - 1);
        let count = core::cmp::min((PAGE_SIZE - offset) as usize, length - copied);
        let physical = mapping
            .physical_page
            .checked_add(offset)
            .ok_or(UserCopyError::AddressOverflow)?;
        let hhdm_address = hhdm_offset
            .checked_add(physical)
            .ok_or(UserCopyError::HhdmOverflow)? as *mut u8;
        unsafe {
            // `copy` handles the unlikely case where a kernel slice aliases
            // the HHDM mapping; the public API never dereferences raw user VA.
            if access == Access::Read {
                core::ptr::copy(hhdm_address, kernel_address.add(copied), count);
            } else {
                core::ptr::copy(kernel_address.add(copied), hhdm_address, count);
            }
        }
        copied += count;
        user_address = user_address
            .checked_add(count as u64)
            .ok_or(UserCopyError::AddressOverflow)?;
    }
    Ok(())
}

/// Exercise cross-page copy, no-partial-copy rejection and permission checks
/// over temporary user mappings in the currently active root.
pub unsafe fn self_test(root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
    const BASE: u64 = 0x0000_4000_0000_4000;
    let flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    let readonly_flags = crate::page_table::MapFlags {
        writable: false,
        user: true,
        executable: false,
    };
    let first_frame = crate::allocate_boot_frame().map_err(|_| "no first user-copy frame")?;
    let second_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(first_frame)
                .map_err(|_| "could not release first user-copy frame")?;
            return Err("no second user-copy frame");
        }
    };
    let readonly_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(second_frame)
                .map_err(|_| "could not release second user-copy frame")?;
            crate::boot_frame_release(first_frame)
                .map_err(|_| "could not release first user-copy frame")?;
            return Err("no read-only user-copy frame");
        }
    };
    let supervisor_frame = match crate::allocate_boot_frame() {
        Ok(frame) => frame,
        Err(_) => {
            crate::boot_frame_release(readonly_frame)
                .map_err(|_| "could not release read-only user-copy frame")?;
            crate::boot_frame_release(second_frame)
                .map_err(|_| "could not release second user-copy frame")?;
            crate::boot_frame_release(first_frame)
                .map_err(|_| "could not release first user-copy frame")?;
            return Err("no supervisor user-copy frame");
        }
    };
    let frames = [first_frame, second_frame, readonly_frame, supervisor_frame];
    let mut mapped = [false; 4];
    let result = (|| {
        crate::page_table::map_page(root, BASE, frames[0], hhdm_offset, flags)
            .map_err(|_| "could not map first user-copy page")?;
        mapped[0] = true;
        crate::page_table::map_page(root, BASE + PAGE_SIZE, frames[1], hhdm_offset, flags)
            .map_err(|_| "could not map second user-copy page")?;
        mapped[1] = true;
        crate::page_table::map_page(
            root,
            BASE + 2 * PAGE_SIZE,
            frames[2],
            hhdm_offset,
            readonly_flags,
        )
        .map_err(|_| "could not map read-only user-copy page")?;
        mapped[2] = true;
        crate::page_table::map_page(
            root,
            BASE + 3 * PAGE_SIZE,
            frames[3],
            hhdm_offset,
            crate::page_table::MapFlags {
                writable: true,
                user: false,
                executable: false,
            },
        )
        .map_err(|_| "could not map supervisor user-copy page")?;
        mapped[3] = true;

        if validate_user_read_range(root, hhdm_offset, BASE + 17, 31).is_err()
            || validate_user_write_range(root, hhdm_offset, BASE + 17, 31).is_err()
            || validate_user_write_range(root, hhdm_offset, BASE + 2 * PAGE_SIZE, 1)
                != Err(UserCopyError::NotWritable)
            || validate_user_read_range(root, hhdm_offset, BASE + 4 * PAGE_SIZE, 1)
                != Err(UserCopyError::Unmapped)
            || validate_user_write_range(root, hhdm_offset, USER_CANONICAL_END_EXCLUSIVE - 2, 8)
                != Err(UserCopyError::InvalidUserRange)
        {
            return Err("standalone user range preflight violated access or whole-range rules");
        }

        let first = hhdm_offset
            .checked_add(frames[0])
            .ok_or("first user-copy HHDM overflow")? as *mut u8;
        let second = hhdm_offset
            .checked_add(frames[1])
            .ok_or("second user-copy HHDM overflow")? as *mut u8;
        unsafe {
            for index in 0..4usize {
                first
                    .add(PAGE_SIZE as usize - 4 + index)
                    .write_volatile(index as u8 + 1);
                second.add(index).write_volatile(index as u8 + 5);
            }
        }

        let mut incoming = [0u8; 8];
        copy_from_user(root, hhdm_offset, BASE + PAGE_SIZE - 4, &mut incoming)
            .map_err(|_| "cross-page copy-in failed")?;
        if incoming != [1, 2, 3, 4, 5, 6, 7, 8] {
            return Err("cross-page copy-in returned wrong bytes");
        }
        let outgoing = [8, 7, 6, 5, 4, 3, 2, 1];
        copy_to_user(root, hhdm_offset, BASE + PAGE_SIZE - 4, &outgoing)
            .map_err(|_| "cross-page copy-out failed")?;
        let mut round_trip = [0u8; 8];
        copy_from_user(root, hhdm_offset, BASE + PAGE_SIZE - 4, &mut round_trip)
            .map_err(|_| "cross-page copy-in after copy-out failed")?;
        if round_trip != outgoing {
            return Err("cross-page copy-out bytes did not round-trip");
        }

        let payload_result = crate::ipc::FramePayload::copy_from_user(
            root,
            hhdm_offset,
            BASE + PAGE_SIZE - 4,
            outgoing.len(),
        );
        let payload = match payload_result {
            Ok(payload) => payload,
            Err(mut failure) => {
                let error = failure.error;
                if failure.payload.release().is_err() {
                    return Err("failed IPC payload allocation leaked unreleased frames");
                }
                return Err(match error {
                    crate::ipc::PayloadStorageError::TooLarge => {
                        "frame-backed IPC payload rejected an allowed length"
                    }
                    crate::ipc::PayloadStorageError::AddressOverflow => {
                        "frame-backed IPC payload address overflowed"
                    }
                    crate::ipc::PayloadStorageError::UserCopy(_) => {
                        "frame-backed IPC payload copy-in failed"
                    }
                    crate::ipc::PayloadStorageError::NoFrames => {
                        "frame allocator exhausted during IPC payload copy-in"
                    }
                    crate::ipc::PayloadStorageError::HhdmOverflow => {
                        "frame-backed IPC payload HHDM address overflowed"
                    }
                    crate::ipc::PayloadStorageError::FrameRelease => {
                        "frame-backed IPC payload rollback could not release storage"
                    }
                });
            }
        };
        if payload.len() != outgoing.len() || payload.is_empty() {
            let mut payload = payload;
            let _ = payload.release();
            return Err("frame-backed IPC payload length invariant failed");
        }
        let message = crate::ipc::ServiceMessage::new(
            0x0000_0001_0000_0000,
            payload,
            &[0x0000_0001_0000_0001],
        )
        .map_err(|_| "service IPC message rejected valid sender or handle metadata")?;
        let mut endpoint = crate::ipc::ServiceEndpointQueue::<4>::new();
        if !endpoint.validate()
            || endpoint.enqueue(message).is_err()
            || !endpoint.validate()
            || endpoint.len() != 1
            || endpoint.queued_bytes() != outgoing.len()
            || endpoint.front().map(|item| {
                item.sender_process() == 0x0000_0001_0000_0000
                    && item.payload_len() == outgoing.len()
                    && item.handles() == [0x0000_0001_0000_0001]
            }) != Some(true)
        {
            return Err("bounded service IPC queue metadata or byte accounting failed");
        }
        let mut message = endpoint
            .dequeue()
            .ok_or("bounded service IPC queue lost its message")?;
        if !endpoint.validate() || endpoint.len() != 0 || endpoint.queued_bytes() != 0 {
            let _ = message.payload_mut().release();
            return Err("bounded service IPC dequeue did not conserve queue accounting");
        }
        message
            .payload()
            .copy_to_user(root, hhdm_offset, BASE + 64)
            .map_err(|_| "frame-backed IPC payload copy-out failed")?;
        let mut payload_round_trip = [0u8; 8];
        copy_from_user(root, hhdm_offset, BASE + 64, &mut payload_round_trip)
            .map_err(|_| "could not inspect frame-backed IPC payload copy-out")?;
        if payload_round_trip != outgoing {
            let _ = message.payload_mut().release();
            return Err("frame-backed IPC payload contents changed in transit");
        }
        message
            .payload_mut()
            .release()
            .map_err(|_| "frame-backed IPC payload frames were not released")?;
        if !message.payload().is_empty() || message.payload_len() != 0 {
            return Err("released IPC payload did not clear its logical length");
        }
        if !endpoint.close() || endpoint.close() || !endpoint.is_closed() {
            return Err("service IPC endpoint close did not reject subsequent sends");
        }
        let close_probe = crate::ipc::ServiceMessage::new(
            0x0000_0001_0000_0000,
            crate::ipc::FramePayload::empty(),
            &[],
        )
        .map_err(|_| "could not construct empty close-rejection probe")?;
        match endpoint.enqueue(close_probe) {
            Err((returned, crate::ipc::IpcError::Closed))
                if returned.sender_process() == 0x0000_0001_0000_0000
                    && returned.payload_len() == 0 => {}
            _ => return Err("closed service IPC endpoint did not return rejected message"),
        }

        let mut depth_probe = crate::ipc::ServiceEndpointQueue::<4>::new();
        for sender in 1..=4 {
            let message = crate::ipc::ServiceMessage::new(
                0x0000_0001_0000_0100 + sender,
                crate::ipc::FramePayload::empty(),
                &[],
            )
            .map_err(|_| "could not construct queue-depth probe")?;
            depth_probe
                .enqueue(message)
                .map_err(|_| "service IPC queue rejected a message within its depth limit")?;
        }
        let fifth = crate::ipc::ServiceMessage::new(
            0x0000_0001_0000_0105,
            crate::ipc::FramePayload::empty(),
            &[],
        )
        .map_err(|_| "could not construct full-queue probe")?;
        match depth_probe.enqueue(fifth) {
            Err((returned, crate::ipc::IpcError::Full))
                if returned.sender_process() == 0x0000_0001_0000_0105 => {}
            _ => return Err("full service IPC queue did not return the rejected message"),
        }
        if depth_probe.len() != crate::ipc::USER_IPC_QUEUE_DEPTH
            || depth_probe.queued_bytes() != 0
            || !depth_probe.validate()
            || !depth_probe.close()
        {
            return Err("service IPC queue depth or close invariant failed");
        }
        for sender in 1..=4 {
            let expected_sender = 0x0000_0001_0000_0100 + sender;
            let Some(message) = depth_probe.dequeue() else {
                return Err("closed service IPC queue did not drain a buffered message");
            };
            if message.sender_process() != expected_sender {
                return Err("service IPC queue violated FIFO order while draining");
            }
        }
        if depth_probe.dequeue().is_some()
            || depth_probe.len() != 0
            || depth_probe.queued_bytes() != 0
            || !depth_probe.validate()
        {
            return Err("service IPC queue retained data after full FIFO drain");
        }

        let excessive_handle_set = [1u64; crate::ipc::USER_IPC_MAX_HANDLES + 1];
        match crate::ipc::ServiceMessage::new(
            0x0000_0001_0000_0200,
            crate::ipc::FramePayload::empty(),
            &excessive_handle_set,
        ) {
            Err((mut payload, crate::ipc::IpcError::InvalidHandleSet)) => {
                payload
                    .release()
                    .map_err(|_| "invalid-handle IPC message rollback failed")?;
            }
            _ => return Err("service IPC message accepted more than sixteen handles"),
        }

        frame_payload_maximum_size_self_test(root, hhdm_offset)?;

        let mut unchanged = [0xCC; 8];
        let unmapped = crate::page_table::unmap_page(root, BASE + PAGE_SIZE, hhdm_offset)
            .map_err(|_| "could not unmap page for partial-copy rejection")?;
        mapped[1] = false;
        if unmapped != frames[1] {
            return Err("unmapped cross-page probe returned the wrong frame");
        }
        if copy_from_user(root, hhdm_offset, BASE + PAGE_SIZE - 4, &mut unchanged)
            != Err(UserCopyError::Unmapped)
            || unchanged != [0xCC; 8]
        {
            return Err("invalid cross-page copy-in partially modified the kernel buffer");
        }

        if copy_to_user(root, hhdm_offset, BASE + 2 * PAGE_SIZE, &[0x5A])
            != Err(UserCopyError::NotWritable)
        {
            return Err("copy-out accepted a read-only user page");
        }
        if check_range(
            root,
            hhdm_offset,
            BASE,
            MAX_USER_COPY_BYTES + 1,
            Access::Read,
        ) != Err(UserCopyError::RangeTooLarge)
        {
            return Err("user copy accepted a range over the configured limit");
        }
        if copy_from_user(root, hhdm_offset, BASE + 4 * PAGE_SIZE, &mut []).is_err() {
            return Err("zero-length user copy was not a no-op");
        }
        let mut supervisor_bytes = [0u8; 8];
        if copy_from_user(
            root,
            hhdm_offset,
            BASE + 3 * PAGE_SIZE,
            &mut supervisor_bytes,
        ) != Err(UserCopyError::SupervisorMapping)
        {
            return Err("copy-in accepted a supervisor-only kernel address");
        }
        if copy_from_user(root, hhdm_offset, u64::MAX - 3, &mut supervisor_bytes)
            != Err(UserCopyError::InvalidUserRange)
            || copy_from_user(
                root,
                hhdm_offset,
                USER_CANONICAL_END_EXCLUSIVE - 2,
                &mut supervisor_bytes,
            ) != Err(UserCopyError::InvalidUserRange)
        {
            return Err("copy-in accepted a non-user or overflowing range");
        }
        Ok(())
    })();

    let mut cleanup_error = None;
    for index in (0..4).rev() {
        if mapped[index] {
            match crate::page_table::unmap_page(root, BASE + index as u64 * PAGE_SIZE, hhdm_offset)
            {
                Ok(frame) if frame == frames[index] => {}
                _ => cleanup_error = Some("user-copy test mapping cleanup failed"),
            }
        }
        if crate::boot_frame_release(frames[index]).is_err() {
            cleanup_error = Some("user-copy test frame release failed");
        }
    }
    result?;
    if let Some(error) = cleanup_error {
        return Err(error);
    }
    Ok(())
}

/// Exercise the full 1-MiB payload bound from an unaligned user address. This
/// spans 257 pages, proving the storage layer's extra-frame bound and cleanup.
unsafe fn frame_payload_maximum_size_self_test(
    root: u64,
    hhdm_offset: u64,
) -> Result<(), &'static str> {
    const BASE: u64 = 0x0000_5000_0000_0000;
    const PAGE_COUNT: usize = crate::ipc::USER_IPC_MAX_FRAMES;
    const PAYLOAD_SIZE: usize = crate::ipc::USER_IPC_MAX_PAYLOAD;
    let flags = crate::page_table::MapFlags {
        writable: true,
        user: true,
        executable: false,
    };
    let mut frames = [0u64; PAGE_COUNT];
    let mut mapped = [false; PAGE_COUNT];
    let cleanup = |frames: &[u64; PAGE_COUNT], mapped: &[bool; PAGE_COUNT], count: usize| {
        let mut failed = false;
        for index in (0..count).rev() {
            if mapped[index]
                && crate::page_table::unmap_page(root, BASE + index as u64 * PAGE_SIZE, hhdm_offset)
                    != Ok(frames[index])
            {
                failed = true;
            }
            if unsafe { crate::boot_frame_release(frames[index]) }.is_err() {
                failed = true;
            }
        }
        !failed
    };

    for index in 0..PAGE_COUNT {
        frames[index] = match unsafe { crate::allocate_boot_frame() } {
            Ok(frame) => frame,
            Err(_) => {
                if !cleanup(&frames, &mapped, index) {
                    return Err("maximum IPC payload frame-acquisition rollback failed");
                }
                return Err("maximum IPC payload test could not allocate user pages");
            }
        };
        if crate::page_table::map_page(
            root,
            BASE + index as u64 * PAGE_SIZE,
            frames[index],
            hhdm_offset,
            flags,
        )
        .is_err()
        {
            if !cleanup(&frames, &mapped, index + 1) {
                return Err("maximum IPC payload mapping rollback failed");
            }
            return Err("maximum IPC payload test could not map user pages");
        }
        mapped[index] = true;
    }

    for (page, frame) in frames.iter().enumerate() {
        let Some(address) = hhdm_offset.checked_add(*frame) else {
            let _ = cleanup(&frames, &mapped, PAGE_COUNT);
            return Err("maximum IPC payload source HHDM overflowed");
        };
        let destination = address as *mut u8;
        for offset in 0..PAGE_SIZE as usize {
            let absolute = page * PAGE_SIZE as usize + offset;
            unsafe {
                destination
                    .add(offset)
                    .write(((absolute * 31 + (absolute / PAGE_SIZE as usize) * 7) % 251) as u8);
            }
        }
    }

    let user_source = BASE + 1;
    let mut payload = match crate::ipc::FramePayload::copy_from_user(
        root,
        hhdm_offset,
        user_source,
        PAYLOAD_SIZE,
    ) {
        Ok(payload) => payload,
        Err(mut failure) => {
            if failure.payload.release().is_err() {
                let _ = cleanup(&frames, &mapped, PAGE_COUNT);
                return Err("maximum IPC payload allocation rollback leaked frames");
            }
            if !cleanup(&frames, &mapped, PAGE_COUNT) {
                return Err("maximum IPC payload user-map cleanup failed after copy-in error");
            }
            return Err(match failure.error {
                crate::ipc::PayloadStorageError::TooLarge => {
                    "maximum IPC payload length was rejected"
                }
                crate::ipc::PayloadStorageError::AddressOverflow => {
                    "maximum IPC payload user address overflowed"
                }
                crate::ipc::PayloadStorageError::UserCopy(_) => {
                    "maximum IPC payload user copy failed"
                }
                crate::ipc::PayloadStorageError::NoFrames => {
                    "frame allocator exhausted during maximum IPC payload test"
                }
                crate::ipc::PayloadStorageError::HhdmOverflow => {
                    "maximum IPC payload HHDM address overflowed"
                }
                crate::ipc::PayloadStorageError::FrameRelease => {
                    "maximum IPC payload could not release rollback frames"
                }
            });
        }
    };
    if payload.len() != PAYLOAD_SIZE {
        let _ = payload.release();
        let _ = cleanup(&frames, &mapped, PAGE_COUNT);
        return Err("maximum IPC payload stored the wrong byte count");
    }
    if payload
        .copy_to_user(root, hhdm_offset, user_source)
        .is_err()
    {
        let _ = payload.release();
        let _ = cleanup(&frames, &mapped, PAGE_COUNT);
        return Err("maximum IPC payload copy-out failed");
    }

    let mut staging = [0u8; PAGE_SIZE as usize];
    let mut observed_sum = 0u64;
    let mut copied = 0usize;
    while copied < PAYLOAD_SIZE {
        let count = core::cmp::min(staging.len(), PAYLOAD_SIZE - copied);
        if copy_from_user(
            root,
            hhdm_offset,
            user_source + copied as u64,
            &mut staging[..count],
        )
        .is_err()
        {
            let _ = payload.release();
            let _ = cleanup(&frames, &mapped, PAGE_COUNT);
            return Err("maximum IPC payload verification copy-in failed");
        }
        observed_sum = staging[..count]
            .iter()
            .fold(observed_sum, |sum, byte| sum + *byte as u64);
        copied += count;
    }
    let expected_sum = (1..=PAYLOAD_SIZE).fold(0u64, |sum, absolute| {
        sum + ((absolute * 31 + (absolute / PAGE_SIZE as usize) * 7) % 251) as u64
    });
    if observed_sum != expected_sum {
        let _ = payload.release();
        let _ = cleanup(&frames, &mapped, PAGE_COUNT);
        return Err("maximum IPC payload changed one or more bytes");
    }
    if payload.release().is_err() {
        let _ = cleanup(&frames, &mapped, PAGE_COUNT);
        return Err("maximum IPC payload storage frames were not released");
    }
    if !cleanup(&frames, &mapped, PAGE_COUNT) {
        return Err("maximum IPC payload user-map cleanup failed");
    }

    let too_large =
        crate::ipc::FramePayload::copy_from_user(root, hhdm_offset, user_source, PAYLOAD_SIZE + 1);
    match too_large {
        Err(mut failure) if failure.error == crate::ipc::PayloadStorageError::TooLarge => {
            if failure.payload.release().is_err() {
                return Err("oversize IPC payload rejection leaked frames");
            }
        }
        Ok(mut payload) => {
            let _ = payload.release();
            return Err("IPC payload limit accepted more than 1 MiB");
        }
        Err(mut failure) => {
            let _ = failure.payload.release();
            return Err("IPC payload limit rejected for the wrong reason");
        }
    }
    Ok(())
}
