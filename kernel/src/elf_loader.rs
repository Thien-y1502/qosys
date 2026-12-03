//! Small, bounded ELF64 ET_EXEC loader used to establish a native user-image path.
//! It intentionally rejects dynamic linking, interpreters and unsupported layouts.

use crate::page_table::{self, MapFlags, PageTableError};

const ELF_HEADER_SIZE: usize = 64;
const PROGRAM_HEADER_SIZE: usize = 56;
const MAX_LOAD_SEGMENTS: usize = 8;
const MAX_IMAGE_PAGES: usize = 128;
pub const MAX_MODULE_BYTES: usize = 262_144;
pub const MAX_USER_STACK_PAGES: usize = 4;
const PAGE_SIZE: u64 = 4096;
const USER_MIN: u64 = 0x0000_0000_0001_0000;
const USER_MAX: u64 = 0x0000_8000_0000_0000;
const USER_STACK: u64 = 0x0000_4000_0000_8000;
const USER_STACK_PEER: u64 = USER_STACK + 2 * PAGE_SIZE;
const PT_NULL: u32 = 0;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

#[derive(Clone, Copy)]
struct Segment {
    offset: u64,
    virtual_address: u64,
    file_size: u64,
    memory_size: u64,
    flags: u32,
}

impl Segment {
    const EMPTY: Self = Self {
        offset: 0,
        virtual_address: 0,
        file_size: 0,
        memory_size: 0,
        flags: 0,
    };
}

struct ParsedElf {
    entry: u64,
    segments: [Segment; MAX_LOAD_SEGMENTS],
    count: usize,
}

pub struct LoadedImage {
    entry: u64,
    pages: [u64; MAX_IMAGE_PAGES],
    frames: [u64; MAX_IMAGE_PAGES],
    page_count: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ImageUnloadFault {
    None,
    AfterFirstPage,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ImageLoadFault {
    None,
    AfterMappedPages(usize),
}

/// One task-owned private user stack in a process address space.
pub struct UserStack {
    page: u64,
    stack_pointer: u64,
    frames: [u64; MAX_USER_STACK_PAGES],
    page_count: usize,
}

/// A validated ELF image with one private, writable/NX user stack mapping.
/// The caller owns the process root and must call `unload` only after no user
/// task can execute in this address space.
pub struct LoadedProgram {
    image: LoadedImage,
    stack: UserStack,
}

fn read_u16(data: &[u8], offset: usize) -> Result<u16, &'static str> {
    let bytes = data
        .get(offset..offset.checked_add(2).ok_or("ELF field offset overflow")?)
        .ok_or("ELF field outside file")?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32(data: &[u8], offset: usize) -> Result<u32, &'static str> {
    let bytes = data
        .get(offset..offset.checked_add(4).ok_or("ELF field offset overflow")?)
        .ok_or("ELF field outside file")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_u64(data: &[u8], offset: usize) -> Result<u64, &'static str> {
    let bytes = data
        .get(offset..offset.checked_add(8).ok_or("ELF field offset overflow")?)
        .ok_or("ELF field outside file")?;
    Ok(u64::from_le_bytes(
        bytes.try_into().map_err(|_| "invalid ELF integer width")?,
    ))
}

fn parse(data: &[u8]) -> Result<ParsedElf, &'static str> {
    if data.len() < ELF_HEADER_SIZE || &data[..4] != b"\x7fELF" || data[4..7] != [2, 1, 1] {
        return Err("ELF identification must be ELF64 little-endian version 1");
    }
    if read_u16(data, 16)? != 2 || read_u16(data, 18)? != 62 || read_u32(data, 20)? != 1 {
        return Err("only version-1 x86-64 ET_EXEC images are supported");
    }
    let entry = read_u64(data, 24)?;
    let phoff =
        usize::try_from(read_u64(data, 32)?).map_err(|_| "ELF program-header offset too large")?;
    if read_u16(data, 52)? as usize != ELF_HEADER_SIZE
        || read_u16(data, 54)? as usize != PROGRAM_HEADER_SIZE
    {
        return Err("ELF header sizes are unsupported");
    }
    let phnum = read_u16(data, 56)? as usize;
    if phnum == 0 || phnum > MAX_LOAD_SEGMENTS {
        return Err("ELF program-header count exceeds fixed loader capacity");
    }
    let ph_end = phoff
        .checked_add(
            phnum
                .checked_mul(PROGRAM_HEADER_SIZE)
                .ok_or("ELF program-header size overflow")?,
        )
        .ok_or("ELF program-header end overflow")?;
    if phoff < ELF_HEADER_SIZE || ph_end > data.len() {
        return Err("ELF program-header table lies outside file");
    }

    let mut parsed = ParsedElf {
        entry,
        segments: [Segment::EMPTY; MAX_LOAD_SEGMENTS],
        count: 0,
    };
    let mut total_pages = 0usize;
    let mut entry_executable = false;
    for index in 0..phnum {
        let offset = phoff + index * PROGRAM_HEADER_SIZE;
        let kind = read_u32(data, offset)?;
        if kind == PT_NULL {
            continue;
        }
        if kind == PT_DYNAMIC || kind == PT_INTERP {
            return Err("dynamic ELF and PT_INTERP are unsupported");
        }
        if kind != PT_LOAD {
            return Err("unsupported ELF program-header type");
        }
        if parsed.count == MAX_LOAD_SEGMENTS {
            return Err("too many loadable ELF segments");
        }
        let flags = read_u32(data, offset + 4)?;
        let file_offset = read_u64(data, offset + 8)?;
        let virtual_address = read_u64(data, offset + 16)?;
        let file_size = read_u64(data, offset + 32)?;
        let memory_size = read_u64(data, offset + 40)?;
        let alignment = read_u64(data, offset + 48)?;
        if flags & !(PF_R | PF_W | PF_X) != 0
            || flags & PF_R == 0
            || flags & (PF_W | PF_X) == (PF_W | PF_X)
        {
            return Err("ELF segment permissions are unsupported or writable-executable");
        }
        if memory_size == 0 || file_size > memory_size {
            return Err("ELF load segment has invalid file/memory size");
        }
        let file_end = file_offset
            .checked_add(file_size)
            .ok_or("ELF file range overflow")?;
        let virtual_end = virtual_address
            .checked_add(memory_size)
            .ok_or("ELF virtual range overflow")?;
        if file_end > data.len() as u64 || virtual_address < USER_MIN || virtual_end > USER_MAX {
            return Err("ELF segment lies outside file or permitted user address range");
        }
        if virtual_address % PAGE_SIZE != file_offset % PAGE_SIZE {
            return Err("ELF file and virtual page offsets are incongruent");
        }
        if alignment > 1
            && (!alignment.is_power_of_two()
                || alignment < PAGE_SIZE
                || virtual_address % alignment != file_offset % alignment)
        {
            return Err("ELF segment alignment is invalid");
        }
        let start_page = virtual_address & !(PAGE_SIZE - 1);
        let end_page = virtual_end
            .checked_add(PAGE_SIZE - 1)
            .ok_or("ELF page range overflow")?
            & !(PAGE_SIZE - 1);
        let pages = usize::try_from((end_page - start_page) / PAGE_SIZE)
            .map_err(|_| "ELF page count overflow")?;
        total_pages = total_pages
            .checked_add(pages)
            .ok_or("ELF total page count overflow")?;
        if total_pages > MAX_IMAGE_PAGES {
            return Err("ELF image exceeds fixed page capacity");
        }
        for prior in parsed.segments.iter().take(parsed.count) {
            let prior_start = prior.virtual_address & !(PAGE_SIZE - 1);
            let prior_end = prior
                .virtual_address
                .checked_add(prior.memory_size)
                .ok_or("ELF prior range overflow")?
                .checked_add(PAGE_SIZE - 1)
                .ok_or("ELF prior page range overflow")?
                & !(PAGE_SIZE - 1);
            if start_page < prior_end && prior_start < end_page {
                return Err("ELF load segments share a page");
            }
        }
        if flags & PF_X != 0
            && entry >= virtual_address
            && entry
                < virtual_address
                    .checked_add(file_size)
                    .ok_or("ELF executable range overflow")?
        {
            entry_executable = true;
        }
        parsed.segments[parsed.count] = Segment {
            offset: file_offset,
            virtual_address,
            file_size,
            memory_size,
            flags,
        };
        parsed.count += 1;
    }
    if parsed.count == 0 || !entry_executable {
        return Err("ELF entry is not inside a file-backed executable segment");
    }
    Ok(parsed)
}

/// Validate that a byte slice is a supported ELF image without mapping it.
/// Boot-graph admission uses this to reject digest-pinned but malformed modules.
pub fn validate_elf(data: &[u8]) -> Result<(), &'static str> {
    parse(data).map(|_| ())
}

impl LoadedImage {
    pub fn entry(&self) -> u64 {
        self.entry
    }

    pub fn remaining_page_count(&self) -> usize {
        self.pages
            .iter()
            .take(self.page_count)
            .filter(|page| **page != 0)
            .count()
    }

    /// Unmap every image page while retaining per-page ownership state after a
    /// partial failure, so the same owner can retry without touching pages
    /// already removed.
    ///
    /// # Safety
    /// The process root must remain alive and active, page-table mutation must
    /// be serialized, and no task may execute from the image.
    pub unsafe fn unload_retryable(
        &mut self,
        root: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        unsafe { self.unload_retryable_with_fault(root, hhdm_offset, ImageUnloadFault::None) }
    }

    /// Bounded fault-injection path for the kernel's process-image owner smoke.
    /// The injected error occurs after one complete image-page unmap.
    ///
    /// # Safety
    /// Same requirements as `unload_retryable`.
    pub(crate) unsafe fn unload_retryable_with_fault(
        &mut self,
        root: u64,
        hhdm_offset: u64,
        fault: ImageUnloadFault,
    ) -> Result<(), &'static str> {
        // Validate every still-owned page before mutating any mapping. A
        // missing leaf is accepted only when this owner can account for the
        // leaf's frame reference and finish its release on retry.
        for index in 0..self.page_count {
            let page = self.pages[index];
            let frame = self.frames[index];
            if page == 0 {
                if frame != 0 {
                    return Err("ELF image released-page state retained a frame owner");
                }
                continue;
            }
            if frame == 0 {
                return Err("ELF image page has no tracked frame owner");
            }
            match unsafe { page_table::lookup(root, page, hhdm_offset) } {
                Ok(mapping)
                    if mapping.user
                        && mapping.physical_page == frame
                        && unsafe { crate::boot_frame_reference_count(frame) } == Some(1) => {}
                Err(PageTableError::MissingEntry)
                    if matches!(
                        unsafe { crate::boot_frame_reference_count(frame) },
                        None | Some(1)
                    ) => {}
                _ => {
                    return Err("ELF unload preflight found invalid image mapping/frame ownership")
                }
            }
        }

        let mut completed = 0usize;
        for index in 0..self.page_count {
            let page = self.pages[index];
            if page == 0 {
                continue;
            }
            let frame = self.frames[index];
            match unsafe { page_table::lookup(root, page, hhdm_offset) } {
                Ok(_) => {
                    match unsafe { page_table::unmap_page(root, page, hhdm_offset) } {
                        Ok(unmapped) if unmapped == frame => {
                            if unsafe { page_table::lookup(root, page, hhdm_offset) }
                                != Err(PageTableError::MissingEntry)
                                || unsafe { crate::boot_frame_reference_count(frame) }.is_some()
                            {
                                return Err("ELF page unmap returned success with residual mapping/frame ownership");
                            }
                        }
                        Ok(_) => return Err("ELF page unmap returned a different physical frame"),
                        Err(_) => {
                            if unsafe { page_table::lookup(root, page, hhdm_offset) }
                                != Err(PageTableError::MissingEntry)
                            {
                                return Err("ELF page unmap failed before removing its mapping; owner retained");
                            }
                            match unsafe { crate::boot_frame_reference_count(frame) } {
                            None => {}
                            Some(1) => unsafe { crate::boot_frame_release(frame) }
                                .map_err(|_| "ELF leaf reference release failed; owner retained for retry")?,
                            _ => return Err("ELF page frame reference state is not retryable"),
                        }
                            if unsafe { crate::boot_frame_reference_count(frame) }.is_some() {
                                return Err(
                                    "ELF page frame remained referenced after failed unmap",
                                );
                            }
                            self.pages[index] = 0;
                            self.frames[index] = 0;
                            return Err("ELF page-table unmap reported incomplete cleanup; image owner retained");
                        }
                    }
                }
                Err(PageTableError::MissingEntry) => match unsafe {
                    crate::boot_frame_reference_count(frame)
                } {
                    None => {}
                    Some(1) => unsafe { crate::boot_frame_release(frame) }.map_err(|_| {
                        "ELF leaf reference release failed; owner retained for retry"
                    })?,
                    _ => return Err("ELF unmapped page frame reference state is not retryable"),
                },
                _ => return Err("ELF page-table lookup failed during retryable unload"),
            }
            if unsafe { crate::boot_frame_reference_count(frame) }.is_some() {
                return Err("ELF page frame remained allocated after leaf release");
            }
            self.pages[index] = 0;
            self.frames[index] = 0;
            completed += 1;
            if fault == ImageUnloadFault::AfterFirstPage && completed == 1 {
                return Err("injected process-image unload failure after first page");
            }
        }
        Ok(())
    }

    /// Consuming compatibility helper for callers that do not need to retry.
    pub unsafe fn unload(mut self, root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
        unsafe { self.unload_retryable(root, hhdm_offset) }
    }
}

fn image_rollback_error(
    image: LoadedImage,
    root: u64,
    hhdm_offset: u64,
    original: &'static str,
) -> &'static str {
    if unsafe { image.unload(root, hhdm_offset) }.is_ok() {
        original
    } else {
        "ELF load failed and image rollback was incomplete"
    }
}

impl LoadedProgram {
    pub fn entry(&self) -> u64 {
        self.image.entry()
    }

    pub fn stack_pointer(&self) -> u64 {
        self.stack.stack_pointer()
    }

    /// Remove the stack and every ELF mapping. The owning root must remain
    /// alive and inactive task contexts must have been switched away first.
    pub unsafe fn unload(self, root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
        let stack = self.stack.unload(root, hhdm_offset);
        let image = self.image.unload(root, hhdm_offset);
        if stack.is_err() || image.is_err() {
            return Err("could not completely unmap loaded user program");
        }
        Ok(())
    }
}

impl UserStack {
    pub fn page(&self) -> u64 {
        self.page
    }

    pub fn stack_pointer(&self) -> u64 {
        self.stack_pointer
    }

    pub fn page_count(&self) -> usize {
        self.page_count
    }

    pub(crate) fn frame(&self) -> u64 {
        self.frames[0]
    }

    pub(crate) fn frame_at(&self, index: usize) -> Option<u64> {
        if index < self.page_count {
            Some(self.frames[index])
        } else {
            None
        }
    }

    /// Unmap a task stack after that task can no longer execute on it.
    /// Ownership is retained if the mapping or its frame remains after a
    /// failed page-table operation, allowing a serialized caller to retry.
    ///
    /// # Safety
    /// The owning root must remain alive, the task must no longer use the
    /// stack, and page-table mutation must be serialized.
    pub unsafe fn unload_retryable(
        &mut self,
        root: u64,
        hhdm_offset: u64,
    ) -> Result<(), &'static str> {
        unsafe { self.unload_retryable_with_fault(root, hhdm_offset, false) }
    }

    /// Deterministic rollback hook for kernel self-tests. When enabled, report
    /// a cleanup failure immediately after attempting the leaf unmap so the
    /// caller must retain and retry this owner.
    ///
    /// # Safety
    /// Same requirements as `unload_retryable`.
    pub(crate) unsafe fn unload_retryable_with_fault(
        &mut self,
        root: u64,
        hhdm_offset: u64,
        fail_after_unmap: bool,
    ) -> Result<(), &'static str> {
        if self.page == 0 || self.page_count == 0 {
            return Ok(());
        }
        for index in 0..self.page_count {
            let page = self.page + index as u64 * PAGE_SIZE;
            let frame = self.frames[index];
            match unsafe { page_table::lookup(root, page, hhdm_offset) } {
                Ok(mapping) if mapping.user && mapping.writable && !mapping.executable => {
                    if mapping.physical_page != frame {
                        return Err("task user-stack mapping no longer matches its owner frame");
                    }
                }
                Err(PageTableError::MissingEntry) => {
                    // The leaf may already have been removed by a prior attempt
                    // that failed while dropping the leaf's frame reference.
                }
                _ => return Err("task user-stack mapping ownership/permissions are invalid"),
            }
        }
        for index in 0..self.page_count {
            let page = self.page + index as u64 * PAGE_SIZE;
            if unsafe { page_table::lookup(root, page, hhdm_offset) }.is_ok() {
                let _ = unsafe { page_table::unmap_page(root, page, hhdm_offset) };
            }
        }
        if fail_after_unmap {
            return Err("injected task user-stack cleanup failure after unmap attempt");
        }
        for index in 0..self.page_count {
            let page = self.page + index as u64 * PAGE_SIZE;
            let frame = self.frames[index];
            if unsafe { page_table::lookup(root, page, hhdm_offset) }
                != Err(PageTableError::MissingEntry)
            {
                return Err("task user-stack unmap incomplete; ownership retained for retry");
            }
            match unsafe { crate::boot_frame_reference_count(frame) } {
                Some(1) => unsafe { crate::boot_frame_release(frame) }
                    .map_err(|_| "task user-stack frame release failed; retry required")?,
                None => {}
                _ => return Err("task user-stack frame reference state is not retryable"),
            }
            if unsafe { crate::boot_frame_is_allocated(frame) } {
                return Err("task user-stack frame remains allocated; ownership retained");
            }
        }
        self.page = 0;
        self.stack_pointer = 0;
        self.frames = [0; MAX_USER_STACK_PAGES];
        self.page_count = 0;
        Ok(())
    }

    /// Consuming compatibility helper for non-retryable callers.
    pub unsafe fn unload(mut self, root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
        unsafe { self.unload_retryable(root, hhdm_offset) }
    }
}

pub unsafe fn load(data: &[u8], root: u64, hhdm_offset: u64) -> Result<LoadedImage, &'static str> {
    unsafe { load_with_fault(data, root, hhdm_offset, ImageLoadFault::None) }
}

/// Deterministic process-image acquisition failpoint used by the live-task
/// rollback matrix. The injected failure is raised only after a page mapping
/// and its frame ownership have been transferred to `LoadedImage`.
///
/// # Safety
/// The process root must be active and page-table/frame mutation serialized.
pub(crate) unsafe fn load_with_fault(
    data: &[u8],
    root: u64,
    hhdm_offset: u64,
    fault: ImageLoadFault,
) -> Result<LoadedImage, &'static str> {
    let parsed = parse(data)?;
    let mut image = LoadedImage {
        entry: parsed.entry,
        pages: [0; MAX_IMAGE_PAGES],
        frames: [0; MAX_IMAGE_PAGES],
        page_count: 0,
    };
    for segment in parsed.segments.iter().take(parsed.count) {
        let Some(segment_end) = segment.virtual_address.checked_add(segment.memory_size) else {
            return Err(image_rollback_error(
                image,
                root,
                hhdm_offset,
                "ELF segment end overflow",
            ));
        };
        let page_start = segment.virtual_address & !(PAGE_SIZE - 1);
        let Some(page_end) = segment_end
            .checked_add(PAGE_SIZE - 1)
            .map(|end| end & !(PAGE_SIZE - 1))
        else {
            return Err(image_rollback_error(
                image,
                root,
                hhdm_offset,
                "ELF page end overflow",
            ));
        };
        let Some(file_virtual_end) = segment.virtual_address.checked_add(segment.file_size) else {
            return Err(image_rollback_error(
                image,
                root,
                hhdm_offset,
                "ELF file-backed virtual range overflow",
            ));
        };
        let flags = MapFlags {
            writable: segment.flags & PF_W != 0,
            user: true,
            executable: segment.flags & PF_X != 0,
        };
        let mut page = page_start;
        while page < page_end {
            let copy_start = page.max(segment.virtual_address);
            let copy_end = (page + PAGE_SIZE).min(file_virtual_end);
            let copy_source = if copy_start < copy_end {
                let source_start = segment
                    .offset
                    .checked_add(copy_start - segment.virtual_address)
                    .and_then(|offset| usize::try_from(offset).ok());
                let length = usize::try_from(copy_end - copy_start).ok();
                match (source_start, length) {
                    (Some(start), Some(length)) => match start.checked_add(length) {
                        Some(end) if data.get(start..end).is_some() => Some((start, length)),
                        _ => {
                            return Err(image_rollback_error(
                                image,
                                root,
                                hhdm_offset,
                                "ELF copy source lies outside validated input",
                            ));
                        }
                    },
                    _ => {
                        return Err(image_rollback_error(
                            image,
                            root,
                            hhdm_offset,
                            "ELF copy range conversion failed",
                        ));
                    }
                }
            } else {
                None
            };
            let frame = match crate::allocate_boot_frame() {
                Ok(frame) => frame,
                Err(_) => {
                    return Err(image_rollback_error(
                        image,
                        root,
                        hhdm_offset,
                        "no physical frame for ELF segment",
                    ));
                }
            };
            let destination = match hhdm_offset.checked_add(frame) {
                Some(address) => address as *mut u8,
                None => {
                    let frame_released = crate::boot_frame_release(frame).is_ok();
                    let rollback_error = image_rollback_error(
                        image,
                        root,
                        hhdm_offset,
                        "ELF frame HHDM address overflow",
                    );
                    return Err(if frame_released {
                        rollback_error
                    } else {
                        "ELF HHDM validation failed and rollback was incomplete"
                    });
                }
            };
            core::ptr::write_bytes(destination, 0, PAGE_SIZE as usize);
            if let Some((source_start, length)) = copy_source {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr().add(source_start),
                    destination.add((copy_start - page) as usize),
                    length,
                );
            }
            match page_table::map_page(root, page, frame, hhdm_offset, flags) {
                Ok(()) => {
                    image.pages[image.page_count] = page;
                    image.frames[image.page_count] = frame;
                    image.page_count += 1;
                    if crate::boot_frame_release(frame).is_err() {
                        let image_unmapped = image.unload(root, hhdm_offset).is_ok();
                        let frame_released = crate::boot_frame_release(frame).is_ok();
                        return Err(if image_unmapped && frame_released {
                            "ELF frame ownership transfer failed"
                        } else {
                            "ELF frame ownership transfer failed and rollback was incomplete"
                        });
                    }
                    if fault == ImageLoadFault::AfterMappedPages(image.page_count) {
                        let pages = image.pages;
                        let frames = image.frames;
                        let page_count = image.page_count;
                        if unsafe { image.unload(root, hhdm_offset) }.is_err()
                            || (0..page_count).any(|index| {
                                (unsafe { page_table::lookup(root, pages[index], hhdm_offset) })
                                    != Err(PageTableError::MissingEntry)
                                    || unsafe { crate::boot_frame_is_allocated(frames[index]) }
                            })
                        {
                            return Err(
                                "injected ELF image acquisition failure rollback incomplete",
                            );
                        }
                        return Err("injected ELF image acquisition failure after mapped page");
                    }
                }
                Err(PageTableError::UserMappingUnsupported) => {
                    let frame_released = crate::boot_frame_release(frame).is_ok();
                    let rollback_error = image_rollback_error(
                        image,
                        root,
                        hhdm_offset,
                        "ELF user mapping conflicts with page-table ancestry",
                    );
                    return Err(if frame_released {
                        rollback_error
                    } else {
                        "ELF mapping conflict and rollback was incomplete"
                    });
                }
                Err(_) => {
                    let frame_released = crate::boot_frame_release(frame).is_ok();
                    let rollback_error = image_rollback_error(
                        image,
                        root,
                        hhdm_offset,
                        "ELF segment page mapping failed",
                    );
                    return Err(if frame_released {
                        rollback_error
                    } else {
                        "ELF map failed and rollback was incomplete"
                    });
                }
            }
            page += PAGE_SIZE;
        }
    }
    Ok(image)
}

/// Load a statically linked ELF64 process image and allocate its initial
/// private stack at `stack_page`. The stack address is supplied by the caller
/// so different tasks in one process can receive distinct stacks. On stack
/// acquisition failure, the already loaded image is rolled back before this
/// function returns.
pub unsafe fn load_program(
    data: &[u8],
    root: u64,
    hhdm_offset: u64,
    stack_page: u64,
) -> Result<LoadedProgram, &'static str> {
    let image = load(data, root, hhdm_offset)?;
    let stack = match allocate_user_stack(root, hhdm_offset, stack_page) {
        Ok(stack) => stack,
        Err(error) => {
            image
                .unload(root, hhdm_offset)
                .map_err(|_| "user stack creation failed and image rollback was incomplete")?;
            return Err(error);
        }
    };
    Ok(LoadedProgram { image, stack })
}

/// Allocate one private writable/NX user stack for a task in an existing
/// process root. This allows sibling tasks to share the process ELF mappings
/// while owning different stack pages.
pub unsafe fn allocate_user_stack(
    root: u64,
    hhdm_offset: u64,
    stack_page: u64,
) -> Result<UserStack, &'static str> {
    unsafe { allocate_user_stack_pages(root, hhdm_offset, stack_page, 1) }
}

/// Allocate `page_count` contiguous writable/NX user stack pages starting at
/// `stack_page`. On any mapping failure, all prior pages and frames are rolled back.
pub unsafe fn allocate_user_stack_pages(
    root: u64,
    hhdm_offset: u64,
    stack_page: u64,
    page_count: usize,
) -> Result<UserStack, &'static str> {
    if page_count == 0 || page_count > MAX_USER_STACK_PAGES {
        return Err("user stack page count is outside supported capacity");
    }
    let total_bytes = (page_count as u64)
        .checked_mul(PAGE_SIZE)
        .ok_or("user stack size overflow")?;
    let stack_end = stack_page
        .checked_add(total_bytes)
        .ok_or("user stack top overflow")?;
    if stack_page & (PAGE_SIZE - 1) != 0 || stack_page < USER_MIN || stack_end > USER_MAX {
        return Err("user stack page is unaligned or outside the supported user range");
    }
    let stack_pointer = stack_end
        .checked_sub(16)
        .ok_or("ELF user stack pointer overflow")?;

    let mut stack = UserStack {
        page: stack_page,
        stack_pointer,
        frames: [0; MAX_USER_STACK_PAGES],
        page_count: 0,
    };

    for index in 0..page_count {
        let page = stack_page + index as u64 * PAGE_SIZE;
        match page_table::lookup(root, page, hhdm_offset) {
            Err(PageTableError::MissingEntry) => {}
            Ok(_) => {
                let _ = stack.unload(root, hhdm_offset);
                return Err("user stack page is already mapped");
            }
            Err(_) => {
                let _ = stack.unload(root, hhdm_offset);
                return Err("could not validate user stack page-table slot");
            }
        }
        let stack_frame = match crate::allocate_boot_frame() {
            Ok(frame) => frame,
            Err(_) => {
                let _ = stack.unload(root, hhdm_offset);
                return Err("no frame for ELF user stack");
            }
        };
        let Some(stack_hhdm_address) = hhdm_offset.checked_add(stack_frame) else {
            let _ = crate::boot_frame_release(stack_frame);
            let _ = stack.unload(root, hhdm_offset);
            return Err("user-stack HHDM address overflow");
        };
        core::ptr::write_bytes(stack_hhdm_address as *mut u8, 0, PAGE_SIZE as usize);
        if page_table::map_page(
            root,
            page,
            stack_frame,
            hhdm_offset,
            MapFlags {
                writable: true,
                user: true,
                executable: false,
            },
        )
        .is_err()
        {
            let _ = crate::boot_frame_release(stack_frame);
            let _ = stack.unload(root, hhdm_offset);
            return Err("could not map ELF user stack writable and NX");
        }
        if crate::boot_frame_release(stack_frame).is_err() {
            let _ = page_table::unmap_page(root, page, hhdm_offset);
            let _ = crate::boot_frame_release(stack_frame);
            let _ = stack.unload(root, hhdm_offset);
            return Err("could not transfer ELF stack-frame ownership");
        }
        stack.frames[index] = stack_frame;
        stack.page_count += 1;
    }

    Ok(stack)
}

/// Load and execute the deterministic ELF fixture through the test-only syscall ABI.
pub unsafe fn smoke(data: &[u8], root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
    if page_table::active_root() != root || data.len() > 16 * 1024 * 1024 {
        return Err("ELF smoke root or input size precondition failed");
    }
    let flags: u64;
    core::arch::asm!("pushfq; pop {}", out(reg) flags, options(preserves_flags));
    if flags & (1 << 9) != 0 {
        return Err("ELF CPL3 smoke requires local interrupts disabled");
    }
    let program = load_program(data, root, hhdm_offset, USER_STACK)?;
    if program.image.remaining_page_count() != 2 {
        let _ = program.unload(root, hhdm_offset);
        return Err("ELF smoke fixture did not load exactly two image pages");
    }
    let peer_stack = match allocate_user_stack(root, hhdm_offset, USER_STACK_PEER) {
        Ok(stack) => stack,
        Err(error) => {
            let _ = program.unload(root, hhdm_offset);
            return Err(error);
        }
    };
    let outcome = (|| {
        let entry_mapping = page_table::lookup(root, program.entry(), hhdm_offset)
            .map_err(|_| "ELF entry mapping is missing")?;
        let stack_mapping = page_table::lookup(root, program.stack.page(), hhdm_offset)
            .map_err(|_| "ELF stack mapping is missing")?;
        let bss_mapping = page_table::lookup(root, program.entry() + PAGE_SIZE, hhdm_offset)
            .map_err(|_| "ELF second-segment BSS mapping is missing")?;
        let peer_stack_mapping = page_table::lookup(root, peer_stack.page(), hhdm_offset)
            .map_err(|_| "ELF peer-task stack mapping is missing")?;
        if !entry_mapping.user
            || entry_mapping.writable
            || !entry_mapping.executable
            || !bss_mapping.user
            || !bss_mapping.writable
            || bss_mapping.executable
            || !stack_mapping.user
            || !stack_mapping.writable
            || stack_mapping.executable
            || !peer_stack_mapping.user
            || !peer_stack_mapping.writable
            || peer_stack_mapping.executable
            || stack_mapping.physical_page == peer_stack_mapping.physical_page
            || program.stack.page() == peer_stack.page()
        {
            return Err("ELF image or per-task stack ownership/permissions are invalid");
        }
        let bss_probe = hhdm_offset
            .checked_add(entry_mapping.physical_page)
            .and_then(|base| base.checked_add(PAGE_SIZE - 1))
            .ok_or("ELF BSS probe HHDM overflow")? as *const u8;
        if bss_probe.read_volatile() != 0 {
            return Err("ELF segment memory beyond file bytes was not zero-filled");
        }
        let bss_page = hhdm_offset
            .checked_add(bss_mapping.physical_page)
            .ok_or("ELF BSS page HHDM overflow")? as *const u8;
        if unsafe { core::slice::from_raw_parts(bss_page, PAGE_SIZE as usize) }
            .iter()
            .any(|byte| *byte != 0)
        {
            return Err("ELF zero-file-size RW BSS segment was not zero-filled");
        }
        crate::interrupts::QOSYS_USER_SYSCALLS.store(0, core::sync::atomic::Ordering::Relaxed);
        let exit_status =
            crate::interrupts::user_exit_status_slot(crate::syscall::active_thread_id())
                .ok_or("ELF process has no exit-status slot")?;
        exit_status.store(u64::MAX, core::sync::atomic::Ordering::Relaxed);
        crate::interrupts::enter_user_mode(program.entry(), program.stack_pointer());
        if crate::interrupts::QOSYS_USER_SYSCALLS.load(core::sync::atomic::Ordering::Relaxed) != 1
            || exit_status.load(core::sync::atomic::Ordering::Relaxed) != 0
        {
            return Err("ELF userspace syscall return/exit sequence failed");
        }
        Ok(())
    })();
    let peer_stack_cleanup = peer_stack.unload(root, hhdm_offset);
    let program_cleanup = program.unload(root, hhdm_offset);
    outcome?;
    peer_stack_cleanup?;
    program_cleanup?;
    crate::serial_write("QOSys: ELF loader process-image/task-stack ownership self-test passed; image_pages=single_process_mapping; user_stacks=2; stack_vas=distinct; stack_frames=distinct; permissions=RW_NX; cleanup=passed.\n");
    Ok(())
}

static ELF_SELFTEST_STAGING: crate::sync::IrqSpinLock<[u8; 65_536]> =
    crate::sync::IrqSpinLock::new([0u8; 65_536]);

/// Read the frozen ELF smoke image from the initialized boot VFS and execute
/// it in the caller's already-attached process root. Single-core bring-up only.
pub unsafe fn boot_module_process_smoke(root: u64, hhdm_offset: u64) -> Result<(), &'static str> {
    let path = b"/boot/qosys-user-smoke.elf";
    crate::vfs::with_module_bytes(path, |bytes| unsafe { smoke(bytes, root, hhdm_offset) })
        .map_err(|_| "ELF boot module is absent or invalid in VFS")?
}

/// Exercise malformed-image rejection using bounded in-memory mutations of the
/// known-good fixture. These checks validate parser logic, not arbitrary pointers.
pub fn self_test(valid_fixture: &[u8]) -> Result<(), &'static str> {
    let mut candidate = ELF_SELFTEST_STAGING.lock();
    if valid_fixture.len() > candidate.len() || parse(valid_fixture).is_err() {
        return Err("ELF parser self-test fixture is invalid");
    }
    let len = valid_fixture.len();
    candidate[..len].copy_from_slice(valid_fixture);
    let must_reject = |image: &[u8]| parse(image).is_err();

    candidate[0] = 0;
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted malformed identification");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[18..20].copy_from_slice(&3u16.to_le_bytes());
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted unsupported machine");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[32..40].copy_from_slice(&u64::MAX.to_le_bytes());
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted out-of-file program headers");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[68..72].copy_from_slice(&(PF_R | PF_W | PF_X).to_le_bytes());
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted writable-executable segment");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[72..80].copy_from_slice(&u64::MAX.to_le_bytes());
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted out-of-file segment bytes");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[64..68].copy_from_slice(&PT_INTERP.to_le_bytes());
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted PT_INTERP");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[56..58].copy_from_slice(&2u16.to_le_bytes());
    candidate[120..176].copy_from_slice(&valid_fixture[64..120]);
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted overlapping load segments");
    }
    candidate[..len].copy_from_slice(valid_fixture);
    candidate[24..32].copy_from_slice(&0x0000_0000_6000_0000u64.to_le_bytes());
    if !must_reject(&candidate[..len]) {
        return Err("ELF parser accepted entry outside executable segment");
    }
    Ok(())
}
