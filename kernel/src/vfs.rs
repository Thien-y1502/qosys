//! Bounded read-only VFS view over files supplied as Limine boot modules.
//! The module bytes stay owned by the bootloader; this layer only indexes them.

use core::ptr::{addr_of, addr_of_mut, copy_nonoverlapping, read_volatile};

pub const MODULE_REQUEST_ID: [u64; 4] = [
    0xc7b1_dd30_df4c_8b88,
    0x0a82_e883_a194_f07b,
    0x3e7e_2797_02be_32af,
    0xca1c_4f3b_d128_0cee,
];
const MAX_FILES: usize = 12;
// Store the maximum 127 path bytes plus the position used to observe NUL.
const MAX_PATH: usize = 128;
const MAX_FILE_SIZE: usize = 16 * 1024 * 1024;

#[repr(C)]
pub struct LimineFile {
    revision: u64,
    address: *const u8,
    size: u64,
    path: *const u8,
    string: *const u8,
    media_type: u32,
    unused: u32,
    tftp_ipv4: [u8; 4],
    tftp_port: u32,
    partition_index: u32,
    mbr_disk_id: u32,
    gpt_disk_uuid: [u8; 16],
    gpt_part_uuid: [u8; 16],
    part_uuid: [u8; 16],
}

#[repr(C)]
pub struct LimineModuleResponse {
    revision: u64,
    module_count: u64,
    modules: *const *const LimineFile,
}

#[derive(Clone, Copy)]
struct BootFile {
    path: [u8; MAX_PATH],
    path_len: usize,
    data: *const u8,
    len: usize,
}

impl BootFile {
    const EMPTY: Self = Self {
        path: [0; MAX_PATH],
        path_len: 0,
        data: core::ptr::null(),
        len: 0,
    };
}

struct BootVfs {
    files: [BootFile; MAX_FILES],
    count: usize,
}

impl BootVfs {
    const EMPTY: Self = Self {
        files: [BootFile::EMPTY; MAX_FILES],
        count: 0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfsError {
    InvalidResponse,
    TooManyFiles,
    InvalidModule,
    InvalidPath,
    DuplicatePath,
    NotInitialized,
    NotFound,
    OffsetOutOfRange,
}

static mut BOOT_VFS: BootVfs = BootVfs::EMPTY;

fn valid_path(path: &[u8]) -> bool {
    if path.is_empty()
        || path[0] != b'/'
        || path.iter().any(|b| !b.is_ascii_graphic() || *b == b'\\')
    {
        return false;
    }
    !path
        .split(|b| *b == b'/')
        .any(|part| part == b"." || part == b"..")
}

/// Initialize once during single-threaded boot from the Limine module response.
/// Limine owns and must retain the backing bytes while this VFS is in use.
pub unsafe fn initialize(response: *const LimineModuleResponse) -> Result<usize, VfsError> {
    if response.is_null() {
        return Err(VfsError::InvalidResponse);
    }
    let response = &*response;
    let count = usize::try_from(response.module_count).map_err(|_| VfsError::TooManyFiles)?;
    if count == 0 || count > MAX_FILES || response.modules.is_null() {
        return Err(VfsError::InvalidResponse);
    }
    let modules = core::slice::from_raw_parts(response.modules, count);
    let mut next = BootVfs::EMPTY;
    for (index, module_ptr) in modules.iter().enumerate() {
        if module_ptr.is_null() {
            return Err(VfsError::InvalidModule);
        }
        let module = &**module_ptr;
        let len = usize::try_from(module.size).map_err(|_| VfsError::InvalidModule)?;
        if module.address.is_null()
            || module.string.is_null()
            || len == 0
            || len > MAX_FILE_SIZE
            || module.address.addr().checked_add(len).is_none()
        {
            return Err(VfsError::InvalidModule);
        }
        let mut path = [0u8; MAX_PATH];
        let mut path_len = 0;
        while path_len < MAX_PATH {
            let byte = read_volatile(module.string.add(path_len));
            if byte == 0 {
                break;
            }
            path[path_len] = byte;
            path_len += 1;
        }
        if path_len == 0 || path_len == MAX_PATH || !valid_path(&path[..path_len]) {
            return Err(VfsError::InvalidPath);
        }
        if next.files[..index]
            .iter()
            .any(|f| f.path_len == path_len && f.path[..path_len] == path[..path_len])
        {
            return Err(VfsError::DuplicatePath);
        }
        next.files[index] = BootFile {
            path,
            path_len,
            data: module.address,
            len,
        };
    }
    next.count = count;
    addr_of_mut!(BOOT_VFS).write(next);
    Ok(count)
}

/// Access the immutable Limine boot module bytes without copying onto a kernel stack.
pub fn with_module_bytes<F, R>(path: &[u8], f: F) -> Result<R, VfsError>
where
    F: FnOnce(&[u8]) -> R,
{
    if !valid_path(path) {
        return Err(VfsError::InvalidPath);
    }
    let vfs = unsafe { &*addr_of!(BOOT_VFS) };
    if vfs.count == 0 {
        return Err(VfsError::NotInitialized);
    }
    let file = vfs.files[..vfs.count]
        .iter()
        .find(|file| file.path_len == path.len() && file.path[..file.path_len] == *path)
        .ok_or(VfsError::NotFound)?;
    if file.data.is_null() || file.len == 0 || file.len > MAX_FILE_SIZE {
        return Err(VfsError::InvalidModule);
    }
    let bytes = unsafe { core::slice::from_raw_parts(file.data, file.len) };
    Ok(f(bytes))
}

/// Copy a bounded portion of a boot module into a caller-owned buffer.
pub fn read_file(path: &[u8], offset: usize, output: &mut [u8]) -> Result<usize, VfsError> {
    if !valid_path(path) {
        return Err(VfsError::InvalidPath);
    }
    let vfs = unsafe { &*addr_of!(BOOT_VFS) };
    if vfs.count == 0 {
        return Err(VfsError::NotInitialized);
    }
    let file = vfs.files[..vfs.count]
        .iter()
        .find(|f| f.path_len == path.len() && f.path[..f.path_len] == *path)
        .ok_or(VfsError::NotFound)?;
    if offset > file.len {
        return Err(VfsError::OffsetOutOfRange);
    }
    let count = output.len().min(file.len - offset);
    if count != 0 {
        unsafe {
            copy_nonoverlapping(file.data.add(offset), output.as_mut_ptr(), count);
        }
    }
    Ok(count)
}

pub fn file_len(path: &[u8]) -> Result<usize, VfsError> {
    if !valid_path(path) {
        return Err(VfsError::InvalidPath);
    }
    let vfs = unsafe { &*addr_of!(BOOT_VFS) };
    if vfs.count == 0 {
        return Err(VfsError::NotInitialized);
    }
    vfs.files[..vfs.count]
        .iter()
        .find(|f| f.path_len == path.len() && f.path[..f.path_len] == *path)
        .map(|file| file.len)
        .ok_or(VfsError::NotFound)
}

/// Hash one immutable boot module with bounded scratch memory.
pub fn sha256_file(path: &[u8]) -> Result<[u8; 32], VfsError> {
    let length = file_len(path)?;
    let mut hasher = crate::sha256::Sha256::new();
    let mut offset = 0usize;
    let mut chunk = [0u8; 4096];
    while offset < length {
        let read = read_file(path, offset, &mut chunk)?;
        if read == 0 {
            return Err(VfsError::InvalidModule);
        }
        hasher.update(&chunk[..read]);
        offset = offset.checked_add(read).ok_or(VfsError::InvalidModule)?;
    }
    Ok(hasher.finalize())
}

pub unsafe fn response_from_request_slot(
    slot: *const *const LimineModuleResponse,
) -> *const LimineModuleResponse {
    read_volatile(slot)
}

pub fn smoke_test() -> Result<usize, VfsError> {
    const PATH: &[u8] = b"/boot/qosys-vfs-smoke.txt";
    const EXPECTED: &[u8] = b"QOSYS-VFS-SMOKE-V1\nread-only module-backed file\n";
    let mut bytes = [0u8; 64];
    let first = read_file(PATH, 0, &mut bytes[..9])?;
    let rest = read_file(PATH, first, &mut bytes[first..])?;
    let total = first + rest;
    if &bytes[..total] != EXPECTED {
        return Err(VfsError::InvalidModule);
    }
    if read_file(PATH, total, &mut bytes)? != 0 {
        return Err(VfsError::InvalidModule);
    }
    if read_file(b"/missing", 0, &mut bytes) != Err(VfsError::NotFound) {
        return Err(VfsError::InvalidModule);
    }
    if read_file(PATH, total + 1, &mut bytes) != Err(VfsError::OffsetOutOfRange) {
        return Err(VfsError::InvalidModule);
    }
    if read_file(b"/../escape", 0, &mut bytes) != Err(VfsError::InvalidPath) {
        return Err(VfsError::InvalidModule);
    }
    Ok(total)
}
