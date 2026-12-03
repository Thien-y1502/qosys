#![no_std]

pub const EINVAL: i64 = -1;
pub const EFAULT: i64 = -2;
pub const ENOSYS: i64 = -3;
pub const EABI: i64 = -4;
pub const EACCES: i64 = -5;
pub const ESTALE: i64 = -6;
pub const ENOTSUP: i64 = -7;
pub const ENOSPC: i64 = -8;
pub const EAGAIN: i64 = -9;
pub const EINTR: i64 = -10;
pub const ETIMEDOUT: i64 = -11;
pub const ECANCELED: i64 = -12;
pub const EIO: i64 = -13;

pub const CLOCK_KERNEL_MONOTONIC: u32 = 0;
pub const CLOCK_BOOT_MONOTONIC: u32 = 1;

pub const BOOT_PROFILE_IDEAL: u8 = 1;
pub const BOOT_PROFILE_ALTERNATE: u8 = 2;

pub const IPC_TIMEOUT_POLL: u64 = 0;
pub const IPC_TIMEOUT_INFINITE: u64 = u64::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AbiInfoV0 {
    pub size_bytes: u32,
    pub abi_major: u16,
    pub abi_minor: u16,
    pub max_ipc_payload_bytes: u32,
    pub max_ipc_handles: u32,
    pub feature_bits: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockInfoV0 {
    pub clock_id: u32,
    pub flags: u32,
    pub ticks: u64,
    pub frequency_hz: u64,
}

impl ClockInfoV0 {
    pub fn elapsed_ns(&self) -> Option<u64> {
        if self.frequency_hz == 0 {
            return None;
        }
        let ns = (self.ticks as u128)
            .checked_mul(1_000_000_000_u128)?
            / (self.frequency_hz as u128);
        u64::try_from(ns).ok()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IpcTransferV0 {
    pub handle: u64,
    pub rights_subset: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootPolicyV0 {
    pub active_profile: u8,
    pub graph_generation: u64,
}

impl BootPolicyV0 {
    pub const WIRE_LEN: usize = 16;

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::WIRE_LEN
            || !eq_bytes(&bytes[..4], b"QCFG")
            || bytes[4] != 1
            || (bytes[5] != BOOT_PROFILE_IDEAL && bytes[5] != BOOT_PROFILE_ALTERNATE)
            || bytes[6] != 0
            || bytes[7] != 0
        {
            return None;
        }
        let graph_generation = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        if graph_generation == 0 {
            return None;
        }
        Some(Self {
            active_profile: bytes[5],
            graph_generation,
        })
    }

    pub fn encode(&self, out: &mut [u8; Self::WIRE_LEN]) {
        out[0..4].copy_from_slice(b"QCFG");
        out[4] = 1;
        out[5] = self.active_profile;
        out[6] = 0;
        out[7] = 0;
        out[8..16].copy_from_slice(&self.graph_generation.to_le_bytes());
    }
}

pub fn abi_info(out: &mut AbiInfoV0) -> Result<(), i64> {
    let result: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 1u64 => result,
            in("rdi") (out as *mut AbiInfoV0) as u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok(())
    } else {
        Err(result as i64)
    }
}

pub fn log_write(bytes: &[u8]) -> Result<(), i64> {
    let result: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 2u64 => result,
            in("rdi") bytes.as_ptr() as u64,
            in("rsi") bytes.len() as u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok(())
    } else {
        Err(result as i64)
    }
}

pub fn log(bytes: &[u8]) {
    let _ = log_write(bytes);
}

pub fn exit(status: u32) -> ! {
    unsafe {
        core::arch::asm!(
            "syscall",
            in("rax") 3u64,
            in("rdi") status as u64,
            options(noreturn, nostack)
        );
    }
}

pub fn handle_close(handle: u64) -> Result<(), i64> {
    let result: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 4u64 => result,
            in("rdi") handle,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok(())
    } else {
        Err(result as i64)
    }
}

pub fn ipc_send(handle: u64, bytes: &[u8]) -> Result<(), i64> {
    ipc_send_with_handles(handle, bytes, &[])
}

pub fn ipc_send_with_handles(
    handle: u64,
    bytes: &[u8],
    transfers: &[IpcTransferV0],
) -> Result<(), i64> {
    let result: u64;
    let ptr = if transfers.is_empty() {
        0u64
    } else {
        transfers.as_ptr() as u64
    };
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 5u64 => result,
            in("rdi") handle,
            in("rsi") bytes.as_ptr() as u64,
            in("rdx") bytes.len() as u64,
            in("r10") ptr,
            in("r8") transfers.len() as u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok(())
    } else {
        Err(result as i64)
    }
}

pub fn ipc_recv(handle: u64, bytes: &mut [u8]) -> Result<usize, i64> {
    ipc_recv_timeout(handle, bytes, IPC_TIMEOUT_POLL)
}

pub fn ipc_recv_blocking(handle: u64, bytes: &mut [u8]) -> Result<usize, i64> {
    ipc_recv_timeout(handle, bytes, IPC_TIMEOUT_INFINITE)
}

pub fn ipc_recv_timeout(handle: u64, bytes: &mut [u8], timeout_ns: u64) -> Result<usize, i64> {
    let mut dummy = [0u64; 0];
    match ipc_recv_with_handles_timeout(handle, bytes, &mut dummy, timeout_ns) {
        Ok((len, _)) => Ok(len),
        Err((err, _, _)) => Err(err),
    }
}

pub fn ipc_recv_with_handles(
    handle: u64,
    bytes: &mut [u8],
    handles: &mut [u64],
) -> Result<(usize, usize), (i64, usize, usize)> {
    ipc_recv_with_handles_timeout(handle, bytes, handles, IPC_TIMEOUT_POLL)
}

pub fn ipc_recv_with_handles_timeout(
    handle: u64,
    bytes: &mut [u8],
    handles: &mut [u64],
    timeout_ns: u64,
) -> Result<(usize, usize), (i64, usize, usize)> {
    let result: u64;
    let payload_len: u64;
    let handle_len: u64;
    let handles_ptr = if handles.is_empty() {
        0u64
    } else {
        handles.as_mut_ptr() as u64
    };
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 6u64 => result,
            in("rdi") handle,
            in("rsi") bytes.as_mut_ptr() as u64,
            inlateout("rdx") bytes.len() as u64 => payload_len,
            inlateout("r10") handles_ptr => handle_len,
            in("r8") handles.len() as u64,
            in("r9") timeout_ns,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok((payload_len as usize, handle_len as usize))
    } else {
        Err((result as i64, payload_len as usize, handle_len as usize))
    }
}

pub fn handle_transfer(
    handle: u64,
    target_process: u64,
    rights_subset: u32,
) -> Result<u64, i64> {
    let result: u64;
    let new_handle: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 7u64 => result,
            in("rdi") handle,
            in("rsi") target_process,
            inlateout("rdx") rights_subset as u64 => new_handle,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok(new_handle)
    } else {
        Err(result as i64)
    }
}

pub fn clock_read(clock_id: u32, out: &mut ClockInfoV0) -> Result<(), i64> {
    let result: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 8u64 => result,
            in("rdi") clock_id as u64,
            in("rsi") (out as *mut ClockInfoV0) as u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if result == 0 {
        Ok(())
    } else {
        Err(result as i64)
    }
}

pub fn clock_monotonic_ns() -> Result<u64, i64> {
    let mut info = ClockInfoV0::default();
    clock_read(CLOCK_KERNEL_MONOTONIC, &mut info)?;
    info.elapsed_ns().ok_or(ENOTSUP)
}

pub fn spin_pause(iterations: u32) {
    let mut n = iterations;
    while n != 0 {
        core::hint::spin_loop();
        n -= 1;
    }
}

pub fn eq_bytes(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    for index in 0..left.len() {
        let a = unsafe { core::ptr::read_volatile(left.as_ptr().add(index)) };
        let b = unsafe { core::ptr::read_volatile(right.as_ptr().add(index)) };
        if a != b {
            return false;
        }
    }
    true
}

pub fn copy_bytes(destination: &mut [u8], source: &[u8]) -> bool {
    if destination.len() != source.len() {
        return false;
    }
    for index in 0..destination.len() {
        let byte = unsafe { core::ptr::read_volatile(source.as_ptr().add(index)) };
        unsafe { core::ptr::write_volatile(destination.as_mut_ptr().add(index), byte) };
    }
    true
}

pub fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|part| eq_bytes(part, needle))
}

pub fn write_hex_bytes(src: &[u8], out: &mut [u8]) -> usize {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let count = src.len().min(out.len() / 2);
    for index in 0..count {
        let byte = src[index];
        out[index * 2] = HEX[(byte >> 4) as usize];
        out[index * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    count * 2
}

pub fn write_u64_dec(mut value: u64, out: &mut [u8]) -> usize {
    let mut tmp = [0u8; 20];
    let mut len = 0usize;
    if value == 0 {
        tmp[0] = b'0';
        len = 1;
    } else {
        while value != 0 {
            tmp[len] = b'0' + (value % 10) as u8;
            value /= 10;
            len += 1;
        }
    }
    let count = len.min(out.len());
    for i in 0..count {
        out[i] = tmp[len - 1 - i];
    }
    count
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_info_computes_nanoseconds() {
        let info = ClockInfoV0 {
            clock_id: 0,
            flags: 0,
            ticks: 123_456,
            frequency_hz: 100_000_000,
        };
        assert_eq!(info.elapsed_ns(), Some(1_234_560));
        assert_eq!(
            ClockInfoV0 {
                clock_id: 0,
                flags: 0,
                ticks: 10,
                frequency_hz: 0,
            }
            .elapsed_ns(),
            None
        );
    }

    #[test]
    fn boot_policy_round_trips_and_rejects_bad_input() {
        let policy = BootPolicyV0 {
            active_profile: BOOT_PROFILE_ALTERNATE,
            graph_generation: 7,
        };
        let mut buf = [0u8; BootPolicyV0::WIRE_LEN];
        policy.encode(&mut buf);
        assert_eq!(BootPolicyV0::decode(&buf), Some(policy));
        buf[5] = 9;
        assert_eq!(BootPolicyV0::decode(&buf), None);
        buf[5] = BOOT_PROFILE_IDEAL;
        buf[0] = b'X';
        assert_eq!(BootPolicyV0::decode(&buf), None);
    }

    #[test]
    fn formatting_helpers_match_expected_ascii() {
        let mut dec = [0u8; 20];
        let n = write_u64_dec(4096, &mut dec);
        assert_eq!(&dec[..n], b"4096");
        let n0 = write_u64_dec(0, &mut dec);
        assert_eq!(&dec[..n0], b"0");

        let mut hex = [0u8; 8];
        let h = write_hex_bytes(&[0x0f, 0xa5, 0x10, 0xff], &mut hex);
        assert_eq!(&hex[..h], b"0fa510ff");
    }

    #[test]
    fn ipc_timeout_constants_match_qosys_sys_v0_abi() {
        assert_eq!(IPC_TIMEOUT_POLL, 0);
        assert_eq!(IPC_TIMEOUT_INFINITE, u64::MAX);
    }
}
