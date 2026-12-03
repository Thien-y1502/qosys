#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]

use qosys_cpl3_rt::{
    abi_info, clock_read, eq_bytes, exit, handle_close, ipc_recv, ipc_recv_blocking, ipc_send, log,
    spin_pause, AbiInfoV0, ClockInfoV0, EACCES, EAGAIN, ESTALE,
};
use qosys_exec_parser::parse_exec_result_v0;

const PRI_SEND: u64 = 0x0000_0001_0000_0001;
const PRI_RECV: u64 = 0x0000_0001_0000_0002;
const QEXECD_SUBMIT_SEND: u64 = 0x0000_0001_0000_0003;
const QEXECD_RESULT_RECV: u64 = 0x0000_0001_0000_0004;

const EXIT_SUCCESS: u32 = 44;
const MAX_MSG: usize = 2048;

// Byte-identical 257-byte Bell request (`qosys.exec.v0`, `backend="vqpu.local"`).
pub const EXEC_REQUEST: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"bell-001","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
const _: () = assert!(EXEC_REQUEST.len() == 257);

static mut RX_BUF: [u8; MAX_MSG] = [0; MAX_MSG];

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    exit(99)
}

fn recv_blocking(handle: u64, buf: &mut [u8]) -> usize {
    match ipc_recv_blocking(handle, buf) {
        Ok(len) => len,
        Err(_) => exit(98),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn qosys_app_secondary_entry() -> ! {
    // Allow APIC timer preemption window.
    spin_pause(0x0002_0000);

    let rx = unsafe { &mut *core::ptr::addr_of_mut!(RX_BUF) };

    // 1. G6: Stale handle close (exactly 1 call -> -ESTALE).
    if handle_close(0x0000_0001_0000_FFFF) != Err(ESTALE) {
        exit(91);
    }

    // 2. SYS_ABI_INFO check.
    let mut info = AbiInfoV0::default();
    if abi_info(&mut info).is_err() || info.size_bytes != 24 || info.max_ipc_handles != 16 {
        exit(90);
    }

    // 3. G7-2: Wrong-right capability checks + clock read.
    if ipc_send(QEXECD_RESULT_RECV, b"X") != Err(EACCES) {
        exit(89);
    }
    if ipc_recv(QEXECD_SUBMIT_SEND, rx) != Err(EACCES) {
        exit(89);
    }
    let mut clk = ClockInfoV0::default();
    if clock_read(0, &mut clk).is_err() || clk.frequency_hz == 0 {
        exit(89);
    }

    // 4. G6 reciprocal exchange with app.primary (QOSZ / QOSY / QOSX + reclaim retry).
    if ipc_send(PRI_SEND, b"QOSZ").is_err() {
        exit(88);
    }
    let len1 = recv_blocking(PRI_RECV, &mut rx[..4]);
    if len1 != 4 || !eq_bytes(&rx[..4], b"QOSY") {
        exit(88);
    }
    let len2 = recv_blocking(PRI_RECV, &mut rx[..4]);
    if len2 != 4 || !eq_bytes(&rx[..4], b"QOSX") {
        exit(88);
    }
    if ipc_recv(PRI_RECV, &mut rx[..4]) != Err(EAGAIN) {
        exit(88);
    }

    // 5. G7-1 / G7-2 / G7-3: Submit byte-identical 257-byte Bell request to qexecd.
    if ipc_send(QEXECD_SUBMIT_SEND, EXEC_REQUEST).is_err() {
        exit(87);
    }
    let rlen = recv_blocking(QEXECD_RESULT_RECV, rx);
    let bell = parse_exec_result_v0(&rx[..rlen]).unwrap_or_else(|| exit(86));
    if !bell.is_valid_bell_completed(16) {
        exit(86);
    }

    // 6. Close session with qexecd and exit 44.
    if ipc_send(QEXECD_SUBMIT_SEND, b"QBYE").is_err() {
        exit(85);
    }
    log(b"QAPP_SECONDARY: G7-1..G7-3 verified; exit=44\n");
    exit(EXIT_SUCCESS);
}

#[cfg(not(test))]
core::arch::global_asm!(
    ".global _start",
    "_start:",
    "call qosys_app_secondary_entry",
    "ud2",
);

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_bell_request_is_exact_257_bytes_and_valid() {
        assert_eq!(EXEC_REQUEST.len(), 257);
        let parsed = qosys_exec_parser::parse_exec_v0(EXEC_REQUEST).unwrap();
        assert_eq!(parsed.request_id, b"bell-001");
        assert_eq!(parsed.qubits, 2);
        assert_eq!(parsed.shots, 16);
    }
}
