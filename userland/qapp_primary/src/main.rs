#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]

use qosys_cpl3_rt::{
    abi_info, clock_read, eq_bytes, exit, handle_close, ipc_recv, ipc_recv_blocking,
    ipc_recv_with_handles, ipc_recv_with_handles_timeout, ipc_send, log, spin_pause, write_u64_dec,
    AbiInfoV0, ClockInfoV0, EACCES, EAGAIN, EFAULT, EINVAL, ENOSPC, ESTALE, IPC_TIMEOUT_INFINITE,
};
use qosys_exec_parser::{parse_exec_result_v0, ResultStatus};

const FIXTURE_RECV: u64 = 0x0000_0001_0000_0001;
const FIXTURE_SEND: u64 = 0x0000_0001_0000_0002;
const SEC_RECV: u64 = 0x0000_0001_0000_0003;
const SEC_SEND: u64 = 0x0000_0001_0000_0004;
const QEXECD_SUBMIT_SEND: u64 = 0x0000_0001_0000_0005;
const QEXECD_RESULT_RECV: u64 = 0x0000_0001_0000_0006;

const EXIT_SUCCESS: u32 = 42;
const MAX_MSG: usize = 2048;

// Frozen byte-identical 257-byte Bell request (`qosys.exec.v0`, `backend="vqpu.local"`).
pub const EXEC_REQUEST: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"bell-001","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
const _: () = assert!(EXEC_REQUEST.len() == 257);

const NEG_REJECT_REQ: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"reject-1","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":true},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
const NEG_FAULT_REQ: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"fault-001","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
const NEG_TIMEOUT_REQ: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"timeout-001","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
const NEG_CANCEL_WIN_REQ: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"cancel-win","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
const NEG_CANCEL_LATE_REQ: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"cancel-late","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;

static mut RX_BUF: [u8; MAX_MSG] = [0; MAX_MSG];
static mut LOG_BUF: [u8; 256] = [0; 256];

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    exit(99)
}

fn push_bytes(buf: &mut [u8], at: &mut usize, src: &[u8]) {
    let n = src.len().min(buf.len().saturating_sub(*at));
    for i in 0..n {
        buf[*at + i] = src[i];
    }
    *at += n;
}

fn emit_metric(metric: &[u8], samples: u64, t0: &ClockInfoV0, t1: &ClockInfoV0) {
    let buf = unsafe { &mut *core::ptr::addr_of_mut!(LOG_BUF) };
    let mut at = 0usize;
    let delta_ticks = t1.ticks.wrapping_sub(t0.ticks);
    let freq = if t1.frequency_hz != 0 {
        t1.frequency_hz
    } else {
        1
    };
    let delta_ns = ((delta_ticks as u128) * 1_000_000_000_u128 / (freq as u128)) as u64;
    let mut dec = [0u8; 20];

    push_bytes(buf, &mut at, b"QOSys: G7_METRIC component=app.primary metric=");
    push_bytes(buf, &mut at, metric);
    push_bytes(buf, &mut at, b" samples=");
    let n = write_u64_dec(samples, &mut dec);
    push_bytes(buf, &mut at, &dec[..n]);
    push_bytes(buf, &mut at, b" start_ticks=");
    let n = write_u64_dec(t0.ticks, &mut dec);
    push_bytes(buf, &mut at, &dec[..n]);
    push_bytes(buf, &mut at, b" end_ticks=");
    let n = write_u64_dec(t1.ticks, &mut dec);
    push_bytes(buf, &mut at, &dec[..n]);
    push_bytes(buf, &mut at, b" delta_ticks=");
    let n = write_u64_dec(delta_ticks, &mut dec);
    push_bytes(buf, &mut at, &dec[..n]);
    push_bytes(buf, &mut at, b" frequency_hz=");
    let n = write_u64_dec(t1.frequency_hz, &mut dec);
    push_bytes(buf, &mut at, &dec[..n]);
    push_bytes(buf, &mut at, b" delta_ns=");
    let n = write_u64_dec(delta_ns, &mut dec);
    push_bytes(buf, &mut at, &dec[..n]);
    push_bytes(buf, &mut at, b"\n");
    log(&buf[..at]);
}

fn recv_blocking(handle: u64, buf: &mut [u8]) -> usize {
    match ipc_recv_blocking(handle, buf) {
        Ok(len) => len,
        Err(_) => exit(98),
    }
}

fn submit_and_recv(req: &[u8], rx: &mut [u8]) -> usize {
    if ipc_send(QEXECD_SUBMIT_SEND, req).is_err() {
        exit(97);
    }
    recv_blocking(QEXECD_RESULT_RECV, rx)
}

#[unsafe(no_mangle)]
pub extern "C" fn qosys_app_primary_entry() -> ! {
    // 1. Real asynchronous CPL3 timer preemption window before exercising syscalls.
    spin_pause(0x0002_0000);

    let rx = unsafe { &mut *core::ptr::addr_of_mut!(RX_BUF) };

    // 2. G6: Probe SYS_HANDLE_CLOSE with impossible slot (must be -ESTALE, exactly 1 call).
    if handle_close(0x0000_0001_0000_FFFF) != Err(ESTALE) {
        exit(91);
    }
    if ipc_send(0x0000_0001_0000_0FFE, &rx[..0]) != Err(ESTALE) {
        exit(91);
    }

    // 3. G7-2: Wrong-right and cross-process capability rejection checks.
    if ipc_send(QEXECD_RESULT_RECV, b"X") != Err(EACCES) {
        exit(90);
    }
    if ipc_recv(QEXECD_SUBMIT_SEND, rx) != Err(EACCES) {
        exit(90);
    }
    if ipc_send(0x0000_0001_0000_0009, b"X") != Err(ESTALE) {
        exit(90);
    }

    // 4. SYS_CLOCK_READ verification + negative cases (EINVAL, EFAULT).
    let (mut c0, mut c1) = (ClockInfoV0::default(), ClockInfoV0::default());
    if clock_read(0, &mut c0).is_err() || c0.frequency_hz == 0 {
        exit(89);
    }
    if clock_read(1, &mut c1).is_err() || c1.frequency_hz == 0 || c1.ticks < c0.ticks {
        exit(89);
    }
    if clock_read(99, &mut c0) != Err(EINVAL) {
        exit(89);
    }
    let bad_clock_res: u64;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") 8u64 => bad_clock_res,
            in("rdi") 0u64,
            in("rsi") 0xFFFF_FFFF_FFFF_F000u64,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    if (bad_clock_res as i64) != EFAULT {
        exit(89);
    }

    // 5. Measured native QEMU OS overhead benchmarks via SYS_CLOCK_READ.
    let mut info = AbiInfoV0::default();
    let (mut t0, mut t1) = (ClockInfoV0::default(), ClockInfoV0::default());
    let _ = clock_read(0, &mut t0);
    for _ in 0..100 {
        if abi_info(&mut info).is_err() {
            exit(88);
        }
    }
    let _ = clock_read(0, &mut t1);
    emit_metric(b"syscall_roundtrip_abi_info", 100, &t0, &t1);

    let mut tmp_clk = ClockInfoV0::default();
    let _ = clock_read(0, &mut t0);
    for _ in 0..100 {
        if clock_read(0, &mut tmp_clk).is_err() {
            exit(88);
        }
    }
    let _ = clock_read(0, &mut t1);
    emit_metric(b"syscall_roundtrip_clock_read", 100, &t0, &t1);

    let _ = clock_read(0, &mut t0);
    for _ in 0..100 {
        if ipc_send(QEXECD_RESULT_RECV, b"X") != Err(EACCES) {
            exit(88);
        }
    }
    let _ = clock_read(0, &mut t1);
    emit_metric(b"kernel_capability_check", 100, &t0, &t1);

    // 6. G6 fixture exchange with processes[1] (QOSY + ENOSPC + reclaim retry).
    if ipc_send(FIXTURE_SEND, b"QOSY").is_err() {
        exit(87);
    }
    let mut dummy_handles = [0u64; 0];
    match ipc_recv_with_handles_timeout(
        FIXTURE_RECV,
        &mut rx[..1],
        &mut dummy_handles,
        IPC_TIMEOUT_INFINITE,
    ) {
        Err((ENOSPC, 4, 0)) => {}
        _ => exit(87),
    }
    match ipc_recv_with_handles(FIXTURE_RECV, &mut rx[..4], &mut dummy_handles) {
        Ok((4, 0)) if eq_bytes(&rx[..4], b"QOSY") => {}
        _ => exit(87),
    }
    if ipc_recv(FIXTURE_RECV, &mut rx[..4]) != Err(EAGAIN) {
        exit(87);
    }

    // 7. SYS_ABI_INFO field check.
    if abi_info(&mut info).is_err()
        || info.size_bytes != 24
        || info.abi_major != 0
        || info.abi_minor != 0
        || info.max_ipc_payload_bytes != (1 << 20)
        || info.max_ipc_handles != 16
    {
        exit(86);
    }

    // 8. G6 reciprocal exchange with app.secondary (QOSY / QOSZ / QOSX + reclaim retry).
    if ipc_send(SEC_SEND, b"QOSY").is_err() {
        exit(85);
    }
    let slen = recv_blocking(SEC_RECV, &mut rx[..4]);
    if slen != 4 || !eq_bytes(&rx[..4], b"QOSZ") {
        exit(85);
    }
    if ipc_send(SEC_SEND, b"QOSX").is_err() {
        exit(85);
    }
    if ipc_recv(SEC_RECV, &mut rx[..4]) != Err(EAGAIN) {
        exit(85);
    }

    // 9. G7-1 / G7-3: Submit frozen 257-byte Bell request and measure E2E IPC round-trip.
    let _ = clock_read(0, &mut t0);
    let rlen = submit_and_recv(EXEC_REQUEST, rx);
    let _ = clock_read(0, &mut t1);
    emit_metric(b"app_qexecd_ipc_roundtrip", 1, &t0, &t1);

    let bell = parse_exec_result_v0(&rx[..rlen]).unwrap_or_else(|| exit(84));
    if !bell.is_valid_bell_completed(16) {
        exit(84);
    }

    // 10. G7-4 Negative / Fault / Timeout / Cancel matrix.
    let len_rej = submit_and_recv(NEG_REJECT_REQ, rx);
    let r_rej = parse_exec_result_v0(&rx[..len_rej]).unwrap_or_else(|| exit(83));
    if r_rej.status != ResultStatus::Rejected
        || r_rej.shots != 0
        || r_rej.total_counts() != 0
        || r_rej.physical_qpu_executed
    {
        exit(83);
    }

    let len_fail = submit_and_recv(NEG_FAULT_REQ, rx);
    let r_fail = parse_exec_result_v0(&rx[..len_fail]).unwrap_or_else(|| exit(82));
    if r_fail.status != ResultStatus::Failed
        || r_fail.shots != 0
        || r_fail.total_counts() != 0
        || r_fail.physical_qpu_executed
    {
        exit(82);
    }

    let len_to = submit_and_recv(NEG_TIMEOUT_REQ, rx);
    let r_to = parse_exec_result_v0(&rx[..len_to]).unwrap_or_else(|| exit(81));
    if r_to.status != ResultStatus::TimedOut
        || r_to.shots != 0
        || r_to.total_counts() != 0
        || r_to.physical_qpu_executed
    {
        exit(81);
    }

    let len_cw = submit_and_recv(NEG_CANCEL_WIN_REQ, rx);
    let r_cw = parse_exec_result_v0(&rx[..len_cw]).unwrap_or_else(|| exit(80));
    if r_cw.status != ResultStatus::Cancelled
        || r_cw.shots != 0
        || r_cw.total_counts() != 0
        || r_cw.physical_qpu_executed
    {
        exit(80);
    }

    let len_cl = submit_and_recv(NEG_CANCEL_LATE_REQ, rx);
    let r_cl = parse_exec_result_v0(&rx[..len_cl]).unwrap_or_else(|| exit(79));
    if !r_cl.is_valid_bell_completed(16) {
        exit(79);
    }

    // 11. Signal session close to qexecd and exit 42.
    if ipc_send(QEXECD_SUBMIT_SEND, b"QBYE").is_err() {
        exit(78);
    }
    log(b"QAPP_PRIMARY: G7-1..G7-4 verified; exit=42\n");
    exit(EXIT_SUCCESS);
}

#[cfg(not(test))]
core::arch::global_asm!(
    ".global _start",
    "_start:",
    "call qosys_app_primary_entry",
    "ud2",
);

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_bell_request_is_exact_257_bytes_and_valid() {
        assert_eq!(EXEC_REQUEST.len(), 257);
        let parsed = qosys_exec_parser::parse_exec_v0(EXEC_REQUEST).unwrap();
        assert_eq!(parsed.request_id, b"bell-001");
        assert_eq!(parsed.qubits, 2);
        assert_eq!(parsed.shots, 16);
    }
}
