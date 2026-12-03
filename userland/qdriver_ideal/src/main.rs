#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]

use qosys_cpl3_rt::{
    clock_monotonic_ns, eq_bytes, exit, ipc_recv, ipc_recv_blocking, ipc_recv_timeout, ipc_send,
    log, spin_pause, ETIMEDOUT,
};
use qosys_exec_parser::Operation;
use qosys_qhal_wire::{
    compute_manifest_digest, decode_cancel, decode_manifest_req, decode_shutdown, decode_submit,
    encode_manifest_resp, encode_report, peek_method, Identity, Manifest, Method, OutcomeCount,
    Report, Status, BACKEND_ID_LEN, BACKEND_VERSION_LEN, MAX_COUNTS, MAX_MESSAGE, MAX_OPERATIONS,
};
use qosys_vqpu::{execute_ideal, Complex64, MAX_BASIS_STATES};

const RECV_HANDLE: u64 = 0x0000_0001_0000_0001;
const SEND_HANDLE: u64 = 0x0000_0001_0000_0002;
const EXIT_SUCCESS: u32 = 52;

static mut STATE: [Complex64; MAX_BASIS_STATES] = [Complex64 { re: 0.0, im: 0.0 }; MAX_BASIS_STATES];
static mut CDF: [u64; MAX_BASIS_STATES] = [0; MAX_BASIS_STATES];
static mut COUNTS: [u32; MAX_BASIS_STATES] = [0; MAX_BASIS_STATES];
static mut RX_BUF: [u8; MAX_MESSAGE] = [0; MAX_MESSAGE];
static mut TX_BUF: [u8; MAX_MESSAGE] = [0; MAX_MESSAGE];
static mut POLL_BUF: [u8; MAX_MESSAGE] = [0; MAX_MESSAGE];
static mut OPS: [Operation; MAX_OPERATIONS] = [Operation {
    gate: qosys_exec_parser::Gate::H,
    targets: [0, 0],
    target_count: 0,
}; MAX_OPERATIONS];
static mut OUT_COUNTS: [OutcomeCount; MAX_COUNTS] = [OutcomeCount { basis: 0, shots: 0 }; MAX_COUNTS];

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    exit(99)
}

pub fn ideal_manifest() -> Manifest {
    let mut manifest = Manifest {
        backend_id: [0; BACKEND_ID_LEN],
        backend_id_len: 10,
        backend_version: [0; BACKEND_VERSION_LEN],
        backend_version_len: 8,
        manifest_generation: 1,
        claimed_evidence_class: 1,
        claimed_physical_qpu: false,
        clock_domain: 1,
        max_qubits: 12,
        operations_mask: 0x0f,
        mid_circuit_measurement: false,
        noise_model: false,
        manifest_sha256: [0; 32],
    };
    for (dst, src) in manifest.backend_id.iter_mut().zip(b"vqpu.local") {
        *dst = *src;
    }
    for (dst, src) in manifest.backend_version.iter_mut().zip(b"ideal-v1") {
        *dst = *src;
    }
    manifest.manifest_sha256 = compute_manifest_digest(&manifest);
    manifest
}

fn make_empty_report(
    manifest: &Manifest,
    status: Status,
    seed: u64,
    started_ns: u64,
    finished_ns: u64,
) -> Report {
    Report {
        status,
        evidence_class: manifest.claimed_evidence_class,
        physical_qpu: manifest.claimed_physical_qpu,
        clock_domain: manifest.clock_domain,
        backend_id: manifest.backend_id,
        backend_id_len: manifest.backend_id_len,
        backend_version: manifest.backend_version,
        backend_version_len: manifest.backend_version_len,
        manifest_sha256: manifest.manifest_sha256,
        shots: 0,
        seed,
        started_ns,
        finished_ns,
        duration_ns: finished_ns.saturating_sub(started_ns),
        count_len: 0,
    }
}

fn empty_identity() -> Identity {
    Identity {
        sequence: 0,
        endpoint_generation: 0,
        manifest_generation: 0,
        request_id: [0; 16],
        request_id_len: 0,
        attempt_id: [0; 16],
        attempt_id_len: 0,
        request_sha256: [0; 32],
    }
}

fn attempt_matches(a: &Identity, b: &Identity) -> bool {
    a.attempt_id_len == b.attempt_id_len
        && eq_bytes(
            &a.attempt_id[..a.attempt_id_len as usize],
            &b.attempt_id[..b.attempt_id_len as usize],
        )
}

#[unsafe(no_mangle)]
pub extern "C" fn qosys_qdriver_ideal_entry() -> ! {
    log(b"QDRIVER_IDEAL: CPL3 service entered\n");
    let manifest = ideal_manifest();
    let rx = unsafe { &mut *core::ptr::addr_of_mut!(RX_BUF) };
    let tx = unsafe { &mut *core::ptr::addr_of_mut!(TX_BUF) };
    let poll_buf = unsafe { &mut *core::ptr::addr_of_mut!(POLL_BUF) };
    let ops = unsafe { &mut *core::ptr::addr_of_mut!(OPS) };
    let state = unsafe { &mut *core::ptr::addr_of_mut!(STATE) };
    let cdf = unsafe { &mut *core::ptr::addr_of_mut!(CDF) };
    let counts = unsafe { &mut *core::ptr::addr_of_mut!(COUNTS) };
    let out_counts = unsafe { &mut *core::ptr::addr_of_mut!(OUT_COUNTS) };

    let mut last_terminal_id = empty_identity();
    let mut has_terminal = false;

    loop {
        let len = match ipc_recv_blocking(RECV_HANDLE, rx) {
            Ok(n) => n,
            Err(_) => exit(98),
        };

        let method = match peek_method(&rx[..len]) {
            Ok(m) => m,
            Err(_) => exit(97),
        };
        let mut id = empty_identity();

        match method {
            Method::ManifestReq => {
                if decode_manifest_req(&rx[..len], &mut id).is_err() {
                    exit(96);
                }
                let out_len = encode_manifest_resp(&id, &manifest, tx).unwrap_or_else(|_| exit(95));
                if ipc_send(SEND_HANDLE, &tx[..out_len]).is_err() {
                    exit(94);
                }
            }
            Method::Submit => {
                let submit = match decode_submit(&rx[..len], &mut id, ops) {
                    Ok(s) => s,
                    Err(_) => exit(93),
                };
                let started_ns = clock_monotonic_ns().unwrap_or(0);
                let req_id = &id.request_id[..id.request_id_len as usize];

                if req_id.starts_with(b"fault-") {
                    let finished_ns = clock_monotonic_ns().unwrap_or(started_ns);
                    let report = make_empty_report(&manifest, Status::Failed, submit.seed, started_ns, finished_ns);
                    let out_len = encode_report(&id, &report, &[], tx).unwrap_or_else(|_| exit(92));
                    if ipc_send(SEND_HANDLE, &tx[..out_len]).is_err() {
                        exit(91);
                    }
                    last_terminal_id = id;
                    has_terminal = true;
                } else if req_id.starts_with(b"timeout-") {
                    let mut guard = 2_000_000u32;
                    let mut now_ns = started_ns;
                    while now_ns <= submit.deadline_ns && guard != 0 {
                        spin_pause(64);
                        now_ns = clock_monotonic_ns().unwrap_or(now_ns + 1);
                        guard -= 1;
                    }
                    let report = make_empty_report(&manifest, Status::TimedOut, submit.seed, started_ns, now_ns);
                    let out_len = encode_report(&id, &report, &[], tx).unwrap_or_else(|_| exit(92));
                    if ipc_send(SEND_HANDLE, &tx[..out_len]).is_err() {
                        exit(91);
                    }
                    last_terminal_id = id;
                    has_terminal = true;
                } else if req_id.starts_with(b"cancel-win") {
                    let mut cancelled = false;
                    match ipc_recv_timeout(RECV_HANDLE, poll_buf, 50_000_000) {
                        Ok(plen) => {
                            if let Ok(Method::Cancel) = peek_method(&poll_buf[..plen]) {
                                let mut cid = empty_identity();
                                if decode_cancel(&poll_buf[..plen], &mut cid).is_ok()
                                    && attempt_matches(&id, &cid)
                                {
                                    cancelled = true;
                                }
                            }
                        }
                        Err(ETIMEDOUT) => {}
                        Err(_) => exit(90),
                    }
                    let finished_ns = clock_monotonic_ns().unwrap_or(started_ns);
                    if cancelled {
                        let report = make_empty_report(&manifest, Status::Cancelled, submit.seed, started_ns, finished_ns);
                        let out_len = encode_report(&id, &report, &[], tx).unwrap_or_else(|_| exit(92));
                        if ipc_send(SEND_HANDLE, &tx[..out_len]).is_err() {
                            exit(91);
                        }
                        last_terminal_id = id;
                        has_terminal = true;
                    } else {
                        let summary = execute_ideal(
                            submit.qubits,
                            &ops[..submit.operation_count as usize],
                            submit.shots,
                            submit.seed,
                            state,
                            cdf,
                            counts,
                        )
                        .unwrap_or_else(|_| exit(89));
                        let count_len = pack_counts(submit.qubits, counts, out_counts);
                        let report = Report {
                            status: Status::Completed,
                            evidence_class: manifest.claimed_evidence_class,
                            physical_qpu: manifest.claimed_physical_qpu,
                            clock_domain: manifest.clock_domain,
                            backend_id: manifest.backend_id,
                            backend_id_len: manifest.backend_id_len,
                            backend_version: manifest.backend_version,
                            backend_version_len: manifest.backend_version_len,
                            manifest_sha256: manifest.manifest_sha256,
                            shots: summary.shots,
                            seed: submit.seed,
                            started_ns,
                            finished_ns,
                            duration_ns: finished_ns.saturating_sub(started_ns),
                            count_len,
                        };
                        let out_len = encode_report(&id, &report, &out_counts[..count_len as usize], tx)
                            .unwrap_or_else(|_| exit(92));
                        if ipc_send(SEND_HANDLE, &tx[..out_len]).is_err() {
                            exit(91);
                        }
                        last_terminal_id = id;
                        has_terminal = true;
                    }
                } else {
                    let summary = execute_ideal(
                        submit.qubits,
                        &ops[..submit.operation_count as usize],
                        submit.shots,
                        submit.seed,
                        state,
                        cdf,
                        counts,
                    )
                    .unwrap_or_else(|_| exit(89));
                    let finished_ns = clock_monotonic_ns().unwrap_or(started_ns);
                    let count_len = pack_counts(submit.qubits, counts, out_counts);
                    let report = Report {
                        status: Status::Completed,
                        evidence_class: manifest.claimed_evidence_class,
                        physical_qpu: manifest.claimed_physical_qpu,
                        clock_domain: manifest.clock_domain,
                        backend_id: manifest.backend_id,
                        backend_id_len: manifest.backend_id_len,
                        backend_version: manifest.backend_version,
                        backend_version_len: manifest.backend_version_len,
                        manifest_sha256: manifest.manifest_sha256,
                        shots: summary.shots,
                        seed: submit.seed,
                        started_ns,
                        finished_ns,
                        duration_ns: finished_ns.saturating_sub(started_ns),
                        count_len,
                    };
                    let out_len = encode_report(&id, &report, &out_counts[..count_len as usize], tx)
                        .unwrap_or_else(|_| exit(92));
                    if ipc_send(SEND_HANDLE, &tx[..out_len]).is_err() {
                        exit(91);
                    }
                    last_terminal_id = id;
                    has_terminal = true;
                }
            }
            Method::Cancel => {
                if decode_cancel(&rx[..len], &mut id).is_err() {
                    exit(88);
                }
                if has_terminal && attempt_matches(&id, &last_terminal_id) {
                    log(b"QDRIVER_IDEAL: late cancel ignored for immutable terminal attempt\n");
                }
            }
            Method::Shutdown => {
                if decode_shutdown(&rx[..len], &mut id).is_err() {
                    exit(87);
                }
                let _ = ipc_recv(RECV_HANDLE, rx);
                log(b"QDRIVER_IDEAL: shutdown\n");
                exit(EXIT_SUCCESS);
            }
            _ => exit(86),
        }
    }
}

fn pack_counts(qubits: u8, counts: &[u32], out: &mut [OutcomeCount; MAX_COUNTS]) -> u8 {
    let basis_count = 1usize << qubits;
    let mut n = 0usize;
    for (basis, &shots) in counts[..basis_count].iter().enumerate() {
        if shots != 0 {
            if n >= MAX_COUNTS {
                break;
            }
            out[n] = OutcomeCount {
                basis: basis as u16,
                shots,
            };
            n += 1;
        }
    }
    n as u8
}

#[cfg(not(test))]
core::arch::global_asm!(
    ".global _start",
    "_start:",
    "call qosys_qdriver_ideal_entry",
    "ud2",
);

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;
    use qosys_exec_parser::Gate;

    #[test]
    fn ideal_manifest_digest_is_deterministic_and_non_physical() {
        let m = ideal_manifest();
        assert!(!m.claimed_physical_qpu);
        assert_eq!(m.claimed_evidence_class, 1);
        assert_eq!(&m.backend_version[..m.backend_version_len as usize], b"ideal-v1");
        assert_eq!(m.manifest_sha256, compute_manifest_digest(&m));
    }

    #[test]
    fn ideal_pack_counts_conserves_bell_shots() {
        let ops = [
            Operation { gate: Gate::H, targets: [0, 0], target_count: 1 },
            Operation { gate: Gate::Cx, targets: [0, 1], target_count: 2 },
            Operation { gate: Gate::MeasureAll, targets: [0, 0], target_count: 0 },
        ];
        let mut st = [Complex64::default(); MAX_BASIS_STATES];
        let mut cdf = [0u64; MAX_BASIS_STATES];
        let mut cnt = [0u32; MAX_BASIS_STATES];
        let summary = execute_ideal(2, &ops, 16, 7, &mut st, &mut cdf, &mut cnt).unwrap();
        let mut out = [OutcomeCount::default(); MAX_COUNTS];
        let n = pack_counts(2, &cnt, &mut out);
        let total: u32 = out[..n as usize].iter().map(|c| c.shots).sum();
        assert_eq!(summary.shots, 16);
        assert_eq!(total, 16);
        assert!(out[..n as usize].iter().all(|c| c.basis == 0 || c.basis == 3));
    }
}
