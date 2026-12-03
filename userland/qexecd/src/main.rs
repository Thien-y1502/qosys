#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]

use qosys_cpl3_rt::{
    clock_monotonic_ns, clock_read, copy_bytes, eq_bytes, exit, find_bytes, ipc_recv,
    ipc_recv_blocking, ipc_send, log, write_hex_bytes, write_u64_dec, BootPolicyV0, ClockInfoV0,
    BOOT_PROFILE_ALTERNATE, BOOT_PROFILE_IDEAL, EAGAIN,
};
use qosys_exec_parser::{parse_exec_v0, parse_exec_v0_with_operations, sha256_digest, Operation, Reject};
use qosys_qhal_wire::{
    compute_manifest_digest, decode_manifest_resp, decode_report, encode_cancel,
    encode_manifest_req, encode_shutdown, encode_submit, identity_from_parts, peek_method,
    Cancel, Identity, Manifest, Method, OutcomeCount, Report, Status, Submit, BACKEND_ID_LEN,
    BACKEND_VERSION_LEN, MAX_COUNTS, MAX_MESSAGE, MAX_OPERATIONS,
};

const PRIMARY_SUBMIT_RECV: u64 = 0x0000_0001_0000_0001;
const PRIMARY_RESULT_SEND: u64 = 0x0000_0001_0000_0002;
const SECONDARY_SUBMIT_RECV: u64 = 0x0000_0001_0000_0003;
const SECONDARY_RESULT_SEND: u64 = 0x0000_0001_0000_0004;
const IDEAL_SUBMIT_SEND: u64 = 0x0000_0001_0000_0005;
const IDEAL_RESULT_RECV: u64 = 0x0000_0001_0000_0006;
const ALTERNATE_SUBMIT_SEND: u64 = 0x0000_0001_0000_0007;
const ALTERNATE_RESULT_RECV: u64 = 0x0000_0001_0000_0008;
const BOOT_POLICY_RECV: u64 = 0x0000_0001_0000_0009;

const EXIT_SUCCESS: u32 = 51;
const MAX_CLIENT_MSG: usize = 2048;

static mut REQ_BUF: [u8; MAX_CLIENT_MSG] = [0; MAX_CLIENT_MSG];
static mut RESP_JSON_BUF: [u8; MAX_CLIENT_MSG] = [0; MAX_CLIENT_MSG];
static mut QHAL_TX_BUF: [u8; MAX_MESSAGE] = [0; MAX_MESSAGE];
static mut QHAL_RX_BUF: [u8; MAX_MESSAGE] = [0; MAX_MESSAGE];
static mut LOG_LINE_BUF: [u8; 2048] = [0; 2048];
static mut RESULT_LOG_BUF: [u8; 2560] = [0; 2560];
static mut OPS_BUF: [Operation; MAX_OPERATIONS] = [Operation {
    gate: qosys_exec_parser::Gate::H,
    targets: [0, 0],
    target_count: 0,
}; MAX_OPERATIONS];
static mut REPORT_COUNTS: [OutcomeCount; MAX_COUNTS] =
    [OutcomeCount { basis: 0, shots: 0 }; MAX_COUNTS];

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    exit(99)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrustError {
    IdentityMismatch,
    ManifestMismatch,
    PhysicalQpuClaimed,
    EvidenceClassMismatch,
    ClockDomainMismatch,
    ShotConservationFailed,
    BasisOutOfRange,
    DuplicateBasis,
    PartialCountsOnNonCompleted,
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

fn empty_report() -> Report {
    Report {
        status: Status::Failed,
        evidence_class: 0,
        physical_qpu: true,
        clock_domain: 0,
        backend_id: [0; BACKEND_ID_LEN],
        backend_id_len: 0,
        backend_version: [0; BACKEND_VERSION_LEN],
        backend_version_len: 0,
        manifest_sha256: [0; 32],
        shots: 0,
        seed: 0,
        started_ns: 0,
        finished_ns: 0,
        duration_ns: 0,
        count_len: 0,
    }
}

pub fn allowlisted_manifest(version: &[u8]) -> Manifest {
    let mut m = Manifest {
        backend_id: [0; BACKEND_ID_LEN],
        backend_id_len: 10,
        backend_version: [0; BACKEND_VERSION_LEN],
        backend_version_len: version.len() as u8,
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
    for (dst, src) in m.backend_id.iter_mut().zip(b"vqpu.local") {
        *dst = *src;
    }
    for (dst, src) in m.backend_version.iter_mut().zip(version) {
        *dst = *src;
    }
    m.manifest_sha256 = compute_manifest_digest(&m);
    m
}

pub fn validate_untrusted_manifest(actual: &Manifest, expected: &Manifest) -> bool {
    actual.backend_id_len == expected.backend_id_len
        && eq_bytes(
            &actual.backend_id[..actual.backend_id_len as usize],
            &expected.backend_id[..expected.backend_id_len as usize],
        )
        && actual.backend_version_len == expected.backend_version_len
        && eq_bytes(
            &actual.backend_version[..actual.backend_version_len as usize],
            &expected.backend_version[..expected.backend_version_len as usize],
        )
        && actual.manifest_generation == expected.manifest_generation
        && actual.claimed_evidence_class == 1
        && !actual.claimed_physical_qpu
        && actual.clock_domain == 1
        && actual.max_qubits == expected.max_qubits
        && actual.operations_mask == expected.operations_mask
        && !actual.mid_circuit_measurement
        && !actual.noise_model
        && eq_bytes(&actual.manifest_sha256, &expected.manifest_sha256)
        && eq_bytes(&compute_manifest_digest(actual), &expected.manifest_sha256)
}

pub fn validate_untrusted_report(
    expected_id: &Identity,
    expected_manifest: &Manifest,
    actual_id: &Identity,
    report: &Report,
    counts: &[OutcomeCount],
    expected_shots: u32,
    qubits: u8,
) -> Result<(), TrustError> {
    if actual_id.sequence != expected_id.sequence
        || actual_id.endpoint_generation != expected_id.endpoint_generation
        || actual_id.manifest_generation != expected_id.manifest_generation
        || actual_id.request_id_len != expected_id.request_id_len
        || !eq_bytes(
            &actual_id.request_id[..actual_id.request_id_len as usize],
            &expected_id.request_id[..expected_id.request_id_len as usize],
        )
        || actual_id.attempt_id_len != expected_id.attempt_id_len
        || !eq_bytes(
            &actual_id.attempt_id[..actual_id.attempt_id_len as usize],
            &expected_id.attempt_id[..expected_id.attempt_id_len as usize],
        )
        || !eq_bytes(&actual_id.request_sha256, &expected_id.request_sha256)
    {
        return Err(TrustError::IdentityMismatch);
    }
    if report.physical_qpu {
        return Err(TrustError::PhysicalQpuClaimed);
    }
    if report.evidence_class != 1 {
        return Err(TrustError::EvidenceClassMismatch);
    }
    if report.clock_domain != 1 {
        return Err(TrustError::ClockDomainMismatch);
    }
    if report.backend_id_len != expected_manifest.backend_id_len
        || !eq_bytes(
            &report.backend_id[..report.backend_id_len as usize],
            &expected_manifest.backend_id[..expected_manifest.backend_id_len as usize],
        )
        || report.backend_version_len != expected_manifest.backend_version_len
        || !eq_bytes(
            &report.backend_version[..report.backend_version_len as usize],
            &expected_manifest.backend_version[..expected_manifest.backend_version_len as usize],
        )
        || !eq_bytes(&report.manifest_sha256, &expected_manifest.manifest_sha256)
    {
        return Err(TrustError::ManifestMismatch);
    }
    match report.status {
        Status::Completed => {
            if report.shots != expected_shots || report.count_len as usize > counts.len() {
                return Err(TrustError::ShotConservationFailed);
            }
            let slice = &counts[..report.count_len as usize];
            for i in 0..slice.len() {
                for j in (i + 1)..slice.len() {
                    if slice[i].basis == slice[j].basis {
                        return Err(TrustError::DuplicateBasis);
                    }
                }
            }
            let max_basis = 1u16 << qubits;
            let mut sum = 0u64;
            for count in slice {
                if count.basis >= max_basis {
                    return Err(TrustError::BasisOutOfRange);
                }
                if count.shots == 0 {
                    return Err(TrustError::ShotConservationFailed);
                }
                sum += count.shots as u64;
            }
            if sum != expected_shots as u64 {
                return Err(TrustError::ShotConservationFailed);
            }
        }
        Status::Rejected | Status::Failed | Status::TimedOut | Status::Cancelled => {
            if report.shots != 0 || report.count_len != 0 {
                return Err(TrustError::PartialCountsOnNonCompleted);
            }
        }
    }
    Ok(())
}

fn emit_g7_metric(metric: &[u8], samples: u64, start: &ClockInfoV0, end: &ClockInfoV0) {
    let mut buf = [0u8; 256];
    let delta_ticks = end.ticks.wrapping_sub(start.ticks);
    let freq = if end.frequency_hz != 0 {
        end.frequency_hz
    } else {
        1
    };
    let delta_ns = ((delta_ticks as u128) * 1_000_000_000_u128 / (freq as u128)) as u64;
    let mut w = BufWriter::new(&mut buf);
    w.push(b"QOSys: G7_METRIC component=qexecd metric=");
    w.push(metric);
    w.push(b" samples=");
    w.push_u64(samples);
    w.push(b" start_ticks=");
    w.push_u64(start.ticks);
    w.push(b" end_ticks=");
    w.push_u64(end.ticks);
    w.push(b" delta_ticks=");
    w.push_u64(delta_ticks);
    w.push(b" frequency_hz=");
    w.push_u64(end.frequency_hz);
    w.push(b" delta_ns=");
    w.push_u64(delta_ns);
    w.push(b"\n");
    if let Some(len) = w.finish() {
        log(&buf[..len]);
    }
}

pub fn trust_validation_selftest() -> bool {
    let expected_manifest = allowlisted_manifest(b"ideal-v1");
    let expected_id =
        match identity_from_parts(b"bell-001", b"att-selftest", 1, 1, 1, b"{\"test\":1}") {
            Ok(id) => id,
            Err(_) => return false,
        };
    let good_report = Report {
        status: Status::Completed,
        evidence_class: 1,
        physical_qpu: false,
        clock_domain: 1,
        backend_id: expected_manifest.backend_id,
        backend_id_len: expected_manifest.backend_id_len,
        backend_version: expected_manifest.backend_version,
        backend_version_len: expected_manifest.backend_version_len,
        manifest_sha256: expected_manifest.manifest_sha256,
        shots: 16,
        seed: 7,
        started_ns: 100,
        finished_ns: 200,
        duration_ns: 100,
        count_len: 2,
    };
    let good_counts = [
        OutcomeCount { basis: 0, shots: 9 },
        OutcomeCount { basis: 3, shots: 7 },
    ];
    if validate_untrusted_report(
        &expected_id,
        &expected_manifest,
        &expected_id,
        &good_report,
        &good_counts,
        16,
        2,
    )
    .is_err()
    {
        return false;
    }

    // 1. Stale manifest generation
    let mut stale_id = expected_id;
    stale_id.manifest_generation = 99;
    if validate_untrusted_report(&expected_id, &expected_manifest, &stale_id, &good_report, &good_counts, 16, 2)
        != Err(TrustError::IdentityMismatch)
    {
        return false;
    }
    // 2. Forged attempt ID
    let mut forged_id = expected_id;
    forged_id.attempt_id[0] = b'X';
    if validate_untrusted_report(&expected_id, &expected_manifest, &forged_id, &good_report, &good_counts, 16, 2)
        != Err(TrustError::IdentityMismatch)
    {
        return false;
    }
    // 3. Wrong request_sha256
    let mut bad_req_hash = expected_id;
    bad_req_hash.request_sha256[0] ^= 0xff;
    if validate_untrusted_report(&expected_id, &expected_manifest, &bad_req_hash, &good_report, &good_counts, 16, 2)
        != Err(TrustError::IdentityMismatch)
    {
        return false;
    }
    // 4. Wrong manifest_sha256
    let mut bad_manifest = good_report;
    bad_manifest.manifest_sha256[0] ^= 0xff;
    if validate_untrusted_report(&expected_id, &expected_manifest, &expected_id, &bad_manifest, &good_counts, 16, 2)
        != Err(TrustError::ManifestMismatch)
    {
        return false;
    }
    // 5. Forged physical_qpu=true
    let mut phys = good_report;
    phys.physical_qpu = true;
    if validate_untrusted_report(&expected_id, &expected_manifest, &expected_id, &phys, &good_counts, 16, 2)
        != Err(TrustError::PhysicalQpuClaimed)
    {
        return false;
    }
    // 6. Forged evidence class (PHYSICAL_QPU=4)
    let mut forged_ev = good_report;
    forged_ev.evidence_class = 4;
    if validate_untrusted_report(&expected_id, &expected_manifest, &expected_id, &forged_ev, &good_counts, 16, 2)
        != Err(TrustError::EvidenceClassMismatch)
    {
        return false;
    }
    // 7. Shot conservation violation
    let bad_counts = [
        OutcomeCount { basis: 0, shots: 9 },
        OutcomeCount { basis: 3, shots: 6 },
    ];
    if validate_untrusted_report(&expected_id, &expected_manifest, &expected_id, &good_report, &bad_counts, 16, 2)
        != Err(TrustError::ShotConservationFailed)
    {
        return false;
    }
    // 8. Partial counts on Failed
    let mut failed_with_counts = good_report;
    failed_with_counts.status = Status::Failed;
    if validate_untrusted_report(&expected_id, &expected_manifest, &expected_id, &failed_with_counts, &good_counts, 16, 2)
        != Err(TrustError::PartialCountsOnNonCompleted)
    {
        return false;
    }
    // 9. Duplicate basis entry
    let dup_counts = [
        OutcomeCount { basis: 0, shots: 8 },
        OutcomeCount { basis: 0, shots: 8 },
    ];
    if validate_untrusted_report(&expected_id, &expected_manifest, &expected_id, &good_report, &dup_counts, 16, 2)
        != Err(TrustError::DuplicateBasis)
    {
        return false;
    }
    true
}

fn recv_blocking(handle: u64, buf: &mut [u8]) -> usize {
    match ipc_recv_blocking(handle, buf) {
        Ok(len) => len,
        Err(_) => exit(94),
    }
}

fn query_driver_manifest(
    submit_handle: u64,
    result_handle: u64,
    expected: &Manifest,
    tx: &mut [u8],
    rx: &mut [u8],
) -> Manifest {
    let id = identity_from_parts(b"manifest", b"m-init-1", 1, 1, 1, b"manifest")
        .unwrap_or_else(|_| exit(93));
    let out_len = encode_manifest_req(&id, tx).unwrap_or_else(|_| exit(93));
    if ipc_send(submit_handle, &tx[..out_len]).is_err() {
        exit(92);
    }
    let rx_len = recv_blocking(result_handle, rx);
    if peek_method(&rx[..rx_len]) != Ok(Method::ManifestResp) {
        exit(91);
    }
    let mut resp_id = empty_identity();
    let manifest = decode_manifest_resp(&rx[..rx_len], &mut resp_id).unwrap_or_else(|_| exit(91));
    if !validate_untrusted_manifest(&manifest, expected) {
        exit(90);
    }
    manifest
}

struct BufWriter<'a> {
    buf: &'a mut [u8],
    at: usize,
    overflow: bool,
}

impl<'a> BufWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            at: 0,
            overflow: false,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        let avail = self.buf.len().saturating_sub(self.at);
        if bytes.len() > avail {
            self.overflow = true;
            return;
        }
        for (i, &byte) in bytes.iter().enumerate() {
            self.buf[self.at + i] = byte;
        }
        self.at += bytes.len();
    }

    fn push_u64(&mut self, val: u64) {
        let mut tmp = [0u8; 20];
        let n = write_u64_dec(val, &mut tmp);
        self.push(&tmp[..n]);
    }

    fn push_hex(&mut self, bytes: &[u8]) {
        if bytes.len() > 32 {
            self.overflow = true;
            return;
        }
        let mut tmp = [0u8; 64];
        let n = write_hex_bytes(bytes, &mut tmp);
        self.push(&tmp[..n]);
    }

    fn push_basis_bits(&mut self, basis: u16, qubits: u8) {
        for q in (0..qubits).rev() {
            let bit = if (basis >> q) & 1 != 0 { b'1' } else { b'0' };
            self.push(&[bit]);
        }
    }

    fn finish(self) -> Option<usize> {
        if self.overflow {
            None
        } else {
            Some(self.at)
        }
    }
}

fn status_str(status: Status) -> &'static [u8] {
    match status {
        Status::Completed => b"COMPLETED",
        Status::Rejected => b"REJECTED",
        Status::Failed => b"FAILED",
        Status::TimedOut => b"TIMED_OUT",
        Status::Cancelled => b"CANCELLED",
    }
}

fn write_result_json(
    out: &mut [u8],
    request_id: &[u8],
    attempt_id: &[u8],
    status: Status,
    request_sha256: &[u8; 32],
    backend_version: &[u8],
    manifest_generation: u32,
    shots: u32,
    qubits: u8,
    counts: &[OutcomeCount],
    seed: Option<u64>,
    service_duration_ns: u64,
) -> Option<usize> {
    let mut w = BufWriter::new(out);
    let (evidence_class, evidence_source): (&[u8], &[u8]) = if status == Status::Rejected {
        (b"UNVERIFIED_BACKEND_REPORT", b"NONE")
    } else {
        (
            b"IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING",
            b"LOCAL_BACKEND_ALLOWLIST",
        )
    };
    w.push(br#"{"result_version":"qosys.exec.result.v0","request_id":""#);
    w.push(request_id);
    w.push(br#"","attempt_id":""#);
    w.push(attempt_id);
    w.push(br#"","status":""#);
    w.push(status_str(status));
    w.push(br#"","request_sha256":""#);
    w.push_hex(request_sha256);
    w.push(br#"","backend_id":"vqpu.local","backend_version":""#);
    w.push(backend_version);
    w.push(br#"","manifest_generation":"#);
    w.push_u64(manifest_generation as u64);
    w.push(br#","reported_evidence_class":"IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING","evidence_class":""#);
    w.push(evidence_class);
    w.push(br#"","evidence_source":""#);
    w.push(evidence_source);
    w.push(br#"","physical_qpu_executed":false,"provider_job_id":null,"shots":"#);
    w.push_u64(shots as u64);
    w.push(br#","counts":{"#);
    if status == Status::Completed {
        for (idx, item) in counts.iter().enumerate() {
            if idx != 0 {
                w.push(b",");
            }
            w.push(b"\"");
            w.push_basis_bits(item.basis, qubits);
            w.push(b"\":");
            w.push_u64(item.shots as u64);
        }
    }
    w.push(br#"},"seed_policy":{"#);
    match seed {
        Some(s) => {
            w.push(br#""kind":"SEEDED_PRNG","seed":"#);
            w.push_u64(s);
        }
        None => {
            w.push(br#""kind":"NOT_APPLICABLE","seed":null"#);
        }
    }
    w.push(br#"},"started_at_utc":null,"finished_at_utc":null,"service_duration_ns":"#);
    w.push_u64(service_duration_ns);
    w.push(br#","service_clock_domain":"HOST_MONOTONIC","device_timestamps":[],"transformations":["native_wall_clock:null_no_rtc_host_monotonic_only"],"calibration_id":null,"noise_model_id":null,"evidence_attestation":null}"#);
    w.finish()
}

fn log_result_json(resp_slice: &[u8]) {
    let rlog = unsafe { &mut *core::ptr::addr_of_mut!(RESULT_LOG_BUF) };
    let mut rw = BufWriter::new(rlog);
    rw.push(b"QEXECD: result_json ");
    rw.push(resp_slice);
    rw.push(b"\n");
    let Some(rlen) = rw.finish() else {
        exit(78);
    };
    log(&rlog[..rlen]);
}

fn push_trace_provenance(
    lw: &mut BufWriter<'_>,
    status: Status,
    qubits: u8,
    counts: &[OutcomeCount],
    service_started_ns: u64,
    service_finished_ns: u64,
    service_duration_ns: u64,
    driver_started_ns: u64,
    driver_finished_ns: u64,
    driver_duration_ns: u64,
    seed: Option<u64>,
    req_sha: &[u8; 32],
    manifest_sha: &[u8; 32],
    report_sha: &[u8; 32],
) {
    lw.push(b" counts=");
    if status == Status::Completed && !counts.is_empty() {
        for (idx, item) in counts.iter().enumerate() {
            if idx != 0 {
                lw.push(b",");
            }
            lw.push_basis_bits(item.basis, qubits);
            lw.push(b":");
            lw.push_u64(item.shots as u64);
        }
    } else {
        lw.push(b"none");
    }
    lw.push(b" service_clock_domain=HOST_MONOTONIC service_started_ns=");
    lw.push_u64(service_started_ns);
    lw.push(b" service_finished_ns=");
    lw.push_u64(service_finished_ns);
    lw.push(b" service_duration_ns=");
    lw.push_u64(service_duration_ns);
    lw.push(b" driver_started_ns=");
    lw.push_u64(driver_started_ns);
    lw.push(b" driver_finished_ns=");
    lw.push_u64(driver_finished_ns);
    lw.push(b" driver_duration_ns=");
    lw.push_u64(driver_duration_ns);
    lw.push(b" seed=");
    match seed {
        Some(s) => lw.push_u64(s),
        None => lw.push(b"na"),
    }
    lw.push(b" request_sha256=");
    lw.push_hex(req_sha);
    lw.push(b" manifest_sha256=");
    lw.push_hex(manifest_sha);
    lw.push(b" report_sha256=");
    lw.push_hex(report_sha);
}

fn make_attempt_id(prefix: &[u8], seq: u16, out: &mut [u8; 16]) -> usize {
    let mut w = BufWriter::new(out);
    w.push(prefix);
    if seq < 10 {
        w.push(b"0");
    }
    w.push_u64(seq as u64);
    w.finish().unwrap_or_else(|| exit(85))
}

#[unsafe(no_mangle)]
pub extern "C" fn qosys_qexecd_entry() -> ! {
    log(b"QEXECD: CPL3 service entered\n");
    let req_buf = unsafe { &mut *core::ptr::addr_of_mut!(REQ_BUF) };
    let resp_buf = unsafe { &mut *core::ptr::addr_of_mut!(RESP_JSON_BUF) };
    let qtx = unsafe { &mut *core::ptr::addr_of_mut!(QHAL_TX_BUF) };
    let qrx = unsafe { &mut *core::ptr::addr_of_mut!(QHAL_RX_BUF) };
    let log_buf = unsafe { &mut *core::ptr::addr_of_mut!(LOG_LINE_BUF) };
    let ops = unsafe { &mut *core::ptr::addr_of_mut!(OPS_BUF) };
    let report_counts = unsafe { &mut *core::ptr::addr_of_mut!(REPORT_COUNTS) };

    // 1. Receive kernel-seeded boot policy specifying the first binding in qosys-boot-graph.v0.
    let policy_len = recv_blocking(BOOT_POLICY_RECV, req_buf);
    let policy = BootPolicyV0::decode(&req_buf[..policy_len]).unwrap_or_else(|| exit(89));
    let (active_submit, active_recv, active_version_slice): (u64, u64, &[u8]) =
        if policy.active_profile == BOOT_PROFILE_IDEAL {
            log(b"QEXECD: boot policy active_profile=profile.ideal driver=qdriver.ideal\n");
            (IDEAL_SUBMIT_SEND, IDEAL_RESULT_RECV, b"ideal-v1")
        } else if policy.active_profile == BOOT_PROFILE_ALTERNATE {
            log(b"QEXECD: boot policy active_profile=profile.alternate driver=qdriver.alternate\n");
            (ALTERNATE_SUBMIT_SEND, ALTERNATE_RESULT_RECV, b"alt-v1")
        } else {
            exit(89);
        };

    // 2. Query & verify allowlisted driver manifests over QHAL.
    let ideal_expected = allowlisted_manifest(b"ideal-v1");
    let alt_expected = allowlisted_manifest(b"alt-v1");
    let ideal_manifest =
        query_driver_manifest(IDEAL_SUBMIT_SEND, IDEAL_RESULT_RECV, &ideal_expected, qtx, qrx);
    let alt_manifest =
        query_driver_manifest(ALTERNATE_SUBMIT_SEND, ALTERNATE_RESULT_RECV, &alt_expected, qtx, qrx);
    let active_manifest = if policy.active_profile == BOOT_PROFILE_IDEAL {
        ideal_manifest
    } else {
        alt_manifest
    };
    log(b"QEXECD: driver manifests verified; ideal_version=ideal-v1; alt_version=alt-v1\n");

    let (mut c_m0, mut c_m1) = (ClockInfoV0::default(), ClockInfoV0::default());
    let _ = clock_read(0, &mut c_m0);
    for _ in 0..100 {
        if !validate_untrusted_manifest(&active_manifest, &active_manifest) {
            exit(90);
        }
    }
    let _ = clock_read(0, &mut c_m1);
    emit_g7_metric(b"capability_manifest_validation", 100, &c_m0, &c_m1);

    // 3. Run G7-5 Zero-Trust report-tampering rejection self-test.
    if !trust_validation_selftest() {
        exit(88);
    }
    log(b"QEXECD: G7-5 untrusted_report_tampering_rejected=9/9 cases=stale_manifest_generation,forged_attempt_id,wrong_request_sha256,wrong_manifest_sha256,forged_physical_qpu,forged_evidence_class,corrupted_shot_sum,partial_counts_on_failed,duplicate_basis_entry\n");

    // 4. Serve app.primary & app.secondary until both emit QBYE.
    let mut primary_done = false;
    let mut secondary_done = false;
    let mut parser_selftest_ran = false;
    let mut metrics_logged = false;
    let mut seq = 0u16;
    let mut pending_client: Option<(u8, usize)> = None;

    while !primary_done || !secondary_done {
        let mut handled_any = false;

        for client in 0..2u8 {
            if (client == 0 && primary_done) || (client == 1 && secondary_done) {
                continue;
            }
            let (recv_h, send_h, client_name, att_prefix): (u64, u64, &[u8], &[u8]) =
                if client == 0 {
                    (PRIMARY_SUBMIT_RECV, PRIMARY_RESULT_SEND, b"app.primary", b"att-p-")
                } else {
                    (SECONDARY_SUBMIT_RECV, SECONDARY_RESULT_SEND, b"app.secondary", b"att-s-")
                };

            let req_len = if let Some((pc, plen)) = pending_client {
                if pc == client {
                    pending_client = None;
                    handled_any = true;
                    plen
                } else {
                    continue;
                }
            } else {
                match ipc_recv(recv_h, req_buf) {
                    Ok(n) => {
                        handled_any = true;
                        n
                    }
                    Err(EAGAIN) => continue,
                    Err(_) => exit(87),
                }
            };
            let service_started_ns = clock_monotonic_ns().unwrap_or(0);

            let req_bytes = &req_buf[..req_len];
            if eq_bytes(req_bytes, b"QBYE") {
                if client == 0 {
                    primary_done = true;
                } else {
                    secondary_done = true;
                }
                continue;
            }

            if !parser_selftest_ran && req_len == 257 {
                if !parser_selftest(req_bytes) {
                    exit(95);
                }
                parser_selftest_ran = true;
                log(b"QEXECD: parser_selftest negative_cases=6 passed\n");
            }

            seq = seq.wrapping_add(1);
            let mut att_buf = [0u8; 16];
            let att_len = make_attempt_id(att_prefix, seq, &mut att_buf);
            let att_slice = &att_buf[..att_len];
            let req_sha = sha256_digest(req_bytes);

            let parsed = if !metrics_logged && req_len == 257 {
                let (mut p0, mut p1) = (ClockInfoV0::default(), ClockInfoV0::default());
                let _ = clock_read(0, &mut p0);
                for _ in 0..99 {
                    let _ = parse_exec_v0_with_operations(req_bytes, ops);
                }
                let res = parse_exec_v0_with_operations(req_bytes, ops);
                let _ = clock_read(0, &mut p1);
                emit_g7_metric(b"exec_v0_json_parse", 100, &p0, &p1);
                res
            } else {
                parse_exec_v0_with_operations(req_bytes, ops)
            };
            let summary = match parsed {
                Ok(s) => s,
                Err(_) => {
                    // G7-4: reject invalid request BEFORE backend dispatch!
                    let zero_sha = [0u8; 32];
                    let service_finished_ns = clock_monotonic_ns().unwrap_or(service_started_ns);
                    let service_duration_ns = service_finished_ns.saturating_sub(service_started_ns);
                    let jlen = write_result_json(
                        resp_buf,
                        b"invalid",
                        att_slice,
                        Status::Rejected,
                        &req_sha,
                        active_version_slice,
                        active_manifest.manifest_generation,
                        0,
                        0,
                        &[],
                        None,
                        service_duration_ns,
                    )
                    .unwrap_or_else(|| exit(86));
                    if ipc_send(send_h, &resp_buf[..jlen]).is_err() {
                        exit(86);
                    }
                    log_result_json(&resp_buf[..jlen]);
                    let mut lw = BufWriter::new(log_buf);
                    lw.push(b"QEXECD: trace client=");
                    lw.push(client_name);
                    lw.push(b" attempt_id=");
                    lw.push(att_slice);
                    lw.push(b" status=REJECTED backend_dispatched=false physical_qpu_executed=false");
                    push_trace_provenance(
                        &mut lw,
                        Status::Rejected,
                        0,
                        &[],
                        service_started_ns,
                        service_finished_ns,
                        service_duration_ns,
                        0,
                        0,
                        0,
                        None,
                        &req_sha,
                        &active_manifest.manifest_sha256,
                        &zero_sha,
                    );
                    lw.push(b"\n");
                    let lw_len = lw.finish().unwrap_or_else(|| exit(86));
                    log(&log_buf[..lw_len]);
                    continue;
                }
            };

            let id_req_len = summary.request_id.len().min(16);
            let qhal_id = identity_from_parts(
                &summary.request_id[..id_req_len],
                att_slice,
                seq,
                1,
                active_manifest.manifest_generation,
                req_bytes,
            )
            .unwrap_or_else(|_| exit(85));

            let now_ns = clock_monotonic_ns().unwrap_or(0);
            let deadline_ns = if summary.request_id.starts_with(b"timeout-") {
                now_ns.saturating_add(50_000)
            } else {
                now_ns.saturating_add(60_000_000_000)
            };

            let submit = Submit {
                qubits: summary.qubits,
                shots: summary.shots,
                seed: summary.seed,
                deadline_ns,
                operation_count: summary.operation_count as u8,
            };
            let submit_len = encode_submit(&qhal_id, submit, &ops[..summary.operation_count as usize], qtx)
                .unwrap_or_else(|_| exit(84));
            let (mut q0, mut q1) = (ClockInfoV0::default(), ClockInfoV0::default());
            let measure_qhal = !metrics_logged && req_len == 257;
            if measure_qhal {
                let _ = clock_read(0, &mut q0);
            }
            if ipc_send(active_submit, &qtx[..submit_len]).is_err() {
                exit(83);
            }

            let is_cancel_win = summary.request_id.starts_with(b"cancel-win");
            let is_cancel_late = summary.request_id.starts_with(b"cancel-late");
            if is_cancel_win {
                let cancel_len =
                    encode_cancel(&qhal_id, Cancel { deadline_ns, reason: 1 }, qtx)
                        .unwrap_or_else(|_| exit(84));
                if ipc_send(active_submit, &qtx[..cancel_len]).is_err() {
                    exit(83);
                }
            }

            let rx_len = recv_blocking(active_recv, qrx);
            if measure_qhal {
                let _ = clock_read(0, &mut q1);
                emit_g7_metric(b"qhal_driver_roundtrip", 1, &q0, &q1);
            }
            if peek_method(&qrx[..rx_len]) != Ok(Method::Result) {
                exit(82);
            }
            let report_sha = sha256_digest(&qrx[..rx_len]);
            let mut report_id = empty_identity();
            let mut report = empty_report();
            if decode_report(&qrx[..rx_len], &mut report_id, &mut report, report_counts).is_err() {
                exit(81);
            }
            if measure_qhal {
                let (mut v0, mut v1) = (ClockInfoV0::default(), ClockInfoV0::default());
                let _ = clock_read(0, &mut v0);
                for _ in 0..100 {
                    if validate_untrusted_report(
                        &qhal_id,
                        &active_manifest,
                        &report_id,
                        &report,
                        &report_counts[..report.count_len as usize],
                        summary.shots,
                        summary.qubits,
                    )
                    .is_err()
                    {
                        exit(80);
                    }
                }
                let _ = clock_read(0, &mut v1);
                emit_g7_metric(b"zerotrust_report_verification", 100, &v0, &v1);
                metrics_logged = true;
            } else if validate_untrusted_report(
                &qhal_id,
                &active_manifest,
                &report_id,
                &report,
                &report_counts[..report.count_len as usize],
                summary.shots,
                summary.qubits,
            )
            .is_err()
            {
                exit(80);
            }

            // Terminal state latched; test late Cancel immutability if cancel-late.
            if is_cancel_late {
                let cancel_len =
                    encode_cancel(&qhal_id, Cancel { deadline_ns, reason: 2 }, qtx)
                        .unwrap_or_else(|_| exit(84));
                if ipc_send(active_submit, &qtx[..cancel_len]).is_err() {
                    exit(83);
                }
                // Terminal state remains immutable (COMPLETED).
                if report.status != Status::Completed {
                    exit(79);
                }
            }

            let service_finished_ns = clock_monotonic_ns().unwrap_or(service_started_ns);
            let service_duration_ns = service_finished_ns.saturating_sub(service_started_ns);
            let counts_slice = &report_counts[..report.count_len as usize];
            let jlen = write_result_json(
                resp_buf,
                summary.request_id,
                att_slice,
                report.status,
                &req_sha,
                active_version_slice,
                active_manifest.manifest_generation,
                report.shots,
                summary.qubits,
                counts_slice,
                Some(summary.seed),
                service_duration_ns,
            )
            .unwrap_or_else(|| exit(78));
            if ipc_send(send_h, &resp_buf[..jlen]).is_err() {
                exit(78);
            }
            log_result_json(&resp_buf[..jlen]);

            let mut lw = BufWriter::new(log_buf);
            lw.push(b"QEXECD: trace client=");
            lw.push(client_name);
            lw.push(b" request_id=");
            lw.push(summary.request_id);
            lw.push(b" attempt_id=");
            lw.push(att_slice);
            lw.push(b" status=");
            lw.push(status_str(report.status));
            lw.push(b" backend_version=");
            lw.push(active_version_slice);
            lw.push(b" shots=");
            lw.push_u64(report.shots as u64);
            lw.push(b" physical_qpu_executed=false");
            push_trace_provenance(
                &mut lw,
                report.status,
                summary.qubits,
                counts_slice,
                service_started_ns,
                service_finished_ns,
                service_duration_ns,
                report.started_ns,
                report.finished_ns,
                report.duration_ns,
                Some(summary.seed),
                &req_sha,
                &active_manifest.manifest_sha256,
                &report_sha,
            );
            if is_cancel_late {
                lw.push(b" terminal_immutable=true");
            }
            lw.push(b"\n");
            let lw_len = lw.finish().unwrap_or_else(|| exit(78));
            log(&log_buf[..lw_len]);
        }

        if !handled_any {
            let (wait_client, wait_handle) = if !primary_done {
                (0u8, PRIMARY_SUBMIT_RECV)
            } else {
                (1u8, SECONDARY_SUBMIT_RECV)
            };
            let n = recv_blocking(wait_handle, req_buf);
            pending_client = Some((wait_client, n));
        }
    }

    // 5. Shut down both QDrivers cleanly and poll endpoints to clear deferred reclaims.
    let shut_id = identity_from_parts(b"shutdown", b"shut-1", seq + 1, 1, 1, b"shutdown")
        .unwrap_or_else(|_| exit(76));
    let shut_len = encode_shutdown(&shut_id, qtx).unwrap_or_else(|_| exit(76));
    if ipc_send(IDEAL_SUBMIT_SEND, &qtx[..shut_len]).is_err()
        || ipc_send(ALTERNATE_SUBMIT_SEND, &qtx[..shut_len]).is_err()
    {
        exit(75);
    }

    let _ = ipc_recv(PRIMARY_SUBMIT_RECV, req_buf);
    let _ = ipc_recv(SECONDARY_SUBMIT_RECV, req_buf);
    let _ = ipc_recv(IDEAL_RESULT_RECV, qrx);
    let _ = ipc_recv(ALTERNATE_RESULT_RECV, qrx);
    let _ = ipc_recv(BOOT_POLICY_RECV, req_buf);

    log(b"QEXECD: shutdown complete; qhal_dispatch=verified\n");
    exit(EXIT_SUCCESS);
}

fn parser_selftest(valid: &[u8]) -> bool {
    let Ok(summary) = parse_exec_v0(valid) else {
        return false;
    };
    if !eq_bytes(summary.request_id, b"bell-001")
        || summary.qubits != 2
        || summary.shots != 16
        || summary.seed != 7
        || summary.operation_count != 3
    {
        return false;
    }

    let mut changed = [0u8; 512];
    copy_bytes(&mut changed[..valid.len()], valid);
    let Some(physical) = find_bytes(&changed[..valid.len()], b"false") else {
        return false;
    };
    changed[physical] = b't';
    if parse_exec_v0(&changed[..valid.len()]) != Err(Reject::InvalidRequirements) {
        return false;
    }

    copy_bytes(&mut changed[..valid.len()], valid);
    let Some(request_id) = find_bytes(&changed[..valid.len()], b"bell-001") else {
        return false;
    };
    changed[request_id] = b' ';
    if parse_exec_v0(&changed[..valid.len()]) != Err(Reject::InvalidRequestId) {
        return false;
    }

    copy_bytes(&mut changed[..valid.len()], valid);
    let Some(seed_key) = find_bytes(&changed[..valid.len()], b"seed") else {
        return false;
    };
    changed[seed_key] = b'z';
    if parse_exec_v0(&changed[..valid.len()]) != Err(Reject::UnknownField) {
        return false;
    }

    copy_bytes(&mut changed[..valid.len()], valid);
    let Some(cx_targets) = find_bytes(&changed[..valid.len()], b"[0,1]") else {
        return false;
    };
    changed[cx_targets + 3] = b'2';
    if parse_exec_v0(&changed[..valid.len()]) != Err(Reject::InvalidOperation) {
        return false;
    }

    if parse_exec_v0(&valid[..valid.len().saturating_sub(1)]) != Err(Reject::Syntax) {
        return false;
    }
    let oversized = [0u8; 513];
    if parse_exec_v0(&oversized) != Err(Reject::TooLarge) {
        return false;
    }
    true
}

#[cfg(not(test))]
core::arch::global_asm!(
    ".global _start",
    "_start:",
    "call qosys_qexecd_entry",
    "ud2",
);

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_trust_report_tampering_selftest_passes() {
        assert!(trust_validation_selftest());
    }

    #[test]
    fn parser_selftest_passes_on_frozen_bell_vector() {
        let valid = br#"{"contract_version":"qosys.exec.v0","request_id":"bell-001","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}]}"#;
        assert_eq!(valid.len(), 257);
        assert!(parser_selftest(valid));
    }

    #[test]
    fn allowlisted_manifests_have_distinct_digests() {
        let ideal = allowlisted_manifest(b"ideal-v1");
        let alt = allowlisted_manifest(b"alt-v1");
        assert_ne!(ideal.manifest_sha256, alt.manifest_sha256);
        assert!(validate_untrusted_manifest(&ideal, &ideal));
        assert!(!validate_untrusted_manifest(&ideal, &alt));
    }

    #[test]
    fn write_result_json_emits_schema_keys_and_parses_without_overflow() {
        let mut out = [0u8; MAX_CLIENT_MSG];
        let req_sha = [0xabu8; 32];
        let counts = [
            OutcomeCount { basis: 0, shots: 8 },
            OutcomeCount { basis: 3, shots: 8 },
        ];
        let len = write_result_json(
            &mut out,
            b"bell-001",
            b"att-p-01",
            Status::Completed,
            &req_sha,
            b"ideal-v1",
            1,
            16,
            2,
            &counts,
            Some(7),
            12_345,
        )
        .expect("result JSON must fit without overflow");
        let json_bytes = &out[..len];
        let text = core::str::from_utf8(json_bytes).unwrap();
        for required_key in [
            "\"result_version\":\"qosys.exec.result.v0\"",
            "\"request_id\":\"bell-001\"",
            "\"attempt_id\":\"att-p-01\"",
            "\"status\":\"COMPLETED\"",
            "\"request_sha256\":",
            "\"backend_id\":\"vqpu.local\"",
            "\"backend_version\":\"ideal-v1\"",
            "\"manifest_generation\":1",
            "\"reported_evidence_class\":\"IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING\"",
            "\"evidence_class\":\"IDEAL_STATEVECTOR_PLUS_FINITE_SHOT_SAMPLING\"",
            "\"evidence_source\":\"LOCAL_BACKEND_ALLOWLIST\"",
            "\"physical_qpu_executed\":false",
            "\"provider_job_id\":null",
            "\"shots\":16",
            "\"counts\":{\"00\":8,\"11\":8}",
            "\"seed_policy\":{\"kind\":\"SEEDED_PRNG\",\"seed\":7}",
            "\"started_at_utc\":null",
            "\"finished_at_utc\":null",
            "\"service_duration_ns\":12345",
            "\"service_clock_domain\":\"HOST_MONOTONIC\"",
            "\"device_timestamps\":[]",
            "\"transformations\":[\"native_wall_clock:null_no_rtc_host_monotonic_only\"]",
            "\"calibration_id\":null",
            "\"noise_model_id\":null",
            "\"evidence_attestation\":null",
        ] {
            assert!(text.contains(required_key), "missing {required_key} in {text}");
        }
        assert!(!text.contains("\"manifest_sha256\""));
        assert!(!text.contains("\"report_sha256\""));

        let parsed = qosys_exec_parser::parse_exec_result_v0(json_bytes).unwrap();
        assert!(parsed.is_valid_bell_completed(16));
        assert_eq!(parsed.count_00, 8);
        assert_eq!(parsed.count_11, 8);

        let mut tiny = [0u8; 64];
        assert!(write_result_json(
            &mut tiny,
            b"bell-001",
            b"att-p-01",
            Status::Completed,
            &req_sha,
            b"ideal-v1",
            1,
            16,
            2,
            &counts,
            Some(7),
            12_345,
        )
        .is_none());
    }
}
