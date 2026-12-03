#![no_std]

use qosys_exec_parser::{sha256_digest, Gate, Operation};

pub const MAX_MESSAGE: usize = 512;
pub const HEADER_LEN: usize = 88;
pub const SUBMIT_FIXED_LEN: usize = 22;
pub const REPORT_FIXED_LEN: usize = 99;
pub const CANCEL_LEN: usize = 9;
pub const MANIFEST_LEN: usize = 69;
pub const MAX_OPERATIONS: usize = (MAX_MESSAGE - HEADER_LEN - SUBMIT_FIXED_LEN) / 3;
pub const MAX_COUNTS: usize = 40;
pub const BACKEND_ID_LEN: usize = 16;
pub const BACKEND_VERSION_LEN: usize = 8;

const MAGIC: &[u8; 4] = b"QHAL";
const ABI_MAJOR: u8 = 0;
const ABI_MINOR: u8 = 1;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Submit = 1,
    Result = 2,
    Error = 3,
    Cancel = 4,
    ManifestReq = 5,
    ManifestResp = 6,
    Shutdown = 7,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Completed = 1,
    Rejected = 2,
    Failed = 3,
    TimedOut = 4,
    Cancelled = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    TooShort,
    TooLarge,
    BadMagic,
    UnsupportedAbi,
    InvalidMethod,
    InvalidLength,
    InvalidIdentity,
    InvalidPayload,
    TooManyOperations,
    TooManyCounts,
    BufferTooSmall,
    InvalidUtf8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub sequence: u16,
    pub endpoint_generation: u32,
    pub manifest_generation: u32,
    pub request_id: [u8; 16],
    pub request_id_len: u8,
    pub attempt_id: [u8; 16],
    pub attempt_id_len: u8,
    pub request_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Submit {
    pub qubits: u8,
    pub shots: u32,
    pub seed: u64,
    pub deadline_ns: u64,
    pub operation_count: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancel {
    pub deadline_ns: u64,
    pub reason: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub backend_id: [u8; BACKEND_ID_LEN],
    pub backend_id_len: u8,
    pub backend_version: [u8; BACKEND_VERSION_LEN],
    pub backend_version_len: u8,
    pub manifest_generation: u32,
    pub claimed_evidence_class: u8,
    pub claimed_physical_qpu: bool,
    pub clock_domain: u8,
    pub max_qubits: u8,
    pub operations_mask: u8,
    pub mid_circuit_measurement: bool,
    pub noise_model: bool,
    pub manifest_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutcomeCount {
    pub basis: u16,
    pub shots: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub status: Status,
    pub evidence_class: u8,
    pub physical_qpu: bool,
    pub clock_domain: u8,
    pub backend_id: [u8; BACKEND_ID_LEN],
    pub backend_id_len: u8,
    pub backend_version: [u8; BACKEND_VERSION_LEN],
    pub backend_version_len: u8,
    pub manifest_sha256: [u8; 32],
    pub shots: u32,
    pub seed: u64,
    pub started_ns: u64,
    pub finished_ns: u64,
    pub duration_ns: u64,
    pub count_len: u8,
}

pub fn peek_method(message: &[u8]) -> Result<Method, Error> {
    if message.len() < HEADER_LEN {
        return Err(Error::TooShort);
    }
    if message.len() > MAX_MESSAGE {
        return Err(Error::TooLarge);
    }
    if &message[..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    if message[4] != ABI_MAJOR || message[5] != ABI_MINOR {
        return Err(Error::UnsupportedAbi);
    }
    if message[7] != 0 {
        return Err(Error::InvalidMethod);
    }
    match message[6] {
        1 => Ok(Method::Submit),
        2 => Ok(Method::Result),
        3 => Ok(Method::Error),
        4 => Ok(Method::Cancel),
        5 => Ok(Method::ManifestReq),
        6 => Ok(Method::ManifestResp),
        7 => Ok(Method::Shutdown),
        _ => Err(Error::InvalidMethod),
    }
}

pub fn compute_manifest_digest(manifest: &Manifest) -> [u8; 32] {
    let mut buf = [0u8; 39];
    buf[0] = ABI_MAJOR;
    buf[1] = ABI_MINOR;
    buf[2] = manifest.backend_id_len;
    buf[3..19].copy_from_slice(&manifest.backend_id);
    buf[19] = manifest.backend_version_len;
    buf[20..28].copy_from_slice(&manifest.backend_version);
    buf[28..32].copy_from_slice(&manifest.manifest_generation.to_le_bytes());
    buf[32] = manifest.claimed_evidence_class;
    buf[33] = manifest.claimed_physical_qpu as u8;
    buf[34] = manifest.clock_domain;
    buf[35] = manifest.max_qubits;
    buf[36] = manifest.operations_mask;
    buf[37] = manifest.mid_circuit_measurement as u8;
    buf[38] = manifest.noise_model as u8;
    sha256_digest(&buf)
}

pub fn encode_submit(
    identity: &Identity,
    submit: Submit,
    operations: &[Operation],
    output: &mut [u8],
) -> Result<usize, Error> {
    if operations.len() != submit.operation_count as usize || operations.len() > MAX_OPERATIONS {
        return Err(Error::TooManyOperations);
    }
    validate_identity(identity)?;
    let payload_len = SUBMIT_FIXED_LEN
        .checked_add(operations.len().checked_mul(3).ok_or(Error::TooLarge)?)
        .ok_or(Error::TooLarge)?;
    let total = HEADER_LEN.checked_add(payload_len).ok_or(Error::TooLarge)?;
    if total > MAX_MESSAGE {
        return Err(Error::TooLarge);
    }
    if output.len() < total {
        return Err(Error::BufferTooSmall);
    }
    write_header(output, Method::Submit, identity, payload_len)?;
    let mut at = HEADER_LEN;
    output[at] = submit.qubits;
    at += 1;
    put_u32(output, &mut at, submit.shots);
    put_u64(output, &mut at, submit.seed);
    put_u64(output, &mut at, submit.deadline_ns);
    output[at] = submit.operation_count;
    at += 1;
    for operation in operations {
        output[at] = operation.gate as u8;
        output[at + 1] = operation.targets[0];
        output[at + 2] = operation.targets[1];
        at += 3;
    }
    Ok(total)
}

pub fn decode_submit(
    message: &[u8],
    identity: &mut Identity,
    operations: &mut [Operation],
) -> Result<Submit, Error> {
    let payload_len = read_header(message, Method::Submit, identity)?;
    if payload_len < SUBMIT_FIXED_LEN {
        return Err(Error::InvalidLength);
    }
    let mut at = HEADER_LEN;
    let qubits = message[at];
    at += 1;
    let shots = get_u32(message, &mut at);
    let seed = get_u64(message, &mut at);
    let deadline_ns = get_u64(message, &mut at);
    let operation_count = message[at];
    at += 1;
    if operation_count as usize > operations.len() || operation_count as usize > MAX_OPERATIONS {
        return Err(Error::TooManyOperations);
    }
    if payload_len != SUBMIT_FIXED_LEN + operation_count as usize * 3 {
        return Err(Error::InvalidLength);
    }
    for operation in operations.iter_mut().take(operation_count as usize) {
        let gate = match message[at] {
            1 => Gate::H,
            2 => Gate::X,
            3 => Gate::Cx,
            4 => Gate::MeasureAll,
            _ => return Err(Error::InvalidPayload),
        };
        *operation = Operation {
            gate,
            targets: [message[at + 1], message[at + 2]],
            target_count: match gate {
                Gate::H | Gate::X => 1,
                Gate::Cx => 2,
                Gate::MeasureAll => 0,
            },
        };
        at += 3;
    }
    Ok(Submit {
        qubits,
        shots,
        seed,
        deadline_ns,
        operation_count,
    })
}

pub fn encode_cancel(
    identity: &Identity,
    cancel: Cancel,
    output: &mut [u8],
) -> Result<usize, Error> {
    validate_identity(identity)?;
    let total = HEADER_LEN + CANCEL_LEN;
    if output.len() < total {
        return Err(Error::BufferTooSmall);
    }
    write_header(output, Method::Cancel, identity, CANCEL_LEN)?;
    let mut at = HEADER_LEN;
    put_u64(output, &mut at, cancel.deadline_ns);
    output[at] = cancel.reason;
    Ok(total)
}

pub fn decode_cancel(message: &[u8], identity: &mut Identity) -> Result<Cancel, Error> {
    let payload_len = read_header(message, Method::Cancel, identity)?;
    if payload_len != CANCEL_LEN {
        return Err(Error::InvalidLength);
    }
    let mut at = HEADER_LEN;
    let deadline_ns = get_u64(message, &mut at);
    let reason = message[at];
    Ok(Cancel {
        deadline_ns,
        reason,
    })
}

pub fn encode_manifest_req(identity: &Identity, output: &mut [u8]) -> Result<usize, Error> {
    validate_identity(identity)?;
    if output.len() < HEADER_LEN {
        return Err(Error::BufferTooSmall);
    }
    write_header(output, Method::ManifestReq, identity, 0)?;
    Ok(HEADER_LEN)
}

pub fn decode_manifest_req(message: &[u8], identity: &mut Identity) -> Result<(), Error> {
    let payload_len = read_header(message, Method::ManifestReq, identity)?;
    if payload_len != 0 {
        return Err(Error::InvalidLength);
    }
    Ok(())
}

pub fn encode_manifest_resp(
    identity: &Identity,
    manifest: &Manifest,
    output: &mut [u8],
) -> Result<usize, Error> {
    if manifest.backend_id_len as usize > BACKEND_ID_LEN
        || manifest.backend_version_len as usize > BACKEND_VERSION_LEN
    {
        return Err(Error::InvalidPayload);
    }
    validate_identity(identity)?;
    let total = HEADER_LEN + MANIFEST_LEN;
    if output.len() < total {
        return Err(Error::BufferTooSmall);
    }
    write_header(output, Method::ManifestResp, identity, MANIFEST_LEN)?;
    let mut at = HEADER_LEN;
    output[at] = manifest.backend_id_len;
    at += 1;
    for byte in manifest.backend_id {
        output[at] = byte;
        at += 1;
    }
    output[at] = manifest.backend_version_len;
    at += 1;
    for byte in manifest.backend_version {
        output[at] = byte;
        at += 1;
    }
    put_u32(output, &mut at, manifest.manifest_generation);
    output[at] = manifest.claimed_evidence_class;
    output[at + 1] = manifest.claimed_physical_qpu as u8;
    output[at + 2] = manifest.clock_domain;
    output[at + 3] = manifest.max_qubits;
    output[at + 4] = manifest.operations_mask;
    output[at + 5] = manifest.mid_circuit_measurement as u8;
    output[at + 6] = manifest.noise_model as u8;
    at += 7;
    for byte in manifest.manifest_sha256 {
        output[at] = byte;
        at += 1;
    }
    debug_assert_eq!(at, total);
    Ok(total)
}

pub fn decode_manifest_resp(message: &[u8], identity: &mut Identity) -> Result<Manifest, Error> {
    let payload_len = read_header(message, Method::ManifestResp, identity)?;
    if payload_len != MANIFEST_LEN {
        return Err(Error::InvalidLength);
    }
    let mut at = HEADER_LEN;
    let backend_id_len = message[at];
    at += 1;
    if backend_id_len as usize > BACKEND_ID_LEN {
        return Err(Error::InvalidPayload);
    }
    let mut backend_id = [0u8; BACKEND_ID_LEN];
    for byte in &mut backend_id {
        *byte = message[at];
        at += 1;
    }
    let backend_version_len = message[at];
    at += 1;
    if backend_version_len as usize > BACKEND_VERSION_LEN {
        return Err(Error::InvalidPayload);
    }
    let mut backend_version = [0u8; BACKEND_VERSION_LEN];
    for byte in &mut backend_version {
        *byte = message[at];
        at += 1;
    }
    let manifest_generation = get_u32(message, &mut at);
    let claimed_evidence_class = message[at];
    let claimed_physical_qpu = match message[at + 1] {
        0 => false,
        1 => true,
        _ => return Err(Error::InvalidPayload),
    };
    let clock_domain = message[at + 2];
    let max_qubits = message[at + 3];
    let operations_mask = message[at + 4];
    let mid_circuit_measurement = match message[at + 5] {
        0 => false,
        1 => true,
        _ => return Err(Error::InvalidPayload),
    };
    let noise_model = match message[at + 6] {
        0 => false,
        1 => true,
        _ => return Err(Error::InvalidPayload),
    };
    at += 7;
    let mut manifest_sha256 = [0u8; 32];
    for byte in &mut manifest_sha256 {
        *byte = message[at];
        at += 1;
    }
    Ok(Manifest {
        backend_id,
        backend_id_len,
        backend_version,
        backend_version_len,
        manifest_generation,
        claimed_evidence_class,
        claimed_physical_qpu,
        clock_domain,
        max_qubits,
        operations_mask,
        mid_circuit_measurement,
        noise_model,
        manifest_sha256,
    })
}

pub fn encode_shutdown(identity: &Identity, output: &mut [u8]) -> Result<usize, Error> {
    validate_identity(identity)?;
    if output.len() < HEADER_LEN {
        return Err(Error::BufferTooSmall);
    }
    write_header(output, Method::Shutdown, identity, 0)?;
    Ok(HEADER_LEN)
}

pub fn decode_shutdown(message: &[u8], identity: &mut Identity) -> Result<(), Error> {
    let payload_len = read_header(message, Method::Shutdown, identity)?;
    if payload_len != 0 {
        return Err(Error::InvalidLength);
    }
    Ok(())
}

pub fn encode_report(
    identity: &Identity,
    report: &Report,
    counts: &[OutcomeCount],
    output: &mut [u8],
) -> Result<usize, Error> {
    if counts.len() != report.count_len as usize || counts.len() > MAX_COUNTS {
        return Err(Error::TooManyCounts);
    }
    if report.backend_id_len as usize > BACKEND_ID_LEN
        || report.backend_version_len as usize > BACKEND_VERSION_LEN
    {
        return Err(Error::InvalidPayload);
    }
    validate_identity(identity)?;
    let payload_len = REPORT_FIXED_LEN
        .checked_add(counts.len().checked_mul(6).ok_or(Error::TooLarge)?)
        .ok_or(Error::TooLarge)?;
    let total = HEADER_LEN.checked_add(payload_len).ok_or(Error::TooLarge)?;
    if total > MAX_MESSAGE {
        return Err(Error::TooLarge);
    }
    if output.len() < total {
        return Err(Error::BufferTooSmall);
    }
    write_header(output, Method::Result, identity, payload_len)?;
    let mut at = HEADER_LEN;
    output[at] = report.status as u8;
    output[at + 1] = report.evidence_class;
    output[at + 2] = report.physical_qpu as u8;
    output[at + 3] = report.clock_domain;
    at += 4;
    output[at] = report.backend_id_len;
    at += 1;
    for byte in report.backend_id {
        output[at] = byte;
        at += 1;
    }
    output[at] = report.backend_version_len;
    at += 1;
    for byte in report.backend_version {
        output[at] = byte;
        at += 1;
    }
    for byte in report.manifest_sha256 {
        output[at] = byte;
        at += 1;
    }
    put_u32(output, &mut at, report.shots);
    put_u64(output, &mut at, report.seed);
    put_u64(output, &mut at, report.started_ns);
    put_u64(output, &mut at, report.finished_ns);
    put_u64(output, &mut at, report.duration_ns);
    output[at] = report.count_len;
    at += 1;
    for count in counts {
        put_u16(output, &mut at, count.basis);
        put_u32(output, &mut at, count.shots);
    }
    debug_assert_eq!(at, total);
    Ok(total)
}

pub fn decode_report(
    message: &[u8],
    identity: &mut Identity,
    report: &mut Report,
    counts: &mut [OutcomeCount],
) -> Result<(), Error> {
    let payload_len = read_header(message, Method::Result, identity)?;
    if payload_len < REPORT_FIXED_LEN {
        return Err(Error::InvalidLength);
    }
    let mut at = HEADER_LEN;
    report.status = match message[at] {
        1 => Status::Completed,
        2 => Status::Rejected,
        3 => Status::Failed,
        4 => Status::TimedOut,
        5 => Status::Cancelled,
        _ => return Err(Error::InvalidPayload),
    };
    report.evidence_class = message[at + 1];
    report.physical_qpu = match message[at + 2] {
        0 => false,
        1 => true,
        _ => return Err(Error::InvalidPayload),
    };
    report.clock_domain = message[at + 3];
    at += 4;
    report.backend_id_len = message[at];
    at += 1;
    if report.backend_id_len as usize > BACKEND_ID_LEN {
        return Err(Error::InvalidPayload);
    }
    for byte in &mut report.backend_id {
        *byte = message[at];
        at += 1;
    }
    report.backend_version_len = message[at];
    at += 1;
    if report.backend_version_len as usize > BACKEND_VERSION_LEN {
        return Err(Error::InvalidPayload);
    }
    for byte in &mut report.backend_version {
        *byte = message[at];
        at += 1;
    }
    for byte in &mut report.manifest_sha256 {
        *byte = message[at];
        at += 1;
    }
    report.shots = get_u32(message, &mut at);
    report.seed = get_u64(message, &mut at);
    report.started_ns = get_u64(message, &mut at);
    report.finished_ns = get_u64(message, &mut at);
    report.duration_ns = get_u64(message, &mut at);
    report.count_len = message[at];
    at += 1;
    if report.count_len as usize > counts.len()
        || report.count_len as usize > MAX_COUNTS
        || payload_len != REPORT_FIXED_LEN + report.count_len as usize * 6
    {
        return Err(Error::TooManyCounts);
    }
    for count in counts.iter_mut().take(report.count_len as usize) {
        count.basis = get_u16(message, &mut at);
        count.shots = get_u32(message, &mut at);
    }
    Ok(())
}

pub fn identity_from_parts(
    request_id: &[u8],
    attempt_id: &[u8],
    sequence: u16,
    endpoint_generation: u32,
    manifest_generation: u32,
    request_bytes: &[u8],
) -> Result<Identity, Error> {
    if request_id.is_empty()
        || request_id.len() > 16
        || attempt_id.is_empty()
        || attempt_id.len() > 16
        || !request_id.iter().chain(attempt_id).all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(*byte, b'-' | b'_' | b'.')
        })
    {
        return Err(Error::InvalidIdentity);
    }
    let mut identity = Identity {
        sequence,
        endpoint_generation,
        manifest_generation,
        request_id: [0; 16],
        request_id_len: request_id.len() as u8,
        attempt_id: [0; 16],
        attempt_id_len: attempt_id.len() as u8,
        request_sha256: sha256_digest(request_bytes),
    };
    for (index, byte) in request_id.iter().enumerate() {
        identity.request_id[index] = *byte;
    }
    for (index, byte) in attempt_id.iter().enumerate() {
        identity.attempt_id[index] = *byte;
    }
    Ok(identity)
}

fn validate_identity(identity: &Identity) -> Result<(), Error> {
    if !(1..=16).contains(&identity.request_id_len)
        || !(1..=16).contains(&identity.attempt_id_len)
        || identity.endpoint_generation == 0
        || identity.manifest_generation == 0
    {
        return Err(Error::InvalidIdentity);
    }
    Ok(())
}

fn write_header(
    output: &mut [u8],
    method: Method,
    identity: &Identity,
    payload_len: usize,
) -> Result<(), Error> {
    output[..4].copy_from_slice(MAGIC);
    output[4] = ABI_MAJOR;
    output[5] = ABI_MINOR;
    output[6] = method as u8;
    output[7] = 0;
    let mut at = 8;
    put_u16(output, &mut at, payload_len as u16);
    put_u16(output, &mut at, identity.sequence);
    put_u32(output, &mut at, identity.endpoint_generation);
    put_u32(output, &mut at, identity.manifest_generation);
    output[at] = identity.request_id_len;
    output[at + 1] = identity.attempt_id_len;
    output[at + 2] = 0;
    output[at + 3] = 0;
    at += 4;
    for byte in identity.request_id {
        output[at] = byte;
        at += 1;
    }
    for byte in identity.attempt_id {
        output[at] = byte;
        at += 1;
    }
    for byte in identity.request_sha256 {
        output[at] = byte;
        at += 1;
    }
    if at != HEADER_LEN {
        return Err(Error::InvalidLength);
    }
    Ok(())
}

fn read_header(message: &[u8], expected_method: Method, identity: &mut Identity) -> Result<usize, Error> {
    if message.len() < HEADER_LEN {
        return Err(Error::TooShort);
    }
    if message.len() > MAX_MESSAGE {
        return Err(Error::TooLarge);
    }
    if &message[..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    if message[4] != ABI_MAJOR || message[5] != ABI_MINOR {
        return Err(Error::UnsupportedAbi);
    }
    if message[6] != expected_method as u8 || message[7] != 0 {
        return Err(Error::InvalidMethod);
    }
    let mut at = 8;
    let payload_len = get_u16(message, &mut at) as usize;
    identity.sequence = get_u16(message, &mut at);
    identity.endpoint_generation = get_u32(message, &mut at);
    identity.manifest_generation = get_u32(message, &mut at);
    identity.request_id_len = message[at];
    identity.attempt_id_len = message[at + 1];
    if message[at + 2] != 0 || message[at + 3] != 0 {
        return Err(Error::InvalidPayload);
    }
    at += 4;
    for byte in &mut identity.request_id {
        *byte = message[at];
        at += 1;
    }
    for byte in &mut identity.attempt_id {
        *byte = message[at];
        at += 1;
    }
    for byte in &mut identity.request_sha256 {
        *byte = message[at];
        at += 1;
    }
    validate_identity(identity)?;
    if payload_len.checked_add(HEADER_LEN) != Some(message.len()) {
        return Err(Error::InvalidLength);
    }
    Ok(payload_len)
}

fn put_u16(output: &mut [u8], at: &mut usize, value: u16) {
    output[*at..*at + 2].copy_from_slice(&value.to_le_bytes());
    *at += 2;
}

fn put_u32(output: &mut [u8], at: &mut usize, value: u32) {
    output[*at..*at + 4].copy_from_slice(&value.to_le_bytes());
    *at += 4;
}

fn put_u64(output: &mut [u8], at: &mut usize, value: u64) {
    output[*at..*at + 8].copy_from_slice(&value.to_le_bytes());
    *at += 8;
}

fn get_u16(input: &[u8], at: &mut usize) -> u16 {
    let value = u16::from_le_bytes([input[*at], input[*at + 1]]);
    *at += 2;
    value
}

fn get_u32(input: &[u8], at: &mut usize) -> u32 {
    let value = u32::from_le_bytes([
        input[*at], input[*at + 1], input[*at + 2], input[*at + 3],
    ]);
    *at += 4;
    value
}

fn get_u64(input: &[u8], at: &mut usize) -> u64 {
    let value = u64::from_le_bytes([
        input[*at],
        input[*at + 1],
        input[*at + 2],
        input[*at + 3],
        input[*at + 4],
        input[*at + 5],
        input[*at + 6],
        input[*at + 7],
    ]);
    *at += 8;
    value
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_round_trips_identity_digest_and_operations() {
        let input = b"frozen-qosys.exec.v0-vector";
        let identity = identity_from_parts(b"bell-001", b"attempt-1", 1, 4, 9, input).unwrap();
        let operations = [
            Operation { gate: Gate::H, targets: [0, 0], target_count: 1 },
            Operation { gate: Gate::Cx, targets: [0, 1], target_count: 2 },
            Operation { gate: Gate::MeasureAll, targets: [0, 0], target_count: 0 },
        ];
        let mut bytes = [0u8; MAX_MESSAGE];
        let submit = Submit {
            qubits: 2,
            shots: 16,
            seed: 7,
            deadline_ns: 123_456_789,
            operation_count: 3,
        };
        let length = encode_submit(&identity, submit, &operations, &mut bytes).unwrap();
        assert_eq!(peek_method(&bytes[..length]).unwrap(), Method::Submit);
        let mut decoded_identity = Identity {
            sequence: 0, endpoint_generation: 0, manifest_generation: 0,
            request_id: [0;16], request_id_len: 0, attempt_id: [0;16],
            attempt_id_len: 0, request_sha256: [0;32],
        };
        let mut decoded_operations = [Operation::default(); 4];
        let decoded = decode_submit(&bytes[..length], &mut decoded_identity, &mut decoded_operations).unwrap();
        assert_eq!(decoded, submit);
        assert_eq!(&decoded_operations[..3], &operations);
        assert_eq!(decoded_identity, identity);
    }

    #[test]
    fn cancel_manifest_and_shutdown_round_trip() {
        let identity = identity_from_parts(b"bell-001", b"attempt-2", 2, 1, 1, b"req").unwrap();
        let mut bytes = [0u8; MAX_MESSAGE];
        let len = encode_cancel(&identity, Cancel { deadline_ns: 999_000, reason: 3 }, &mut bytes).unwrap();
        assert_eq!(peek_method(&bytes[..len]).unwrap(), Method::Cancel);
        let mut out_id = identity;
        assert_eq!(decode_cancel(&bytes[..len], &mut out_id).unwrap(), Cancel { deadline_ns: 999_000, reason: 3 });

        let req_len = encode_manifest_req(&identity, &mut bytes).unwrap();
        assert_eq!(peek_method(&bytes[..req_len]).unwrap(), Method::ManifestReq);
        decode_manifest_req(&bytes[..req_len], &mut out_id).unwrap();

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
        for (d, s) in manifest.backend_id.iter_mut().zip(b"vqpu.local") { *d = *s; }
        for (d, s) in manifest.backend_version.iter_mut().zip(b"ideal-v1") { *d = *s; }
        manifest.manifest_sha256 = compute_manifest_digest(&manifest);
        let resp_len = encode_manifest_resp(&identity, &manifest, &mut bytes).unwrap();
        assert_eq!(peek_method(&bytes[..resp_len]).unwrap(), Method::ManifestResp);
        assert_eq!(decode_manifest_resp(&bytes[..resp_len], &mut out_id).unwrap(), manifest);

        let shut_len = encode_shutdown(&identity, &mut bytes).unwrap();
        assert_eq!(peek_method(&bytes[..shut_len]).unwrap(), Method::Shutdown);
        decode_shutdown(&bytes[..shut_len], &mut out_id).unwrap();
    }

    #[test]
    fn rejects_malformed_wire_headers_and_payloads() {
        let identity = identity_from_parts(b"bell-001", b"attempt-1", 1, 1, 1, b"req").unwrap();
        let mut bytes = [0u8; MAX_MESSAGE];
        let len = encode_manifest_req(&identity, &mut bytes).unwrap();
        bytes[0] = b'X';
        assert_eq!(peek_method(&bytes[..len]), Err(Error::BadMagic));
        bytes[0] = b'Q';
        bytes[6] = 99;
        assert_eq!(peek_method(&bytes[..len]), Err(Error::InvalidMethod));
        bytes[6] = Method::ManifestReq as u8;
        assert_eq!(decode_cancel(&bytes[..len], &mut identity.clone()), Err(Error::InvalidMethod));
    }

    #[test]
    fn report_round_trip_preserves_all_counts_and_evidence_fields() {
        let identity = identity_from_parts(b"bell-001", b"attempt-1", 1, 4, 9, b"request").unwrap();
        let mut report = Report {
            status: Status::Completed, evidence_class: 1, physical_qpu: false,
            clock_domain: 1, backend_id: [0;BACKEND_ID_LEN], backend_id_len: 10,
            backend_version: [0;BACKEND_VERSION_LEN], backend_version_len: 8,
            manifest_sha256: [7;32], shots: 16, seed: 7,
            started_ns: 100, finished_ns: 200, duration_ns: 100, count_len: 2,
        };
        for (dst, src) in report.backend_id.iter_mut().zip(b"vqpu.local") { *dst=*src; }
        for (dst, src) in report.backend_version.iter_mut().zip(b"ideal-v1") { *dst=*src; }
        let expected = [OutcomeCount {basis: 0, shots: 8}, OutcomeCount {basis: 3, shots: 8}];
        let mut bytes = [0u8; MAX_MESSAGE];
        let length = encode_report(&identity, &report, &expected, &mut bytes).unwrap();
        let mut actual = Report { status: Status::Failed, evidence_class: 0, physical_qpu: true,
            clock_domain: 0, backend_id: [0;BACKEND_ID_LEN], backend_id_len: 0,
            backend_version: [0;BACKEND_VERSION_LEN], backend_version_len: 0,
            manifest_sha256: [0;32], shots: 0, seed: 0, started_ns: 0,
            finished_ns: 0, duration_ns: 0, count_len: 0 };
        let mut actual_counts = [OutcomeCount::default(); MAX_COUNTS];
        let mut actual_identity = identity;
        decode_report(&bytes[..length], &mut actual_identity, &mut actual, &mut actual_counts).unwrap();
        assert_eq!(actual, report);
        assert_eq!(&actual_counts[..2], &expected);
        assert_eq!(actual_identity, identity);
    }
}
