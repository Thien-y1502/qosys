#![no_std]

mod result;
mod sha256;
pub use result::{parse_exec_result_v0, ExecResultSummary, ResultStatus};
pub use sha256::{digest as sha256_digest, self_test as sha256_self_test, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    TooLarge,
    Syntax,
    UnsupportedEncoding,
    UnknownField,
    DuplicateField,
    MissingField,
    WrongContract,
    InvalidRequestId,
    InvalidBackend,
    InvalidInteger,
    OutOfRange,
    InvalidRequirements,
    InvalidOperation,
    MeasurementNotFinal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestSummary<'a> {
    pub request_id: &'a [u8],
    pub qubits: u8,
    pub shots: u32,
    pub seed: u64,
    pub operation_count: u16,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Gate {
    #[default]
    H = 1,
    X = 2,
    Cx = 3,
    MeasureAll = 4,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Operation {
    pub gate: Gate,
    pub targets: [u8; 2],
    pub target_count: u8,
}

const MAX_REQUEST_BYTES: usize = 512;
const MAX_OPERATIONS: u16 = 10_000;

struct Json<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Json<'a> {
    fn ws(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.at += 1;
        }
    }

    fn byte(&mut self, expected: u8) -> Result<(), Reject> {
        self.ws();
        if self.bytes.get(self.at) != Some(&expected) {
            return Err(Reject::Syntax);
        }
        self.at += 1;
        Ok(())
    }

    fn string(&mut self) -> Result<&'a [u8], Reject> {
        self.ws();
        if self.bytes.get(self.at) != Some(&b'"') {
            return Err(Reject::Syntax);
        }
        self.at += 1;
        let start = self.at;
        while let Some(&ch) = self.bytes.get(self.at) {
            match ch {
                b'"' => {
                    let result = &self.bytes[start..self.at];
                    core::str::from_utf8(result).map_err(|_| Reject::UnsupportedEncoding)?;
                    self.at += 1;
                    return Ok(result);
                }
                b'\\' => return Err(Reject::UnsupportedEncoding),
                0x00..=0x1f => return Err(Reject::Syntax),
                _ => self.at += 1,
            }
        }
        Err(Reject::Syntax)
    }

    fn literal(&mut self, expected: &[u8]) -> Result<(), Reject> {
        self.ws();
        let end = self.at.checked_add(expected.len()).ok_or(Reject::Syntax)?;
        if !self
            .bytes
            .get(self.at..end)
            .is_some_and(|actual| eq_bytes(actual, expected))
        {
            return Err(Reject::Syntax);
        }
        self.at = end;
        Ok(())
    }

    fn uint(&mut self) -> Result<u64, Reject> {
        self.ws();
        let start = self.at;
        if self.bytes.get(self.at) == Some(&b'0') {
            self.at += 1;
            if matches!(self.bytes.get(self.at), Some(b'0'..=b'9')) {
                return Err(Reject::InvalidInteger);
            }
            return Ok(0);
        }
        let mut value = 0u64;
        while matches!(self.bytes.get(self.at), Some(b'0'..=b'9')) {
            value = value
                .checked_mul(10)
                .and_then(|v| v.checked_add((self.bytes[self.at] - b'0') as u64))
                .ok_or(Reject::InvalidInteger)?;
            self.at += 1;
        }
        if self.at == start {
            Err(Reject::InvalidInteger)
        } else {
            Ok(value)
        }
    }

    fn comma_or_end(&mut self, end: u8) -> Result<bool, Reject> {
        self.ws();
        match self.bytes.get(self.at) {
            Some(&b',') => {
                self.at += 1;
                Ok(false)
            }
            Some(&found) if found == end => {
                self.at += 1;
                Ok(true)
            }
            _ => Err(Reject::Syntax),
        }
    }
}

pub fn parse_exec_v0<'a>(input: &'a [u8]) -> Result<RequestSummary<'a>, Reject> {
    let mut operations = [Operation::default(); 64];
    parse_exec_v0_with_operations(input, &mut operations)
}

pub fn parse_exec_v0_with_operations<'a>(
    input: &'a [u8],
    operation_buffer: &mut [Operation],
) -> Result<RequestSummary<'a>, Reject> {
    if input.len() > MAX_REQUEST_BYTES {
        return Err(Reject::TooLarge);
    }
    let mut j = Json {
        bytes: input,
        at: 0,
    };
    j.byte(b'{')?;
    let mut seen = 0u8;
    let mut request_id = None;
    let mut qubits = None;
    let mut shots = None;
    let mut seed = None;
    let mut operations = None;
    let mut greatest_target = None;
    let mut iteration = 0usize;
    loop {
        let key = j.string()?;
        j.byte(b':')?;
        let bit = if eq_bytes(key, b"contract_version") {
            j.literal(b"\"qosys.exec.v0\"")?;
            1 << 0
        } else if eq_bytes(key, b"request_id") {
            let id = j.string()?;
            if id.is_empty()
                || id.len() > 128
                || id.iter().any(|byte| !(0x20..=0x7e).contains(byte))
                || id.iter().any(|byte| *byte < 0x20 || *byte == 0x7f)
                || id.first().is_some_and(u8::is_ascii_whitespace)
                || id.last().is_some_and(u8::is_ascii_whitespace)
            {
                return Err(Reject::InvalidRequestId);
            }
            request_id = Some(id);
            1 << 1
        } else if eq_bytes(key, b"backend") {
            if !eq_bytes(j.string()?, b"vqpu.local") {
                return Err(Reject::InvalidBackend);
            }
            1 << 2
        } else if eq_bytes(key, b"qubits") {
            let value = j.uint()?;
            if !(1..=12).contains(&value) {
                return Err(Reject::OutOfRange);
            }
            qubits = Some(value as u8);
            1 << 3
        } else if eq_bytes(key, b"shots") {
            let value = j.uint()?;
            if !(1..=1_000_000).contains(&value) {
                return Err(Reject::OutOfRange);
            }
            shots = Some(value as u32);
            1 << 4
        } else if eq_bytes(key, b"seed") {
            seed = Some(j.uint()?);
            1 << 5
        } else if eq_bytes(key, b"requirements") {
            parse_requirements(&mut j)?;
            1 << 6
        } else if eq_bytes(key, b"program") {
            let (count, maximum) = parse_program(&mut j, operation_buffer)?;
            operations = Some(count);
            greatest_target = maximum;
            1 << 7
        } else {
            return Err(Reject::UnknownField);
        };
        if seen & bit != 0 {
            return Err(Reject::DuplicateField);
        }
        seen |= bit;
        iteration += 1;
        if iteration > 8 {
            return Err(Reject::UnknownField);
        }
        if j.comma_or_end(b'}')? {
            break;
        }
    }
    j.ws();
    if j.at != input.len() {
        return Err(Reject::Syntax);
    }
    if seen != 0xff {
        return Err(Reject::MissingField);
    }
    let qubits = qubits.ok_or(Reject::MissingField)?;
    if greatest_target.is_some_and(|target| target >= qubits as u64) {
        return Err(Reject::InvalidOperation);
    }
    Ok(RequestSummary {
        request_id: request_id.ok_or(Reject::MissingField)?,
        qubits,
        shots: shots.ok_or(Reject::MissingField)?,
        seed: seed.ok_or(Reject::MissingField)?,
        operation_count: operations.ok_or(Reject::MissingField)?,
    })
}

fn parse_requirements(j: &mut Json<'_>) -> Result<(), Reject> {
    j.byte(b'{')?;
    j.ws();
    if j.bytes.get(j.at) == Some(&b'}') {
        j.at += 1;
        return Ok(());
    }
    let mut seen_physical = false;
    loop {
        let key = j.string()?;
        j.byte(b':')?;
        if !eq_bytes(key, b"physical_qpu") {
            return Err(Reject::UnknownField);
        }
        if seen_physical {
            return Err(Reject::DuplicateField);
        }
        seen_physical = true;
        j.ws();
        if j.bytes.get(j.at) != Some(&b'f') {
            return Err(Reject::InvalidRequirements);
        }
        j.literal(b"false")?;
        if j.comma_or_end(b'}')? {
            return Ok(());
        }
    }
}

fn parse_program(
    j: &mut Json<'_>,
    operation_buffer: &mut [Operation],
) -> Result<(u16, Option<u64>), Reject> {
    j.byte(b'[')?;
    let mut count = 0u16;
    let mut measured = false;
    let mut greatest_target = None;
    j.ws();
    if j.bytes.get(j.at) == Some(&b']') {
        return Err(Reject::InvalidOperation);
    }
    loop {
        if measured {
            return Err(Reject::MeasurementNotFinal);
        }
        let (operation, maximum) = parse_operation(j)?;
        measured = operation.gate == Gate::MeasureAll;
        let output = operation_buffer
            .get_mut(count as usize)
            .ok_or(Reject::OutOfRange)?;
        *output = operation;
        if let Some(target) = maximum {
            greatest_target = Some(greatest_target.map_or(target, |prior: u64| prior.max(target)));
        }
        count = count.checked_add(1).ok_or(Reject::OutOfRange)?;
        if count > MAX_OPERATIONS {
            return Err(Reject::OutOfRange);
        }
        if j.comma_or_end(b']')? {
            break;
        }
    }
    if !measured {
        return Err(Reject::InvalidOperation);
    }
    Ok((count, greatest_target))
}

fn parse_operation(j: &mut Json<'_>) -> Result<(Operation, Option<u64>), Reject> {
    j.byte(b'{')?;
    let mut seen = 0u8;
    let mut gate: Option<Gate> = None;
    let mut targets = [0u64; 2];
    let mut target_count = 0usize;
    loop {
        let key = j.string()?;
        j.byte(b':')?;
        let bit = match key {
            b"gate" => {
                let value = j.string()?;
                gate = Some(if eq_bytes(value, b"H") {
                    Gate::H
                } else if eq_bytes(value, b"X") {
                    Gate::X
                } else if eq_bytes(value, b"CX") {
                    Gate::Cx
                } else if eq_bytes(value, b"MEASURE_ALL") {
                    Gate::MeasureAll
                } else {
                    return Err(Reject::InvalidOperation);
                });
                1
            }
            b"targets" => {
                j.byte(b'[')?;
                j.ws();
                if j.bytes.get(j.at) != Some(&b']') {
                    loop {
                        if target_count == targets.len() {
                            return Err(Reject::InvalidOperation);
                        }
                        targets[target_count] = j.uint()?;
                        target_count += 1;
                        if j.comma_or_end(b']')? {
                            break;
                        }
                    }
                } else {
                    j.at += 1;
                }
                2
            }
            _ => return Err(Reject::UnknownField),
        };
        if seen & bit != 0 {
            return Err(Reject::DuplicateField);
        }
        seen |= bit;
        if j.comma_or_end(b'}')? {
            break;
        }
    }
    let gate = gate.ok_or(Reject::MissingField)?;
    if seen != 3 {
        return Err(Reject::MissingField);
    }
    match gate {
        Gate::H | Gate::X if target_count == 1 => Ok((
            Operation {
                gate,
                targets: [targets[0] as u8, 0],
                target_count: 1,
            },
            Some(targets[0]),
        )),
        Gate::Cx if target_count == 2 && targets[0] != targets[1] => Ok((
            Operation {
                gate,
                targets: [targets[0] as u8, targets[1] as u8],
                target_count: 2,
            },
            Some(targets[0].max(targets[1])),
        )),
        Gate::MeasureAll if target_count == 0 => Ok((
            Operation {
                gate,
                targets: [0, 0],
                target_count: 0,
            },
            None,
        )),
        _ => Err(Reject::InvalidOperation),
    }
}

// Keep the freestanding ELF independent of libc memcmp/GOT relocations.
fn eq_bytes(left: &[u8], right: &[u8]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    for index in 0..left.len() {
        // Volatile loads prevent LLVM from lowering this freestanding compare
        // into an unresolved libc memcmp/GOT call.
        let a = unsafe { core::ptr::read_volatile(left.as_ptr().add(index)) };
        let b = unsafe { core::ptr::read_volatile(right.as_ptr().add(index)) };
        if a != b {
            return false;
        }
    }
    true
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &[u8] = br#"{"contract_version":"qosys.exec.v0","request_id":"bell-001","backend":"vqpu.local","qubits":2,"shots":16,"seed":7,"requirements":{"physical_qpu":false},"program":[{"gate":"H","targets":[0]},{"gate":"CX","targets":[0,1]},{"gate":"MEASURE_ALL","targets":[]}] }"#;

    #[test]
    fn parses_frozen_bell_request() {
        let request = parse_exec_v0(VALID).unwrap();
        assert_eq!(request.request_id, b"bell-001");
        assert_eq!(request.qubits, 2);
        assert_eq!(request.shots, 16);
        assert_eq!(request.seed, 7);
        assert_eq!(request.operation_count, 3);
    }

    #[test]
    fn rejects_physical_execution_request() {
        let input = std::string::String::from_utf8(VALID.to_vec())
            .unwrap()
            .replace(r#""physical_qpu":false"#, r#""physical_qpu":true"#);
        assert_eq!(
            parse_exec_v0(input.as_bytes()),
            Err(Reject::InvalidRequirements)
        );
    }

    #[test]
    fn rejects_unknown_and_duplicate_top_level_fields() {
        let unknown = VALID.strip_suffix(b"}").unwrap();
        let mut with_unknown = unknown.to_vec();
        with_unknown.extend_from_slice(br#","extra":1}"#);
        assert_eq!(parse_exec_v0(&with_unknown), Err(Reject::UnknownField));

        let duplicate = std::string::String::from_utf8(VALID.to_vec())
            .unwrap()
            .replace("\"qubits\":2", "\"qubits\":2,\"qubits\":2");
        assert_eq!(
            parse_exec_v0(duplicate.as_bytes()),
            Err(Reject::DuplicateField)
        );
    }

    #[test]
    fn rejects_bad_targets_and_nonfinal_measurement() {
        let bad_target = std::string::String::from_utf8(VALID.to_vec())
            .unwrap()
            .replace("\"targets\":[0,1]", "\"targets\":[0,2]");
        assert_eq!(
            parse_exec_v0(bad_target.as_bytes()),
            Err(Reject::InvalidOperation)
        );

        let nonfinal = std::string::String::from_utf8(VALID.to_vec())
            .unwrap()
            .replace(
                "{\"gate\":\"MEASURE_ALL\",\"targets\":[]}",
                "{\"gate\":\"MEASURE_ALL\",\"targets\":[]},{\"gate\":\"X\",\"targets\":[0]}",
            );
        assert_eq!(
            parse_exec_v0(nonfinal.as_bytes()),
            Err(Reject::MeasurementNotFinal)
        );
    }

    #[test]
    fn rejects_escaped_strings_in_bounded_parser_subset() {
        let escaped = std::string::String::from_utf8(VALID.to_vec())
            .unwrap()
            .replace("bell-001", r#"bell\-001"#);
        assert_eq!(
            parse_exec_v0(escaped.as_bytes()),
            Err(Reject::UnsupportedEncoding)
        );
    }

    #[test]
    fn parses_exec_result_v0_bell_and_empty_counts() {
        let ok = br#"{"result_version":"qosys.exec.result.v0","request_id":"bell-001","attempt_id":"att-p-01","status":"COMPLETED","physical_qpu_executed":false,"shots":16,"counts":{"00":9,"11":7}}"#;
        let parsed = parse_exec_result_v0(ok).unwrap();
        assert!(parsed.is_valid_bell_completed(16));
        let failed = br#"{"result_version":"qosys.exec.result.v0","request_id":"fault-001","attempt_id":"att-p-02","status":"FAILED","physical_qpu_executed":false,"shots":0,"counts":{}}"#;
        let pfail = parse_exec_result_v0(failed).unwrap();
        assert_eq!(pfail.status, ResultStatus::Failed);
        assert_eq!(pfail.shots, 0);
        assert_eq!(pfail.total_counts(), 0);
    }
}
