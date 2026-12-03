//! Strict bounded parser for `qosys.exec.result.v0` JSON returned by `qexecd`.

use crate::eq_bytes;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultStatus {
    Completed,
    Rejected,
    Failed,
    TimedOut,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecResultSummary {
    pub status: ResultStatus,
    pub physical_qpu_executed: bool,
    pub shots: u32,
    pub count_00: u32,
    pub count_01: u32,
    pub count_10: u32,
    pub count_11: u32,
    pub other_counts_sum: u32,
}

impl ExecResultSummary {
    pub fn total_counts(&self) -> u32 {
        self.count_00 + self.count_01 + self.count_10 + self.count_11 + self.other_counts_sum
    }

    pub fn is_valid_bell_completed(&self, expected_shots: u32) -> bool {
        self.status == ResultStatus::Completed
            && !self.physical_qpu_executed
            && self.shots == expected_shots
            && self.count_01 == 0
            && self.count_10 == 0
            && self.other_counts_sum == 0
            && self.count_00 + self.count_11 == expected_shots
    }
}

pub fn parse_exec_result_v0(bytes: &[u8]) -> Option<ExecResultSummary> {
    if !contains(bytes, br#""result_version":"qosys.exec.result.v0""#) {
        return None;
    }
    let physical_qpu_executed = if contains(bytes, br#""physical_qpu_executed":false"#) {
        false
    } else if contains(bytes, br#""physical_qpu_executed":true"#) {
        true
    } else {
        return None;
    };
    let status = if contains(bytes, br#""status":"COMPLETED""#) {
        ResultStatus::Completed
    } else if contains(bytes, br#""status":"REJECTED""#) {
        ResultStatus::Rejected
    } else if contains(bytes, br#""status":"FAILED""#) {
        ResultStatus::Failed
    } else if contains(bytes, br#""status":"TIMED_OUT""#) {
        ResultStatus::TimedOut
    } else if contains(bytes, br#""status":"CANCELLED""#) {
        ResultStatus::Cancelled
    } else {
        return None;
    };
    let shots = extract_u32_field(bytes, br#""shots":"#)?;
    let counts_start = find(bytes, br#""counts":{"#)? + br#""counts":{"#.len();
    let counts_tail = &bytes[counts_start..];
    let counts_end = find(counts_tail, b"}")?;
    let counts_body = &counts_tail[..counts_end];

    let mut summary = ExecResultSummary {
        status,
        physical_qpu_executed,
        shots,
        count_00: 0,
        count_01: 0,
        count_10: 0,
        count_11: 0,
        other_counts_sum: 0,
    };

    if !counts_body.is_empty() {
        for entry in counts_body.split(|&b| b == b',') {
            let colon = entry.iter().position(|&b| b == b':')?;
            let key = &entry[..colon];
            let val = parse_u32(&entry[colon + 1..])?;
            if eq_bytes(key, br#""00""#) {
                summary.count_00 = val;
            } else if eq_bytes(key, br#""01""#) {
                summary.count_01 = val;
            } else if eq_bytes(key, br#""10""#) {
                summary.count_10 = val;
            } else if eq_bytes(key, br#""11""#) {
                summary.count_11 = val;
            } else {
                summary.other_counts_sum = summary.other_counts_sum.saturating_add(val);
            }
        }
    }
    Some(summary)
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| eq_bytes(w, needle))
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    find(haystack, needle).is_some()
}

fn extract_u32_field(haystack: &[u8], prefix: &[u8]) -> Option<u32> {
    let start = find(haystack, prefix)? + prefix.len();
    let rest = &haystack[start..];
    let end = rest
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    parse_u32(&rest[..end])
}

fn parse_u32(digits: &[u8]) -> Option<u32> {
    if digits.is_empty() {
        return None;
    }
    let mut val = 0u32;
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(val)
}
