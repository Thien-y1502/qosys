#![no_std]

use qosys_exec_parser::{Gate, Operation};

pub const MAX_QUBITS: u8 = 12;
pub const MAX_BASIS_STATES: usize = 1 << MAX_QUBITS;
const CDF_SCALE: u64 = 1 << 48;
const INV_SQRT_2: f64 = core::f64::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QubitRange,
    ShotRange,
    EmptyProgram,
    MissingFinalMeasurement,
    NonfinalMeasurement,
    InvalidTarget,
    BufferTooSmall,
    ZeroNorm,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionSummary {
    pub shots: u32,
    pub nonzero_outcomes: u16,
}

/// Execute the supported ideal circuit subset and finite-shot measurement.
/// State, CDF, and counts buffers are caller-owned so freestanding services can
/// keep bounded storage in their image BSS rather than overflowing a user stack.
pub fn execute_ideal(
    qubits: u8,
    program: &[Operation],
    shots: u32,
    seed: u64,
    state: &mut [Complex64],
    cumulative: &mut [u64],
    counts: &mut [u32],
) -> Result<ExecutionSummary, Error> {
    if !(1..=MAX_QUBITS).contains(&qubits) {
        return Err(Error::QubitRange);
    }
    if !(1..=1_000_000).contains(&shots) {
        return Err(Error::ShotRange);
    }
    if program.is_empty() {
        return Err(Error::EmptyProgram);
    }
    let basis_count = 1usize << qubits;
    if state.len() < basis_count || cumulative.len() < basis_count || counts.len() < basis_count {
        return Err(Error::BufferTooSmall);
    }
    if program
        .last()
        .is_none_or(|operation| operation.gate != Gate::MeasureAll)
    {
        return Err(Error::MissingFinalMeasurement);
    }
    if program[..program.len() - 1]
        .iter()
        .any(|operation| operation.gate == Gate::MeasureAll)
    {
        return Err(Error::NonfinalMeasurement);
    }

    for amp in &mut state[..basis_count] {
        *amp = Complex64::default();
    }
    for count in &mut counts[..basis_count] {
        *count = 0;
    }
    state[0].re = 1.0;

    for operation in &program[..program.len() - 1] {
        match operation.gate {
            Gate::H if operation.target_count == 1 => {
                let target = operation.targets[0];
                if target >= qubits {
                    return Err(Error::InvalidTarget);
                }
                let mask = 1usize << target;
                for low in 0..basis_count {
                    if low & mask == 0 {
                        let high = low | mask;
                        let a = state[low];
                        let b = state[high];
                        state[low] = scale(add(a, b), INV_SQRT_2);
                        state[high] = scale(sub(a, b), INV_SQRT_2);
                    }
                }
            }
            Gate::X if operation.target_count == 1 => {
                let mask = 1usize << operation.targets[0];
                if operation.targets[0] >= qubits {
                    return Err(Error::InvalidTarget);
                }
                for low in 0..basis_count {
                    if low & mask == 0 {
                        state.swap(low, low | mask);
                    }
                }
            }
            Gate::Cx if operation.target_count == 2 => {
                let control = operation.targets[0];
                let target = operation.targets[1];
                if control >= qubits || target >= qubits || control == target {
                    return Err(Error::InvalidTarget);
                }
                let control_mask = 1usize << control;
                let target_mask = 1usize << target;
                for low in 0..basis_count {
                    if low & control_mask != 0 && low & target_mask == 0 {
                        state.swap(low, low | target_mask);
                    }
                }
            }
            Gate::MeasureAll if operation.target_count == 0 => {}
            _ => return Err(Error::InvalidTarget),
        }
    }

    let mut norm = 0.0;
    for amp in &state[..basis_count] {
        norm += amp.re * amp.re + amp.im * amp.im;
    }
    if !norm.is_finite() || norm <= 0.0 {
        return Err(Error::ZeroNorm);
    }

    let mut running = 0u64;
    let mut last_nonzero = None;
    for (index, amp) in state[..basis_count].iter().enumerate() {
        let probability = (amp.re * amp.re + amp.im * amp.im) / norm;
        let weight = (probability * CDF_SCALE as f64) as u64;
        running = running.saturating_add(weight).min(CDF_SCALE);
        cumulative[index] = running;
        if weight != 0 {
            last_nonzero = Some(index);
        }
    }
    let last_nonzero = last_nonzero.ok_or(Error::ZeroNorm)?;
    cumulative[last_nonzero] = CDF_SCALE;
    for index in last_nonzero + 1..basis_count {
        cumulative[index] = CDF_SCALE;
    }

    for shot in 0..shots {
        let target =
            ((splitmix64(seed.wrapping_add(shot as u64)) as u128 * CDF_SCALE as u128) >> 64) as u64;
        let mut low = 0usize;
        let mut high = basis_count;
        while low < high {
            let middle = low + (high - low) / 2;
            if cumulative[middle] > target {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        if low >= basis_count {
            return Err(Error::ZeroNorm);
        }
        counts[low] = counts[low].checked_add(1).ok_or(Error::ShotRange)?;
    }

    let nonzero_outcomes = counts[..basis_count]
        .iter()
        .filter(|count| **count != 0)
        .count() as u16;
    Ok(ExecutionSummary {
        shots,
        nonzero_outcomes,
    })
}

fn add(a: Complex64, b: Complex64) -> Complex64 {
    Complex64 {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}

fn sub(a: Complex64, b: Complex64) -> Complex64 {
    Complex64 {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}

fn scale(value: Complex64, factor: f64) -> Complex64 {
    Complex64 {
        re: value.re * factor,
        im: value.im * factor,
    }
}

fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bell_state_is_reproducible_and_conserves_shots() {
        let program = [
            Operation {
                gate: Gate::H,
                targets: [0, 0],
                target_count: 1,
            },
            Operation {
                gate: Gate::Cx,
                targets: [0, 1],
                target_count: 2,
            },
            Operation {
                gate: Gate::MeasureAll,
                targets: [0, 0],
                target_count: 0,
            },
        ];
        let mut state = [Complex64::default(); MAX_BASIS_STATES];
        let mut cdf = [0; MAX_BASIS_STATES];
        let mut counts = [0; MAX_BASIS_STATES];
        let first = execute_ideal(2, &program, 4096, 7, &mut state, &mut cdf, &mut counts).unwrap();
        let saved = [counts[0], counts[3]];
        assert_eq!(first.shots, 4096);
        assert_eq!(counts[1], 0);
        assert_eq!(counts[2], 0);
        assert_eq!(counts[0] + counts[3], 4096);
        assert!((1920..=2176).contains(&counts[0]));
        execute_ideal(2, &program, 4096, 7, &mut state, &mut cdf, &mut counts).unwrap();
        assert_eq!(saved, [counts[0], counts[3]]);
    }
}
