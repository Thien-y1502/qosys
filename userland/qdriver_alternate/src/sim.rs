//! Independently implemented no_std quantum statevector simulator for qdriver.alternate.
//! Uses stride-stepped 2x2 unitary evolution, xorshift64* PRNG, and linear CDF scan.

use qosys_exec_parser::{Gate, Operation};

pub const ALT_MAX_QUBITS: u8 = 12;
pub const ALT_MAX_STATES: usize = 1 << ALT_MAX_QUBITS;
const INV_SQRT2: f64 = core::f64::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AltComplex {
    pub re: f64,
    pub im: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimError {
    BadQubits,
    BadShots,
    BadProgram,
    BadTarget,
    BufferSmall,
    ZeroProbability,
}

pub fn run_alternate_sim(
    qubits: u8,
    program: &[Operation],
    shots: u32,
    seed: u64,
    amplitudes: &mut [AltComplex],
    probs: &mut [f64],
    counts: &mut [u32],
) -> Result<(), SimError> {
    if !(1..=ALT_MAX_QUBITS).contains(&qubits) {
        return Err(SimError::BadQubits);
    }
    if !(1..=1_000_000).contains(&shots) {
        return Err(SimError::BadShots);
    }
    if program.is_empty()
        || program.last().is_none_or(|op| op.gate != Gate::MeasureAll)
        || program[..program.len() - 1]
            .iter()
            .any(|op| op.gate == Gate::MeasureAll)
    {
        return Err(SimError::BadProgram);
    }

    let dim = 1usize << qubits;
    if amplitudes.len() < dim || probs.len() < dim || counts.len() < dim {
        return Err(SimError::BufferSmall);
    }

    for amp in &mut amplitudes[..dim] {
        *amp = AltComplex::default();
    }
    for c in &mut counts[..dim] {
        *c = 0;
    }
    amplitudes[0].re = 1.0;

    for op in &program[..program.len() - 1] {
        match op.gate {
            Gate::H => {
                if op.target_count != 1 || op.targets[0] >= qubits {
                    return Err(SimError::BadTarget);
                }
                let stride = 1usize << op.targets[0];
                let mut block = 0usize;
                while block < dim {
                    for offset in 0..stride {
                        let i0 = block + offset;
                        let i1 = i0 + stride;
                        let a = amplitudes[i0];
                        let b = amplitudes[i1];
                        amplitudes[i0] = AltComplex {
                            re: (a.re + b.re) * INV_SQRT2,
                            im: (a.im + b.im) * INV_SQRT2,
                        };
                        amplitudes[i1] = AltComplex {
                            re: (a.re - b.re) * INV_SQRT2,
                            im: (a.im - b.im) * INV_SQRT2,
                        };
                    }
                    block += stride * 2;
                }
            }
            Gate::X => {
                if op.target_count != 1 || op.targets[0] >= qubits {
                    return Err(SimError::BadTarget);
                }
                let stride = 1usize << op.targets[0];
                let mut block = 0usize;
                while block < dim {
                    for offset in 0..stride {
                        amplitudes.swap(block + offset, block + offset + stride);
                    }
                    block += stride * 2;
                }
            }
            Gate::Cx => {
                if op.target_count != 2 {
                    return Err(SimError::BadTarget);
                }
                let ctrl = op.targets[0];
                let targ = op.targets[1];
                if ctrl >= qubits || targ >= qubits || ctrl == targ {
                    return Err(SimError::BadTarget);
                }
                let c_mask = 1usize << ctrl;
                let t_mask = 1usize << targ;
                for idx in 0..dim {
                    if (idx & c_mask) != 0 && (idx & t_mask) == 0 {
                        amplitudes.swap(idx, idx | t_mask);
                    }
                }
            }
            Gate::MeasureAll => return Err(SimError::BadProgram),
        }
    }

    let mut total_prob = 0.0f64;
    for (i, amp) in amplitudes[..dim].iter().enumerate() {
        let p = amp.re * amp.re + amp.im * amp.im;
        probs[i] = p;
        total_prob += p;
    }
    if !total_prob.is_finite() || total_prob <= 0.0 {
        return Err(SimError::ZeroProbability);
    }

    let mut prng = (seed ^ 0x9e37_79b9_7f4a_7c15) | 1;
    // Warm up xorshift64*
    for _ in 0..4 {
        prng = xorshift64star(prng);
    }

    for _ in 0..shots {
        prng = xorshift64star(prng);
        let u = ((prng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * total_prob;
        let mut acc = 0.0f64;
        let mut chosen = dim - 1;
        for (i, &p) in probs[..dim].iter().enumerate() {
            acc += p;
            if u < acc && p > 0.0 {
                chosen = i;
                break;
            }
        }
        counts[chosen] = counts[chosen].saturating_add(1);
    }
    Ok(())
}

#[inline]
fn xorshift64star(mut x: u64) -> u64 {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}
