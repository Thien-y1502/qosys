//! Boot-time x86-64 monotonic clock foundation.
//!
//! The Limine TSC frequency is explicitly a best-effort estimate. This module
//! therefore exposes relative nanoseconds with that provenance; it does not
//! claim wall-clock accuracy or a calibrated hardware clock.

use core::arch::x86_64::__cpuid;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClockError {
    ZeroFrequency,
    InvariantTscUnavailable,
    CounterMovedBackwards,
    CounterDidNotAdvance,
    ConversionOverflow,
}

pub struct MonotonicClock {
    frequency_hz: u64,
    epoch_ticks: u64,
}

impl MonotonicClock {
    /// Construct from the bootloader-provided TSC rate after checking that the
    /// processor advertises an invariant TSC. The supplied rate remains an
    /// estimate with the accuracy limits of the bootloader/platform.
    pub unsafe fn from_bootloader_frequency(frequency_hz: u64) -> Result<Self, ClockError> {
        if frequency_hz == 0 {
            return Err(ClockError::ZeroFrequency);
        }
        if !invariant_tsc_supported() {
            return Err(ClockError::InvariantTscUnavailable);
        }
        Ok(Self {
            frequency_hz,
            epoch_ticks: read_tsc_ordered(),
        })
    }

    pub fn frequency_hz(&self) -> u64 {
        self.frequency_hz
    }

    /// Read boot-relative nanoseconds. Monotonicity relies on invariant-TSC
    /// support and a single CPU; cross-CPU synchronization is not established.
    pub fn now_ns(&self) -> Result<u64, ClockError> {
        let ticks = read_tsc_ordered()
            .checked_sub(self.epoch_ticks)
            .ok_or(ClockError::CounterMovedBackwards)?;
        ticks_to_nanoseconds(ticks, self.frequency_hz)
    }
}

pub unsafe fn invariant_tsc_supported() -> bool {
    let maximum_extended_leaf = __cpuid(0x8000_0000).eax;
    maximum_extended_leaf >= 0x8000_0007 && (__cpuid(0x8000_0007).edx & (1 << 8)) != 0
}

fn read_tsc_ordered() -> u64 {
    let low: u32;
    let high: u32;
    unsafe {
        core::arch::asm!(
            "lfence",
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nomem, nostack)
        );
    }
    ((high as u64) << 32) | low as u64
}

fn ticks_to_nanoseconds(ticks: u64, frequency_hz: u64) -> Result<u64, ClockError> {
    if frequency_hz == 0 {
        return Err(ClockError::ZeroFrequency);
    }
    let nanoseconds = (ticks as u128) * 1_000_000_000_u128 / frequency_hz as u128;
    u64::try_from(nanoseconds).map_err(|_| ClockError::ConversionOverflow)
}

/// Validate the rate conversion and relative-clock contract without asserting
/// a physical duration. This is a bounded boot smoke, not frequency calibration.
pub fn smoke(clock: &MonotonicClock) -> Result<(u64, u64), ClockError> {
    let first = clock.now_ns()?;
    for _ in 0..100_000 {
        core::hint::spin_loop();
    }
    let second = clock.now_ns()?;
    if second < first {
        return Err(ClockError::CounterMovedBackwards);
    }
    if second == first {
        return Err(ClockError::CounterDidNotAdvance);
    }
    Ok((first, second))
}
