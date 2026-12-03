//! Bounded device-to-driver binding and lifecycle supervision primitives.
//!
//! This is a kernel-side registry state machine, not a userspace driver
//! runtime. Callers must serialize mutations (the current boot fixture runs
//! with interrupts disabled on one CPU). A reported driver fault quarantines
//! the binding; it cannot contain an in-kernel panic or arbitrary memory
//! corruption.

const MAX_PROBE_FAILURES: u8 = 3;
pub(crate) static SELF_TEST_STAGE: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DriverState {
    Empty,
    Discovered,
    Probing,
    Online,
    Quarantined,
    Stopping,
    Stopped,
    Retired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DriverError {
    InvalidIdentity,
    Capacity,
    AlreadyBound,
    InvalidToken,
    InvalidTransition,
    NotOnline,
    CallbackFailed,
    GenerationExhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DriverCallbackError {
    UnsupportedDevice,
    ProtocolFailure,
    ResourceUnavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DriverToken(u64);

#[derive(Clone, Copy)]
struct DriverEntry {
    generation: u32,
    device_id: u64,
    driver_id: u64,
    state: DriverState,
    probe_failures: u8,
    runtime_faults: u32,
}

impl DriverEntry {
    const EMPTY: Self = Self {
        generation: 0,
        device_id: 0,
        driver_id: 0,
        state: DriverState::Empty,
        probe_failures: 0,
        runtime_faults: 0,
    };
}

/// Fixed-capacity registry. Device and driver identities are opaque nonzero
/// IDs assigned by the platform/device-enumeration layer.
pub(crate) struct DriverRegistry<const N: usize> {
    entries: [DriverEntry; N],
}

impl<const N: usize> DriverRegistry<N> {
    pub(crate) const fn new() -> Self {
        assert!(N > 0 && N <= u32::MAX as usize);
        Self {
            entries: [DriverEntry::EMPTY; N],
        }
    }

    pub(crate) fn bind(
        &mut self,
        device_id: u64,
        driver_id: u64,
    ) -> Result<DriverToken, DriverError> {
        if device_id == 0 || driver_id == 0 {
            return Err(DriverError::InvalidIdentity);
        }
        if self.entries.iter().any(|entry| {
            entry.device_id == device_id
                && !matches!(entry.state, DriverState::Empty | DriverState::Retired)
        }) {
            return Err(DriverError::AlreadyBound);
        }
        for (slot, entry) in self.entries.iter_mut().enumerate() {
            if entry.state != DriverState::Empty {
                continue;
            }
            let Some(generation) = entry.generation.checked_add(1) else {
                entry.state = DriverState::Retired;
                continue;
            };
            *entry = DriverEntry {
                generation,
                device_id,
                driver_id,
                state: DriverState::Discovered,
                probe_failures: 0,
                runtime_faults: 0,
            };
            return Ok(Self::token(slot, generation));
        }
        Err(DriverError::Capacity)
    }

    pub(crate) fn begin_probe(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Discovered {
            return Err(DriverError::InvalidTransition);
        }
        entry.state = DriverState::Probing;
        Ok(())
    }

    pub(crate) fn probe_succeeded(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Probing {
            return Err(DriverError::InvalidTransition);
        }
        entry.state = DriverState::Online;
        Ok(())
    }

    /// Invoke one synchronous probe callback after entering Probing. A
    /// returned callback error consumes one bounded retry and is never treated
    /// as a successful binding. Panics and memory faults are not caught here.
    pub(crate) fn probe_with(
        &mut self,
        token: DriverToken,
        callback: impl FnOnce(u64) -> Result<(), DriverCallbackError>,
    ) -> Result<(), DriverError> {
        let device_id = self.entry(token)?.device_id;
        self.begin_probe(token)?;
        match callback(device_id) {
            Ok(()) => self.probe_succeeded(token),
            Err(_) => {
                self.probe_failed(token)?;
                Err(DriverError::CallbackFailed)
            }
        }
    }

    /// Record a returned probe error. The binding is quarantined after three
    /// failures; before that it returns to Discovered for an explicit retry.
    pub(crate) fn probe_failed(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Probing {
            return Err(DriverError::InvalidTransition);
        }
        entry.probe_failures = entry.probe_failures.saturating_add(1);
        entry.state = if entry.probe_failures >= MAX_PROBE_FAILURES {
            DriverState::Quarantined
        } else {
            DriverState::Discovered
        };
        Ok(())
    }

    /// Quarantine an online binding after its execution boundary reports a
    /// fault. This only handles returned fault reports; it does not catch a
    /// kernel panic or isolate a driver's address space.
    pub(crate) fn report_runtime_fault(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Online {
            return Err(DriverError::NotOnline);
        }
        entry.runtime_faults = entry.runtime_faults.saturating_add(1);
        entry.state = DriverState::Quarantined;
        Ok(())
    }

    pub(crate) fn admit_operation(&self, token: DriverToken) -> Result<(), DriverError> {
        if self.entry(token)?.state != DriverState::Online {
            return Err(DriverError::NotOnline);
        }
        Ok(())
    }

    pub(crate) fn begin_stop(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if !matches!(
            entry.state,
            DriverState::Discovered | DriverState::Online | DriverState::Quarantined
        ) {
            return Err(DriverError::InvalidTransition);
        }
        entry.state = DriverState::Stopping;
        Ok(())
    }

    pub(crate) fn stop_succeeded(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Stopping {
            return Err(DriverError::InvalidTransition);
        }
        entry.state = DriverState::Stopped;
        Ok(())
    }

    fn stop_failed(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Stopping {
            return Err(DriverError::InvalidTransition);
        }
        entry.runtime_faults = entry.runtime_faults.saturating_add(1);
        entry.state = DriverState::Quarantined;
        Ok(())
    }

    /// Invoke one synchronous stop callback after entering Stopping. A
    /// returned error quarantines the binding. This does not isolate the
    /// callback from kernel panics, memory corruption, hangs, or device faults.
    pub(crate) fn stop_with(
        &mut self,
        token: DriverToken,
        callback: impl FnOnce(u64) -> Result<(), DriverCallbackError>,
    ) -> Result<(), DriverError> {
        let device_id = self.entry(token)?.device_id;
        self.begin_stop(token)?;
        match callback(device_id) {
            Ok(()) => self.stop_succeeded(token),
            Err(_) => {
                self.stop_failed(token)?;
                Err(DriverError::CallbackFailed)
            }
        }
    }

    /// Revoke a stopped binding. Reuse changes the generation so old tokens
    /// cannot name a subsequently registered device.
    pub(crate) fn unbind(&mut self, token: DriverToken) -> Result<(), DriverError> {
        let entry = self.entry_mut(token)?;
        if entry.state != DriverState::Stopped {
            return Err(DriverError::InvalidTransition);
        }
        if entry.generation == u32::MAX {
            entry.state = DriverState::Retired;
            entry.device_id = 0;
            entry.driver_id = 0;
            return Err(DriverError::GenerationExhausted);
        }
        let generation = entry.generation;
        *entry = DriverEntry {
            generation,
            ..DriverEntry::EMPTY
        };
        Ok(())
    }

    pub(crate) fn state(&self, token: DriverToken) -> Result<DriverState, DriverError> {
        Ok(self.entry(token)?.state)
    }

    pub(crate) fn fault_counts(&self, token: DriverToken) -> Result<(u8, u32), DriverError> {
        let entry = self.entry(token)?;
        Ok((entry.probe_failures, entry.runtime_faults))
    }

    pub(crate) fn identities(&self, token: DriverToken) -> Result<(u64, u64), DriverError> {
        let entry = self.entry(token)?;
        Ok((entry.device_id, entry.driver_id))
    }

    fn token(slot: usize, generation: u32) -> DriverToken {
        DriverToken(((generation as u64) << 32) | slot as u64)
    }

    fn locate(&self, token: DriverToken) -> Result<usize, DriverError> {
        let slot = token.0 as u32 as usize;
        let generation = (token.0 >> 32) as u32;
        let entry = self.entries.get(slot).ok_or(DriverError::InvalidToken)?;
        if generation == 0
            || entry.generation != generation
            || matches!(entry.state, DriverState::Empty | DriverState::Retired)
        {
            return Err(DriverError::InvalidToken);
        }
        Ok(slot)
    }

    fn entry(&self, token: DriverToken) -> Result<&DriverEntry, DriverError> {
        let slot = self.locate(token)?;
        Ok(&self.entries[slot])
    }

    fn entry_mut(&mut self, token: DriverToken) -> Result<&mut DriverEntry, DriverError> {
        let slot = self.locate(token)?;
        Ok(&mut self.entries[slot])
    }
}

/// Deterministic state-machine checks with synthetic callbacks only; no device
/// I/O or hardware driver executes.
pub(crate) fn self_test() -> bool {
    use core::sync::atomic::Ordering;
    SELF_TEST_STAGE.store(1, Ordering::Relaxed);
    let mut registry = DriverRegistry::<2>::new();
    if registry.bind(0, 1) != Err(DriverError::InvalidIdentity) {
        return false;
    }
    let Ok(token) = registry.bind(0x1001, 0x2001) else {
        return false;
    };
    let mut successful_probe_calls = 0;
    SELF_TEST_STAGE.store(2, Ordering::Relaxed);
    if registry.identities(token) != Ok((0x1001, 0x2001))
        || registry.bind(0x1001, 0x2002) != Err(DriverError::AlreadyBound)
        || registry.admit_operation(token) != Err(DriverError::NotOnline)
        || registry
            .probe_with(token, |device_id| {
                successful_probe_calls += 1;
                if device_id == 0x1001 {
                    Ok(())
                } else {
                    Err(DriverCallbackError::UnsupportedDevice)
                }
            })
            .is_err()
        || successful_probe_calls != 1
        || registry.admit_operation(token).is_err()
        || registry.report_runtime_fault(token).is_err()
        || registry.admit_operation(token) != Err(DriverError::NotOnline)
        || registry.state(token) != Ok(DriverState::Quarantined)
        || registry.fault_counts(token) != Ok((0, 1))
        || registry.stop_with(token, |device_id| {
            if device_id == 0x1001 {
                Err(DriverCallbackError::ProtocolFailure)
            } else {
                Ok(())
            }
        }) != Err(DriverError::CallbackFailed)
        || registry.state(token) != Ok(DriverState::Quarantined)
        || registry.fault_counts(token) != Ok((0, 2))
        || registry.admit_operation(token) != Err(DriverError::NotOnline)
        || registry
            .stop_with(token, |device_id| {
                if device_id == 0x1001 {
                    Ok(())
                } else {
                    Err(DriverCallbackError::UnsupportedDevice)
                }
            })
            .is_err()
        || registry.state(token) != Ok(DriverState::Stopped)
        || registry.unbind(token).is_err()
        || registry.state(token) != Err(DriverError::InvalidToken)
    {
        return false;
    }

    let Ok(replacement) = registry.bind(0x1001, 0x2002) else {
        return false;
    };
    SELF_TEST_STAGE.store(3, Ordering::Relaxed);
    if replacement == token
        || replacement.0 >> 32 != 2
        || registry.state(token) != Err(DriverError::InvalidToken)
    {
        return false;
    }
    let mut failed_probe_calls = 0;
    for attempt in 0..MAX_PROBE_FAILURES {
        if registry.probe_with(replacement, |device_id| {
            failed_probe_calls += 1;
            if device_id == 0x1001 {
                Err(DriverCallbackError::ResourceUnavailable)
            } else {
                Ok(())
            }
        }) != Err(DriverError::CallbackFailed)
        {
            return false;
        }
        let expected = if attempt + 1 == MAX_PROBE_FAILURES {
            DriverState::Quarantined
        } else {
            DriverState::Discovered
        };
        if registry.state(replacement) != Ok(expected)
            || registry.admit_operation(replacement) != Err(DriverError::NotOnline)
        {
            return false;
        }
    }
    if failed_probe_calls != MAX_PROBE_FAILURES
        || registry.fault_counts(replacement) != Ok((MAX_PROBE_FAILURES, 0))
        || registry.admit_operation(replacement) != Err(DriverError::NotOnline)
    {
        return false;
    }

    let mut exhausted = DriverRegistry::<2>::new();
    SELF_TEST_STAGE.store(4, Ordering::Relaxed);
    exhausted.entries[0].generation = u32::MAX;
    let Ok(after_retirement) = exhausted.bind(0x3001, 0x4001) else {
        return false;
    };
    if exhausted.entries[0].state != DriverState::Retired
        || after_retirement.0 as u32 != 1
        || exhausted.bind(0x3002, 0x4002) != Err(DriverError::Capacity)
    {
        return false;
    }

    // Exercise unbind at the terminal generation without exposing a setter in
    // the production API.
    let mut terminal = DriverRegistry::<1>::new();
    SELF_TEST_STAGE.store(5, Ordering::Relaxed);
    if terminal.bind(0x5001, 0x6001).is_err() {
        return false;
    }
    let generation_max = DriverToken((u32::MAX as u64) << 32);
    terminal.entries[0] = DriverEntry {
        generation: u32::MAX,
        device_id: 0x5001,
        driver_id: 0x6001,
        state: DriverState::Stopped,
        probe_failures: 0,
        runtime_faults: 0,
    };
    let passed = terminal.unbind(generation_max) == Err(DriverError::GenerationExhausted)
        && terminal.entries[0].state == DriverState::Retired;
    if passed {
        SELF_TEST_STAGE.store(0, Ordering::Relaxed);
    }
    passed
}
