//! Minimal x86-64 interrupt-safe spin lock for kernel-owned shared state.
//!
//! This serializes cooperating CPU contexts, but does not make every caller
//! participate automatically. NMI, machine-check, and recursive acquisition
//! are unsupported. Lock ordering and cross-object transactions remain the
//! caller's responsibility.

use core::cell::UnsafeCell;
use core::hint::spin_loop;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, Ordering};

pub struct IrqSpinLock<T> {
    locked: AtomicBool,
    value: UnsafeCell<T>,
}

unsafe impl<T: Send> Sync for IrqSpinLock<T> {}
unsafe impl<T: Send> Send for IrqSpinLock<T> {}

impl<T> IrqSpinLock<T> {
    pub const fn new(value: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    pub fn lock(&self) -> IrqSpinLockGuard<'_, T> {
        let interrupts_were_enabled = disable_local_interrupts();
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while self.locked.load(Ordering::Relaxed) {
                spin_loop();
            }
        }
        IrqSpinLockGuard {
            lock: self,
            interrupts_were_enabled,
            _not_send: PhantomData,
        }
    }
}

pub struct IrqSpinLockGuard<'a, T> {
    lock: &'a IrqSpinLock<T>,
    interrupts_were_enabled: bool,
    _not_send: PhantomData<*mut ()>,
}

impl<T> Deref for IrqSpinLockGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        // SAFETY: the guard is created only after acquiring the lock and keeps
        // it held until Drop.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> DerefMut for IrqSpinLockGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: the guard is the unique holder of the acquired lock.
        unsafe { &mut *self.lock.value.get() }
    }
}

impl<T> Drop for IrqSpinLockGuard<'_, T> {
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
        restore_local_interrupts(self.interrupts_were_enabled);
    }
}

#[inline]
fn disable_local_interrupts() -> bool {
    let flags = unsafe { asm_read_rflags() };
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
    }
    flags & (1 << 9) != 0
}

#[inline]
fn restore_local_interrupts(were_enabled: bool) {
    if were_enabled {
        unsafe { core::arch::asm!("sti", options(nomem, nostack)) };
    }
}

#[inline]
unsafe fn asm_read_rflags() -> u64 {
    let flags: u64;
    core::arch::asm!("pushfq", "pop {}", out(reg) flags);
    flags
}

fn interrupts_enabled() -> bool {
    unsafe { asm_read_rflags() & (1 << 9) != 0 }
}

/// Exercises lock acquisition, mutation, release, and restoration of the
/// caller's interrupt-enable state. This is a uniprocessor functional check,
/// not evidence of simultaneous multi-CPU contention behavior.
pub fn self_test() -> bool {
    let lock = IrqSpinLock::new(0_u32);
    let initial_if = interrupts_enabled();
    {
        let mut value = lock.lock();
        if interrupts_enabled() {
            return false;
        }
        *value = 7;
    }
    if interrupts_enabled() != initial_if {
        return false;
    }
    let value = lock.lock();
    *value == 7 && interrupts_enabled() == false
}
