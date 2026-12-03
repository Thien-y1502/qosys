//! Small, single-core cooperative and timer-preemptive kernel-task scheduler bring-up.
//!
//! Smoke coverage proves callee-saved context switching, deterministic
//! cooperative resumption, and APIC timer preemption between two kernel tasks.
//! It does not implement user-process scheduling, a production wait ABI, SMP,
//! or address-space switching. The scheduler smoke uses a bounded set of
//! generation-checked wait objects and an APIC timer wait object; the
//! cooperative test runs with IF=0.

use core::arch::{asm, global_asm};
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::page_table::PageTableError;
use crate::process::{ProcessError, ProcessKernel, ProcessState, ProcessTermination};

const TASK_COUNT: usize = 2;
/// Number of fixed processes used by the legacy two-process APIC fixtures.
const PROCESS_COUNT: usize = 2;
/// Process registry includes the two legacy fixture processes plus five
/// independently rooted boot-graph services (`app.primary`, `app.secondary`,
/// `qexecd`, `qdriver.ideal`, `qdriver.alternate`).
const PROCESS_REGISTRY_CAPACITY: usize = PROCESS_COUNT + DYNAMIC_CPL3_APP_COUNT;
const TASKS_PER_PROCESS: usize = 2;
const PREEMPTIBLE_TASK_COUNT: usize = PROCESS_COUNT * TASKS_PER_PROCESS;
/// Manifest-selected CPL3 services follow the four legacy scheduler fixtures.
const DYNAMIC_CPL3_TASK_SLOT: usize = PREEMPTIBLE_TASK_COUNT;
const DYNAMIC_CPL3_APP_COUNT: usize = 5;
const DYNAMIC_CPL3_SECONDARY_TASK_SLOT: usize = DYNAMIC_CPL3_TASK_SLOT + 1;
const DYNAMIC_CPL3_QEXECD_TASK_SLOT: usize = DYNAMIC_CPL3_TASK_SLOT + 2;
const DYNAMIC_CPL3_QDRIVER_IDEAL_TASK_SLOT: usize = DYNAMIC_CPL3_TASK_SLOT + 3;
const DYNAMIC_CPL3_QDRIVER_ALTERNATE_TASK_SLOT: usize = DYNAMIC_CPL3_TASK_SLOT + 4;
const LIVE_SCHEDULED_TASK_COUNT: usize = PREEMPTIBLE_TASK_COUNT + DYNAMIC_CPL3_APP_COUNT;
const PROCESS_TASK_CAPACITY: usize = crate::vm_layout::TASK_STACK_CAPACITY;
const PREEMPTIBLE_CONTEXT_CAPACITY: usize = PROCESS_TASK_CAPACITY;
const TASK_STEPS: usize = 3;
const STACK_BYTES: usize = 8192;
const PREEMPTION_STACK_BYTES: usize = crate::vm_layout::TASK_STACK_SIZE as usize;
const PREEMPTION_STACK_PAGE_COUNT: usize = crate::task_stack::STACK_PAGE_COUNT;
const PREEMPTIBLE_STACK_OBJECT_BASE: u64 = 0x5155_414e_5455_4d40;
const G7_ENDPOINT_TO_DYNAMIC_OBJECT_ID: u64 = 0x5151_5043_0000_0001;
const G7_ENDPOINT_TO_FIXTURE_OBJECT_ID: u64 = 0x5151_5043_0000_0002;
const G7_ENDPOINT_TO_PRIMARY_OBJECT_ID: u64 = 0x5151_5043_0000_0003;
const G7_ENDPOINT_TO_SECONDARY_OBJECT_ID: u64 = 0x5151_5043_0000_0004;
const G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID: u64 = 0x5151_5043_0000_0005;
const G7_ENDPOINT_QEXECD_PRIMARY_RESULT_OBJECT_ID: u64 = 0x5151_5043_0000_0006;
pub(crate) const G7_FIXTURE_SEND_HANDLE: u64 = 0x0000_0001_0000_0009;
const G7_DYNAMIC_SEND_HANDLE: u64 = 0x0000_0001_0000_0002;
pub(crate) const G7_FIXTURE_RECEIVE_HANDLE: u64 = 0x0000_0001_0000_000a;
const G7_DYNAMIC_RECEIVE_HANDLE: u64 = 0x0000_0001_0000_0001;
const G7_PRIMARY_RECEIVE_SECONDARY_HANDLE: u64 = 0x0000_0001_0000_0003;
const G7_PRIMARY_SEND_SECONDARY_HANDLE: u64 = 0x0000_0001_0000_0004;
const G7_SECONDARY_SEND_PRIMARY_HANDLE: u64 = 0x0000_0001_0000_0001;
const G7_SECONDARY_RECEIVE_PRIMARY_HANDLE: u64 = 0x0000_0001_0000_0002;
const G7_PRIMARY_QEXECD_SEND_HANDLE: u64 = 0x0000_0001_0000_0005;
const G7_PRIMARY_QEXECD_RESULT_HANDLE: u64 = 0x0000_0001_0000_0006;
const G7_QEXECD_PRIMARY_RECEIVE_HANDLE: u64 = 0x0000_0001_0000_0001;
const G7_QEXECD_PRIMARY_SEND_HANDLE: u64 = 0x0000_0001_0000_0002;
const G7_ENDPOINT_BOOT_POLICY_OBJECT_ID: u64 = 0x5151_5147_0000_0109;
const PREEMPTION_TICK_TARGET: u64 = 12;
const COORDINATOR_FPU_MARKER: u32 = 0xc00d_c0de;
const MAX_WAIT_OBJECTS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct WaitObjectId {
    slot: usize,
    generation: u32,
}

// Slot zero is reserved for the bounded APIC timer smoke object. Other wait
// objects are allocated from the remaining fixed slots and generation-checked.
const TIMER_WAIT_OBJECT: WaitObjectId = WaitObjectId {
    slot: 0,
    generation: 1,
};
const TIMEOUT_WAIT_OBJECT: WaitObjectId = WaitObjectId {
    slot: 1,
    generation: 1,
};
const IDLE_PROBE_WAIT_OBJECT: WaitObjectId = WaitObjectId {
    slot: 2,
    generation: 1,
};

/// Wrap-safe deadline ordering. Durations must stay below half the u64 range.
fn deadline_reached(now: u64, deadline: u64) -> bool {
    now.wrapping_sub(deadline) < (1_u64 << 63)
}

#[repr(C, align(16))]
struct FpuState([u8; 512]);

/// Per-slot context state consumed by the live, single-core preemptive path.
/// Storage follows the bounded VM task-slot capacity; the current boot fixture
/// initializes and dispatches only its first four slots.
struct PreemptibleTaskContext {
    kernel_rsp: u64,
    resume_mode: u64,
    fpu_state: FpuState,
    interrupt_frame: [u64; 20],
}

impl PreemptibleTaskContext {
    const fn empty() -> Self {
        Self {
            kernel_rsp: 0,
            resume_mode: 0,
            fpu_state: FpuState([0; 512]),
            interrupt_frame: [0; 20],
        }
    }
}

pub(crate) const fn preemptible_context_capacity() -> usize {
    PREEMPTIBLE_CONTEXT_CAPACITY
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TaskState {
    New,
    Reserved,
    Ready,
    Running,
    Blocked,
    BlockedIpcRecv,
    Finished,
    Retired,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum IpcWakeReason {
    MessageReady,
    TimedOut,
    Closed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum QueueError {
    InvalidTask,
    InvalidTransition,
    AlreadyRunning,
    NoRunningTask,
    QueueFull,
    CorruptQueue,
    InvalidWaitObject,
    StaleWaitObject,
    WaitObjectFull,
    WaitObjectBusy,
    CorruptWaitTable,
    InvalidDeadline,
    ProcessTaskRunning,
    TaskCreationInProgress,
    StaleTaskToken,
    TaskCapacityExhausted,
}

/// Generation-checked reservation for one bounded scheduler task slot.
/// A reservation is not runnable until context/resource initialization commits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TaskReservation {
    slot: usize,
    generation: u32,
    process: u64,
}

impl TaskReservation {
    pub(crate) const fn slot(self) -> usize {
        self.slot
    }

    pub(crate) const fn process(self) -> u64 {
        self.process
    }

    pub(crate) const fn generation(self) -> u32 {
        self.generation
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaitReason {
    Signaled,
    Cancelled,
    TimedOut,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct WaitCompletion {
    pub(crate) object: WaitObjectId,
    pub(crate) reason: WaitReason,
}

/// Fixed-capacity FIFO ready queue with an IPC-wake boosted prefix. Callers
/// must serialize mutations; the live kernel instance is only touched with
/// local interrupts disabled on one CPU.
pub(crate) struct RunQueue<const N: usize> {
    states: [TaskState; N],
    owners: [Option<u64>; N],
    generations: [u32; N],
    entries: [usize; N],
    head: usize,
    tail: usize,
    len: usize,
    ipc_boost_count: usize,
    running: Option<usize>,
    ipc_wait_objects: [Option<u64>; N],
    ipc_wait_deadlines_ns: [Option<u64>; N],
    ipc_wait_seq: [u64; N],
    ipc_next_seq: u64,
    ipc_wake_reasons: [Option<IpcWakeReason>; N],
}

/// One bounded FIFO wait queue owned by a generation-checked wait object.
#[derive(Clone, Copy)]
struct WaitObject<const N: usize> {
    generation: u32,
    active: bool,
    retired: bool,
    waiters: [usize; N],
    deadlines: [Option<u64>; N],
    head: usize,
    tail: usize,
    len: usize,
}

impl<const N: usize> WaitObject<N> {
    const fn new() -> Self {
        Self {
            generation: 0,
            active: false,
            retired: false,
            waiters: [0; N],
            deadlines: [None; N],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    fn validate(&self) -> bool {
        self.head < N && self.tail < N && self.len <= N && (self.head + self.len) % N == self.tail
    }

    fn push(&mut self, task: usize, deadline: Option<u64>) -> Result<(), QueueError> {
        if !self.validate() {
            return Err(QueueError::CorruptWaitTable);
        }
        if self.len == N {
            return Err(QueueError::WaitObjectFull);
        }
        self.waiters[self.tail] = task;
        self.deadlines[self.tail] = deadline;
        self.tail = (self.tail + 1) % N;
        self.len += 1;
        Ok(())
    }

    fn front(&self) -> Option<(usize, Option<u64>)> {
        (self.len > 0).then_some((self.waiters[self.head], self.deadlines[self.head]))
    }

    fn pop(&mut self) -> Option<(usize, Option<u64>)> {
        let waiter = self.front()?;
        self.deadlines[self.head] = None;
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(waiter)
    }
}

/// Fixed-capacity wait-object registry. Each task may wait on one object; each
/// object maintains FIFO ordering. Queue and object mutations are serialized
/// together by the live single-core IF=0 scheduler invariant.
pub(crate) struct WaitTable<const N: usize, const O: usize> {
    objects: [WaitObject<N>; O],
    task_objects: [Option<WaitObjectId>; N],
    completions: [Option<WaitCompletion>; N],
}

impl<const N: usize, const O: usize> WaitTable<N, O> {
    pub(crate) const fn new() -> Self {
        assert!(N > 0 && O > 0);
        Self {
            objects: [WaitObject::new(); O],
            task_objects: [None; N],
            completions: [None; N],
        }
    }

    pub(crate) fn create_object(&mut self) -> Result<WaitObjectId, QueueError> {
        for (slot, object) in self.objects.iter_mut().enumerate() {
            if object.active || object.retired {
                continue;
            }
            let Some(generation) = object.generation.checked_add(1) else {
                object.retired = true;
                continue;
            };
            object.generation = generation;
            object.active = true;
            return Ok(WaitObjectId { slot, generation });
        }
        Err(QueueError::WaitObjectFull)
    }

    fn object_mut(&mut self, id: WaitObjectId) -> Result<&mut WaitObject<N>, QueueError> {
        let object = self
            .objects
            .get_mut(id.slot)
            .ok_or(QueueError::InvalidWaitObject)?;
        if object.generation != id.generation {
            return Err(QueueError::StaleWaitObject);
        }
        if !object.active {
            return Err(QueueError::InvalidWaitObject);
        }
        Ok(object)
    }

    pub(crate) fn destroy_object(&mut self, id: WaitObjectId) -> Result<(), QueueError> {
        let object = self.object_mut(id)?;
        if object.len != 0 {
            return Err(QueueError::WaitObjectBusy);
        }
        object.active = false;
        Ok(())
    }

    pub(crate) fn block_current(
        &mut self,
        queue: &mut RunQueue<N>,
        id: WaitObjectId,
    ) -> Result<Option<usize>, QueueError> {
        self.block_current_until(queue, id, None)
    }

    fn block_current_for(
        &mut self,
        queue: &mut RunQueue<N>,
        id: WaitObjectId,
        now: u64,
        duration: u64,
    ) -> Result<Option<usize>, QueueError> {
        if duration == 0 || duration >= (1_u64 << 63) {
            return Err(QueueError::InvalidDeadline);
        }
        self.block_current_until(queue, id, Some(now.wrapping_add(duration)))
    }

    fn block_current_until(
        &mut self,
        queue: &mut RunQueue<N>,
        id: WaitObjectId,
        deadline: Option<u64>,
    ) -> Result<Option<usize>, QueueError> {
        let task = queue.current().ok_or(QueueError::NoRunningTask)?;
        let task_object = self
            .task_objects
            .get(task)
            .ok_or(QueueError::CorruptWaitTable)?;
        let completion = self
            .completions
            .get(task)
            .ok_or(QueueError::CorruptWaitTable)?;
        if task_object.is_some() || completion.is_some() {
            return Err(QueueError::InvalidTransition);
        }
        let object = self.object_mut(id)?;
        if !object.validate() {
            return Err(QueueError::CorruptWaitTable);
        }
        if object.len == N {
            return Err(QueueError::WaitObjectFull);
        }
        let next = queue.block_current()?;
        self.object_mut(id)?.push(task, deadline)?;
        self.task_objects[task] = Some(id);
        Ok(next)
    }

    fn wake_one(
        &mut self,
        queue: &mut RunQueue<N>,
        id: WaitObjectId,
    ) -> Result<Option<usize>, QueueError> {
        let object = self.object_mut(id)?;
        if !object.validate() {
            return Err(QueueError::CorruptWaitTable);
        }
        let Some((task, _)) = object.front() else {
            return Ok(None);
        };
        if task >= N || self.task_objects[task] != Some(id) {
            return Err(QueueError::CorruptWaitTable);
        }
        queue.wake(task)?;
        self.object_mut(id)?.pop();
        self.task_objects[task] = None;
        self.completions[task] = Some(WaitCompletion {
            object: id,
            reason: WaitReason::Signaled,
        });
        Ok(Some(task))
    }

    /// Remove a task from its object's FIFO wait ring and return it to READY.
    /// Publish a one-shot cancellation completion before the task can resume.
    fn cancel_wait(
        &mut self,
        queue: &mut RunQueue<N>,
        task: usize,
    ) -> Result<Option<WaitObjectId>, QueueError> {
        let id = *self.task_objects.get(task).ok_or(QueueError::InvalidTask)?;
        let Some(id) = id else {
            return Ok(None);
        };
        let object = self.object_mut(id)?;
        if !object.validate() || object.front().is_none() {
            return Err(QueueError::CorruptWaitTable);
        }
        let mut retained = [0usize; N];
        let mut retained_deadlines = [None; N];
        let mut retained_len = 0;
        let mut removed = false;
        for offset in 0..object.len {
            let index = (object.head + offset) % N;
            let waiter = object.waiters[index];
            if waiter == task {
                removed = true;
            } else {
                retained[retained_len] = waiter;
                retained_deadlines[retained_len] = object.deadlines[index];
                retained_len += 1;
            }
        }
        if !removed || queue.state(task) != Ok(TaskState::Blocked) {
            return Err(QueueError::CorruptWaitTable);
        }
        queue.wake(task)?;
        let object = self.object_mut(id)?;
        object.waiters = retained;
        object.deadlines = retained_deadlines;
        object.head = 0;
        object.len = retained_len;
        object.tail = retained_len % N;
        self.task_objects[task] = None;
        self.completions[task] = Some(WaitCompletion {
            object: id,
            reason: WaitReason::Cancelled,
        });
        retire_idle_probe_wait_bit(id, task);
        Ok(Some(id))
    }

    /// Complete task-exit cleanup for a blocked waiter. Unlike `cancel_wait`,
    /// this does not wake the task or publish a completion result.
    fn finish_blocked_task(
        &mut self,
        queue: &mut RunQueue<N>,
        task: usize,
    ) -> Result<WaitObjectId, QueueError> {
        if !queue.validate() || !self.validate(queue) {
            return Err(QueueError::CorruptWaitTable);
        }
        let id = self
            .task_objects
            .get(task)
            .copied()
            .ok_or(QueueError::InvalidTask)?
            .ok_or(QueueError::InvalidTransition)?;
        if queue.state(task)? != TaskState::Blocked || self.completions[task].is_some() {
            return Err(QueueError::InvalidTransition);
        }
        let object = self.object_mut(id)?;
        if !object.validate() {
            return Err(QueueError::CorruptWaitTable);
        }
        let mut retained = [0usize; N];
        let mut retained_deadlines = [None; N];
        let mut retained_len = 0;
        let mut removed = false;
        for offset in 0..object.len {
            let index = (object.head + offset) % N;
            let waiter = object.waiters[index];
            if waiter == task {
                if removed {
                    return Err(QueueError::CorruptWaitTable);
                }
                removed = true;
            } else {
                retained[retained_len] = waiter;
                retained_deadlines[retained_len] = object.deadlines[index];
                retained_len += 1;
            }
        }
        if !removed {
            return Err(QueueError::CorruptWaitTable);
        }

        // All remaining operations are infallible under the checks above and
        // are one atomic mutation under the scheduler's IF=0 invariant.
        queue.finish_blocked(task)?;
        let object = self.object_mut(id)?;
        object.waiters = retained;
        object.deadlines = retained_deadlines;
        object.head = 0;
        object.len = retained_len;
        object.tail = retained_len % N;
        self.task_objects[task] = None;
        self.completions[task] = None;
        retire_idle_probe_wait_bit(id, task);
        Ok(id)
    }

    /// Finish all non-running tasks owned by a process. The preflight pass
    /// rejects a running owner before mutating any queue or wait-object state.
    /// Blocked tasks leave their FIFO without wakeup; ready tasks are removed
    /// from the ready queue. A caller must still transition process state only
    /// after this operation and a quiescence check both succeed.
    pub(crate) fn finish_process_tasks(
        &mut self,
        queue: &mut RunQueue<N>,
        process: u64,
    ) -> Result<usize, QueueError> {
        if process == 0 || !queue.validate() || !self.validate(queue) {
            return Err(QueueError::CorruptWaitTable);
        }
        for (task, owner) in queue.owners.iter().enumerate() {
            if *owner == Some(process) && queue.state(task)? == TaskState::Running {
                return Err(QueueError::ProcessTaskRunning);
            }
        }

        let mut finished = 0;
        for task in 0..N {
            if queue.owners[task] != Some(process) {
                continue;
            }
            match queue.state(task)? {
                TaskState::Ready => {
                    queue.finish_ready_task(task)?;
                    self.completions[task] = None;
                    finished += 1;
                }
                TaskState::Blocked => {
                    self.finish_blocked_task(queue, task)?;
                    finished += 1;
                }
                TaskState::BlockedIpcRecv => {
                    queue.finish_ipc_blocked(task)?;
                    finished += 1;
                }
                TaskState::Finished => {}
                TaskState::Reserved => return Err(QueueError::TaskCreationInProgress),
                TaskState::New | TaskState::Running | TaskState::Retired => {
                    return Err(QueueError::CorruptWaitTable);
                }
            }
        }
        if !queue.validate() || !self.validate(queue) {
            return Err(QueueError::CorruptWaitTable);
        }
        Ok(finished)
    }

    fn expire_due(&mut self, queue: &mut RunQueue<N>, now: u64) -> Result<usize, QueueError> {
        if !queue.validate() || !self.validate(queue) {
            return Err(QueueError::CorruptWaitTable);
        }
        let mut total_expired = 0;
        for slot in 0..O {
            if !self.objects[slot].active {
                continue;
            }
            let generation = self.objects[slot].generation;
            let mut retained = [0usize; N];
            let mut retained_deadlines = [None; N];
            let mut retained_len = 0;
            let mut expired = [0usize; N];
            let mut expired_len = 0;
            let object = &self.objects[slot];
            if !object.validate() {
                return Err(QueueError::CorruptWaitTable);
            }
            for offset in 0..object.len {
                let index = (object.head + offset) % N;
                let task = object.waiters[index];
                let deadline = object.deadlines[index];
                if task >= N || self.task_objects[task] != Some(WaitObjectId { slot, generation }) {
                    return Err(QueueError::CorruptWaitTable);
                }
                if let Some(deadline) = deadline {
                    if deadline_reached(now, deadline) {
                        if queue.state(task) != Ok(TaskState::Blocked) {
                            return Err(QueueError::CorruptWaitTable);
                        }
                        if self.completions[task].is_some() {
                            return Err(QueueError::CorruptWaitTable);
                        }
                        expired[expired_len] = task;
                        expired_len += 1;
                        continue;
                    }
                }
                retained[retained_len] = task;
                retained_deadlines[retained_len] = deadline;
                retained_len += 1;
            }
            for task in expired.iter().take(expired_len).copied() {
                queue.wake(task)?;
                self.task_objects[task] = None;
                self.completions[task] = Some(WaitCompletion {
                    object: WaitObjectId { slot, generation },
                    reason: WaitReason::TimedOut,
                });
                total_expired += 1;
            }
            let object = &mut self.objects[slot];
            object.waiters = retained;
            object.deadlines = retained_deadlines;
            object.head = 0;
            object.len = retained_len;
            object.tail = retained_len % N;
        }
        Ok(total_expired)
    }

    fn take_completion(&mut self, task: usize) -> Result<Option<WaitCompletion>, QueueError> {
        self.completions
            .get_mut(task)
            .map(Option::take)
            .ok_or(QueueError::InvalidTask)
    }

    fn validate(&self, queue: &RunQueue<N>) -> bool {
        let mut seen = [false; N];
        for (slot, object) in self.objects.iter().enumerate() {
            if !object.validate() || (!object.active && object.len != 0) {
                return false;
            }
            for offset in 0..object.len {
                let index = (object.head + offset) % N;
                let task = object.waiters[index];
                if task >= N
                    || seen[task]
                    || !object.active
                    || self.task_objects[task]
                        != Some(WaitObjectId {
                            slot,
                            generation: object.generation,
                        })
                {
                    return false;
                }
                if self.completions[task].is_some() || !object.active {
                    return false;
                }
                seen[task] = true;
            }
        }
        self.task_objects.iter().enumerate().all(|(task, id)| {
            id.is_some() == seen[task]
                && id.is_some() == (queue.state(task) == Ok(TaskState::Blocked))
                && (self.completions[task].is_none()
                    || matches!(queue.state(task), Ok(TaskState::Ready | TaskState::Running)))
        })
    }

    fn has_waiters(&self) -> bool {
        self.objects.iter().any(|object| object.len != 0)
    }
}

/// Single-core process/task control plane that owns the process registry,
/// ready queue and wait-object table as one runtime instance. Its mutable
/// scheduler components are touched only with local interrupts disabled.
pub(crate) struct ProcessTaskRuntime<
    const P: usize,
    const H: usize,
    const O: usize,
    const N: usize,
    const W: usize,
    const E: usize = 0,
> {
    processes: ProcessKernel<P, H, O>,
    queue: RunQueue<N>,
    waits: WaitTable<N, W>,
    ipc_endpoints: crate::ipc::UserEndpointRegistry<E>,
    deferred_ipc_payload_reclaims:
        [Option<crate::ipc::FramePayload>; crate::ipc::USER_IPC_QUEUE_DEPTH],
}

impl<
        const P: usize,
        const H: usize,
        const O: usize,
        const N: usize,
        const W: usize,
        const E: usize,
    > ProcessTaskRuntime<P, H, O, N, W, E>
{
    pub(crate) const fn new() -> Self {
        Self {
            processes: ProcessKernel::new(),
            queue: RunQueue::new(),
            waits: WaitTable::new(),
            ipc_endpoints: crate::ipc::UserEndpointRegistry::new(),
            deferred_ipc_payload_reclaims: [const { None }; crate::ipc::USER_IPC_QUEUE_DEPTH],
        }
    }

    fn retry_deferred_ipc_payload_reclaims<F>(&mut self, mut release_frame: F) -> bool
    where
        F: FnMut(u64) -> Result<(), ()>,
    {
        for slot in &mut self.deferred_ipc_payload_reclaims {
            let released = match slot.as_mut() {
                Some(payload) => payload.release_with(&mut release_frame).is_ok(),
                None => continue,
            };
            if released {
                *slot = None;
            }
        }
        self.deferred_ipc_payload_reclaims
            .iter()
            .any(Option::is_none)
    }

    fn defer_ipc_payload_reclaim(&mut self, payload: crate::ipc::FramePayload) -> bool {
        let Some(slot) = self
            .deferred_ipc_payload_reclaims
            .iter_mut()
            .find(|slot| slot.is_none())
        else {
            return false;
        };
        *slot = Some(payload);
        true
    }

    pub(crate) fn create_process(&self) -> Result<u64, ProcessError> {
        self.processes.create_process()
    }

    pub(crate) fn attach_address_space(&self, process: u64, root: u64) -> Result<(), ProcessError> {
        self.processes.attach_address_space(process, root)
    }

    pub(crate) fn address_space_for_task(&self, task: usize) -> Result<u64, ProcessError> {
        let process = self
            .queue
            .task_owner(task)
            .map_err(|_| ProcessError::SchedulerQueueInvalid)?;
        self.processes.address_space_root(process)
    }

    pub(crate) fn task_owner(&self, task: usize) -> Result<u64, ProcessError> {
        self.queue
            .task_owner(task)
            .map_err(|_| ProcessError::SchedulerQueueInvalid)
    }

    pub(crate) fn register_ipc_endpoint(
        &mut self,
        object_id: u64,
        receiver_process: u64,
    ) -> Result<u32, crate::ipc::EndpointRegistryError> {
        if self.processes.process_state(receiver_process) != Ok(ProcessState::Active) {
            return Err(crate::ipc::EndpointRegistryError::Invalid);
        }
        self.ipc_endpoints.register(object_id, receiver_process)
    }

    /// Admit a boot-owned service endpoint with a receiver-bound queue and
    /// distinct process-local SEND/RECEIVE handles. The endpoint registry is
    /// provisioned first and rolled back if atomic capability admission fails.
    pub(crate) fn admit_ipc_endpoint(
        &mut self,
        object_id: u64,
        creator: u64,
        sender: u64,
        receiver: u64,
    ) -> Result<(u64, u64, u32), ProcessError> {
        let generation = self
            .register_ipc_endpoint(object_id, receiver)
            .map_err(|_| ProcessError::Capability(crate::capability::CapabilityError::Invalid))?;
        match self
            .processes
            .create_ipc_endpoint_handles(creator, sender, receiver, object_id)
        {
            Ok((send_handle, receive_handle)) => Ok((send_handle, receive_handle, generation)),
            Err(error) => {
                let retired = self.unregister_ipc_endpoint(object_id).is_ok();
                if retired {
                    Err(error)
                } else {
                    Err(ProcessError::SchedulerQueueInvalid)
                }
            }
        }
    }

    pub(crate) fn unregister_ipc_endpoint(
        &mut self,
        object_id: u64,
    ) -> Result<(), crate::ipc::EndpointRegistryError> {
        self.ipc_endpoints.unregister(object_id)
    }

    pub(crate) fn ipc_endpoint_receiver(
        &self,
        object_id: u64,
    ) -> Result<u64, crate::ipc::EndpointRegistryError> {
        self.ipc_endpoints.receiver(object_id)
    }

    /// Resolve a process-local endpoint handle through its required right,
    /// then bind the resulting object identity to an admitted receiver.
    /// Callers must use this before touching the endpoint queue; a numeric
    /// object ID alone never grants SEND or RECEIVE authority.
    pub(crate) fn resolve_ipc_endpoint(
        &self,
        process: u64,
        handle: u64,
        required_right: u32,
    ) -> Result<(u64, u64), ProcessError> {
        let object_id = self.processes.resolve(process, handle, required_right)?;
        let receiver = self
            .ipc_endpoints
            .receiver(object_id)
            .map_err(|_| ProcessError::Capability(crate::capability::CapabilityError::Stale))?;
        Ok((object_id, receiver))
    }

    /// Publish a copied IPC payload and transfer attenuated handles as one
    /// single-core transaction. Queue capacity is reserved before capability
    /// mutation; the reservation keeps the queue slot unavailable to any
    /// competing sender until the pending target tokens are attached.
    pub(crate) fn send_ipc_message(
        &mut self,
        sender: u64,
        endpoint_handle: u64,
        payload: crate::ipc::FramePayload,
        transfers: &[(u64, u32)],
    ) -> Result<(), crate::ipc::ServiceSendFailure> {
        self.send_ipc_message_with_wake(sender, endpoint_handle, payload, transfers)
            .map(|_| ())
    }

    pub(crate) fn send_ipc_message_with_wake(
        &mut self,
        sender: u64,
        endpoint_handle: u64,
        payload: crate::ipc::FramePayload,
        transfers: &[(u64, u32)],
    ) -> Result<Option<usize>, crate::ipc::ServiceSendFailure> {
        let rflags: u64;
        unsafe {
            core::arch::asm!("pushfq; pop {}", out(reg) rflags, options(nomem, preserves_flags));
        }
        if rflags & (1 << 9) != 0 {
            return Err(crate::ipc::ServiceSendFailure {
                payload,
                error: crate::ipc::ServiceSendError::Invalid,
            });
        }
        if sender == 0 || transfers.len() > crate::ipc::USER_IPC_MAX_HANDLES {
            return Err(crate::ipc::ServiceSendFailure {
                payload,
                error: crate::ipc::ServiceSendError::Invalid,
            });
        }
        let (object_id, receiver) =
            match self.resolve_ipc_endpoint(sender, endpoint_handle, crate::capability::RIGHT_SEND)
            {
                Ok(endpoint) => endpoint,
                Err(error) => {
                    return Err(crate::ipc::ServiceSendFailure {
                        payload,
                        error: crate::ipc::ServiceSendError::Endpoint(error),
                    });
                }
            };
        let queue = match self.ipc_endpoints.get_mut(object_id) {
            Ok(queue) => queue,
            Err(_) => {
                return Err(crate::ipc::ServiceSendFailure {
                    payload,
                    error: crate::ipc::ServiceSendError::Endpoint(ProcessError::Capability(
                        crate::capability::CapabilityError::Stale,
                    )),
                });
            }
        };
        let admission = match queue.reserve_enqueue(payload.len()) {
            Ok(admission) => admission,
            Err(crate::ipc::IpcError::Closed) => {
                return Err(crate::ipc::ServiceSendFailure {
                    payload,
                    error: crate::ipc::ServiceSendError::Queue(crate::ipc::IpcError::Closed),
                });
            }
            Err(error) => {
                return Err(crate::ipc::ServiceSendFailure {
                    payload,
                    error: crate::ipc::ServiceSendError::Queue(error),
                });
            }
        };

        let mut received_handles = [0_u64; crate::ipc::USER_IPC_MAX_HANDLES];
        if !transfers.is_empty() {
            if let Err(error) = self.processes.transfer_many_pending(
                sender,
                receiver,
                transfers,
                &mut received_handles[..transfers.len()],
            ) {
                return Err(crate::ipc::ServiceSendFailure {
                    payload,
                    error: crate::ipc::ServiceSendError::Capability(error),
                });
            }
        }

        let message = crate::ipc::ServiceMessage::from_validated_transfers(
            sender,
            payload,
            &received_handles[..transfers.len()],
        );
        admission.commit(message);
        let woken = self
            .queue
            .wake_ipc_waiters(object_id, IpcWakeReason::MessageReady, false)
            .ok()
            .flatten();
        Ok(woken)
    }

    pub(crate) fn ipc_endpoint_queue(
        &self,
        object_id: u64,
    ) -> Result<
        &crate::ipc::ServiceEndpointQueue<{ crate::ipc::USER_IPC_QUEUE_DEPTH }>,
        crate::ipc::EndpointRegistryError,
    > {
        self.ipc_endpoints.get(object_id)
    }

    pub(crate) fn ipc_endpoint_queue_mut(
        &mut self,
        object_id: u64,
    ) -> Result<
        &mut crate::ipc::ServiceEndpointQueue<{ crate::ipc::USER_IPC_QUEUE_DEPTH }>,
        crate::ipc::EndpointRegistryError,
    > {
        self.ipc_endpoints.get_mut(object_id)
    }

    pub(crate) fn detach_quiescent_address_space(&self, process: u64) -> Result<u64, ProcessError> {
        self.processes
            .detach_quiescent_address_space(process, &self.queue)
    }

    pub(crate) fn spawn_task(&mut self, process: u64, task: usize) -> Result<(), ProcessError> {
        self.processes
            .spawn_scheduler_task(process, task, &mut self.queue)
    }

    pub(crate) fn reserve_task(&mut self, process: u64) -> Result<TaskReservation, ProcessError> {
        self.processes
            .reserve_scheduler_task(process, &mut self.queue)
    }

    pub(crate) fn commit_task(
        &mut self,
        process: u64,
        reservation: TaskReservation,
    ) -> Result<usize, ProcessError> {
        self.processes
            .commit_scheduler_task(process, reservation, &mut self.queue)
    }

    pub(crate) fn abort_task(
        &mut self,
        process: u64,
        reservation: TaskReservation,
    ) -> Result<(), ProcessError> {
        self.processes
            .abort_scheduler_task(process, reservation, &mut self.queue)
    }

    pub(crate) fn release_finished_task_slots(
        &mut self,
        process: u64,
    ) -> Result<usize, ProcessError> {
        if self.processes.process_state(process) != Err(ProcessError::Stale)
            || self.queue.process_is_quiescent(process) != Ok(true)
        {
            return Err(ProcessError::ProcessNotQuiescent);
        }
        for task in 0..N {
            if self.queue.owners[task] == Some(process)
                && (self.queue.state(task) != Ok(TaskState::Finished)
                    || self.waits.task_objects[task].is_some()
                    || self.waits.completions[task].is_some()
                    || self.queue.ipc_wait_objects[task].is_some()
                    || self.queue.ipc_wake_reasons[task].is_some())
            {
                return Err(ProcessError::SchedulerQueueInvalid);
            }
        }
        self.queue
            .release_finished_process_tasks(process)
            .map_err(|_| ProcessError::SchedulerQueueInvalid)
    }

    pub(crate) fn reservation_is_pending(&self, reservation: TaskReservation) -> bool {
        self.queue.reservation_is_pending(reservation)
    }

    pub(crate) fn create_frame_object(
        &self,
        process: u64,
        object_id: u64,
        rights: u32,
        physical_frame: u64,
        ownership: &impl crate::capability::FrameOwnership,
    ) -> Result<(), ProcessError> {
        self.processes
            .create_frame_object(process, object_id, rights, physical_frame, ownership)
    }

    pub(crate) fn create_object(
        &self,
        process: u64,
        object_id: u64,
        rights: u32,
    ) -> Result<(), ProcessError> {
        self.processes.create_object(process, object_id, rights)
    }

    pub(crate) fn open_handle(
        &self,
        process: u64,
        object_id: u64,
        rights: u32,
    ) -> Result<u64, ProcessError> {
        self.processes.open_handle(process, object_id, rights)
    }

    pub(crate) fn close_handle_for_task<R: crate::capability::FrameReclaimer>(
        &self,
        task: usize,
        handle: u64,
        reclaimer: &mut R,
    ) -> Result<(), ProcessError> {
        let process = self.task_owner(task)?;
        self.processes.close_handle(process, handle, reclaimer)
    }

    pub(crate) fn transfer_handle_for_task(
        &self,
        task: usize,
        handle: u64,
        target_process: u64,
        rights_subset: u32,
    ) -> Result<u64, ProcessError> {
        let source_process = self.task_owner(task)?;
        self.processes
            .transfer(source_process, handle, target_process, rights_subset)
    }

    pub(crate) fn create_wait_object(&mut self) -> Result<WaitObjectId, QueueError> {
        self.waits.create_object()
    }

    pub(crate) fn destroy_wait_object(&mut self, object: WaitObjectId) -> Result<(), QueueError> {
        self.waits.destroy_object(object)
    }

    pub(crate) fn dispatch_next(&mut self) -> Result<Option<usize>, QueueError> {
        self.queue.dispatch()
    }

    pub(crate) fn current_task(&self) -> Option<usize> {
        self.queue.current()
    }

    pub(crate) fn finish_current(&mut self) -> Result<Option<usize>, QueueError> {
        self.queue.finish_current()
    }

    pub(crate) fn yield_current(&mut self) -> Result<Option<usize>, QueueError> {
        self.queue.yield_current()
    }

    pub(crate) fn block_current(
        &mut self,
        object: WaitObjectId,
    ) -> Result<Option<usize>, QueueError> {
        self.waits.block_current(&mut self.queue, object)
    }

    pub(crate) fn block_current_for(
        &mut self,
        object: WaitObjectId,
        now: u64,
        duration: u64,
    ) -> Result<Option<usize>, QueueError> {
        self.waits
            .block_current_for(&mut self.queue, object, now, duration)
    }

    pub(crate) fn wake_one(&mut self, object: WaitObjectId) -> Result<Option<usize>, QueueError> {
        self.waits.wake_one(&mut self.queue, object)
    }

    pub(crate) fn expire_waits(&mut self, now: u64) -> Result<usize, QueueError> {
        self.waits.expire_due(&mut self.queue, now)
    }

    pub(crate) fn take_wait_completion(
        &mut self,
        task: usize,
    ) -> Result<Option<WaitCompletion>, QueueError> {
        self.waits.take_completion(task)
    }

    pub(crate) fn has_waiters(&self) -> bool {
        self.waits.has_waiters()
    }

    pub(crate) fn has_blocked_tasks(&self) -> bool {
        self.queue.has_blocked()
    }

    pub(crate) fn has_ready_tasks(&self) -> bool {
        self.queue.has_ready()
    }

    pub(crate) fn has_timed_ipc_waiters(&self) -> bool {
        self.queue.has_timed_ipc_waiters()
    }

    pub(crate) fn block_current_ipc_recv(
        &mut self,
        endpoint_object_id: u64,
        deadline_ns: Option<u64>,
    ) -> Result<Option<usize>, QueueError> {
        self.queue
            .block_current_ipc_recv(endpoint_object_id, deadline_ns)
    }

    pub(crate) fn handoff_current_to_ready(&mut self, target: usize) -> Result<(), QueueError> {
        self.queue.handoff_current_to_ready(target)
    }

    pub(crate) fn expire_ipc_waits(&mut self, now_ns: u64) -> Result<usize, QueueError> {
        self.queue.expire_ipc_waits(now_ns)
    }

    pub(crate) fn take_ipc_wake_reason(
        &mut self,
        task: usize,
    ) -> Result<Option<IpcWakeReason>, QueueError> {
        self.queue.take_ipc_wake_reason(task)
    }

    /// Compact failure-only snapshot: scheduler state in bits 0..7, wait
    /// object slot+1 in bits 8..15 (zero means no object), completion-present
    /// in bit 16, owner-process state in bits 17..24, termination kind in
    /// bits 25..32, user-exception exit requests in bits 33..40, and syscall
    /// exits in bits 41..48.
    pub(crate) fn task_wait_state_diagnostic(&self, task: usize) -> u64 {
        let state = match self.queue.state(task) {
            Ok(TaskState::New) => 1,
            Ok(TaskState::Reserved) => 2,
            Ok(TaskState::Ready) => 3,
            Ok(TaskState::Running) => 4,
            Ok(TaskState::Blocked) => 5,
            Ok(TaskState::Finished) => 6,
            Ok(TaskState::Retired) => 7,
            Ok(TaskState::BlockedIpcRecv) => 8,
            Err(_) => 0,
        };
        let wait_slot = self
            .waits
            .task_objects
            .get(task)
            .copied()
            .flatten()
            .map_or(0, |object| object.slot.saturating_add(1).min(255) as u64);
        let completion = self
            .waits
            .completions
            .get(task)
            .is_some_and(Option::is_some) as u64;
        let owner_state = self
            .queue
            .owners
            .get(task)
            .copied()
            .flatten()
            .and_then(|owner| self.processes.process_state(owner).ok())
            .map_or(0, |process_state| match process_state {
                ProcessState::Active => 1,
                ProcessState::ExitPending => 2,
                ProcessState::Exiting => 3,
                ProcessState::Zombie => 4,
            });
        let termination = self
            .queue
            .owners
            .get(task)
            .copied()
            .flatten()
            .and_then(|owner| self.processes.termination(owner).ok().flatten())
            .map_or(0, |cause| match cause {
                ProcessTermination::KernelRequest => 1,
                ProcessTermination::SyscallExit { .. } => 2,
                ProcessTermination::UserException { .. } => 3,
            });
        let fault_requests = PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS
            .get(task)
            .map_or(0, |count| count.load(Ordering::Acquire).min(255));
        let syscall_exits = PREEMPTIBLE_CPL3_EXIT_SYSCALLS
            .get(task)
            .map_or(0, |count| count.load(Ordering::Acquire).min(255));
        state
            | (wait_slot << 8)
            | (completion << 16)
            | (owner_state << 17)
            | (termination << 25)
            | (fault_requests << 33)
            | (syscall_exits << 41)
    }

    pub(crate) fn validate(&self) -> bool {
        self.queue.validate() && self.waits.validate(&self.queue)
    }

    pub(crate) fn begin_exit_if_quiescent(&mut self, process: u64) -> Result<(), ProcessError> {
        self.processes.begin_exit_if_quiescent(process, &self.queue)
    }

    pub(crate) fn begin_exit_with_teardown(&mut self, process: u64) -> Result<usize, ProcessError> {
        self.processes
            .begin_exit_with_teardown(process, &mut self.queue, &mut self.waits)
    }

    /// Mark the current process for deferred exit. No task-owned resource is
    /// reclaimed until the scheduler has switched away from the current task.
    pub(crate) fn request_exit_from_current(&self, process: u64) -> Result<(), ProcessError> {
        self.processes
            .request_exit_from_current(process, &self.queue)
    }

    pub(crate) fn request_exit_from_current_with_termination(
        &self,
        process: u64,
        termination: ProcessTermination,
    ) -> Result<(), ProcessError> {
        self.processes
            .request_exit_from_current_with_termination(process, &self.queue, termination)
    }

    pub(crate) fn request_current_process_exit(&self) -> Result<u64, ProcessError> {
        self.request_current_process_exit_with_termination(ProcessTermination::KernelRequest)
    }

    pub(crate) fn request_current_process_exit_with_termination(
        &self,
        termination: ProcessTermination,
    ) -> Result<u64, ProcessError> {
        let request_task = self.queue.current();
        let request_process = self.queue.current_process().map(|(_, process)| process);
        let (kind, detail) = match termination {
            ProcessTermination::KernelRequest => (1u8, 0u64),
            ProcessTermination::SyscallExit { status } => (2, status as u64),
            ProcessTermination::UserException { vector, .. } => (3, vector as u64),
        };
        record_preemptible_process_exit_event(request_task, request_process, kind, 1);
        // A second task owned by the same process can reach its exit trampoline
        // before the next timer interrupt tears down siblings. Treat that
        // already-pending request as the same process-level exit, not as a
        // scheduler error.
        if let Some(process) = self.current_exit_pending()? {
            record_preemptible_process_exit_event(request_task, Some(process), kind, 2);
            return Ok(process);
        }
        let process = self
            .queue
            .current_process()
            .map(|(_, process)| process)
            .ok_or(ProcessError::ProcessNotQuiescent)?;
        let process_slot = process as u32 as usize;
        if let Err(error) = self.request_exit_from_current_with_termination(process, termination) {
            record_preemptible_process_exit_event(request_task, Some(process), kind, 4);
            return Err(error);
        }
        record_preemptible_process_exit_event(request_task, Some(process), kind, 3);
        if let Some(diagnostic) = PREEMPTIBLE_PROCESS_EXIT_REQUEST_DIAGS.get(process_slot) {
            diagnostic.store(
                (request_task.map_or(0, |task| task.saturating_add(1).min(255) as u64))
                    | ((kind as u64) << 8)
                    | (detail << 16),
                Ordering::Release,
            );
        }
        Ok(process)
    }

    pub(crate) fn current_exit_pending(&self) -> Result<Option<u64>, ProcessError> {
        let Some((_, process)) = self.queue.current_process() else {
            return Ok(None);
        };
        if self.processes.process_state(process)? == ProcessState::ExitPending {
            Ok(Some(process))
        } else {
            Ok(None)
        }
    }

    /// Complete a deferred self-exit after control is in the timer/scheduler
    /// context: discard the current task, terminate the process's READY and
    /// BLOCKED tasks, enter EXITING, then dispatch a task owned by another
    /// process if one is available. The caller must switch stacks before it
    /// reaps process resources.
    pub(crate) fn finish_deferred_current_exit(
        &mut self,
    ) -> Result<(u64, usize, Option<usize>), ProcessError> {
        let process = self
            .queue
            .current_process()
            .map(|(_, process)| process)
            .ok_or(ProcessError::ProcessNotQuiescent)?;
        if self.processes.process_state(process)? != ProcessState::ExitPending {
            return Err(ProcessError::ProcessNotActive);
        }
        self.queue
            .finish_current_without_dispatch()
            .map_err(|_| ProcessError::SchedulerQueueInvalid)?;
        let finished =
            self.processes
                .begin_exit_with_teardown(process, &mut self.queue, &mut self.waits)?;
        if !self.queue.validate() || !self.waits.validate(&self.queue) {
            return Err(ProcessError::SchedulerQueueInvalid);
        }
        let next = self
            .queue
            .dispatch()
            .map_err(|_| ProcessError::SchedulerQueueInvalid)?;
        Ok((process, finished, next))
    }

    pub(crate) fn process_tasks_quiescent(&self, process: u64) -> Result<bool, ProcessError> {
        self.queue
            .process_is_quiescent(process)
            .map_err(|_| ProcessError::SchedulerQueueInvalid)
    }

    pub(crate) fn process_state(&self, process: u64) -> Result<ProcessState, ProcessError> {
        self.processes.process_state(process)
    }

    pub(crate) fn process_termination(
        &self,
        process: u64,
    ) -> Result<Option<ProcessTermination>, ProcessError> {
        self.processes.termination(process)
    }

    pub(crate) fn object_reference_count(&self, object_id: u64) -> Result<u32, ProcessError> {
        self.processes.object_reference_count(object_id)
    }

    pub(crate) fn reap_exit<R: crate::capability::FrameReclaimer>(
        &self,
        process: u64,
        reclaimer: &mut R,
    ) -> Result<crate::process::ReapSummary, ProcessError> {
        self.processes.reap_exit(process, reclaimer)
    }

    pub(crate) fn release_zombie(&self, process: u64) -> Result<(), ProcessError> {
        self.processes.release_zombie(process)
    }
}

type LiveProcessTaskRuntime = ProcessTaskRuntime<
    PROCESS_REGISTRY_CAPACITY,
    16,
    { PROCESS_REGISTRY_CAPACITY * 9 },
    PROCESS_TASK_CAPACITY,
    MAX_WAIT_OBJECTS,
    16,
>;

/// Single-producer (timer ISR), single-consumer (coordinator) bounded token
/// queue. Empty entries use zero; process generation tokens are never zero.
struct ReapRequestQueue<const N: usize> {
    entries: [AtomicU64; N],
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl<const N: usize> ReapRequestQueue<N> {
    const fn new() -> Self {
        assert!(N > 1);
        Self {
            entries: [const { AtomicU64::new(0) }; N],
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        for entry in &self.entries {
            entry.store(0, Ordering::Relaxed);
        }
        self.head.store(0, Ordering::Relaxed);
        self.tail.store(0, Ordering::Relaxed);
    }

    fn push(&self, token: u64) -> Result<(), u64> {
        if token == 0 {
            return Err(token);
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= N {
            return Err(token);
        }
        let slot = tail % N;
        if self.entries[slot]
            .compare_exchange(0, token, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return Err(token);
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    fn pop(&self) -> Option<u64> {
        let head = self.head.load(Ordering::Relaxed);
        if head == self.tail.load(Ordering::Acquire) {
            return None;
        }
        let slot = head % N;
        let token = self.entries[slot].swap(0, Ordering::Relaxed);
        if token == 0 {
            return None;
        }
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some(token)
    }
}

/// Interior-mutable live runtime. Every access is serialized by the existing
/// single-core IF=0 scheduler invariant, including timer-ISR mutation.
struct SchedulerProcessRuntime(UnsafeCell<MaybeUninit<LiveProcessTaskRuntime>>);

unsafe impl Sync for SchedulerProcessRuntime {}

impl SchedulerProcessRuntime {
    const fn new() -> Self {
        Self(UnsafeCell::new(MaybeUninit::uninit()))
    }

    unsafe fn initialize(&self, runtime: LiveProcessTaskRuntime) {
        // SAFETY: initialized once before the APIC scheduler becomes active.
        unsafe { (&mut *self.0.get()).write(runtime) };
    }

    unsafe fn get_mut(&self) -> &mut LiveProcessTaskRuntime {
        // SAFETY: caller holds the single-core, interrupts-disabled scheduler
        // execution context; no concurrent CPU access is supported.
        unsafe { (&mut *self.0.get()).assume_init_mut() }
    }

    unsafe fn with_mut<R>(&self, operation: impl FnOnce(&mut LiveProcessTaskRuntime) -> R) -> R {
        let saved_flags: u64;
        core::arch::asm!("pushfq", "pop {}", "cli", out(reg) saved_flags, options());
        // Keep the unique mutable reference inside this interrupt-disabled
        // closure. Never retain it across CPL3 entry, a task switch, or hlt.
        let result = operation(unsafe { (&mut *self.0.get()).assume_init_mut() });
        if saved_flags & (1 << 9) != 0 {
            core::arch::asm!("sti", options(nomem, nostack));
        }
        result
    }
}

impl<const N: usize> RunQueue<N> {
    pub(crate) const fn new() -> Self {
        assert!(N > 0);
        Self {
            states: [TaskState::New; N],
            owners: [None; N],
            generations: [1; N],
            entries: [0; N],
            head: 0,
            tail: 0,
            len: 0,
            ipc_boost_count: 0,
            running: None,
            ipc_wait_objects: [None; N],
            ipc_wait_deadlines_ns: [None; N],
            ipc_wait_seq: [0; N],
            ipc_next_seq: 1,
            ipc_wake_reasons: [None; N],
        }
    }

    fn enqueue_new(&mut self, task: usize) -> Result<(), QueueError> {
        self.check_task(task)?;
        if self.states[task] != TaskState::New {
            return Err(QueueError::InvalidTransition);
        }
        self.push_ready(task)
    }

    /// Admit one process-owned task. ProcessKernel serializes this operation
    /// with process state changes and keeps local interrupts disabled.
    pub(crate) fn enqueue_process_task(
        &mut self,
        task: usize,
        process: u64,
    ) -> Result<(), QueueError> {
        self.check_task(task)?;
        if process == 0 || self.owners[task].is_some() || self.states[task] != TaskState::New {
            return Err(QueueError::InvalidTransition);
        }
        self.owners[task] = Some(process);
        if let Err(error) = self.enqueue_new(task) {
            self.owners[task] = None;
            return Err(error);
        }
        Ok(())
    }

    /// Reserve an unused process-owned slot. The caller must initialize all
    /// task context and resource state before committing it to the ready queue.
    pub(crate) fn reserve_process_task(
        &mut self,
        process: u64,
    ) -> Result<TaskReservation, QueueError> {
        if process == 0 || !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let Some(slot) = (0..N)
            .find(|slot| self.states[*slot] == TaskState::New && self.owners[*slot].is_none())
        else {
            return Err(QueueError::TaskCapacityExhausted);
        };
        let generation = self.generations[slot];
        if generation == 0 {
            return Err(QueueError::CorruptQueue);
        }
        self.states[slot] = TaskState::Reserved;
        self.owners[slot] = Some(process);
        if !self.validate() {
            self.states[slot] = TaskState::New;
            self.owners[slot] = None;
            return Err(QueueError::CorruptQueue);
        }
        Ok(TaskReservation {
            slot,
            generation,
            process,
        })
    }

    /// Commit a fully initialized reservation to the runnable FIFO.
    pub(crate) fn commit_process_task(
        &mut self,
        reservation: TaskReservation,
    ) -> Result<usize, QueueError> {
        self.validate_reservation(reservation, TaskState::Reserved)?;
        self.push_ready(reservation.slot)?;
        Ok(reservation.slot)
    }

    /// Abort an uncommitted reservation and invalidate every copy of its token.
    pub(crate) fn abort_process_task(
        &mut self,
        reservation: TaskReservation,
    ) -> Result<(), QueueError> {
        self.validate_reservation(reservation, TaskState::Reserved)?;
        let slot = reservation.slot;
        self.owners[slot] = None;
        if self.generations[slot] == u32::MAX {
            self.states[slot] = TaskState::Retired;
        } else {
            self.generations[slot] += 1;
            self.states[slot] = TaskState::New;
        }
        if self.validate() {
            Ok(())
        } else {
            Err(QueueError::CorruptQueue)
        }
    }

    /// Release finished owner bindings only after process resources are reaped.
    /// Released slots advance their generation before they can be reserved.
    pub(crate) fn release_finished_process_tasks(
        &mut self,
        process: u64,
    ) -> Result<usize, QueueError> {
        if process == 0 || !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let mut count = 0;
        for (task, owner) in self.owners.iter().enumerate() {
            if *owner == Some(process) {
                if self.states[task] != TaskState::Finished || self.running == Some(task) {
                    return Err(QueueError::InvalidTransition);
                }
                count += 1;
            }
        }
        if count == 0 {
            return Err(QueueError::InvalidTransition);
        }
        for task in 0..N {
            if self.owners[task] != Some(process) {
                continue;
            }
            self.owners[task] = None;
            if let Some(generation) = self.generations[task].checked_add(1) {
                self.generations[task] = generation;
                self.states[task] = TaskState::New;
            } else {
                self.states[task] = TaskState::Retired;
            }
        }
        if self.validate() {
            Ok(count)
        } else {
            Err(QueueError::CorruptQueue)
        }
    }

    fn validate_reservation(
        &self,
        reservation: TaskReservation,
        expected_state: TaskState,
    ) -> Result<(), QueueError> {
        if !self.validate()
            || reservation.slot >= N
            || reservation.generation == 0
            || self.generations[reservation.slot] != reservation.generation
            || self.owners[reservation.slot] != Some(reservation.process)
            || self.states[reservation.slot] != expected_state
        {
            return Err(QueueError::StaleTaskToken);
        }
        Ok(())
    }

    pub(crate) fn reservation_is_pending(&self, reservation: TaskReservation) -> bool {
        self.validate_reservation(reservation, TaskState::Reserved)
            .is_ok()
    }

    /// Return true only when at least one task belongs to this process and all
    /// of its tasks are FINISHED. Empty ownership is not evidence of quiescence.
    pub(crate) fn process_is_quiescent(&self, process: u64) -> Result<bool, QueueError> {
        if process == 0 || !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let mut found = false;
        for (task, owner) in self.owners.iter().enumerate() {
            if *owner == Some(process) {
                found = true;
                if self.states[task] != TaskState::Finished {
                    return Ok(false);
                }
            }
        }
        Ok(found)
    }

    pub(crate) fn wake(&mut self, task: usize) -> Result<(), QueueError> {
        self.check_task(task)?;
        if self.states[task] != TaskState::Blocked {
            return Err(QueueError::InvalidTransition);
        }
        self.push_ready(task)
    }

    pub(crate) fn dispatch(&mut self) -> Result<Option<usize>, QueueError> {
        if self.running.is_some() {
            return Err(QueueError::AlreadyRunning);
        }
        self.pop_ready()
    }

    fn yield_current(&mut self) -> Result<Option<usize>, QueueError> {
        let task = self.running.ok_or(QueueError::NoRunningTask)?;
        if self.states[task] != TaskState::Running {
            return Err(QueueError::CorruptQueue);
        }
        if self.len == N {
            return Err(QueueError::QueueFull);
        }
        self.running = None;
        self.push_ready(task)?;
        self.pop_ready()
    }

    pub(crate) fn block_current(&mut self) -> Result<Option<usize>, QueueError> {
        let task = self.running.ok_or(QueueError::NoRunningTask)?;
        if self.states[task] != TaskState::Running {
            return Err(QueueError::CorruptQueue);
        }
        self.running = None;
        self.states[task] = TaskState::Blocked;
        self.pop_ready()
    }

    pub(crate) fn finish_current(&mut self) -> Result<Option<usize>, QueueError> {
        let task = self.running.ok_or(QueueError::NoRunningTask)?;
        if self.states[task] != TaskState::Running {
            return Err(QueueError::CorruptQueue);
        }
        self.running = None;
        self.states[task] = TaskState::Finished;
        self.pop_ready()
    }

    fn finish_current_without_dispatch(&mut self) -> Result<(), QueueError> {
        let task = self.running.ok_or(QueueError::NoRunningTask)?;
        if self.states[task] != TaskState::Running {
            return Err(QueueError::CorruptQueue);
        }
        self.running = None;
        self.states[task] = TaskState::Finished;
        Ok(())
    }

    fn finish_ready_task(&mut self, task: usize) -> Result<(), QueueError> {
        self.check_task(task)?;
        if self.states[task] != TaskState::Ready || !self.validate() {
            return Err(QueueError::InvalidTransition);
        }
        let mut retained = [0usize; N];
        let mut retained_len = 0;
        let mut removed = false;
        let mut removed_boosted = false;
        for offset in 0..self.len {
            let queued = self.entries[(self.head + offset) % N];
            if queued == task {
                if removed {
                    return Err(QueueError::CorruptQueue);
                }
                removed = true;
                if offset < self.ipc_boost_count {
                    removed_boosted = true;
                }
            } else {
                retained[retained_len] = queued;
                retained_len += 1;
            }
        }
        if !removed {
            return Err(QueueError::CorruptQueue);
        }
        self.entries = retained;
        self.head = 0;
        self.len = retained_len;
        self.tail = retained_len % N;
        if removed_boosted {
            self.ipc_boost_count -= 1;
        }
        self.ipc_wake_reasons[task] = None;
        self.states[task] = TaskState::Finished;
        if self.validate() {
            Ok(())
        } else {
            Err(QueueError::CorruptQueue)
        }
    }

    /// Mark a blocked task finished without making it runnable. The wait table
    /// must first remove the task from its object's waiter ring.
    fn finish_blocked(&mut self, task: usize) -> Result<(), QueueError> {
        self.check_task(task)?;
        if self.states[task] != TaskState::Blocked {
            return Err(QueueError::InvalidTransition);
        }
        self.states[task] = TaskState::Finished;
        Ok(())
    }

    /// Mark a task blocked on IPC receive finished without wakeup during
    /// process teardown.
    fn finish_ipc_blocked(&mut self, task: usize) -> Result<(), QueueError> {
        self.check_task(task)?;
        if self.states[task] != TaskState::BlockedIpcRecv {
            return Err(QueueError::InvalidTransition);
        }
        self.ipc_wait_objects[task] = None;
        self.ipc_wait_deadlines_ns[task] = None;
        self.ipc_wait_seq[task] = 0;
        self.ipc_wake_reasons[task] = None;
        self.states[task] = TaskState::Finished;
        Ok(())
    }

    pub(crate) fn block_current_ipc_recv(
        &mut self,
        endpoint_object_id: u64,
        deadline_ns: Option<u64>,
    ) -> Result<Option<usize>, QueueError> {
        if endpoint_object_id == 0 || !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let task = self.running.ok_or(QueueError::NoRunningTask)?;
        if self.states[task] != TaskState::Running
            || self.ipc_wait_objects[task].is_some()
            || self.ipc_wake_reasons[task].is_some()
        {
            return Err(QueueError::InvalidTransition);
        }
        let seq = self.ipc_next_seq;
        self.ipc_next_seq = self.ipc_next_seq.wrapping_add(1).max(1);
        self.running = None;
        self.states[task] = TaskState::BlockedIpcRecv;
        self.ipc_wait_objects[task] = Some(endpoint_object_id);
        self.ipc_wait_deadlines_ns[task] = deadline_ns;
        self.ipc_wait_seq[task] = seq;
        self.pop_ready()
    }

    pub(crate) fn wake_ipc_waiters(
        &mut self,
        endpoint_object_id: u64,
        reason: IpcWakeReason,
        wake_all: bool,
    ) -> Result<Option<usize>, QueueError> {
        if endpoint_object_id == 0 || !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let mut first_woken: Option<usize> = None;
        loop {
            let mut chosen: Option<(usize, u64)> = None;
            for task in 0..N {
                if self.states[task] == TaskState::BlockedIpcRecv
                    && self.ipc_wait_objects[task] == Some(endpoint_object_id)
                {
                    let seq = self.ipc_wait_seq[task];
                    let is_earlier = match chosen {
                        None => true,
                        Some((_, best_seq)) => seq < best_seq,
                    };
                    if is_earlier {
                        chosen = Some((task, seq));
                    }
                }
            }
            let Some((task, _)) = chosen else {
                break;
            };
            self.ipc_wait_objects[task] = None;
            self.ipc_wait_deadlines_ns[task] = None;
            self.ipc_wait_seq[task] = 0;
            self.ipc_wake_reasons[task] = Some(reason);
            self.push_ready_ipc_boost(task)?;
            if first_woken.is_none() {
                first_woken = Some(task);
            }
            if !wake_all {
                break;
            }
        }
        Ok(first_woken)
    }

    /// Direct IPC handoff: move the currently running sender into the IPC-boosted
    /// ready tier and immediately select `target` (already Ready) as Running.
    pub(crate) fn handoff_current_to_ready(&mut self, target: usize) -> Result<(), QueueError> {
        self.check_task(target)?;
        if !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let current = self.running.ok_or(QueueError::NoRunningTask)?;
        if current == target
            || self.states[current] != TaskState::Running
            || self.states[target] != TaskState::Ready
        {
            return Err(QueueError::InvalidTransition);
        }
        let mut retained = [0usize; N];
        let mut retained_len = 0;
        let mut removed = false;
        let mut removed_boosted = false;
        for offset in 0..self.len {
            let queued = self.entries[(self.head + offset) % N];
            if queued == target {
                if removed {
                    return Err(QueueError::CorruptQueue);
                }
                removed = true;
                if offset < self.ipc_boost_count {
                    removed_boosted = true;
                }
            } else {
                retained[retained_len] = queued;
                retained_len += 1;
            }
        }
        if !removed {
            return Err(QueueError::CorruptQueue);
        }
        self.entries = retained;
        self.head = 0;
        self.len = retained_len;
        self.tail = retained_len % N;
        if removed_boosted {
            self.ipc_boost_count -= 1;
        }
        self.states[target] = TaskState::Running;
        self.running = Some(target);
        self.push_ready_ipc_boost(current)
    }

    pub(crate) fn expire_ipc_waits(&mut self, now_ns: u64) -> Result<usize, QueueError> {
        if !self.validate() {
            return Err(QueueError::CorruptQueue);
        }
        let mut expired = 0;
        for task in 0..N {
            if self.states[task] != TaskState::BlockedIpcRecv {
                continue;
            }
            if let Some(deadline) = self.ipc_wait_deadlines_ns[task] {
                if deadline_reached(now_ns, deadline) {
                    self.ipc_wait_objects[task] = None;
                    self.ipc_wait_deadlines_ns[task] = None;
                    self.ipc_wait_seq[task] = 0;
                    self.ipc_wake_reasons[task] = Some(IpcWakeReason::TimedOut);
                    self.push_ready_ipc_boost(task)?;
                    expired += 1;
                }
            }
        }
        Ok(expired)
    }

    pub(crate) fn take_ipc_wake_reason(
        &mut self,
        task: usize,
    ) -> Result<Option<IpcWakeReason>, QueueError> {
        self.ipc_wake_reasons
            .get_mut(task)
            .map(Option::take)
            .ok_or(QueueError::InvalidTask)
    }

    pub(crate) fn current(&self) -> Option<usize> {
        self.running
    }

    fn task_owner(&self, task: usize) -> Result<u64, QueueError> {
        self.check_task(task)?;
        self.owners[task].ok_or(QueueError::InvalidTransition)
    }

    pub(crate) fn current_process(&self) -> Option<(usize, u64)> {
        let task = self.running?;
        self.owners[task].map(|owner| (task, owner))
    }

    fn has_blocked(&self) -> bool {
        self.states
            .iter()
            .any(|state| matches!(*state, TaskState::Blocked | TaskState::BlockedIpcRecv))
    }

    fn has_ready(&self) -> bool {
        self.len > 0
    }

    fn has_timed_ipc_waiters(&self) -> bool {
        (0..N).any(|task| {
            self.states[task] == TaskState::BlockedIpcRecv
                && self.ipc_wait_deadlines_ns[task].is_some()
        })
    }

    fn state(&self, task: usize) -> Result<TaskState, QueueError> {
        self.check_task(task)?;
        Ok(self.states[task])
    }

    fn validate(&self) -> bool {
        if self.head >= N
            || self.tail >= N
            || self.len > N
            || self.ipc_boost_count > self.len
            || (self.head + self.len) % N != self.tail
        {
            return false;
        }
        let mut seen = [false; N];
        for offset in 0..self.len {
            let task = self.entries[(self.head + offset) % N];
            if task >= N || seen[task] || self.states[task] != TaskState::Ready {
                return false;
            }
            seen[task] = true;
        }
        for (task, state) in self.states.iter().enumerate() {
            if (*state == TaskState::Ready) != seen[task] {
                return false;
            }
            if self.generations[task] == 0
                || (matches!(*state, TaskState::New | TaskState::Retired)
                    && self.owners[task].is_some())
                || (*state == TaskState::Reserved && self.owners[task].is_none())
            {
                return false;
            }
            if (*state == TaskState::Running) != (self.running == Some(task)) {
                return false;
            }
            if (*state == TaskState::BlockedIpcRecv) != self.ipc_wait_objects[task].is_some() {
                return false;
            }
            if self.ipc_wait_deadlines_ns[task].is_some() && *state != TaskState::BlockedIpcRecv {
                return false;
            }
            if self.ipc_wake_reasons[task].is_some()
                && !matches!(*state, TaskState::Ready | TaskState::Running)
            {
                return false;
            }
        }
        self.running.is_none_or(|task| task < N)
    }

    fn push_ready(&mut self, task: usize) -> Result<(), QueueError> {
        if self.len == N {
            return Err(QueueError::QueueFull);
        }
        self.entries[self.tail] = task;
        self.tail = (self.tail + 1) % N;
        self.len += 1;
        self.states[task] = TaskState::Ready;
        if self.validate() {
            Ok(())
        } else {
            Err(QueueError::CorruptQueue)
        }
    }

    /// Insert an IPC-woken or IPC-handoff task at the tail of the IPC-boosted
    /// prefix, preserving FIFO order among IPC tasks while placing them ahead
    /// of background timer-preempted tasks.
    fn push_ready_ipc_boost(&mut self, task: usize) -> Result<(), QueueError> {
        if self.len == N {
            return Err(QueueError::QueueFull);
        }
        let insert_at = self.ipc_boost_count;
        let mut offset = self.len;
        while offset > insert_at {
            let dst = (self.head + offset) % N;
            let src = (self.head + offset - 1) % N;
            self.entries[dst] = self.entries[src];
            offset -= 1;
        }
        self.entries[(self.head + insert_at) % N] = task;
        self.len += 1;
        self.tail = (self.head + self.len) % N;
        self.ipc_boost_count += 1;
        self.states[task] = TaskState::Ready;
        if self.validate() {
            Ok(())
        } else {
            Err(QueueError::CorruptQueue)
        }
    }

    fn pop_ready(&mut self) -> Result<Option<usize>, QueueError> {
        if self.len == 0 {
            return Ok(None);
        }
        let task = self.entries[self.head];
        if task >= N || self.states[task] != TaskState::Ready {
            return Err(QueueError::CorruptQueue);
        }
        self.head = (self.head + 1) % N;
        self.len -= 1;
        if self.ipc_boost_count > 0 {
            self.ipc_boost_count -= 1;
        }
        self.states[task] = TaskState::Running;
        self.running = Some(task);
        if self.validate() {
            Ok(Some(task))
        } else {
            Err(QueueError::CorruptQueue)
        }
    }

    fn check_task(&self, task: usize) -> Result<(), QueueError> {
        if task >= N {
            Err(QueueError::InvalidTask)
        } else {
            Ok(())
        }
    }
}

#[repr(align(16))]
#[allow(dead_code)]
struct TaskStack([u8; STACK_BYTES]);

#[used]
#[link_section = ".bss"]
static mut TASK_STACKS: [TaskStack; TASK_COUNT] =
    [const { TaskStack([0; STACK_BYTES]) }; TASK_COUNT];

#[used]
#[link_section = ".bss"]
static mut TASK_RSP: [u64; TASK_COUNT] = [0; TASK_COUNT];

#[used]
#[link_section = ".bss"]
static mut SCHEDULER_RSP: u64 = 0;

#[used]
#[link_section = ".bss"]
static mut CURRENT_TASK: usize = 0;

#[used]
#[link_section = ".bss"]
static mut TASK_RUNS: [u64; TASK_COUNT] = [0; TASK_COUNT];

#[used]
#[link_section = ".bss"]
static mut TASK_FINISHED: [bool; TASK_COUNT] = [false; TASK_COUNT];

#[used]
#[link_section = ".bss"]
static mut ROUND_ROBIN_TRACE: u64 = 0;

#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_CONTEXTS: [PreemptibleTaskContext; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { PreemptibleTaskContext::empty() }; PREEMPTIBLE_CONTEXT_CAPACITY];
#[repr(align(16))]
struct PreemptibleIdleStack {
    _bytes: [u8; PREEMPTION_STACK_BYTES],
}
#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_IDLE_STACK: PreemptibleIdleStack = PreemptibleIdleStack {
    _bytes: [0; PREEMPTION_STACK_BYTES],
};
#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_IDLE_CONTEXT_RSP: u64 = 0;
#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_IDLE_INTERRUPT_RSP: u64 = 0;
/// Runtime observations and injected-failure controls for one record-backed
/// CPL3 task. Keeping this state slot-indexed prevents a sibling task from
/// overwriting identity or lifecycle evidence during overlapping execution.
struct DynamicCpl3TaskState {
    timer_preemptions: AtomicU64,
    ipc_reclaim_fail_next: AtomicBool,
    ipc_reclaim_failure_observed: AtomicBool,
    generation: AtomicU64,
    reuse_generation: AtomicU64,
    process: AtomicU64,
    exit_status: AtomicU64,
    returned: AtomicBool,
}

const DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY: usize = 32;
const DYNAMIC_LAUNCH_CAPACITY: usize = PREEMPTIBLE_CONTEXT_CAPACITY - DYNAMIC_CPL3_TASK_SLOT;

#[derive(Clone, Copy, PartialEq, Eq)]
struct DynamicLaunch {
    reservation: TaskReservation,
    service_id: [u8; DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY],
    service_id_len: usize,
    service_role: crate::boot_manifest::ServiceRole,
}

struct DynamicLaunchTable<const N: usize> {
    entries: [Option<DynamicLaunch>; N],
}

impl<const N: usize> DynamicLaunchTable<N> {
    const fn new() -> Self {
        Self { entries: [None; N] }
    }

    fn can_register(
        &self,
        reservation: TaskReservation,
        service_id: &[u8],
        service_role: crate::boot_manifest::ServiceRole,
    ) -> bool {
        reservation.process() != 0
            && reservation.generation() != 0
            && (DYNAMIC_CPL3_TASK_SLOT..PREEMPTIBLE_CONTEXT_CAPACITY).contains(&reservation.slot())
            && valid_dynamic_service_id(service_id)
            && dynamic_service_role_matches_id(service_id, service_role)
            && !self.entries.iter().flatten().any(|entry| {
                entry.reservation.slot() == reservation.slot() || entry.reservation == reservation
            })
            && self.entries.iter().any(Option::is_none)
    }

    fn register(
        &mut self,
        reservation: TaskReservation,
        service_id: &[u8],
        service_role: crate::boot_manifest::ServiceRole,
    ) -> Result<(), ()> {
        if !self.can_register(reservation, service_id, service_role) {
            return Err(());
        }
        let Some(slot) = self.entries.iter_mut().find(|entry| entry.is_none()) else {
            return Err(());
        };
        let mut id = [0; DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY];
        id[..service_id.len()].copy_from_slice(service_id);
        *slot = Some(DynamicLaunch {
            reservation,
            service_id: id,
            service_id_len: service_id.len(),
            service_role,
        });
        Ok(())
    }

    fn for_task_slot(&self, task_slot: usize) -> Option<DynamicLaunch> {
        self.entries
            .iter()
            .flatten()
            .find(|entry| entry.reservation.slot() == task_slot)
            .copied()
    }

    fn remove(&mut self, reservation: TaskReservation) -> Result<DynamicLaunch, ()> {
        let index = self
            .entries
            .iter()
            .position(|entry| entry.is_some_and(|entry| entry.reservation == reservation))
            .ok_or(())?;
        self.entries[index].take().ok_or(())
    }

    fn validate(&self) -> bool {
        self.entries.iter().enumerate().all(|(index, entry)| {
            let Some(entry) = entry else {
                return true;
            };
            let valid_entry = entry.reservation.process() != 0
                && entry.reservation.generation() != 0
                && (DYNAMIC_CPL3_TASK_SLOT..PREEMPTIBLE_CONTEXT_CAPACITY)
                    .contains(&entry.reservation.slot())
                && (1..=DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY).contains(&entry.service_id_len)
                && valid_dynamic_service_id(&entry.service_id[..entry.service_id_len])
                && dynamic_service_role_matches_id(
                    &entry.service_id[..entry.service_id_len],
                    entry.service_role,
                );
            valid_entry
                && self.entries[index + 1..].iter().flatten().all(|other| {
                    other.reservation.slot() != entry.reservation.slot()
                        && other.reservation != entry.reservation
                })
        })
    }

    fn is_empty(&self) -> bool {
        self.entries.iter().all(Option::is_none)
    }
}

fn valid_dynamic_service_id(service_id: &[u8]) -> bool {
    !service_id.is_empty()
        && service_id.len() <= DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY
        && service_id[0].is_ascii_lowercase()
        && service_id.iter().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'.' || *byte == b'-'
        })
}

fn dynamic_service_role_matches_id(
    service_id: &[u8],
    role: crate::boot_manifest::ServiceRole,
) -> bool {
    use crate::boot_manifest::ServiceRole::{Application, Driver, Executive};
    match service_id {
        b"app.primary" | b"app.secondary" => role == Application,
        b"qexecd" => role == Executive,
        b"qdriver.ideal" | b"qdriver.alternate" => role == Driver,
        _ => false,
    }
}

fn dynamic_launch_table_self_test() -> Result<(), &'static str> {
    let first = TaskReservation {
        slot: DYNAMIC_CPL3_TASK_SLOT,
        generation: 3,
        process: (1u64 << 32) | 7,
    };
    let second = TaskReservation {
        slot: DYNAMIC_CPL3_TASK_SLOT + 1,
        generation: 9,
        process: (1u64 << 32) | 8,
    };
    let mut table = DynamicLaunchTable::<2>::new();
    if table
        .register(
            first,
            b"app.primary",
            crate::boot_manifest::ServiceRole::Application,
        )
        .is_err()
        || table
            .register(
                second,
                b"app.secondary",
                crate::boot_manifest::ServiceRole::Application,
            )
            .is_err()
        || !table.validate()
    {
        return Err("dynamic launch table did not retain two owner-keyed entries");
    }
    let first_entry = table
        .for_task_slot(first.slot())
        .ok_or("dynamic launch table lost the first task-slot lookup")?;
    let second_entry = table
        .for_task_slot(second.slot())
        .ok_or("dynamic launch table lost the second task-slot lookup")?;
    if first_entry.reservation != first
        || &first_entry.service_id[..first_entry.service_id_len] != b"app.primary"
        || first_entry.service_role != crate::boot_manifest::ServiceRole::Application
        || second_entry.reservation != second
        || &second_entry.service_id[..second_entry.service_id_len] != b"app.secondary"
        || second_entry.service_role != crate::boot_manifest::ServiceRole::Application
        || table
            .register(
                first,
                b"app.secondary",
                crate::boot_manifest::ServiceRole::Application,
            )
            .is_ok()
        || table
            .register(
                first,
                b"qexecd",
                crate::boot_manifest::ServiceRole::Application,
            )
            .is_ok()
        || table
            .register(
                first,
                b"qdriver.ideal",
                crate::boot_manifest::ServiceRole::Executive,
            )
            .is_ok()
        || table
            .register(
                TaskReservation {
                    generation: first.generation + 1,
                    ..first
                },
                b"app.stale",
                crate::boot_manifest::ServiceRole::Application,
            )
            .is_ok()
        || table
            .remove(TaskReservation {
                generation: first.generation + 1,
                ..first
            })
            .is_ok()
        || !table.validate()
    {
        return Err("dynamic launch table owner, duplicate-slot, or stale-generation check failed");
    }
    table
        .remove(first)
        .map_err(|_| "dynamic launch table could not remove the first owner")?;
    table
        .remove(second)
        .map_err(|_| "dynamic launch table could not remove the second owner")?;
    if table.for_task_slot(first.slot()).is_some()
        || table.for_task_slot(second.slot()).is_some()
        || !table.validate()
    {
        return Err("dynamic launch table retained a removed slot or invalid state");
    }
    table
        .register(
            first,
            b"qexecd",
            crate::boot_manifest::ServiceRole::Executive,
        )
        .map_err(|_| "dynamic launch table rejected a role-correct executive owner")?;
    table
        .register(
            second,
            b"qdriver.ideal",
            crate::boot_manifest::ServiceRole::Driver,
        )
        .map_err(|_| "dynamic launch table rejected a role-correct driver owner")?;
    let executive_entry = table
        .for_task_slot(first.slot())
        .ok_or("dynamic launch table lost its executive entry")?;
    let driver_entry = table
        .for_task_slot(second.slot())
        .ok_or("dynamic launch table lost its driver entry")?;
    if executive_entry.service_role != crate::boot_manifest::ServiceRole::Executive
        || driver_entry.service_role != crate::boot_manifest::ServiceRole::Driver
        || !table.validate()
    {
        return Err("dynamic launch table did not retain executive and driver roles");
    }
    table
        .remove(first)
        .map_err(|_| "dynamic launch table could not remove its executive owner")?;
    table
        .remove(second)
        .map_err(|_| "dynamic launch table could not remove its driver owner")?;
    if !table.is_empty() || !table.validate() {
        return Err("dynamic launch table retained a role-bound service entry");
    }
    Ok(())
}

fn dynamic_launch_for_slot(task_slot: usize) -> Option<DynamicLaunch> {
    PREEMPTIBLE_DYNAMIC_LAUNCHES.lock().for_task_slot(task_slot)
}

impl DynamicCpl3TaskState {
    const fn new() -> Self {
        Self {
            timer_preemptions: AtomicU64::new(0),
            ipc_reclaim_fail_next: AtomicBool::new(false),
            ipc_reclaim_failure_observed: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            reuse_generation: AtomicU64::new(0),
            process: AtomicU64::new(0),
            exit_status: AtomicU64::new(u64::MAX),
            returned: AtomicBool::new(false),
        }
    }
}

fn dynamic_cpl3_task_state_slot_self_test() -> Result<(), &'static str> {
    let first_slot = DYNAMIC_CPL3_TASK_SLOT;
    let second_slot = first_slot + 1;
    if second_slot >= PREEMPTIBLE_CONTEXT_CAPACITY {
        return Err("dynamic CPL3 state has no adjacent task slot for isolation check");
    }
    let first = &PREEMPTIBLE_DYNAMIC_TASK_STATES[first_slot];
    let second = &PREEMPTIBLE_DYNAMIC_TASK_STATES[second_slot];
    let (
        first_timer,
        first_fail_next,
        first_failure_observed,
        first_generation,
        first_reuse_generation,
        first_process,
        first_exit_status,
        first_returned,
        second_timer,
        second_fail_next,
        second_failure_observed,
        second_generation,
        second_reuse_generation,
        second_process,
        second_exit_status,
        second_returned,
    ) = (
        first.timer_preemptions.load(Ordering::Relaxed),
        first.ipc_reclaim_fail_next.load(Ordering::Relaxed),
        first.ipc_reclaim_failure_observed.load(Ordering::Relaxed),
        first.generation.load(Ordering::Relaxed),
        first.reuse_generation.load(Ordering::Relaxed),
        first.process.load(Ordering::Relaxed),
        first.exit_status.load(Ordering::Relaxed),
        first.returned.load(Ordering::Relaxed),
        second.timer_preemptions.load(Ordering::Relaxed),
        second.ipc_reclaim_fail_next.load(Ordering::Relaxed),
        second.ipc_reclaim_failure_observed.load(Ordering::Relaxed),
        second.generation.load(Ordering::Relaxed),
        second.reuse_generation.load(Ordering::Relaxed),
        second.process.load(Ordering::Relaxed),
        second.exit_status.load(Ordering::Relaxed),
        second.returned.load(Ordering::Relaxed),
    );

    first.timer_preemptions.store(11, Ordering::Relaxed);
    first.ipc_reclaim_fail_next.store(true, Ordering::Relaxed);
    first
        .ipc_reclaim_failure_observed
        .store(false, Ordering::Relaxed);
    first.generation.store(13, Ordering::Relaxed);
    first.reuse_generation.store(14, Ordering::Relaxed);
    first.process.store(15, Ordering::Relaxed);
    first.exit_status.store(16, Ordering::Relaxed);
    first.returned.store(true, Ordering::Relaxed);
    second.timer_preemptions.store(21, Ordering::Relaxed);
    second.ipc_reclaim_fail_next.store(false, Ordering::Relaxed);
    second
        .ipc_reclaim_failure_observed
        .store(true, Ordering::Relaxed);
    second.generation.store(23, Ordering::Relaxed);
    second.reuse_generation.store(24, Ordering::Relaxed);
    second.process.store(25, Ordering::Relaxed);
    second.exit_status.store(26, Ordering::Relaxed);
    second.returned.store(false, Ordering::Relaxed);

    let isolated = first.timer_preemptions.load(Ordering::Relaxed) == 11
        && first.ipc_reclaim_fail_next.load(Ordering::Relaxed)
        && !first.ipc_reclaim_failure_observed.load(Ordering::Relaxed)
        && first.generation.load(Ordering::Relaxed) == 13
        && first.reuse_generation.load(Ordering::Relaxed) == 14
        && first.process.load(Ordering::Relaxed) == 15
        && first.exit_status.load(Ordering::Relaxed) == 16
        && first.returned.load(Ordering::Relaxed)
        && second.timer_preemptions.load(Ordering::Relaxed) == 21
        && !second.ipc_reclaim_fail_next.load(Ordering::Relaxed)
        && second.ipc_reclaim_failure_observed.load(Ordering::Relaxed)
        && second.generation.load(Ordering::Relaxed) == 23
        && second.reuse_generation.load(Ordering::Relaxed) == 24
        && second.process.load(Ordering::Relaxed) == 25
        && second.exit_status.load(Ordering::Relaxed) == 26
        && !second.returned.load(Ordering::Relaxed);

    first
        .timer_preemptions
        .store(first_timer, Ordering::Relaxed);
    first
        .ipc_reclaim_fail_next
        .store(first_fail_next, Ordering::Relaxed);
    first
        .ipc_reclaim_failure_observed
        .store(first_failure_observed, Ordering::Relaxed);
    first.generation.store(first_generation, Ordering::Relaxed);
    first
        .reuse_generation
        .store(first_reuse_generation, Ordering::Relaxed);
    first.process.store(first_process, Ordering::Relaxed);
    first
        .exit_status
        .store(first_exit_status, Ordering::Relaxed);
    first.returned.store(first_returned, Ordering::Relaxed);
    second
        .timer_preemptions
        .store(second_timer, Ordering::Relaxed);
    second
        .ipc_reclaim_fail_next
        .store(second_fail_next, Ordering::Relaxed);
    second
        .ipc_reclaim_failure_observed
        .store(second_failure_observed, Ordering::Relaxed);
    second
        .generation
        .store(second_generation, Ordering::Relaxed);
    second
        .reuse_generation
        .store(second_reuse_generation, Ordering::Relaxed);
    second.process.store(second_process, Ordering::Relaxed);
    second
        .exit_status
        .store(second_exit_status, Ordering::Relaxed);
    second.returned.store(second_returned, Ordering::Relaxed);

    if !isolated {
        return Err("dynamic CPL3 task state fields alias across task slots");
    }
    unsafe {
        crate::serial_write("QOSys: dynamic CPL3 task-state slot isolation self-test passed; slots=4,5; generation_process_exit=distinct; timer_reclaim_return=distinct; prior_state=restored.\n");
    }
    Ok(())
}

#[used]
#[link_section = ".bss"]
#[no_mangle]
static PREEMPTIBLE_PROGRESS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
#[used]
#[link_section = ".bss"]
#[no_mangle]
static PREEMPTIBLE_DONE: [AtomicBool; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicBool::new(false) }; PREEMPTIBLE_CONTEXT_CAPACITY];
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_PROCESS_RUNTIME: SchedulerProcessRuntime = SchedulerProcessRuntime::new();
#[no_mangle]
static PREEMPTIBLE_KERNEL_ROOT: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_PREEMPTIBLE_NEXT_ROOT: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_CR3_SWITCHES: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_TASK_ROOTS_OBSERVED: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_PROCESS_MASK: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
static QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_CPL3_TIMER_FLAG_HHDM_ADDRESS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_TIMER_PREEMPTIONS: AtomicU64 = AtomicU64::new(0);
static G7_PROGRESS_SYSCALL_TRACE_COUNT: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_REJECTED_TASK_GENERATION: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_DYNAMIC_TASK_STATES: [DynamicCpl3TaskState; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { DynamicCpl3TaskState::new() }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_DYNAMIC_LAUNCHES: crate::sync::IrqSpinLock<
    DynamicLaunchTable<DYNAMIC_LAUNCH_CAPACITY>,
> = crate::sync::IrqSpinLock::new(DynamicLaunchTable::new());
static PREEMPTIBLE_G7_CROSS_PROCESS_IPC_VERIFIED: AtomicBool = AtomicBool::new(false);
static PREEMPTIBLE_CPL3_TASK_MASK: AtomicU64 = AtomicU64::new(0);
/// Minimum run granularity (2 ms) granted at most once after a voluntary IPC
/// dispatch so a stale pending APIC timer IRQ from the sender's quantum cannot
/// preempt a freshly woken receiver on its first user instruction.
const VOLUNTARY_MIN_QUANTUM_NS: u64 = 2_000_000;
static PREEMPTIBLE_VOLUNTARY_DISPATCH_NS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_VOLUNTARY_GRACE_ARMED: [AtomicBool; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicBool::new(false) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_LOOP_FRAMES: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_SIGNALS_SENT: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_SIGNAL_AT_RETURN: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(u64::MAX) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_RESUME_SYSCALLS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_EXIT_SYSCALLS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_PROCESS_TOKENS: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_CPL3_REAP_ORDER: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_REAP_TERMINATION_KIND: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_REAP_TERMINATION_STATUS: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_REAP_TERMINATION_VECTOR: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_REAP_TERMINATION_ERROR: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_REAP_TERMINATION_ADDRESS: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_REAP_TERMINATION_RIP: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_CPL3_EXIT_REAPED_MASK: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_CPL3_FIXTURE_RETURNED: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_IDLE_PROBE_COMPLETED: AtomicBool = AtomicBool::new(false);
// Retain the last coordinator wake-set comparison so failed boot fixtures can
// distinguish stale mask bits from missing waiters without logging in IRQ context.
static PREEMPTIBLE_IDLE_PROBE_LAST_EXPECTED_MASK: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_IDLE_PROBE_LAST_WOKEN_MASK: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_IDLE_PROBE_TASK0_STATE_WAIT_DIAG: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_IDLE_PROBE_TASK_STATE_DIAGS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];
static PREEMPTIBLE_IDLE_PROBE_TASK_OWNER_DIAGS: [AtomicU64; PREEMPTIBLE_CONTEXT_CAPACITY] =
    [const { AtomicU64::new(0) }; PREEMPTIBLE_CONTEXT_CAPACITY];

/// Keep the idle-probe diagnostic set consistent with scheduler wait cleanup.
/// The probe mask is only a boot-fixture observation; it must not outlive a
/// waiter that was cancelled or removed by process teardown.
fn retire_idle_probe_wait_bit(object: WaitObjectId, task: usize) {
    if object != IDLE_PROBE_WAIT_OBJECT
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || PREEMPTIBLE_IDLE_PROBE_COMPLETED.load(Ordering::Acquire)
        || task >= u64::BITS as usize
    {
        return;
    }
    PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.fetch_and(!(1_u64 << task), Ordering::AcqRel);
}

static PREEMPTIBLE_PROCESS_EXIT_REQUEST_DIAGS: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
static PREEMPTIBLE_PROCESS_EXIT_EVENT_SEQUENCE: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_PROCESS_EXIT_EVENTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

pub(crate) fn record_preemptible_process_exit_event(
    task: Option<usize>,
    process: Option<u64>,
    kind: u8,
    phase: u8,
) {
    let sequence = PREEMPTIBLE_PROCESS_EXIT_EVENT_SEQUENCE.fetch_add(1, Ordering::AcqRel) + 1;
    let task_code = task.map_or(0, |task| task.saturating_add(1).min(255) as u64);
    let process_slot = process.map_or(255, |process| process as u32 as u8) as u64;
    let event = ((sequence & 0xffff) << 48)
        | task_code
        | (process_slot << 8)
        | ((kind as u64) << 16)
        | ((phase as u64) << 24);
    PREEMPTIBLE_PROCESS_EXIT_EVENTS[sequence as usize % PREEMPTIBLE_PROCESS_EXIT_EVENTS.len()]
        .store(event, Ordering::Release);
}
static PREEMPTIBLE_IDLE_PROBE_LAST_CPL3_ACTIVE_MASK: AtomicU64 = AtomicU64::new(0);
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_REAP_REQUESTS: ReapRequestQueue<8> = ReapRequestQueue::new();
static PREEMPTIBLE_EXIT_FRAMES: [AtomicU64; PROCESS_REGISTRY_CAPACITY] =
    [const { AtomicU64::new(0) }; PROCESS_REGISTRY_CAPACITY];
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_SWITCHES: AtomicU64 = AtomicU64::new(0);
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_SCHEDULER_ERRORS: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_SCHEDULER_ERROR_FIRST_SITE: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_SCHEDULER_ERROR_LAST_SITE: AtomicU64 = AtomicU64::new(0);
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_TIMER_WAKEUPS: AtomicU64 = AtomicU64::new(0);
static PREEMPTIBLE_TIMEOUT_WAKEUPS: AtomicU64 = AtomicU64::new(0);
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_IDLE_TICKS: AtomicU64 = AtomicU64::new(0);
#[used]
#[link_section = ".bss"]
static PREEMPTIBLE_IDLE_WAKEUPS: AtomicU64 = AtomicU64::new(0);
#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_MAIN_RSP: u64 = 0;
#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_MAIN_FPU_STATE: FpuState = FpuState([0; 512]);
#[used]
#[link_section = ".bss"]
static mut PREEMPTIBLE_IDLE_FPU_STATE: FpuState = FpuState([0; 512]);
#[used]
#[link_section = ".bss"]
#[no_mangle]
static PREEMPTIBLE_FPU_ERRORS: AtomicU64 = AtomicU64::new(0);

macro_rules! record_preemptible_scheduler_error {
    () => {{
        let site = line!() as u64;
        PREEMPTIBLE_SCHEDULER_ERRORS.fetch_add(1, Ordering::Relaxed);
        let _ = PREEMPTIBLE_SCHEDULER_ERROR_FIRST_SITE.compare_exchange(
            0,
            site,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        PREEMPTIBLE_SCHEDULER_ERROR_LAST_SITE.store(site, Ordering::Release);
    }};
}

#[no_mangle]
pub static QOSYS_PREEMPTIVE_ACTIVE: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS: AtomicU64 = AtomicU64::new(0);
#[no_mangle]
pub static QOSYS_PREEMPTION_TICK_TARGET: u64 = PREEMPTION_TICK_TARGET;

global_asm!(
    ".global qosys_context_switch",
    "qosys_context_switch:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov qword ptr [rdi], rsp",
    "mov rsp, rsi",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
    ".global qosys_voluntary_switch",
    "qosys_voluntary_switch:",
    // System V args: rdi=old_rsp_ptr, rsi=old_fpu_ptr, rdx=next_rsp_tagged,
    // rcx=next_fpu_ptr, r8=next_cr3. Caller holds IF=0 and has updated
    // PREEMPTIBLE_CONTEXTS[current].resume_mode = 0, FPU pointer, and entry stack.
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov qword ptr [rdi], rsp",
    "fxsave64 [rsi]",
    "fxrstor64 [rcx]",
    "mov r13, rdx",
    "mov rax, rdx",
    "and rax, -4",
    "mov rsp, rax",
    "mov rax, cr3",
    "cmp rax, r8",
    "je .Lqosys_vol_same_cr3",
    "mov cr3, r8",
    ".Lqosys_vol_same_cr3:",
    "test r13, 1",
    "jnz .Lqosys_vol_restore_iret",
    "test r13, 2",
    "jnz .Lqosys_vol_restore_task_sti",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
    ".Lqosys_vol_restore_task_sti:",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "sti",
    "ret",
    ".Lqosys_vol_restore_iret:",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop r11",
    "pop r10",
    "pop r9",
    "pop r8",
    "pop rdi",
    "pop rsi",
    "pop rbp",
    "pop rdx",
    "pop rcx",
    "pop rbx",
    "pop rax",
    "iretq",
    ".global qosys_context_switch_with_fpu_marker",
    "qosys_context_switch_with_fpu_marker:",
    // Stack is aligned for the nested context-switch call. Preserve RBX per ABI.
    "push rbx",
    "movd xmm0, ecx",
    "fxsave64 [rdx]",
    "call qosys_context_switch",
    "movd eax, xmm0",
    "pop rbx",
    "ret",
    ".global qosys_scheduler_task_trampoline",
    "qosys_scheduler_task_trampoline:",
    "call qosys_scheduler_task_bootstrap",
    "ud2",
    ".global qosys_preemptible_task_trampoline",
    "qosys_preemptible_task_trampoline:",
    "call qosys_preemptible_fpu_restore_current",
    "call qosys_preemptible_task_bootstrap",
    "ud2",
    ".global qosys_preemptible_idle_trampoline",
    "qosys_preemptible_idle_trampoline:",
    "call qosys_preemptible_idle_bootstrap",
    "ud2",
    ".global qosys_preemptible_fpu_restore_current",
    "qosys_preemptible_fpu_restore_current:",
    "mov rax, qword ptr [rip + QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS]",
    "fxrstor64 [rax]",
    "ret",
    ".global qosys_preemptible_task_run",
    "qosys_preemptible_task_run:",
    // rdi=task id, esi=task-specific XMM0 marker. This integer-only loop
    // keeps a 128-bit XMM0 pattern live across interrupts and checks all lanes.
    "mov r9, rdi",
    "mov r10d, esi",
    "movd xmm0, esi",
    "lea r8, [rip + PREEMPTIBLE_PROGRESS]",
    "lea rcx, [rip + QOSYS_TIMER_TICKS]",
    ".Lqosys_preemptible_task_loop:",
    "movd xmm1, r10d",
    "pcmpeqd xmm1, xmm0",
    "pmovmskb eax, xmm1",
    "cmp eax, 0xffff",
    "je .Lqosys_preemptible_fpu_ok",
    "lock inc qword ptr [rip + PREEMPTIBLE_FPU_ERRORS]",
    ".Lqosys_preemptible_fpu_ok:",
    "lock inc qword ptr [r8 + r9*8]",
    // Keep each process alive until every suspended CPL3 fixture has returned.
    "cmp qword ptr [rip + QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE], 0",
    "jne .Lqosys_preemptible_task_loop",
    "mov rax, qword ptr [rcx]",
    "cmp rax, qword ptr [rip + QOSYS_PREEMPTION_TICK_TARGET]",
    "jae .Lqosys_preemptible_task_done",
    ".Lqosys_preemptible_task_wait:",
    "pause",
    "jmp .Lqosys_preemptible_task_loop",
    ".Lqosys_preemptible_task_done:",
    "push r9",
    "call qosys_preemptible_task_request_exit",
    "pop r9",
    "lea rax, [rip + PREEMPTIBLE_DONE]",
    "mov byte ptr [rax + r9], 1",
    ".Lqosys_preemptible_task_halt:",
    "sti",
    "hlt",
    "jmp .Lqosys_preemptible_task_halt",
);

unsafe extern "C" {
    fn qosys_context_switch(old_rsp: *mut u64, new_rsp: u64);
    fn qosys_voluntary_switch(
        old_rsp: *mut u64,
        old_fpu: *mut u8,
        next_rsp_tagged: u64,
        next_fpu: *const u8,
        next_cr3: u64,
    );
    fn qosys_context_switch_with_fpu_marker(
        old_rsp: *mut u64,
        new_rsp: u64,
        fpu_state: *mut FpuState,
        marker: u32,
    ) -> u32;
    fn qosys_scheduler_task_trampoline() -> !;
    fn qosys_preemptible_task_trampoline() -> !;
    fn qosys_preemptible_idle_trampoline() -> !;
    fn qosys_preemptible_task_run(task: usize, marker: u32) -> !;
}

#[no_mangle]
pub extern "C" fn qosys_preemptible_task_request_exit() {
    unsafe {
        let saved_flags: u64;
        asm!("pushfq; pop {}; cli", out(reg) saved_flags, options(nomem));
        let runtime = PREEMPTIBLE_PROCESS_RUNTIME.get_mut();
        if let Err(error) = runtime.request_current_process_exit() {
            record_preemptible_scheduler_error!();
            let error_code = match error {
                ProcessError::Stale => 1,
                ProcessError::NoSpace => 2,
                ProcessError::ProcessNotActive => 3,
                ProcessError::ProcessNotExiting => 4,
                ProcessError::ProcessNotQuiescent => 5,
                ProcessError::SchedulerQueueInvalid => 6,
                ProcessError::InvalidAddressSpaceRoot => 7,
                ProcessError::AddressSpaceAlreadyAttached => 8,
                ProcessError::AddressSpaceNotAttached => 9,
                ProcessError::AddressSpaceStillAttached => 10,
                ProcessError::Capability(_) => 11,
                ProcessError::TaskCapacityExhausted => 12,
                ProcessError::StaleTaskToken => 13,
            };
            let current_task = runtime.current_task().map_or(u64::MAX, |task| task as u64);
            let current_process = runtime
                .queue
                .current_process()
                .map_or(0, |(_, process)| process);
            let process_state = match runtime.process_state(current_process) {
                Ok(ProcessState::Active) => 1,
                Ok(ProcessState::ExitPending) => 2,
                Ok(ProcessState::Exiting) => 3,
                Ok(ProcessState::Zombie) => 4,
                Err(_) => 0,
            };
            crate::serial_write("QOSys: deferred process exit request rejected; error_code=");
            crate::serial_write_u64(error_code);
            crate::serial_write("; current_task=");
            crate::serial_write_u64(current_task);
            crate::serial_write("; current_process=");
            crate::serial_write_u64(current_process);
            crate::serial_write("; process_state=");
            crate::serial_write_u64(process_state);
            crate::serial_write(".\n");
        }
        if saved_flags & (1 << 9) != 0 {
            asm!("sti", options(nomem, nostack));
        }
    }
}

/// Enable the legacy x87/SSE context format used by the preemptive scheduler.
/// AVX state is deliberately disabled until an XSAVE-based context contract exists.
pub unsafe fn initialize_fpu_context_switching() -> Result<(), &'static str> {
    let features = core::arch::x86_64::__cpuid(1);
    const FXSR: u32 = 1 << 24;
    const SSE: u32 = 1 << 25;
    const SSE2: u32 = 1 << 26;
    if features.edx & (FXSR | SSE | SSE2) != (FXSR | SSE | SSE2) {
        return Err("CPU lacks required FXSR/SSE/SSE2 support");
    }

    let mut cr0: u64;
    asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
    cr0 &= !((1 << 2) | (1 << 3)); // clear EM and TS
    cr0 |= (1 << 1) | (1 << 5); // set MP and native x87 exception reporting
    asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack, preserves_flags));

    let mut cr4: u64;
    asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
    cr4 |= 1 << 9; // OSFXSR: FXSAVE/FXRSTOR include XMM and MXCSR state.
    cr4 &= !((1 << 18) | (1 << 10)); // No AVX/XSAVE state or #XF handler yet.
    asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack, preserves_flags));
    asm!("fninit", options(nomem, nostack));
    let default_mxcsr = 0x1f80_u32;
    asm!("ldmxcsr [{}]", in(reg) &default_mxcsr, options(readonly, nostack, preserves_flags));
    Ok(())
}

/// Exercise FIFO dispatch plus NEW/READY/RUNNING/BLOCKED/FINISHED transitions,
/// including invalid duplicate transitions and wake from an idle queue.
pub fn queue_self_test() -> Result<(), &'static str> {
    task_reservation_self_test()?;
    user_endpoint_registry_self_test()?;
    let mut queue = RunQueue::<3>::new();
    let mut waits = WaitTable::<3, MAX_WAIT_OBJECTS>::new();
    let event_a = waits
        .create_object()
        .map_err(|_| "scheduler wait table failed to allocate wait object A")?;
    let event_b = waits
        .create_object()
        .map_err(|_| "scheduler wait table failed to allocate wait object B")?;
    if !queue.validate()
        || queue.dispatch() != Ok(None)
        || queue.wake(0) != Err(QueueError::InvalidTransition)
    {
        return Err("scheduler queue did not start empty or reject invalid wake");
    }
    queue
        .enqueue_new(0)
        .map_err(|_| "scheduler queue rejected task 0 admission")?;
    if queue.enqueue_new(0) != Err(QueueError::InvalidTransition) {
        return Err("scheduler queue admitted a duplicate task");
    }
    queue
        .enqueue_new(1)
        .map_err(|_| "scheduler queue rejected task 1 admission")?;
    queue
        .enqueue_new(2)
        .map_err(|_| "scheduler queue rejected task 2 admission")?;

    let mut trace = 0_u64;
    let mut selected = queue
        .dispatch()
        .map_err(|_| "scheduler queue initial dispatch failed")?;
    if selected != Some(0) || queue.dispatch() != Err(QueueError::AlreadyRunning) {
        return Err("scheduler queue violated initial FIFO dispatch");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    selected = queue
        .yield_current()
        .map_err(|_| "scheduler queue yield transition failed")?;
    if selected != Some(1) {
        return Err("scheduler queue did not rotate to task 1");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    selected = waits
        .block_current(&mut queue, event_a)
        .map_err(|_| "scheduler queue block transition failed")?;
    if selected != Some(2) {
        return Err("scheduler queue did not dispatch task 2 after block");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    if waits.wake_one(&mut queue, event_b) != Ok(None)
        || waits.destroy_object(event_a) != Err(QueueError::WaitObjectBusy)
    {
        return Err("scheduler wait objects crossed queues or destroyed a busy object");
    }
    if waits.wake_one(&mut queue, event_a) != Ok(Some(1))
        || waits.take_completion(1)
            != Ok(Some(WaitCompletion {
                object: event_a,
                reason: WaitReason::Signaled,
            }))
        || !waits.validate(&queue)
    {
        return Err("scheduler wait object failed to wake its matching blocked task");
    }
    if queue.wake(1) != Err(QueueError::InvalidTransition) {
        return Err("scheduler queue admitted a duplicate wake");
    }
    selected = queue
        .yield_current()
        .map_err(|_| "scheduler queue second yield failed")?;
    if selected != Some(0) {
        return Err("scheduler queue failed FIFO ordering after wake");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    selected = queue
        .finish_current()
        .map_err(|_| "scheduler queue finish transition failed")?;
    if selected != Some(1) {
        return Err("scheduler queue failed to resume task 1 after task 0 finished");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    selected = queue
        .finish_current()
        .map_err(|_| "scheduler queue second finish transition failed")?;
    if selected != Some(2) {
        return Err("scheduler queue failed to resume task 2 after task 1 finished");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    if waits
        .block_current(&mut queue, event_a)
        .map_err(|_| "scheduler queue idle block transition failed")?
        .is_some()
        || queue.current().is_some()
    {
        return Err("scheduler queue did not enter idle state when all tasks blocked");
    }
    if waits.wake_one(&mut queue, event_a) != Ok(Some(2)) {
        return Err("scheduler wait object did not wake from idle");
    }
    selected = queue
        .dispatch()
        .map_err(|_| "scheduler queue failed dispatch after idle wake")?;
    if selected != Some(2) {
        return Err("scheduler queue selected the wrong task after idle wake");
    }
    if waits.take_completion(2)
        != Ok(Some(WaitCompletion {
            object: event_a,
            reason: WaitReason::Signaled,
        }))
    {
        return Err("scheduler task missed its one-shot signal completion");
    }
    trace = trace * 10 + selected.unwrap() as u64 + 1;
    if queue
        .finish_current()
        .map_err(|_| "scheduler queue final finish transition failed")?
        .is_some()
        || trace != 1_231_233
        || !queue.validate()
        || !waits.validate(&queue)
        || (0..3).any(|task| queue.state(task) != Ok(TaskState::Finished))
        || queue.wake(1) != Err(QueueError::InvalidTransition)
        || queue.state(3) != Err(QueueError::InvalidTask)
    {
        return Err("scheduler queue final states or deterministic trace mismatch");
    }
    waits
        .destroy_object(event_a)
        .map_err(|_| "scheduler wait object A did not destroy after its queue drained")?;
    waits
        .destroy_object(event_b)
        .map_err(|_| "scheduler wait object B did not destroy when empty")?;
    let replacement = waits
        .create_object()
        .map_err(|_| "scheduler wait table failed to reuse an empty object slot")?;
    if replacement.slot != event_a.slot
        || replacement.generation == event_a.generation
        || waits.wake_one(&mut queue, event_a) != Err(QueueError::StaleWaitObject)
    {
        return Err("scheduler wait object generation did not reject a stale handle");
    }
    let mut remaining_objects = [replacement; MAX_WAIT_OBJECTS - 1];
    for object in &mut remaining_objects {
        *object = waits
            .create_object()
            .map_err(|_| "scheduler wait-object registry filled before its fixed capacity")?;
    }
    if waits.create_object() != Err(QueueError::WaitObjectFull) {
        return Err("scheduler wait-object registry did not fail closed at capacity");
    }
    wait_object_fifo_self_test()?;
    wait_object_cancel_self_test()?;
    wait_object_exit_self_test()?;
    wait_object_timeout_self_test()?;
    Ok(())
}

fn user_endpoint_registry_self_test() -> Result<(), &'static str> {
    let mut reclaim_runtime = ProcessTaskRuntime::<1, 1, 1, 1, 1, 1>::new();
    for index in 0..crate::ipc::USER_IPC_QUEUE_DEPTH {
        let frame = 0x8000 + (index as u64) * crate::vm_layout::PAGE_SIZE;
        if !reclaim_runtime.defer_ipc_payload_reclaim(
            crate::ipc::FramePayload::single_frame_self_test_payload(frame),
        ) {
            return Err("IPC deferred-reclaim fixture could not fill its bounded retry queue");
        }
    }
    let over_capacity =
        reclaim_runtime.defer_ipc_payload_reclaim(crate::ipc::FramePayload::empty());
    let capacity_after_injected_failures =
        reclaim_runtime.retry_deferred_ipc_payload_reclaims(|_| Err(()));
    let capacity_after_retry = reclaim_runtime.retry_deferred_ipc_payload_reclaims(|_| Ok(()));
    let pending_after_retry = reclaim_runtime
        .deferred_ipc_payload_reclaims
        .iter()
        .any(Option::is_some);
    if over_capacity
        || capacity_after_injected_failures
        || !capacity_after_retry
        || pending_after_retry
    {
        return Err("IPC deferred-reclaim capacity or retry ownership invariant failed");
    }

    let mut runtime = ProcessTaskRuntime::<2, 2, 4, 2, 1, 1>::new();
    let receiver = runtime
        .create_process()
        .map_err(|_| "IPC endpoint registry could not create receiver process")?;
    let sender = runtime
        .create_process()
        .map_err(|_| "IPC endpoint registry could not create sender process")?;
    let (send_handle, receive_handle, generation) = runtime
        .admit_ipc_endpoint(0x5150, receiver, sender, receiver)
        .map_err(|_| {
            "IPC endpoint registry could not atomically admit distinct send/receive capabilities"
        })?;
    if generation == 0
        || runtime.ipc_endpoint_receiver(0x5150) != Ok(receiver)
        || runtime.resolve_ipc_endpoint(sender, send_handle, crate::capability::RIGHT_SEND)
            != Ok((0x5150, receiver))
        || runtime.resolve_ipc_endpoint(sender, send_handle, crate::capability::RIGHT_RECEIVE)
            != Err(ProcessError::Capability(
                crate::capability::CapabilityError::AccessDenied,
            ))
        || runtime.resolve_ipc_endpoint(receiver, receive_handle, crate::capability::RIGHT_RECEIVE)
            != Ok((0x5150, receiver))
        || runtime.resolve_ipc_endpoint(receiver, receive_handle, crate::capability::RIGHT_SEND)
            != Err(ProcessError::Capability(
                crate::capability::CapabilityError::AccessDenied,
            ))
        || runtime.ipc_endpoint_queue(0x5150).map(|queue| queue.len()) != Ok(0)
        || runtime.register_ipc_endpoint(0x5150, receiver)
            != Err(crate::ipc::EndpointRegistryError::Duplicate)
    {
        return Err(
            "IPC endpoint admission, distinct process rights, identity, or duplicate check failed",
        );
    }
    let transferable_rights = crate::capability::RIGHT_TRANSFER
        | crate::capability::RIGHT_READ_RESULT
        | crate::capability::RIGHT_CLOSE;
    runtime
        .processes
        .create_object(sender, 0x5151, transferable_rights)
        .map_err(|_| "IPC send transaction could not create transferable object")?;
    let moving_handle = runtime
        .processes
        .open_handle(sender, 0x5151, transferable_rights)
        .map_err(|_| "IPC send transaction could not open transferable handle")?;
    let invalid_rights_failure = runtime.send_ipc_message(
        sender,
        send_handle,
        crate::ipc::FramePayload::empty(),
        &[(moving_handle, crate::capability::RIGHT_READ_RESULT)],
    );
    if !matches!(
        invalid_rights_failure,
        Err(crate::ipc::ServiceSendFailure {
            payload,
            error: crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                crate::capability::CapabilityError::Invalid,
            )),
        }) if payload.is_empty()
    ) || runtime
        .processes
        .resolve(sender, moving_handle, crate::capability::RIGHT_TRANSFER)
        != Ok(0x5151)
        || runtime.ipc_endpoint_queue(0x5150).map(|queue| queue.len()) != Ok(0)
    {
        return Err("invalid IPC transfer rights changed authority or queue state");
    }
    let mut fillers = 0;
    while fillers < crate::ipc::USER_IPC_QUEUE_DEPTH {
        let message =
            crate::ipc::ServiceMessage::new(sender, crate::ipc::FramePayload::empty(), &[])
                .map_err(|_| "IPC endpoint queue self-test could not construct filler")?;
        runtime
            .ipc_endpoint_queue_mut(0x5150)
            .map_err(|_| "IPC endpoint registry lost a registered queue")?
            .enqueue(message)
            .map_err(|_| "IPC endpoint queue self-test rejected a valid filler")?;
        fillers += 1;
    }
    let full_failure = runtime.send_ipc_message(
        sender,
        send_handle,
        crate::ipc::FramePayload::empty(),
        &[(
            moving_handle,
            transferable_rights & !crate::capability::RIGHT_TRANSFER,
        )],
    );
    if !matches!(
        full_failure,
        Err(crate::ipc::ServiceSendFailure {
            payload,
            error: crate::ipc::ServiceSendError::Queue(crate::ipc::IpcError::Full),
        }) if payload.is_empty()
    ) || runtime
        .processes
        .resolve(sender, moving_handle, crate::capability::RIGHT_TRANSFER)
        != Ok(0x5151)
        || runtime.ipc_endpoint_queue(0x5150).map(|queue| queue.len())
            != Ok(crate::ipc::USER_IPC_QUEUE_DEPTH)
    {
        return Err("full IPC queue mutated sender capability or queue state");
    }
    while runtime
        .ipc_endpoint_queue_mut(0x5150)
        .map_err(|_| "IPC endpoint registry lost its queue during drain")?
        .dequeue()
        .is_some()
    {}
    runtime
        .send_ipc_message(
            sender,
            send_handle,
            crate::ipc::FramePayload::empty(),
            &[(
                moving_handle,
                transferable_rights & !crate::capability::RIGHT_TRANSFER,
            )],
        )
        .map_err(|_| "IPC send transaction failed after queue and rights preflight")?;
    let pending_token = runtime
        .ipc_endpoint_queue(0x5150)
        .map_err(|_| "IPC endpoint registry lost committed message")?
        .front()
        .and_then(|message| message.handles().first().copied())
        .ok_or("IPC send transaction did not publish transferred handle")?;
    if runtime
        .processes
        .resolve(sender, moving_handle, crate::capability::RIGHT_CLOSE)
        != Err(ProcessError::Capability(
            crate::capability::CapabilityError::Stale,
        ))
        || runtime.processes.resolve(
            receiver,
            pending_token,
            crate::capability::RIGHT_READ_RESULT,
        ) != Err(ProcessError::Capability(
            crate::capability::CapabilityError::Pending,
        ))
    {
        return Err("IPC send did not revoke sender token or keep receiver token pending");
    }
    let message = runtime
        .ipc_endpoint_queue_mut(0x5150)
        .map_err(|_| "IPC endpoint registry lost committed message")?
        .dequeue()
        .ok_or("IPC endpoint queue lost its committed message")?;
    runtime
        .processes
        .activate_pending(receiver, message.handles())
        .map_err(|_| "IPC receive-side pending handle could not be activated")?;
    if runtime.processes.resolve(
        receiver,
        pending_token,
        crate::capability::RIGHT_READ_RESULT,
    ) != Ok(0x5151)
        || runtime
            .ipc_endpoint_queue(0x5150)
            .map(|queue| queue.validate())
            != Ok(true)
        || runtime.ipc_endpoints.unregister(0x5150).is_err()
        || runtime.ipc_endpoint_receiver(0x5150) != Err(crate::ipc::EndpointRegistryError::Stale)
    {
        return Err("IPC queue dequeue, handle activation, or endpoint retirement failed");
    }
    Ok(())
}

fn task_reservation_self_test() -> Result<(), &'static str> {
    let mut runtime = ProcessTaskRuntime::<2, 1, 1, 2, 1>::new();
    let owner = runtime
        .create_process()
        .map_err(|_| "task-slot test could not create owner process")?;
    let peer = runtime
        .create_process()
        .map_err(|_| "task-slot test could not create peer process")?;

    let first = runtime
        .reserve_task(owner)
        .map_err(|_| "task-slot test could not reserve first slot")?;
    if first.slot() != 0
        || first.process() != owner
        || runtime.process_tasks_quiescent(owner) != Ok(false)
        || runtime.dispatch_next() != Ok(None)
        || runtime.commit_task(peer, first) != Err(ProcessError::StaleTaskToken)
        || !runtime.validate()
    {
        return Err("task-slot reservation leaked across process ownership");
    }
    if runtime.commit_task(owner, first) != Ok(0)
        || runtime.commit_task(owner, first) != Err(ProcessError::StaleTaskToken)
    {
        return Err("task-slot commit was not single-use and generation checked");
    }

    let abandoned = runtime
        .reserve_task(peer)
        .map_err(|_| "task-slot test could not reserve peer slot")?;
    if abandoned.slot() != 1
        || runtime.reserve_task(owner) != Err(ProcessError::TaskCapacityExhausted)
        || runtime.abort_task(peer, abandoned).is_err()
        || runtime.abort_task(peer, abandoned) != Err(ProcessError::StaleTaskToken)
    {
        return Err("task-slot exhaustion or abort semantics failed");
    }
    let reused = runtime
        .reserve_task(peer)
        .map_err(|_| "task-slot test could not reuse aborted slot")?;
    if reused.slot() != abandoned.slot()
        || reused == abandoned
        || runtime.commit_task(peer, abandoned) != Err(ProcessError::StaleTaskToken)
        || runtime.commit_task(peer, reused) != Ok(1)
        || !runtime.validate()
    {
        return Err("aborted task-slot generation was reused or stale token was accepted");
    }

    if runtime.dispatch_next() != Ok(Some(0))
        || runtime.finish_current() != Ok(Some(1))
        || runtime.finish_current() != Ok(None)
        || runtime.process_tasks_quiescent(owner) != Ok(true)
        || runtime.process_tasks_quiescent(peer) != Ok(true)
        || !runtime.validate()
    {
        return Err("committed task slots did not retain process-owned scheduler lifecycle");
    }

    let mut generation_exhaustion = RunQueue::<1>::new();
    generation_exhaustion.generations[0] = u32::MAX;
    let last_generation = generation_exhaustion
        .reserve_process_task(7)
        .map_err(|_| "task-slot test could not reserve final generation")?;
    if generation_exhaustion
        .abort_process_task(last_generation)
        .is_err()
        || generation_exhaustion.state(0) != Ok(TaskState::Retired)
        || generation_exhaustion.reserve_process_task(7) != Err(QueueError::TaskCapacityExhausted)
        || generation_exhaustion.commit_process_task(last_generation)
            != Err(QueueError::StaleTaskToken)
        || !generation_exhaustion.validate()
    {
        return Err("task-slot generation wrap did not retire the slot safely");
    }
    Ok(())
}

fn graph_channel_object_id(channel_id: &[u8]) -> Option<u64> {
    match channel_id {
        b"primary-submit" => Some(0x5151_5147_0000_0101),
        b"primary-result" => Some(0x5151_5147_0000_0102),
        b"secondary-submit" => Some(0x5151_5147_0000_0103),
        b"secondary-result" => Some(0x5151_5147_0000_0104),
        b"ideal-submit" => Some(0x5151_5147_0000_0105),
        b"ideal-result" => Some(0x5151_5147_0000_0106),
        b"alternate-submit" => Some(0x5151_5147_0000_0107),
        b"alternate-result" => Some(0x5151_5147_0000_0108),
        _ => None,
    }
}

fn graph_channel_capability_admission_self_test() -> Result<(), &'static str> {
    let graph_path = b"/boot/qosys-boot-graph.v0";
    let graph_length = crate::vfs::file_len(graph_path)
        .map_err(|_| "graph-channel test could not find the boot policy")?;
    let mut graph_bytes = [0u8; 2048];
    if graph_length == 0
        || graph_length > graph_bytes.len()
        || crate::vfs::read_file(graph_path, 0, &mut graph_bytes[..graph_length])
            .map_err(|_| "graph-channel test could not read the boot policy")?
            != graph_length
    {
        return Err("graph-channel test read an invalid boot policy length");
    }
    let graph = crate::boot_manifest::BootServiceGraph::parse(&graph_bytes[..graph_length])
        .map_err(|_| "graph-channel test rejected the boot policy")?;
    if graph.generation() == 0 || graph.services().count() != 5 || graph.channels().count() != 8 {
        return Err("graph-channel test found an unexpected generation or topology size");
    }

    // This isolated kernel self-test maps graph service names to temporary
    // process tokens. It exercises runtime capability materialization and
    // teardown, not scheduled service processes or application execution.
    let mut service_ids: [&[u8]; 5] = [&[]; 5];
    let mut service_processes = [0u64; 5];
    let mut runtime = ProcessTaskRuntime::<5, 11, 45, 16, MAX_WAIT_OBJECTS, 8>::new();
    for (index, service) in graph.services().enumerate() {
        service_ids[index] = service.id;
        service_processes[index] = runtime
            .create_process()
            .map_err(|_| "graph-channel test could not create a service owner token")?;
        runtime
            .spawn_task(service_processes[index], index)
            .map_err(|_| "graph-channel test could not create an owner task")?;
    }
    if runtime.dispatch_next() != Ok(Some(0)) {
        return Err("graph-channel test could not dispatch its temporary owner task set");
    }
    for task in 0..service_processes.len() {
        let expected_next = (task + 1 < service_processes.len()).then_some(task + 1);
        if runtime.finish_current() != Ok(expected_next) {
            return Err("graph-channel test owner tasks did not finish in FIFO order");
        }
    }
    let process_for_service = |service_id: &[u8]| {
        service_ids
            .iter()
            .position(|candidate| *candidate == service_id)
            .map(|index| service_processes[index])
    };
    let mut admitted: [Option<(u64, u64, u64, u32)>; 8] = [None; 8];
    for (index, channel) in graph.channels().enumerate() {
        let object_id = graph_channel_object_id(channel.id)
            .ok_or("graph-channel test found an unmapped channel identity")?;
        let sender = process_for_service(channel.sender)
            .ok_or("graph-channel sender has no temporary service owner")?;
        let receiver = process_for_service(channel.receiver)
            .ok_or("graph-channel receiver has no temporary service owner")?;
        if sender == receiver
            || admitted[..index]
                .iter()
                .flatten()
                .any(|(prior_id, _, _, _)| *prior_id == object_id)
        {
            return Err("graph-channel test found a self-edge or duplicate endpoint identity");
        }
        let (send_handle, receive_handle, generation) = runtime
            .admit_ipc_endpoint(object_id, sender, sender, receiver)
            .map_err(|_| "graph channel could not create least-right endpoint handles")?;
        if generation == 0
            || runtime.ipc_endpoint_receiver(object_id) != Ok(receiver)
            || runtime.resolve_ipc_endpoint(sender, send_handle, crate::capability::RIGHT_SEND)
                != Ok((object_id, receiver))
            || runtime.resolve_ipc_endpoint(sender, send_handle, crate::capability::RIGHT_RECEIVE)
                != Err(ProcessError::Capability(
                    crate::capability::CapabilityError::AccessDenied,
                ))
            || runtime.resolve_ipc_endpoint(
                receiver,
                receive_handle,
                crate::capability::RIGHT_RECEIVE,
            ) != Ok((object_id, receiver))
            || runtime.resolve_ipc_endpoint(receiver, receive_handle, crate::capability::RIGHT_SEND)
                != Err(ProcessError::Capability(
                    crate::capability::CapabilityError::AccessDenied,
                ))
            || runtime
                .ipc_endpoint_queue(object_id)
                .map(|queue| queue.len())
                != Ok(0)
        {
            return Err("graph-derived endpoint identity or least-right grant failed");
        }
        admitted[index] = Some((object_id, send_handle, receive_handle, generation));
    }
    if graph.channels().count() != admitted.iter().flatten().count() {
        return Err("graph-channel runtime did not materialize every declared edge");
    }
    for endpoint in admitted.iter().flatten() {
        if runtime
            .ipc_endpoint_queue(endpoint.0)
            .map_err(|_| "graph-channel endpoint disappeared before drain")?
            .len()
            != 0
            || runtime.unregister_ipc_endpoint(endpoint.0).is_err()
        {
            return Err("graph-channel endpoint could not be drained and retired");
        }
    }
    for process in service_processes {
        runtime
            .begin_exit_with_teardown(process)
            .map_err(|_| "temporary graph service owner did not enter teardown")?;
        let mut frames = crate::BootFrameManager;
        runtime
            .reap_exit(process, &mut frames)
            .map_err(|_| "temporary graph service owner handles could not be drained")?;
        runtime
            .release_zombie(process)
            .map_err(|_| "temporary graph service owner zombie was not released")?;
        if runtime.release_finished_task_slots(process) != Ok(1) {
            return Err("temporary graph owner task slot was not released after process reap");
        }
        if runtime.process_state(process) != Err(ProcessError::Stale) {
            return Err("temporary graph service owner token remained valid after cleanup");
        }
    }
    if !runtime.validate() {
        return Err("isolated graph-channel runtime failed final invariant validation");
    }
    unsafe {
        crate::serial_write("QOSys: G7 graph-channel capability admission self-test passed; source=boot_graph; service_owner_tokens=5_temporary; declared_channels=8; endpoint_objects=unique; grants=sender_SEND_receiver_RECEIVE; wrong_rights=refused; queues=drained; endpoints=retired; owner_tokens=invalidated; service_scheduling=not_tested.\n");
    }
    Ok(())
}

fn process_registry_capacity_self_test() -> Result<(), &'static str> {
    let mut runtime = LiveProcessTaskRuntime::new();
    let mut processes = [0u64; PROCESS_REGISTRY_CAPACITY];
    for process in &mut processes {
        *process = runtime
            .create_process()
            .map_err(|_| "process-registry test could not fill its configured capacity")?;
    }
    if runtime.create_process() != Err(ProcessError::NoSpace)
        || processes
            .iter()
            .enumerate()
            .any(|(index, token)| *token as u32 as usize != index)
    {
        return Err(
            "process registry did not fail closed at its configured generation-token capacity",
        );
    }

    let mut reservations = [None; PROCESS_REGISTRY_CAPACITY];
    for (index, process) in processes.iter().copied().enumerate() {
        reservations[index] = Some(
            runtime
                .reserve_task(process)
                .map_err(|_| "process-registry test could not reserve a task for each process")?,
        );
    }
    let mut task_slots = [usize::MAX; PROCESS_REGISTRY_CAPACITY];
    for (index, process) in processes.iter().copied().enumerate() {
        task_slots[index] = runtime
            .commit_task(
                process,
                reservations[index].ok_or("process-registry reservation unexpectedly absent")?,
            )
            .map_err(|_| "process-registry test could not commit each process task")?;
    }
    if task_slots.iter().enumerate().any(|(index, slot)| *slot != index)
        || runtime.commit_task(processes[2], reservations[2].unwrap())
            != Err(ProcessError::StaleTaskToken)
        || runtime.dispatch_next() != Ok(Some(0))
        || (1..PROCESS_REGISTRY_CAPACITY)
            .any(|expected| runtime.finish_current() != Ok(Some(expected)))
        || runtime.finish_current() != Ok(None)
        || processes
            .iter()
            .any(|process| runtime.process_tasks_quiescent(*process) != Ok(true))
        || !runtime.validate()
    {
        return Err("seven-process task admission, single-use commit, or scheduler completion invariant failed");
    }
    Ok(())
}

fn wait_object_fifo_self_test() -> Result<(), &'static str> {
    let mut queue = RunQueue::<2>::new();
    let mut waits = WaitTable::<2, MAX_WAIT_OBJECTS>::new();
    let object = waits
        .create_object()
        .map_err(|_| "wait FIFO test could not allocate an object")?;
    queue
        .enqueue_new(0)
        .and_then(|_| queue.enqueue_new(1))
        .map_err(|_| "wait FIFO test could not enqueue tasks")?;
    if queue.dispatch() != Ok(Some(0))
        || waits.block_current(&mut queue, object) != Ok(Some(1))
        || waits.block_current(&mut queue, object) != Ok(None)
        || waits.wake_one(&mut queue, object) != Ok(Some(0))
        || waits.take_completion(0)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Signaled,
            }))
        || waits.wake_one(&mut queue, object) != Ok(Some(1))
        || waits.take_completion(1)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Signaled,
            }))
        || !waits.validate(&queue)
        || queue.dispatch() != Ok(Some(0))
    {
        return Err("wait object did not preserve FIFO waiter order");
    }
    let mut exhausted = WaitTable::<1, 1>::new();
    let last_generation = exhausted
        .create_object()
        .map_err(|_| "generation-wrap test could not allocate its object")?;
    exhausted
        .destroy_object(last_generation)
        .map_err(|_| "generation-wrap test could not destroy its empty object")?;
    exhausted.objects[0].generation = u32::MAX;
    if exhausted.create_object() != Err(QueueError::WaitObjectFull) || !exhausted.objects[0].retired
    {
        return Err("wait object registry did not retire a generation-exhausted slot");
    }
    Ok(())
}

fn wait_object_cancel_self_test() -> Result<(), &'static str> {
    let mut queue = RunQueue::<3>::new();
    let mut waits = WaitTable::<3, MAX_WAIT_OBJECTS>::new();
    let object = waits
        .create_object()
        .map_err(|_| "wait cancellation test could not allocate an object")?;
    for task in 0..3 {
        queue
            .enqueue_new(task)
            .map_err(|_| "wait cancellation test could not enqueue tasks")?;
    }
    if queue.dispatch() != Ok(Some(0))
        || waits.block_current(&mut queue, object) != Ok(Some(1))
        || waits.block_current(&mut queue, object) != Ok(Some(2))
        || waits.block_current(&mut queue, object) != Ok(None)
        || waits.cancel_wait(&mut queue, 1) != Ok(Some(object))
        || waits.take_completion(1)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Cancelled,
            }))
        || waits.take_completion(1) != Ok(None)
        || waits.cancel_wait(&mut queue, 1) != Ok(None)
        || waits.wake_one(&mut queue, object) != Ok(Some(0))
        || waits.take_completion(0)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Signaled,
            }))
        || waits.wake_one(&mut queue, object) != Ok(Some(2))
        || waits.take_completion(2)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Signaled,
            }))
        || waits.wake_one(&mut queue, object) != Ok(None)
        || !waits.validate(&queue)
        || queue.dispatch() != Ok(Some(1))
    {
        return Err("wait cancellation failed to remove one waiter and preserve FIFO order");
    }
    Ok(())
}

fn wait_object_exit_self_test() -> Result<(), &'static str> {
    let mut queue = RunQueue::<3>::new();
    let mut waits = WaitTable::<3, MAX_WAIT_OBJECTS>::new();
    let object = waits
        .create_object()
        .map_err(|_| "wait exit test could not allocate an object")?;
    for task in 0..3 {
        queue
            .enqueue_new(task)
            .map_err(|_| "wait exit test could not enqueue tasks")?;
    }
    if queue.dispatch() != Ok(Some(0))
        || waits.block_current_for(&mut queue, object, 100, 100) != Ok(Some(1))
        || waits.block_current_for(&mut queue, object, 100, 2) != Ok(Some(2))
        || waits.block_current_for(&mut queue, object, 100, 20) != Ok(None)
        || waits.finish_blocked_task(&mut queue, 1) != Ok(object)
        || queue.state(1) != Ok(TaskState::Finished)
        || waits.task_objects[1].is_some()
        || waits.completions[1].is_some()
        || waits.finish_blocked_task(&mut queue, 1) != Err(QueueError::InvalidTransition)
        || waits.expire_due(&mut queue, 119) != Ok(0)
        || waits.wake_one(&mut queue, object) != Ok(Some(0))
        || waits.take_completion(0)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Signaled,
            }))
        || queue.dispatch() != Ok(Some(0))
        || queue.finish_current() != Ok(None)
        || waits.expire_due(&mut queue, 120) != Ok(1)
        || queue.dispatch() != Ok(Some(2))
        || waits.take_completion(2)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::TimedOut,
            }))
        || queue.finish_current() != Ok(None)
        || waits.wake_one(&mut queue, object) != Ok(None)
        || !queue.validate()
        || !waits.validate(&queue)
        || (0..3).any(|task| queue.state(task) != Ok(TaskState::Finished))
    {
        return Err("wait exit cleanup retained or woke the exited task, or changed FIFO order");
    }
    Ok(())
}

fn wait_object_timeout_self_test() -> Result<(), &'static str> {
    let mut queue = RunQueue::<3>::new();
    let mut waits = WaitTable::<3, MAX_WAIT_OBJECTS>::new();
    let object = waits
        .create_object()
        .map_err(|_| "wait timeout test could not allocate an object")?;
    for task in 0..3 {
        queue
            .enqueue_new(task)
            .map_err(|_| "wait timeout test could not enqueue tasks")?;
    }
    if queue.dispatch() != Ok(Some(0)) {
        return Err("wait timeout test could not dispatch task 0");
    }
    let start = u64::MAX - 2;
    if waits.block_current_for(&mut queue, object, start, 0) != Err(QueueError::InvalidDeadline)
        || waits.block_current_for(&mut queue, object, start, 1_u64 << 63)
            != Err(QueueError::InvalidDeadline)
        || queue.current() != Some(0)
        || waits.block_current_for(&mut queue, object, start, 4) != Ok(Some(1))
        || waits.block_current_for(&mut queue, object, start, 2) != Ok(Some(2))
        || waits.block_current(&mut queue, object) != Ok(None)
        || waits.expire_due(&mut queue, start.wrapping_add(1)) != Ok(0)
        || waits.expire_due(&mut queue, start.wrapping_add(2)) != Ok(1)
        || waits.take_completion(1)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::TimedOut,
            }))
        || waits.expire_due(&mut queue, start.wrapping_add(4)) != Ok(1)
        || waits.take_completion(0)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::TimedOut,
            }))
        || waits.take_completion(0) != Ok(None)
        || waits.wake_one(&mut queue, object) != Ok(Some(2))
        || waits.take_completion(2)
            != Ok(Some(WaitCompletion {
                object,
                reason: WaitReason::Signaled,
            }))
        || waits.take_completion(2) != Ok(None)
        || queue.dispatch() != Ok(Some(1))
        || !waits.validate(&queue)
    {
        return Err("wait timeout or wrap-boundary completion semantics failed");
    }

    // Verify blocking IPC receive states, boosted FIFO wakeup, direct handoff,
    // monotonic deadline expiry, and process teardown of BlockedIpcRecv tasks.
    let mut ipc_rt = ProcessTaskRuntime::<2, 1, 1, 3, 2>::new();
    let p0 = ipc_rt
        .create_process()
        .map_err(|_| "ipc wait self-test could not create process 0")?;
    let p1 = ipc_rt
        .create_process()
        .map_err(|_| "ipc wait self-test could not create process 1")?;
    ipc_rt
        .spawn_task(p0, 0)
        .map_err(|_| "ipc wait self-test could not spawn task 0")?;
    ipc_rt
        .spawn_task(p0, 1)
        .map_err(|_| "ipc wait self-test could not spawn task 1")?;
    ipc_rt
        .spawn_task(p1, 2)
        .map_err(|_| "ipc wait self-test could not spawn task 2")?;
    if ipc_rt.dispatch_next() != Ok(Some(0))
        || ipc_rt.block_current_ipc_recv(0x11, None) != Ok(Some(1))
        || ipc_rt.block_current_ipc_recv(0x22, Some(500)) != Ok(Some(2))
        || !ipc_rt.has_blocked_tasks()
        || !ipc_rt.has_timed_ipc_waiters()
        || ipc_rt
            .queue
            .wake_ipc_waiters(0x11, IpcWakeReason::MessageReady, false)
            != Ok(Some(0))
        || ipc_rt.handoff_current_to_ready(0) != Ok(())
        || ipc_rt.current_task() != Some(0)
        || ipc_rt.take_ipc_wake_reason(0) != Ok(Some(IpcWakeReason::MessageReady))
        || ipc_rt.take_ipc_wake_reason(0) != Ok(None)
        || ipc_rt.expire_ipc_waits(499) != Ok(0)
        || ipc_rt.expire_ipc_waits(500) != Ok(1)
        || ipc_rt.take_ipc_wake_reason(1) != Ok(Some(IpcWakeReason::TimedOut))
        || ipc_rt.block_current_ipc_recv(0x33, None) != Ok(Some(2))
        || ipc_rt.finish_current() != Ok(Some(1))
        || ipc_rt.finish_current() != Ok(None)
        || ipc_rt.begin_exit_with_teardown(p0) != Ok(1)
        || ipc_rt.has_blocked_tasks()
        || !ipc_rt.validate()
    {
        return Err("blocking IPC wait/wake/handoff/timeout/teardown self-test failed");
    }
    Ok(())
}

fn deferred_process_exit_self_test() -> Result<(), &'static str> {
    let mut runtime = ProcessTaskRuntime::<2, 1, 1, 3, 2>::new();
    let owner = runtime
        .create_process()
        .map_err(|_| "deferred-exit test could not create owner process")?;
    let peer = runtime
        .create_process()
        .map_err(|_| "deferred-exit test could not create peer process")?;
    let wait = runtime
        .create_wait_object()
        .map_err(|_| "deferred-exit test could not create wait object")?;
    runtime
        .spawn_task(owner, 0)
        .map_err(|_| "deferred-exit test could not spawn current owner task")?;
    runtime
        .spawn_task(owner, 1)
        .map_err(|_| "deferred-exit test could not spawn blocked owner task")?;
    runtime
        .spawn_task(peer, 2)
        .map_err(|_| "deferred-exit test could not spawn peer task")?;
    if runtime.dispatch_next() != Ok(Some(0))
        || runtime.yield_current() != Ok(Some(1))
        || runtime.block_current(wait) != Ok(Some(2))
        || runtime.yield_current() != Ok(Some(0))
        || runtime.request_exit_from_current(owner).is_err()
        || runtime.request_current_process_exit() != Ok(owner)
        || runtime.process_state(owner) != Ok(ProcessState::ExitPending)
        || runtime.spawn_task(owner, 0) != Err(ProcessError::ProcessNotActive)
        || runtime.process_state(peer) != Ok(ProcessState::Active)
    {
        return Err("deferred-exit request or admission denial failed");
    }
    let (exited, stopped, next) = runtime
        .finish_deferred_current_exit()
        .map_err(|_| "scheduler failed to complete deferred process exit")?;
    if exited != owner
        || stopped != 1
        || next != Some(2)
        || runtime.current_task() != Some(2)
        || runtime.process_state(owner) != Ok(ProcessState::Exiting)
        || runtime.process_tasks_quiescent(owner) != Ok(true)
        || runtime.has_waiters()
        || !runtime.validate()
        || runtime.destroy_wait_object(wait).is_err()
    {
        return Err("deferred exit failed to retire owner tasks and preserve peer execution");
    }
    if runtime.request_exit_from_current(peer).is_err()
        || runtime.process_state(peer) != Ok(ProcessState::ExitPending)
    {
        return Err("peer process could not independently request deferred exit");
    }
    let (peer_exited, peer_stopped, peer_next) = runtime
        .finish_deferred_current_exit()
        .map_err(|_| "scheduler failed to complete peer deferred exit")?;
    if peer_exited != peer
        || peer_stopped != 0
        || peer_next.is_some()
        || runtime.current_task().is_some()
        || runtime.process_state(owner) != Ok(ProcessState::Exiting)
        || runtime.process_state(peer) != Ok(ProcessState::Exiting)
        || !runtime.validate()
    {
        return Err("two process exit tokens were not simultaneously pending reaping");
    }

    let pending_reaps = ReapRequestQueue::<4>::new();
    if pending_reaps.push(owner).is_err() || pending_reaps.push(peer).is_err() {
        return Err("two pending process tokens did not fit the reaper queue");
    }
    let mut no_owned_frames = |_frame: u64| Ok(());
    for expected in [owner, peer] {
        let Some(token) = pending_reaps.pop() else {
            return Err("multiple process reaper tokens were not queued");
        };
        if token != expected
            || runtime.process_state(token) != Ok(ProcessState::Exiting)
            || !runtime.process_tasks_quiescent(token).unwrap_or(false)
            || runtime.reap_exit(token, &mut no_owned_frames).is_err()
            || runtime.process_state(token) != Ok(ProcessState::Zombie)
            || runtime.release_zombie(token).is_err()
            || runtime.process_state(token) != Err(ProcessError::Stale)
        {
            return Err("FIFO reaper failed to finalize distinct pending process tokens");
        }
    }
    if pending_reaps.pop().is_some()
        || owner == peer
        || runtime.process_state(owner) != Err(ProcessError::Stale)
        || runtime.process_state(peer) != Err(ProcessError::Stale)
    {
        return Err("multi-process reaper queue retained or aliased a process token");
    }
    Ok(())
}

fn reaper_request_queue_self_test() -> Result<(), &'static str> {
    let queue = ReapRequestQueue::<8>::new();
    if queue.push(0).is_ok() {
        return Err("bounded reaper queue accepted the reserved empty token");
    }
    for token in 1..=8 {
        if queue.push(token).is_err() {
            return Err("bounded reaper queue did not use its full eight-token capacity");
        }
    }
    if queue.push(9) != Err(9) || queue.pop() != Some(1) || queue.push(9).is_err() {
        return Err("bounded reaper queue overflow or wraparound transition failed");
    }
    for token in 2..=9 {
        if queue.pop() != Some(token) {
            return Err("bounded reaper queue FIFO ordering failed after wraparound");
        }
    }
    if queue.pop().is_some() {
        return Err("bounded reaper queue returned an item while empty");
    }
    Ok(())
}

/// Exercise stable simultaneous ownership of two process images and two
/// task records before exposing multi-process CPL3 admission. The tasks stay
/// RESERVED: this validates storage/lifetime invariants, not user execution.
unsafe fn task_execution_multi_process_store_smoke(
    runtime: &mut LiveProcessTaskRuntime,
    process_a: u64,
    root_a: u64,
    process_b: u64,
    root_b: u64,
    hhdm_offset: u64,
) -> Result<(), &'static str> {
    let reservation_a = runtime
        .reserve_task(process_a)
        .map_err(|_| "multi-image store could not reserve the first process task")?;
    let reservation_b = match runtime.reserve_task(process_b) {
        Ok(reservation) => reservation,
        Err(_) => {
            let _ = runtime.abort_task(process_a, reservation_a);
            return Err("multi-image store could not reserve the second process task");
        }
    };
    let expected_a = PREEMPTIBLE_TASK_COUNT;
    let expected_b = PREEMPTIBLE_TASK_COUNT + 1;
    if reservation_a.slot() != expected_a
        || reservation_b.slot() != expected_b
        || reservation_a.process() != process_a
        || reservation_b.process() != process_b
    {
        let _ = runtime.abort_task(process_b, reservation_b);
        let _ = runtime.abort_task(process_a, reservation_a);
        return Err("multi-image store reservations did not preserve slot/process ownership");
    }

    let previous_root = unsafe { crate::page_table::active_root() };
    let mut store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
    if !store.is_empty() {
        let _ = runtime.abort_task(process_b, reservation_b);
        let _ = runtime.abort_task(process_a, reservation_a);
        return Err("multi-image store was occupied before its two-process smoke");
    }

    let work = (|| -> Result<(), &'static str> {
        // Resolve two non-application roles from the boot-supplied graph.
        // Records remain RESERVED: this checks role, digest, ELF ownership,
        // and teardown, not service scheduling or IPC execution.
        let graph_path = b"/boot/qosys-boot-graph.v0";
        let graph_length = crate::vfs::file_len(graph_path)
            .map_err(|_| "multi-image store could not find the boot service graph")?;
        let mut graph_bytes = [0u8; 2048];
        if graph_length == 0
            || graph_length > graph_bytes.len()
            || crate::vfs::read_file(graph_path, 0, &mut graph_bytes[..graph_length])
                .map_err(|_| "multi-image store could not read the boot service graph")?
                != graph_length
        {
            return Err("multi-image store read an invalid boot service graph");
        }
        let graph = crate::boot_manifest::BootServiceGraph::parse(&graph_bytes[..graph_length])
            .map_err(|_| "multi-image store rejected the boot service graph")?;
        let executive = graph
            .service_with_role(b"qexecd", crate::boot_manifest::ServiceRole::Executive)
            .ok_or("boot graph has no role-qualified qexecd executive")?;
        let driver = graph
            .service_with_role(b"qdriver.ideal", crate::boot_manifest::ServiceRole::Driver)
            .ok_or("boot graph has no role-qualified ideal QDriver")?;
        if graph.generation() != 1 || graph.services().count() != 5 {
            return Err("multi-image store found an unexpected graph generation or service count");
        }
        let path_a = executive.module_path;
        let path_b = driver.module_path;
        if crate::vfs::sha256_file(path_a) != Ok(executive.module_sha256)
            || crate::vfs::sha256_file(path_b) != Ok(driver.module_sha256)
        {
            return Err("multi-image store configured ELF failed its SHA-256 pin");
        }
        unsafe { crate::page_table::activate_root(root_a) };
        let image_a = crate::vfs::with_module_bytes(path_a, |bytes| {
            if bytes.is_empty() || bytes.len() > crate::elf_loader::MAX_MODULE_BYTES {
                return Err("multi-image store first configured ELF module was invalid");
            }
            unsafe {
                crate::task_execution::ProcessExecutionImage::load(
                    process_a,
                    root_a,
                    hhdm_offset,
                    bytes,
                )
            }
        })
        .map_err(|_| "multi-image store could not read the first configured ELF")??;
        if let Err(image) = store.install_image(image_a) {
            let _ = unsafe { image.unload(hhdm_offset) };
            return Err("multi-image store rejected the first process image");
        }

        let differs = crate::vfs::with_module_bytes(path_a, |bytes_a| {
            crate::vfs::with_module_bytes(path_b, |bytes_b| bytes_a != bytes_b)
        })
        .map_err(|_| "multi-image store could not compare the ELF modules")?
        .map_err(|_| "multi-image store could not compare the second ELF module")?;
        if !differs {
            return Err("multi-image store configured paths resolved to identical ELF bytes");
        }
        unsafe { crate::page_table::activate_root(root_b) };
        let image_b = crate::vfs::with_module_bytes(path_b, |bytes| {
            if bytes.is_empty() || bytes.len() > crate::elf_loader::MAX_MODULE_BYTES {
                return Err("multi-image store second configured ELF module was invalid");
            }
            unsafe {
                crate::task_execution::ProcessExecutionImage::load(
                    process_b,
                    root_b,
                    hhdm_offset,
                    bytes,
                )
            }
        })
        .map_err(|_| "multi-image store could not read the second configured ELF")??;
        if let Err(image) = store.install_image(image_b) {
            let _ = unsafe { image.unload(hhdm_offset) };
            return Err("multi-image store rejected the second process image");
        }

        unsafe { crate::page_table::activate_root(root_a) };
        unsafe {
            store.prepare_record(
                reservation_a,
                hhdm_offset,
                qosys_preemptible_task_trampoline as *const () as usize as u64,
                crate::task_execution::PrepareFault::None,
            )
        }?;
        unsafe { crate::page_table::activate_root(root_b) };
        unsafe {
            store.prepare_record(
                reservation_b,
                hhdm_offset,
                qosys_preemptible_task_trampoline as *const () as usize as u64,
                crate::task_execution::PrepareFault::None,
            )
        }?;

        let record_a = store.record_for_slot(expected_a)?;
        let record_b = store.record_for_slot(expected_b)?;
        if record_a.process() != process_a
            || record_a.reservation() != reservation_a
            || record_b.process() != process_b
            || record_b.reservation() != reservation_b
            || store.image_for_process(process_a)?.root() != root_a
            || store.image_for_process(process_b)?.root() != root_b
            || record_a.initial_context().instruction_pointer
                != store.image_for_process(process_a)?.entry()
            || record_b.initial_context().instruction_pointer
                != store.image_for_process(process_b)?.entry()
            || store.image().is_ok()
            || store.record().is_ok()
            || store.clear_released_record().is_ok()
            || runtime.commit_task(process_a, reservation_b) != Err(ProcessError::StaleTaskToken)
            || !runtime.reservation_is_pending(reservation_a)
            || !runtime.reservation_is_pending(reservation_b)
        {
            return Err(
                "multi-image records aliased process image, root, reservation or task owner",
            );
        }
        unsafe { crate::page_table::activate_root(root_a) };
        if unsafe { store.unload_image_for_process(process_a, hhdm_offset) }.is_ok() {
            return Err("multi-image store unloaded an image while its task record borrowed it");
        }
        Ok(())
    })();

    let mut cleanup_error = None;
    for (process, root, slot) in [
        (process_a, root_a, expected_a),
        (process_b, root_b, expected_b),
    ] {
        unsafe { crate::page_table::activate_root(root) };
        if store.record_for_slot(slot).is_ok() {
            if store
                .record_mut_for_slot(slot)
                .and_then(|record| unsafe { record.abort_retryable(hhdm_offset) })
                .is_err()
                || store.clear_released_record_for_slot(slot).is_err()
            {
                cleanup_error = Some("multi-image store could not release a prepared task record");
                continue;
            }
        }
        if store.image_for_process(process).is_ok()
            && unsafe { store.unload_image_for_process(process, hhdm_offset) }.is_err()
        {
            cleanup_error = Some("multi-image store could not unload a process-owned image");
        }
    }
    unsafe { crate::page_table::activate_root(previous_root) };
    if runtime.reservation_is_pending(reservation_b)
        && runtime.abort_task(process_b, reservation_b).is_err()
    {
        cleanup_error = Some("multi-image store could not abort the second reservation");
    }
    if runtime.reservation_is_pending(reservation_a)
        && runtime.abort_task(process_a, reservation_a).is_err()
    {
        cleanup_error = Some("multi-image store could not abort the first reservation");
    }
    if !store.is_empty() {
        cleanup_error = Some("multi-image store retained image or record ownership after cleanup");
    }
    drop(store);
    if let Some(error) = cleanup_error {
        return Err(error);
    }
    work?;
    crate::serial_write("QOSys: multi-process CPL3 image/record store self-test passed; graph_generation=1; graph_services=5; services=qexecd,qdriver.ideal; roles=executive,driver; image_sha256=verified; images=distinct_boot_modules; roots=distinct; records=two_reserved_slots; owner_lookup=process_token_and_task_slot; ambiguous_legacy_lookup=refused; foreign_commit=rejected; image_unload_while_borrowed=rejected; record_then_image_cleanup=verified; task_publication=not_committed; service_execution=not_claimed.\n");
    Ok(())
}

unsafe fn task_execution_record_prepare_abort_smoke(
    runtime: &mut LiveProcessTaskRuntime,
    process: u64,
    root: u64,
    hhdm_offset: u64,
) -> Result<(), &'static str> {
    let reservation = runtime
        .reserve_task(process)
        .map_err(|_| "process could not reserve a task slot for execution-record smoke")?;
    let expected_slot = PREEMPTIBLE_TASK_COUNT;
    if expected_slot >= preemptible_context_capacity() {
        let _ = runtime.abort_task(process, reservation);
        return Err("reserved task has no scheduler context slot");
    }
    if reservation.slot() != expected_slot {
        let _ = runtime.abort_task(process, reservation);
        return Err("execution-record smoke did not reserve the next free task slot");
    }

    let previous_root = unsafe { crate::page_table::active_root() };
    unsafe { crate::page_table::activate_root(root) };
    let mut record_store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
    if !record_store.is_empty() {
        unsafe { crate::page_table::activate_root(previous_root) };
        let _ = runtime.abort_task(process, reservation);
        return Err("persistent task-record store was not empty before smoke admission");
    }
    let work = (|| -> Result<(), &'static str> {
        let path = b"/boot/qosys-user-smoke.elf";
        let process_image = crate::vfs::with_module_bytes(path, |bytes| {
            if bytes.is_empty() || bytes.len() > crate::elf_loader::MAX_MODULE_BYTES {
                return Err("execution-record smoke read an invalid ELF module length");
            }
            unsafe {
                crate::task_execution::ProcessExecutionImage::load(
                    process,
                    root,
                    hhdm_offset,
                    bytes,
                )
            }
        })
        .map_err(|_| "execution-record smoke could not find the ELF VFS module")??;
        if let Err(image) = record_store.install_image(process_image) {
            let _ = unsafe { image.unload(hhdm_offset) };
            return Err("persistent task-record store rejected an unowned process image");
        }
        let image_entry = record_store.image_for_process(process)?.entry();
        if unsafe { activate_preemptible_task_root(expected_slot, root) } != Ok(root)
            || PREEMPTIBLE_TASK_ROOTS_OBSERVED[expected_slot].load(Ordering::Acquire) != root
        {
            return Err(
                "reserved task could not bind its process root to a scheduler context slot",
            );
        }
        let user_stack_page = crate::task_execution::user_stack_page(expected_slot)?;
        let user_stack_guard = crate::task_execution::user_stack_guard(expected_slot)?;
        let kernel_stack_base = crate::vm_layout::task_stack_base(expected_slot)
            .ok_or("execution-record kernel-stack slot is outside the VM reservation")?;
        let fault_stages = [
            crate::task_execution::PrepareFault::AfterUserStack,
            crate::task_execution::PrepareFault::AfterKernelStack,
            crate::task_execution::PrepareFault::AfterKernelStackMappedPage(1),
            crate::task_execution::PrepareFault::AfterKernelStackMappedPage(2),
            crate::task_execution::PrepareFault::AfterKernelStackMappedPage(3),
            crate::task_execution::PrepareFault::AfterKernelStackMappedPage(4),
            crate::task_execution::PrepareFault::AfterInitialContext,
        ];
        for fault in fault_stages {
            let error = match unsafe {
                record_store.prepare_record(
                    reservation,
                    hhdm_offset,
                    qosys_preemptible_task_trampoline as *const () as usize as u64,
                    fault,
                )
            } {
                Ok(()) => {
                    unsafe {
                        record_store
                            .record_mut_for_slot(reservation.slot())?
                            .abort_retryable(hhdm_offset)
                    }
                    .map_err(|_| "unexpected injected-failure record could not abort")?;
                    record_store.clear_released_record_for_slot(reservation.slot())?;
                    return Err("task preparation ignored an enabled rollback fail point");
                }
                Err(error) => error,
            };
            if !error.starts_with("injected task preparation failure after ")
                || !runtime.reservation_is_pending(reservation)
                || unsafe { crate::page_table::lookup(root, user_stack_page, hhdm_offset) }
                    != Err(PageTableError::MissingEntry)
                || unsafe { crate::page_table::lookup(root, user_stack_guard, hhdm_offset) }
                    != Err(PageTableError::MissingEntry)
            {
                return Err(
                    "injected task preparation failure left an invalid reservation or user stack",
                );
            }
            for page in 0..PREEMPTION_STACK_PAGE_COUNT {
                let address = kernel_stack_base + page as u64 * crate::vm_layout::PAGE_SIZE;
                if unsafe { crate::page_table::lookup(root, address, hhdm_offset) }
                    != Err(PageTableError::MissingEntry)
                {
                    return Err("injected task preparation failure left a kernel-stack mapping");
                }
            }
        }

        unsafe {
            record_store.prepare_record(
                reservation,
                hhdm_offset,
                qosys_preemptible_task_trampoline as *const () as usize as u64,
                crate::task_execution::PrepareFault::None,
            )
        }?;
        if record_store
            .clear_released_record_for_slot(reservation.slot())
            .is_ok()
            || record_store
                .record_for_slot(reservation.slot())?
                .reservation()
                != reservation
            || record_store.record_for_slot(reservation.slot())?.process() != process
            || !runtime.reservation_is_pending(reservation)
        {
            return Err("task-record store did not reject early clear while resources were owned");
        }
        let record = record_store.record_mut_for_slot(reservation.slot())?;
        let context = record.initial_context();
        let user_frames = record.user_stack_frames(hhdm_offset)?;
        let user_frame = user_frames[0];
        let mut user_mapping_ok = true;
        let mut user_stack_is_zero = true;
        for (page_idx, frame) in user_frames.iter().enumerate() {
            let page_va = record.user_stack_page() + page_idx as u64 * crate::vm_layout::PAGE_SIZE;
            let user_mapping = unsafe { crate::page_table::lookup(root, page_va, hhdm_offset) }
                .map_err(|_| "prepared task user stack is not mapped")?;
            if !user_mapping.user || !user_mapping.writable || user_mapping.executable {
                user_mapping_ok = false;
            }
            let hhdm_user_stack = hhdm_offset
                .checked_add(*frame)
                .ok_or("prepared user-stack HHDM address overflow")?
                as *const u8;
            if unsafe {
                core::slice::from_raw_parts(hhdm_user_stack, crate::vm_layout::PAGE_SIZE as usize)
                    .iter()
                    .any(|byte| *byte != 0)
            } {
                user_stack_is_zero = false;
            }
        }
        let kernel_stack = record.kernel_stack();
        let kernel_base = kernel_stack.base();
        let kernel_rsp = record.kernel_rsp();
        let initial_frame = unsafe { core::slice::from_raw_parts(kernel_rsp as *const u64, 7) };
        let expected_trampoline = qosys_preemptible_task_trampoline as *const () as usize as u64;
        let kernel_frames = core::array::from_fn::<_, PREEMPTION_STACK_PAGE_COUNT, _>(|page| {
            kernel_stack.frame(page).unwrap_or(0)
        });
        let user_stack_top = record.user_stack_page()
            + crate::task_execution::USER_STACK_PAGES as u64 * crate::vm_layout::PAGE_SIZE;
        if record.reservation().slot() != expected_slot
            || record.reservation().generation() != reservation.generation()
            || record.reservation().process() != process
            || context.instruction_pointer != image_entry
            || context.user_stack_pointer <= record.user_stack_page()
            || context.user_stack_pointer > user_stack_top
            || context.kernel_stack_top != kernel_base + crate::vm_layout::TASK_STACK_SIZE
            || kernel_rsp < kernel_base
            || kernel_rsp + 7 * core::mem::size_of::<u64>() as u64 != context.kernel_stack_top
            || initial_frame[..6] != [0; 6]
            || initial_frame[6] != expected_trampoline
            || context.code_selector != 0x23
            || context.stack_selector != 0x1b
            || context.rflags != 0x202
            || !record.fpu_state_is_initialized()
            || !user_stack_is_zero
            || !user_mapping_ok
        {
            unsafe { record.abort_retryable(hhdm_offset) }
                .map_err(|_| "invalid execution record could not release its stacks")?;
            record_store.clear_released_record_for_slot(reservation.slot())?;
            return Err("prepared execution record failed owner/context/resource validation");
        }
        for page in 0..PREEMPTION_STACK_PAGE_COUNT {
            let address = kernel_base + page as u64 * crate::vm_layout::PAGE_SIZE;
            let mapping = unsafe { crate::page_table::lookup(root, address, hhdm_offset) }
                .map_err(|_| "prepared task kernel stack mapping is missing")?;
            if Some(mapping.physical_page) != kernel_stack.frame(page)
                || mapping.user
                || mapping.executable
                || !mapping.writable
            {
                unsafe { record.abort_retryable(hhdm_offset) }
                    .map_err(|_| "invalid kernel-stack mapping could not be released")?;
                record_store.clear_released_record_for_slot(reservation.slot())?;
                return Err("prepared task kernel-stack ownership or permissions mismatch");
            }
        }

        let scheduler_context =
            unsafe { &mut *core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[expected_slot]) };
        let prior_kernel_rsp = scheduler_context.kernel_rsp;
        let prior_resume_mode = scheduler_context.resume_mode;
        let prior_fpu_state = scheduler_context.fpu_state.0;
        let installed_context = record.install_initial_scheduler_context(
            &mut scheduler_context.kernel_rsp,
            &mut scheduler_context.fpu_state.0,
        );
        scheduler_context.resume_mode = 2;
        let scheduler_context_matches = scheduler_context.kernel_rsp == kernel_rsp
            && record.scheduler_fpu_state_matches(&scheduler_context.fpu_state.0)
            && installed_context.instruction_pointer == context.instruction_pointer
            && installed_context.user_stack_pointer == context.user_stack_pointer
            && installed_context.kernel_stack_top == context.kernel_stack_top
            && installed_context.code_selector == context.code_selector
            && installed_context.stack_selector == context.stack_selector
            && installed_context.rflags == context.rflags;

        let cleanup_fault = unsafe {
            record.abort_retryable_with_fault(
                hhdm_offset,
                crate::task_execution::CleanupFault::AfterUserStackUnmap,
            )
        };
        scheduler_context.kernel_rsp = prior_kernel_rsp;
        scheduler_context.resume_mode = prior_resume_mode;
        scheduler_context.fpu_state.0 = prior_fpu_state;
        let scheduler_context_restored = scheduler_context.kernel_rsp == prior_kernel_rsp
            && scheduler_context.resume_mode == prior_resume_mode
            && scheduler_context.fpu_state.0 == prior_fpu_state;
        if !scheduler_context_matches || !scheduler_context_restored {
            unsafe { record.abort_retryable(hhdm_offset) }
                .map_err(|_| "invalid scheduler context copy could not release its stacks")?;
            record_store.clear_released_record_for_slot(reservation.slot())?;
            return Err("prepared execution record context transfer or restoration failed");
        }
        if cleanup_fault.is_ok()
            || record.reservation() != reservation
            || record.process() != process
            || (unsafe { crate::page_table::lookup(root, user_stack_page, hhdm_offset) })
                != Err(PageTableError::MissingEntry)
            || unsafe { crate::boot_frame_is_allocated(user_frame) }
            || (0..PREEMPTION_STACK_PAGE_COUNT).any(|page| {
                let address = kernel_base + page as u64 * crate::vm_layout::PAGE_SIZE;
                (unsafe { crate::page_table::lookup(root, address, hhdm_offset) })
                    != Err(PageTableError::MissingEntry)
            })
            || kernel_frames
                .iter()
                .any(|frame| *frame == 0 || unsafe { crate::boot_frame_is_allocated(*frame) })
            || !runtime.reservation_is_pending(reservation)
        {
            return Err(
                "injected user-stack cleanup failure did not retain a retryable record state",
            );
        }
        unsafe { record.abort_retryable(hhdm_offset) }
            .map_err(|_| "user-stack cleanup retry could not finish releasing the record")?;
        record_store.clear_released_record_for_slot(reservation.slot())?;
        if record_store.record_for_slot(reservation.slot()).is_ok()
            || record_store.image_for_process(process)?.process() != process
            || unsafe { crate::boot_frame_is_allocated(user_frame) }
            || unsafe { crate::page_table::lookup(root, user_stack_page, hhdm_offset) }
                != Err(PageTableError::MissingEntry)
        {
            return Err("user-stack cleanup retry retained its frame or mapping");
        }

        // Prepare a second record with the same still-pending reservation to
        // inject a partial kernel-stack teardown after exactly one page has
        // been unmapped. The frame owner remains in the record for retry.
        unsafe {
            record_store.prepare_record(
                reservation,
                hhdm_offset,
                qosys_preemptible_task_trampoline as *const () as usize as u64,
                crate::task_execution::PrepareFault::None,
            )
        }?;
        let kernel_retry_record = record_store.record_mut_for_slot(reservation.slot())?;
        let retry_user_stack_page = kernel_retry_record.user_stack_page();
        let retry_user_frame = kernel_retry_record.user_stack_frame(hhdm_offset)?;
        let retry_kernel_stack = kernel_retry_record.kernel_stack();
        let retry_kernel_base = retry_kernel_stack.base();
        let retry_kernel_frames =
            core::array::from_fn::<_, PREEMPTION_STACK_PAGE_COUNT, _>(|page| {
                retry_kernel_stack.frame(page).unwrap_or(0)
            });
        let cleanup_fault = unsafe {
            kernel_retry_record.abort_retryable_with_fault(
                hhdm_offset,
                crate::task_execution::CleanupFault::AfterKernelStackFirstUnmap,
            )
        };
        let first_unmapped_page = PREEMPTION_STACK_PAGE_COUNT - 1;
        if cleanup_fault.is_ok()
            || kernel_retry_record.reservation() != reservation
            || kernel_retry_record.process() != process
            || !runtime.reservation_is_pending(reservation)
            || unsafe { crate::page_table::lookup(root, retry_user_stack_page, hhdm_offset) }
                != Err(PageTableError::MissingEntry)
            || unsafe { crate::boot_frame_is_allocated(retry_user_frame) }
            || (unsafe {
                crate::page_table::lookup(
                    root,
                    retry_kernel_base + first_unmapped_page as u64 * crate::vm_layout::PAGE_SIZE,
                    hhdm_offset,
                )
            }) != Err(PageTableError::MissingEntry)
            || (unsafe {
                crate::boot_frame_reference_count(retry_kernel_frames[first_unmapped_page])
            }) != Some(1)
        {
            return Err(
                "injected kernel-stack cleanup did not expose one retryable unmapped frame",
            );
        }
        for page in 0..PREEMPTION_STACK_PAGE_COUNT - 1 {
            let address = retry_kernel_base + page as u64 * crate::vm_layout::PAGE_SIZE;
            if unsafe { crate::page_table::lookup(root, address, hhdm_offset) }
                .map(|mapping| mapping.physical_page)
                != Ok(retry_kernel_frames[page])
            {
                return Err("injected kernel-stack cleanup changed an untouched page");
            }
        }
        unsafe { kernel_retry_record.abort_retryable(hhdm_offset) }
            .map_err(|_| "kernel-stack cleanup retry could not finish releasing the record")?;
        record_store.clear_released_record_for_slot(reservation.slot())?;
        if record_store.record_for_slot(reservation.slot()).is_ok()
            || record_store.image_for_process(process)?.process() != process
            || unsafe { crate::boot_frame_is_allocated(retry_user_frame) }
            || retry_kernel_frames
                .iter()
                .any(|frame| *frame == 0 || unsafe { crate::boot_frame_is_allocated(*frame) })
        {
            return Err("kernel-stack cleanup retry retained a task-owned frame");
        }
        for page in 0..PREEMPTION_STACK_PAGE_COUNT {
            let address = retry_kernel_base + page as u64 * crate::vm_layout::PAGE_SIZE;
            if unsafe { crate::page_table::lookup(root, address, hhdm_offset) }
                != Err(PageTableError::MissingEntry)
            {
                return Err("kernel-stack cleanup retry retained a task-owned mapping");
            }
        }

        for page in 0..PREEMPTION_STACK_PAGE_COUNT {
            let address = kernel_base + page as u64 * crate::vm_layout::PAGE_SIZE;
            if unsafe { crate::page_table::lookup(root, address, hhdm_offset) }
                != Err(PageTableError::MissingEntry)
            {
                return Err("normal execution-record abort retained a kernel-stack mapping");
            }
        }
        Ok(())
    })();

    let image_cleanup = if work.is_ok() {
        (|| -> Result<(), &'static str> {
            let image = record_store.image_for_process(process)?;
            let process_entry = image.entry();
            let initial_image_pages = image.remaining_page_count();
            let image_process = image.process();
            let code_page = process_entry & !(crate::vm_layout::PAGE_SIZE - 1);
            let bss_page = code_page
                .checked_add(crate::vm_layout::PAGE_SIZE)
                .ok_or("process-image BSS page address overflow")?;
            if initial_image_pages != 2 || image_process != process {
                return Err(
                    "process-image unload retry smoke requires a two-page owner for this process",
                );
            }
            let code_frame = unsafe { crate::page_table::lookup(root, code_page, hhdm_offset) }
                .map_err(|_| "process-image code page missing before unload retry")?
                .physical_page;
            let bss_mapping = unsafe { crate::page_table::lookup(root, bss_page, hhdm_offset) }
                .map_err(|_| "process-image BSS page missing before unload retry")?;
            let bss_frame = bss_mapping.physical_page;
            if !bss_mapping.user || !bss_mapping.writable || bss_mapping.executable {
                return Err("process-image BSS mapping did not preserve RW/NX permissions");
            }

            let injected = unsafe {
                record_store.unload_image_for_process_with_fault(
                    process,
                    hhdm_offset,
                    crate::elf_loader::ImageUnloadFault::AfterFirstPage,
                )
            };
            if injected.is_ok()
                || record_store.is_empty()
                || record_store
                    .image_for_process(process)?
                    .remaining_page_count()
                    != initial_image_pages - 1
                || record_store.image_for_process(process)?.process() != process
                || unsafe { crate::page_table::lookup(root, code_page, hhdm_offset) }
                    != Err(PageTableError::MissingEntry)
                || unsafe { crate::boot_frame_is_allocated(code_frame) }
                || unsafe { crate::page_table::lookup(root, bss_page, hhdm_offset) }
                    .map(|mapping| mapping.physical_page)
                    != Ok(bss_frame)
                || !unsafe { crate::boot_frame_is_allocated(bss_frame) }
            {
                return Err(
                    "injected process-image unload did not retain exact retryable partial state",
                );
            }
            unsafe { record_store.unload_image_for_process(process, hhdm_offset) }
                .map_err(|_| "process-image unload retry could not release remaining pages")?;
            if !record_store.is_empty()
                || unsafe { crate::page_table::lookup(root, bss_page, hhdm_offset) }
                    != Err(PageTableError::MissingEntry)
                || unsafe { crate::boot_frame_is_allocated(bss_frame) }
            {
                return Err("process-image unload retry retained its owner, mapping, or frame");
            }
            Ok(())
        })()
    } else {
        Ok(())
    };
    let store_empty = record_store.is_empty();
    drop(record_store);
    unsafe { crate::page_table::activate_root(previous_root) };
    if work.is_err() || image_cleanup.is_err() || !store_empty {
        return Err("execution-record rollback smoke failed; reservation retained for diagnosis");
    }
    runtime
        .abort_task(process, reservation)
        .map_err(|_| "execution-record smoke could not invalidate its reservation")?;
    if runtime.reservation_is_pending(reservation) {
        return Err("execution-record abort left its old reservation valid");
    }
    let replacement = runtime
        .reserve_task(process)
        .map_err(|_| "execution-record smoke could not reuse the aborted task slot")?;
    if replacement.slot() != reservation.slot()
        || replacement.generation() != reservation.generation().wrapping_add(1)
    {
        return Err("execution-record slot reuse did not advance its generation");
    }
    runtime
        .abort_task(process, replacement)
        .map_err(|_| "execution-record smoke could not release its replacement reservation")?;
    crate::serial_write("QOSys: transactional CPL3 task execution-record prepare/abort smoke passed; process_image=owned_shared_root; reservation=slot4_generation_checked; task_resources=user_stack_kernel_stack_FPU_initial_context; kernel_switch_frame=restore_order_and_trampoline_verified; scheduler_context_slots=16; reserved_slot4_root_binding=verified; record_store=stable_process_image_and_task_record; clear_guard=rejects_owned_resources; injected_failures=after_user_stack,after_kernel_stack,after_each_kernel_stack_mapped_page,after_context; cleanup_retry=after_user_stack_unmap,after_kernel_stack_first_unmap; partial_state=verified; retry=ownership_retained_and_all_frames_released; record_clear=after_resource_release; image_unload=after_record_clear; image_unload_retry=after_first_page; image_owner_retained=verified; image_page_partial_state=code_unmapped_bss_mapped; image_retry=remaining_mappings_and_frames_released; rollback=all_stack_mappings_and_frames_released; user_stack=zeroed_before_mapping; runnable_publication=not_committed; generation_advance=verified.\n");
    Ok(())
}

unsafe fn live_task_image_load_failure_smoke(
    root: u64,
    hhdm_offset: u64,
) -> Result<(), &'static str> {
    let path = b"/boot/qosys-live-task.elf";
    crate::vfs::with_module_bytes(path, |bytes| {
        if bytes.is_empty() || bytes.len() > crate::elf_loader::MAX_MODULE_BYTES {
            return Err("live-task image rollback smoke read an invalid ELF length");
        }
        for boundary in [1usize, 2usize] {
            let result = unsafe {
                crate::elf_loader::load_with_fault(
                    bytes,
                    root,
                    hhdm_offset,
                    crate::elf_loader::ImageLoadFault::AfterMappedPages(boundary),
                )
            };
            if !matches!(
                result,
                Err("injected ELF image acquisition failure after mapped page")
            ) || unsafe { crate::page_table::lookup(root, 0x4000_0000, hhdm_offset) }
                != Err(PageTableError::MissingEntry)
                || unsafe { crate::page_table::lookup(root, 0x4000_1000, hhdm_offset) }
                    != Err(PageTableError::MissingEntry)
            {
                return Err(
                    "injected live-task image load did not rollback every acquired page/frame",
                );
            }
        }
        Ok(())
    })
    .map_err(|_| "live-task image rollback smoke could not find its ELF module")??;
    crate::serial_write("QOSys: live ELF image-load rollback fault injection passed; image_pages=2; fail_after_mapped_pages=1,2; image_mappings=absent; acquired_frame_references=released; retryable_owner=not_needed.\n");
    Ok(())
}

/// Reserve the next scheduler-owned task slot for one live ELF process and
/// publish its fully initialized record only after task/context identity has
/// been reconciled against the persistent process runtime.
unsafe fn admit_live_cpl3_record_task(
    runtime: &mut LiveProcessTaskRuntime,
    process: u64,
    task_slot: usize,
    service_id: &[u8],
    required_role: crate::boot_manifest::ServiceRole,
    foreign_process: u64,
    hhdm_offset: u64,
    reject_foreign_commit_for_test: bool,
) -> Result<crate::task_execution::InitialCpl3Context, &'static str> {
    let reservation = runtime
        .reserve_task(process)
        .map_err(|_| "live CPL3 process could not reserve a task slot")?;
    if reservation.slot() != task_slot || reservation.process() != process {
        let _ = runtime.abort_task(process, reservation);
        return Err("live CPL3 admission did not select the next free owner slot");
    }
    let context_slot = unsafe { core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[reservation.slot()]) };
    if unsafe { (*context_slot).kernel_rsp != 0 || (*context_slot).resume_mode != 0 } {
        let _ = runtime.abort_task(process, reservation);
        return Err("live CPL3 admission selected a context slot with stale state");
    }
    let root = match runtime.address_space_for_task(reservation.slot()) {
        Ok(root) if root != 0 => root,
        _ => {
            let _ = runtime.abort_task(process, reservation);
            return Err("live CPL3 reservation has no runtime-derived owner root");
        }
    };
    let previous_root = unsafe { crate::page_table::active_root() };
    if unsafe { activate_preemptible_task_root(reservation.slot(), root) } != Ok(root)
        || PREEMPTIBLE_TASK_ROOTS_OBSERVED[reservation.slot()].load(Ordering::Acquire) != root
    {
        unsafe { crate::page_table::activate_root(previous_root) };
        let _ = runtime.abort_task(process, reservation);
        return Err("live CPL3 task slot could not bind its runtime-derived process root");
    }
    unsafe { crate::page_table::activate_root(root) };
    if reject_foreign_commit_for_test
        && unsafe { live_task_image_load_failure_smoke(root, hhdm_offset) }.is_err()
    {
        unsafe { crate::page_table::activate_root(previous_root) };
        let _ = runtime.abort_task(process, reservation);
        PREEMPTIBLE_TASK_ROOTS_OBSERVED[reservation.slot()].store(0, Ordering::Release);
        return Err("live-task image acquisition rollback smoke failed");
    }
    let mut store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
    if store.record_for_slot(reservation.slot()).is_ok() || store.image_for_process(process).is_ok()
    {
        unsafe { crate::page_table::activate_root(previous_root) };
        let _ = runtime.abort_task(process, reservation);
        return Err("live CPL3 admission found an occupied execution-record owner");
    }
    let image_result = (|| -> Result<crate::task_execution::InitialCpl3Context, &'static str> {
        // Resolve the requested identity only under its declared graph role,
        // then recheck the pinned digest at the live admission boundary.
        let graph_path = b"/boot/qosys-boot-graph.v0";
        let graph_length = crate::vfs::file_len(graph_path)
            .map_err(|_| "live CPL3 boot service graph is absent from the boot VFS")?;
        if graph_length == 0 || graph_length > 2048 {
            return Err("live CPL3 boot service graph length is invalid");
        }
        let mut graph_bytes = [0u8; 2048];
        if crate::vfs::read_file(graph_path, 0, &mut graph_bytes[..graph_length])
            .map_err(|_| "live CPL3 boot service graph could not be read")?
            != graph_length
        {
            return Err("live CPL3 boot service graph read was incomplete");
        }
        let graph = crate::boot_manifest::BootServiceGraph::parse(&graph_bytes[..graph_length])
            .map_err(|_| "live CPL3 boot service graph failed validation")?;
        let service = graph
            .service_with_role(service_id, required_role)
            .ok_or("live CPL3 graph has no entry for the requested service ID and role")?;
        if crate::vfs::sha256_file(service.module_path) != Ok(service.module_sha256) {
            return Err("live CPL3 graph service ELF failed its SHA-256 pin");
        }
        let path = service.module_path;
        let image = crate::vfs::with_module_bytes(path, |bytes| {
            if bytes.is_empty() || bytes.len() > crate::elf_loader::MAX_MODULE_BYTES {
                return Err("graph-selected live CPL3 ELF module length was invalid");
            }
            unsafe {
                crate::task_execution::ProcessExecutionImage::load(
                    process,
                    root,
                    hhdm_offset,
                    bytes,
                )
            }
        })
        .map_err(|_| "graph-selected live CPL3 ELF module is absent from the boot VFS")??;
        if let Err(image) = store.install_image(image) {
            let _ = unsafe { image.unload(hhdm_offset) };
            return Err("live CPL3 execution-record store rejected its process image");
        }
        unsafe {
            store.prepare_record(
                reservation,
                hhdm_offset,
                qosys_preemptible_task_trampoline as *const () as usize as u64,
                crate::task_execution::PrepareFault::None,
            )
        }?;
        let record = store.record_for_slot(reservation.slot())?;
        let context = record.initial_context();
        if record.reservation() != reservation
            || record.process() != process
            || store.image_for_process(process)?.process() != process
            || store.image_for_process(process)?.root() != root
            || store.image_for_process(process)?.entry() != context.instruction_pointer
            || !record.fpu_state_is_initialized()
        {
            return Err("live CPL3 record owner, ELF context or FPU state did not reconcile");
        }
        let task_context = unsafe { &mut *context_slot };
        let installed = record.install_initial_scheduler_context(
            &mut task_context.kernel_rsp,
            &mut task_context.fpu_state.0,
        );
        if installed.instruction_pointer != context.instruction_pointer
            || installed.user_stack_pointer != context.user_stack_pointer
            || installed.kernel_stack_top != context.kernel_stack_top
        {
            return Err("live CPL3 record context did not transfer into its selected task slot");
        }
        task_context.resume_mode = 2;
        Ok(context)
    })();
    let context = match image_result {
        Ok(context) => context,
        Err(reason) => {
            if store.record_for_slot(reservation.slot()).is_ok() {
                if store
                    .record_mut_for_slot(reservation.slot())
                    .and_then(|record| unsafe { record.abort_retryable(hhdm_offset) })
                    .is_err()
                {
                    unsafe { crate::page_table::activate_root(previous_root) };
                    return Err(
                        "live CPL3 prepare rollback failed; record and reservation retained",
                    );
                }
                if store
                    .clear_released_record_for_slot(reservation.slot())
                    .is_err()
                {
                    unsafe { crate::page_table::activate_root(previous_root) };
                    return Err(
                        "live CPL3 prepare rollback released resources but record clear failed",
                    );
                }
            }
            if store.image_for_process(process).is_ok() {
                if unsafe { store.unload_image_for_process(process, hhdm_offset) }.is_err() {
                    unsafe { crate::page_table::activate_root(previous_root) };
                    return Err(
                        "live CPL3 prepare rollback could not unload image; owner retained",
                    );
                }
            }
            unsafe { crate::page_table::activate_root(previous_root) };
            let _ = runtime.abort_task(process, reservation);
            unsafe {
                (*context_slot).kernel_rsp = 0;
                (*context_slot).resume_mode = 0;
                (*context_slot).fpu_state.0.fill(0);
            }
            PREEMPTIBLE_TASK_ROOTS_OBSERVED[reservation.slot()].store(0, Ordering::Release);
            return Err(reason);
        }
    };
    {
        let mut launches = PREEMPTIBLE_DYNAMIC_LAUNCHES.lock();
        if launches
            .register(reservation, service_id, required_role)
            .is_err()
        {
            let cleanup = store
                .record_mut_for_slot(reservation.slot())
                .and_then(|record| unsafe { record.abort_retryable(hhdm_offset) })
                .and_then(|_| store.clear_released_record_for_slot(reservation.slot()))
                .and_then(|_| unsafe { store.unload_image_for_process(process, hhdm_offset) });
            if cleanup.is_err() {
                unsafe { crate::page_table::activate_root(previous_root) };
                return Err(
                    "launch-table registration failed and prepared CPL3 resources remain owned",
                );
            }
            if runtime.abort_task(process, reservation).is_err() {
                unsafe { crate::page_table::activate_root(previous_root) };
                return Err(
                    "launch-table registration rollback could not abort its task reservation",
                );
            }
            unsafe { crate::page_table::activate_root(previous_root) };
            unsafe {
                (*context_slot).kernel_rsp = 0;
                (*context_slot).resume_mode = 0;
                (*context_slot).fpu_state.0.fill(0);
            }
            PREEMPTIBLE_TASK_ROOTS_OBSERVED[reservation.slot()].store(0, Ordering::Release);
            return Err("live CPL3 launch-table registration rejected the reservation");
        }
    }
    let committed = if reject_foreign_commit_for_test {
        runtime.commit_task(foreign_process, reservation)
    } else {
        runtime.commit_task(process, reservation)
    };
    let rejected_commit_left_task_unpublished = reject_foreign_commit_for_test
        && committed == Err(ProcessError::StaleTaskToken)
        && runtime.reservation_is_pending(reservation)
        && runtime.queue.state(reservation.slot()) == Ok(TaskState::Reserved)
        && PREEMPTIBLE_DYNAMIC_LAUNCHES
            .lock()
            .for_task_slot(reservation.slot())
            .is_some_and(|launch| launch.reservation == reservation);
    if committed != Ok(task_slot) {
        let rollback = store
            .record_mut_for_slot(reservation.slot())
            .and_then(|record| unsafe { record.abort_retryable(hhdm_offset) });
        if rollback.is_err() {
            unsafe { crate::page_table::activate_root(previous_root) };
            return Err("live CPL3 commit rejection cleanup failed; ownership retained");
        }
        if store
            .clear_released_record_for_slot(reservation.slot())
            .is_err()
            || unsafe { store.unload_image_for_process(process, hhdm_offset) }.is_err()
        {
            unsafe { crate::page_table::activate_root(previous_root) };
            return Err("live CPL3 commit rejection did not complete owner cleanup");
        }
        if runtime.abort_task(process, reservation).is_err() {
            unsafe { crate::page_table::activate_root(previous_root) };
            return Err("live CPL3 commit rejection cleanup could not abort its reservation");
        }
        PREEMPTIBLE_DYNAMIC_LAUNCHES
            .lock()
            .remove(reservation)
            .map_err(|_| "live CPL3 commit rejection left an unexpected launch-table owner")?;
        unsafe { crate::page_table::activate_root(previous_root) };
        unsafe {
            (*context_slot).kernel_rsp = 0;
            (*context_slot).resume_mode = 0;
            (*context_slot).fpu_state.0.fill(0);
        }
        PREEMPTIBLE_TASK_ROOTS_OBSERVED[reservation.slot()].store(0, Ordering::Release);
        if reject_foreign_commit_for_test
            && rejected_commit_left_task_unpublished
            && !runtime.reservation_is_pending(reservation)
            && unsafe { (*context_slot).kernel_rsp == 0 && (*context_slot).resume_mode == 0 }
            && PREEMPTIBLE_TASK_ROOTS_OBSERVED[reservation.slot()].load(Ordering::Acquire) == 0
            && store.is_empty()
            && PREEMPTIBLE_DYNAMIC_LAUNCHES
                .lock()
                .for_task_slot(reservation.slot())
                .is_none()
        {
            PREEMPTIBLE_REJECTED_TASK_GENERATION
                .store(reservation.generation() as u64, Ordering::Release);
            return Err("expected foreign-owner commit rejection rolled back atomically");
        }
        return Err("live CPL3 scheduler rejected task commit; rollback was attempted");
    }
    let dynamic_state = &PREEMPTIBLE_DYNAMIC_TASK_STATES[reservation.slot()];
    dynamic_state
        .generation
        .store(reservation.generation() as u64, Ordering::Release);
    dynamic_state.reuse_generation.store(0, Ordering::Release);
    dynamic_state.process.store(process, Ordering::Release);
    dynamic_state.timer_preemptions.store(0, Ordering::Release);
    G7_PROGRESS_SYSCALL_TRACE_COUNT.store(0, Ordering::Release);
    dynamic_state.exit_status.store(u64::MAX, Ordering::Release);
    dynamic_state.returned.store(false, Ordering::Release);
    dynamic_state
        .ipc_reclaim_fail_next
        .store(true, Ordering::Release);
    dynamic_state
        .ipc_reclaim_failure_observed
        .store(false, Ordering::Release);
    unsafe { crate::page_table::activate_root(previous_root) };
    Ok(context)
}

/// Release one switched-away record-backed CPL3 task while its owning process
/// root is active. Keeping teardown keyed by task slot and process token lets a
/// later supervisor reap several dynamic task records without relying on the
/// legacy slot-4 singleton.
unsafe fn release_reaped_cpl3_task_record(
    runtime: &mut LiveProcessTaskRuntime,
    process: u64,
    task_slot: usize,
    hhdm_offset: u64,
    fault: crate::task_execution::CleanupFault,
) -> Result<TaskReservation, &'static str> {
    if task_slot < DYNAMIC_CPL3_TASK_SLOT
        || task_slot >= PREEMPTIBLE_CONTEXT_CAPACITY
        || runtime.task_owner(task_slot) != Ok(process)
        || runtime.process_state(process) != Ok(ProcessState::Exiting)
        || runtime.process_tasks_quiescent(process) != Ok(true)
    {
        return Err(
            "CPL3 record teardown requires a quiescent exiting owner and valid dynamic slot",
        );
    }
    let previous_root = crate::page_table::active_root();
    let root = runtime
        .address_space_for_task(task_slot)
        .map_err(|_| "CPL3 record teardown lost the owner process root")?;
    unsafe { crate::page_table::activate_root(root) };
    if crate::page_table::active_root() != root {
        unsafe { crate::page_table::activate_root(previous_root) };
        return Err("CPL3 record teardown could not activate its process root");
    }
    let cleanup = (|| {
        let mut store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
        let record = store
            .record_for_slot(task_slot)
            .map_err(|_| "coordinator lost the committed CPL3 task record before reap")?;
        let reservation = record.reservation();
        let launch = PREEMPTIBLE_DYNAMIC_LAUNCHES
            .lock()
            .for_task_slot(task_slot)
            .ok_or("coordinator lost the registered dynamic launch before reap")?;
        if reservation.slot() != task_slot
            || reservation.process() != process
            || launch.reservation != reservation
            || launch.service_id_len == 0
            || launch.service_id_len > DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY
            || !valid_dynamic_service_id(&launch.service_id[..launch.service_id_len])
            || reservation.generation() as u64
                != PREEMPTIBLE_DYNAMIC_TASK_STATES[task_slot]
                    .generation
                    .load(Ordering::Acquire)
            || record.process() != process
            || store.image_for_process(process)?.root() != root
            || crate::page_table::active_root() != root
        {
            return Err("coordinator CPL3 task/image owner identity changed before reap");
        }
        let record = store.record_mut_for_slot(task_slot)?;
        let release = if fault == crate::task_execution::CleanupFault::None {
            unsafe { record.abort_retryable(hhdm_offset) }
        } else {
            unsafe { record.abort_retryable_with_fault(hhdm_offset, fault) }
        };
        release.map_err(|_| "coordinator could not release the switched-away CPL3 task record")?;
        store
            .clear_released_record_for_slot(task_slot)
            .map_err(|_| "coordinator could not clear released CPL3 task-record ownership")?;
        unsafe { store.unload_image_for_process(process, hhdm_offset) }
            .map_err(|_| "coordinator could not unload the reaped CPL3 process image")?;
        PREEMPTIBLE_DYNAMIC_LAUNCHES
            .lock()
            .remove(reservation)
            .map_err(|_| "coordinator could not retire the exact reaped launch-table owner")?;
        Ok(reservation)
    })();
    unsafe { crate::page_table::activate_root(previous_root) };
    if crate::page_table::active_root() != previous_root {
        return Err("coordinator could not restore its address-space root after CPL3 reap");
    }
    cleanup
}

/// Run four CPU-bound kernel tasks under APIC preemption: two tasks in each
/// of two process tokens. The fixture validates process-wide teardown.
/// The caller must configure and unmask the local timer first while IF=0.
pub unsafe fn timer_preemption_smoke(
) -> Result<(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, bool), &'static str> {
    let saved_flags: u64;
    asm!("pushfq; pop {}", out(reg) saved_flags, options(preserves_flags));
    if saved_flags & (1 << 9) != 0 {
        return Err("timer-preemption scheduler requires IF=0 at entry");
    }
    process_registry_capacity_self_test()?;
    reaper_request_queue_self_test()?;
    deferred_process_exit_self_test()?;
    graph_channel_capability_admission_self_test()?;

    // Exercise the generic bounded stack owner with a cardinality larger than
    // the two-task APIC fixture, then prove its mappings and frames can be
    // returned before the live process adopts any stack frames.
    let hhdm_offset = unsafe { crate::limine_hhdm_offset() }
        .ok_or("scheduler could not read the validated HHDM offset")?;
    let stack_root = crate::page_table::active_root();
    PREEMPTIBLE_KERNEL_ROOT.store(stack_root, Ordering::Release);
    PREEMPTIBLE_CR3_SWITCHES.store(0, Ordering::Relaxed);
    for observed in &PREEMPTIBLE_TASK_ROOTS_OBSERVED {
        observed.store(0, Ordering::Relaxed);
    }
    PREEMPTIBLE_CPL3_PROCESS_MASK.store(0, Ordering::Relaxed);
    PREEMPTIBLE_CPL3_TIMER_PREEMPTIONS.store(0, Ordering::Relaxed);
    for task in DYNAMIC_CPL3_TASK_SLOT..PREEMPTIBLE_CONTEXT_CAPACITY {
        let state = &PREEMPTIBLE_DYNAMIC_TASK_STATES[task];
        state.timer_preemptions.store(0, Ordering::Relaxed);
        state.generation.store(0, Ordering::Relaxed);
        state.reuse_generation.store(0, Ordering::Relaxed);
        state.process.store(0, Ordering::Relaxed);
        state.exit_status.store(u64::MAX, Ordering::Relaxed);
        state.returned.store(false, Ordering::Relaxed);
        state.ipc_reclaim_fail_next.store(false, Ordering::Relaxed);
        state
            .ipc_reclaim_failure_observed
            .store(false, Ordering::Relaxed);
    }
    PREEMPTIBLE_G7_CROSS_PROCESS_IPC_VERIFIED.store(false, Ordering::Relaxed);
    dynamic_cpl3_task_state_slot_self_test()?;
    dynamic_launch_table_self_test()?;
    crate::serial_write("QOSys: dynamic CPL3 launch-table self-test passed; capacity=bounded; key=process_token,task_slot,generation; duplicate_slot=refused; stale_owner=refused; service_id=validated; service_roles=application,executive,driver; service_role=bound; role_mismatch=refused; remove=exact_owner.\n");
    PREEMPTIBLE_REJECTED_TASK_GENERATION.store(0, Ordering::Relaxed);
    PREEMPTIBLE_CPL3_TASK_MASK.store(0, Ordering::Relaxed);
    for token in &PREEMPTIBLE_PROCESS_TOKENS {
        token.store(0, Ordering::Relaxed);
    }
    for token in &PREEMPTIBLE_CPL3_REAP_ORDER {
        token.store(0, Ordering::Relaxed);
    }
    for records in [
        &PREEMPTIBLE_REAP_TERMINATION_KIND,
        &PREEMPTIBLE_REAP_TERMINATION_STATUS,
        &PREEMPTIBLE_REAP_TERMINATION_VECTOR,
        &PREEMPTIBLE_REAP_TERMINATION_ERROR,
        &PREEMPTIBLE_REAP_TERMINATION_ADDRESS,
        &PREEMPTIBLE_REAP_TERMINATION_RIP,
    ] {
        for field in records {
            field.store(0, Ordering::Relaxed);
        }
    }
    for task in 0..LIVE_SCHEDULED_TASK_COUNT {
        PREEMPTIBLE_CPL3_LOOP_FRAMES[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_CPL3_SIGNALS_SENT[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_CPL3_SIGNAL_AT_RETURN[task].store(u64::MAX, Ordering::Relaxed);
        PREEMPTIBLE_CPL3_RESUME_SYSCALLS[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_CPL3_EXIT_SYSCALLS[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS[task].store(0, Ordering::Relaxed);
    }
    PREEMPTIBLE_CPL3_FIXTURE_RETURNED.store(0, Ordering::Relaxed);
    PREEMPTIBLE_CPL3_EXIT_REAPED_MASK.store(0, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.store(0, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_PROBE_COMPLETED.store(false, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_PROBE_LAST_EXPECTED_MASK.store(0, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_PROBE_LAST_WOKEN_MASK.store(0, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_PROBE_TASK0_STATE_WAIT_DIAG.store(0, Ordering::Relaxed);
    for task in 0..PREEMPTIBLE_CONTEXT_CAPACITY {
        PREEMPTIBLE_IDLE_PROBE_TASK_STATE_DIAGS[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_IDLE_PROBE_TASK_OWNER_DIAGS[task].store(0, Ordering::Relaxed);
    }
    PREEMPTIBLE_IDLE_PROBE_LAST_CPL3_ACTIVE_MASK.store(0, Ordering::Relaxed);
    for flag_address in &PREEMPTIBLE_CPL3_TIMER_FLAG_HHDM_ADDRESS {
        flag_address.store(0, Ordering::Relaxed);
    }
    QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.store(0, Ordering::Relaxed);
    let stack_probe =
        unsafe { crate::task_stack::TaskStackSet::<3>::allocate(stack_root, hhdm_offset) }?;
    for task in 0..3 {
        let base = stack_probe
            .base(task)
            .ok_or("generic task-stack base missing")?;
        let guard =
            crate::vm_layout::task_stack_guard(task).ok_or("generic task-stack guard missing")?;
        if crate::page_table::lookup(stack_root, guard, hhdm_offset)
            != Err(crate::page_table::PageTableError::MissingEntry)
        {
            return Err("generic task-stack guard mapping invariant failed");
        }
        for page in 0..PREEMPTION_STACK_PAGE_COUNT {
            let mapping = crate::page_table::lookup(
                stack_root,
                base + page as u64 * crate::vm_layout::PAGE_SIZE,
                hhdm_offset,
            )
            .map_err(|_| "generic task-stack mapping missing")?;
            if Some(mapping.physical_page) != stack_probe.frame(task, page)
                || mapping.user
                || mapping.executable
                || !mapping.writable
            {
                return Err("generic task-stack mapping permission/ownership mismatch");
            }
        }
    }
    unsafe { stack_probe.release_unowned(stack_root, hhdm_offset) }?;

    let single_stack = unsafe {
        crate::task_stack::TaskKernelStack::allocate(
            stack_root,
            hhdm_offset,
            PREEMPTIBLE_TASK_COUNT,
        )
    }?;
    let single_stack_check = (|| {
        let base = single_stack.base();
        let expected_base = crate::vm_layout::task_stack_base(PREEMPTIBLE_TASK_COUNT)
            .ok_or("single task-stack VM slot is outside the reservation")?;
        let guard = crate::vm_layout::task_stack_guard(PREEMPTIBLE_TASK_COUNT)
            .ok_or("single task-stack guard is outside the reservation")?;
        if base != expected_base
            || single_stack.top() != base + crate::vm_layout::TASK_STACK_SIZE
            || crate::page_table::lookup(stack_root, guard, hhdm_offset)
                != Err(crate::page_table::PageTableError::MissingEntry)
        {
            return Err("single task-stack base/top/guard invariant failed");
        }
        for page in 0..PREEMPTION_STACK_PAGE_COUNT {
            let address = base + page as u64 * crate::vm_layout::PAGE_SIZE;
            let mapping = crate::page_table::lookup(stack_root, address, hhdm_offset)
                .map_err(|_| "single task-stack mapping is missing")?;
            if Some(mapping.physical_page) != single_stack.frame(page)
                || mapping.user
                || mapping.executable
                || !mapping.writable
            {
                return Err("single task-stack frame or permission mismatch");
            }
        }
        Ok(())
    })();
    let single_stack_release = unsafe { single_stack.release_unowned(stack_root, hhdm_offset) };
    single_stack_check?;
    single_stack_release?;

    let contexts = core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS).cast::<PreemptibleTaskContext>();
    for task in 0..PREEMPTIBLE_TASK_COUNT {
        // Mode 2 resumes the initial cooperative frame and enables IF before
        // task code; mode 1 resumes a complete hardware-interrupt frame.
        unsafe { (*contexts.add(task)).resume_mode = 2 };
    }
    PREEMPTIBLE_REAP_REQUESTS.reset();
    for process in 0..PROCESS_REGISTRY_CAPACITY {
        PREEMPTIBLE_EXIT_FRAMES[process].store(0, Ordering::Relaxed);
    }
    unsafe { PREEMPTIBLE_PROCESS_RUNTIME.initialize(ProcessTaskRuntime::new()) };
    for diagnostic in &PREEMPTIBLE_PROCESS_EXIT_REQUEST_DIAGS {
        diagnostic.store(0, Ordering::Relaxed);
    }
    PREEMPTIBLE_PROCESS_EXIT_EVENT_SEQUENCE.store(0, Ordering::Relaxed);
    for event in &PREEMPTIBLE_PROCESS_EXIT_EVENTS {
        event.store(0, Ordering::Relaxed);
    }
    let (processes, task_stack_frames, task_stack_bases, process_roots) = {
        let runtime = unsafe { PREEMPTIBLE_PROCESS_RUNTIME.get_mut() };
        let mut processes = [0; PROCESS_REGISTRY_CAPACITY];
        for process in &mut processes {
            *process = runtime
                .create_process()
                .map_err(|_| "scheduler failed to create both kernel processes")?;
        }
        let stack_set = unsafe {
            crate::task_stack::TaskStackSet::<PREEMPTIBLE_TASK_COUNT>::allocate(
                stack_root,
                hhdm_offset,
            )
        }?;
        let (task_stack_frames, task_stack_bases) = stack_set.into_parts();
        let mut process_roots = [0u64; PROCESS_REGISTRY_CAPACITY];
        for process_index in 0..PROCESS_REGISTRY_CAPACITY {
            let clone = match unsafe { crate::page_table::clone_root(stack_root, hhdm_offset) } {
                Ok(clone) => clone,
                Err(_) => {
                    for prior_root in process_roots.into_iter().filter(|root| *root != 0) {
                        let _ = unsafe {
                            crate::page_table::destroy_cloned_root(prior_root, hhdm_offset)
                        };
                    }
                    return Err("could not create process-owned page-table root");
                }
            };
            process_roots[process_index] = clone.new_root;
            runtime
                .attach_address_space(processes[process_index], clone.new_root)
                .map_err(|_| "could not bind page-table root to process generation token")?;
        }
        for task in 0..PREEMPTIBLE_TASK_COUNT {
            let guard = crate::vm_layout::task_stack_guard(task)
                .ok_or("task stack guard address underflow")?;
            if crate::interrupts::guard_page_fault_self_test(guard).is_err() {
                return Err("controlled supervisor guard-page #PF recovery failed");
            }
        }
        for task in 0..PREEMPTIBLE_TASK_COUNT {
            for page in 0..PREEMPTION_STACK_PAGE_COUNT {
                let offset = (task * PREEMPTION_STACK_PAGE_COUNT + page) as u64;
                let object_id = PREEMPTIBLE_STACK_OBJECT_BASE + offset;
                runtime
                    .create_frame_object(
                        processes[task / TASKS_PER_PROCESS],
                        object_id,
                        crate::capability::RIGHT_CLOSE,
                        task_stack_frames[task][page],
                        &crate::BootFrameManager,
                    )
                    .map_err(|_| "process could not adopt an owned task-stack frame")?;
                runtime
                    .open_handle(
                        processes[task / TASKS_PER_PROCESS],
                        object_id,
                        crate::capability::RIGHT_CLOSE,
                    )
                    .map_err(|_| "process could not create a task-stack frame handle")?;
            }
        }
        for process in 0..PROCESS_REGISTRY_CAPACITY {
            let exit_frame = unsafe { crate::allocate_boot_frame() }
                .map_err(|_| "scheduler process could not allocate its owned frame")?;
            let object_id = 0x5155_414e_5455_4d30 + process as u64;
            runtime
                .create_frame_object(
                    processes[process],
                    object_id,
                    crate::capability::RIGHT_CLOSE,
                    exit_frame,
                    &crate::BootFrameManager,
                )
                .map_err(|_| "scheduler process could not adopt its owned frame")?;
            runtime
                .open_handle(
                    processes[process],
                    object_id,
                    crate::capability::RIGHT_CLOSE,
                )
                .map_err(|_| "scheduler process could not open its owned frame handle")?;
            PREEMPTIBLE_EXIT_FRAMES[process].store(exit_frame, Ordering::Release);
        }
        let (fixture_send, dynamic_receive, dynamic_endpoint_generation) = runtime
            .admit_ipc_endpoint(
                G7_ENDPOINT_TO_DYNAMIC_OBJECT_ID,
                processes[2],
                processes[1],
                processes[2],
            )
            .map_err(|error| match error {
                ProcessError::Capability(crate::capability::CapabilityError::Invalid) => {
                    "G7 endpoint A admission returned capability Invalid"
                }
                ProcessError::Capability(crate::capability::CapabilityError::NoSpace) => {
                    "G7 endpoint A admission returned capability NoSpace"
                }
                ProcessError::Capability(crate::capability::CapabilityError::AccessDenied) => {
                    "G7 endpoint A admission returned capability AccessDenied"
                }
                ProcessError::SchedulerQueueInvalid => {
                    "G7 endpoint A admission failed registry rollback"
                }
                _ => "G7 endpoint A admission returned another process error",
            })?;
        let (dynamic_send, fixture_receive, fixture_endpoint_generation) = runtime
            .admit_ipc_endpoint(
                G7_ENDPOINT_TO_FIXTURE_OBJECT_ID,
                processes[1],
                processes[2],
                processes[1],
            )
            .map_err(|_| "G7 supervisor could not grant dynamic SEND and fixture RECEIVE")?;
        let (secondary_send, primary_receive_secondary, primary_endpoint_generation) = runtime
            .admit_ipc_endpoint(
                G7_ENDPOINT_TO_PRIMARY_OBJECT_ID,
                processes[2],
                processes[3],
                processes[2],
            )
            .map_err(|_| "G7 supervisor could not grant secondary SEND and primary RECEIVE")?;
        let (primary_send_secondary, secondary_receive, secondary_endpoint_generation) = runtime
            .admit_ipc_endpoint(
                G7_ENDPOINT_TO_SECONDARY_OBJECT_ID,
                processes[3],
                processes[2],
                processes[3],
            )
            .map_err(|_| "G7 supervisor could not grant primary SEND and secondary RECEIVE")?;
        let (boot_graph_generation, active_profile, graph_channels) = crate::vfs::with_module_bytes(
            b"/boot/qosys-boot-graph.v0",
            |graph_bytes| -> Result<(u64, u8, [(u64, u64, u64); 8]), &'static str> {
                let graph = crate::boot_manifest::BootServiceGraph::parse(graph_bytes)
                    .map_err(|_| "G7 supervisor could not parse /boot/qosys-boot-graph.v0")?;
                let first_binding = graph
                    .bindings()
                    .next()
                    .ok_or("G7 boot graph missing active backend binding")?;
                let active_profile = if first_binding.logical_backend != b"vqpu.local" {
                    return Err("G7 active binding logical backend must be vqpu.local");
                } else if first_binding.driver_id == b"qdriver.ideal"
                    && first_binding.profile == b"profile.ideal"
                {
                    1u8
                } else if first_binding.driver_id == b"qdriver.alternate"
                    && first_binding.profile == b"profile.alternate"
                {
                    2u8
                } else {
                    return Err("G7 active binding references unknown driver profile");
                };
                let service_process = |id: &[u8]| -> Option<u64> {
                    match id {
                        b"app.primary" => Some(processes[2]),
                        b"app.secondary" => Some(processes[3]),
                        b"qexecd" => Some(processes[4]),
                        b"qdriver.ideal" => Some(processes[5]),
                        b"qdriver.alternate" => Some(processes[6]),
                        _ => None,
                    }
                };
                let mut channels = [(0u64, 0u64, 0u64); 8];
                let mut count = 0usize;
                for channel in graph.channels() {
                    if count >= 8 {
                        return Err("G7 boot graph exceeded 8 channels");
                    }
                    let sender = service_process(channel.sender)
                        .ok_or("G7 boot graph channel sender unknown")?;
                    let receiver = service_process(channel.receiver)
                        .ok_or("G7 boot graph channel receiver unknown")?;
                    channels[count] = (
                        G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + count as u64,
                        sender,
                        receiver,
                    );
                    count += 1;
                }
                if count != 8 {
                    return Err("G7 boot graph did not declare 8 channels");
                }
                Ok((graph.generation(), active_profile, channels))
            },
        )
        .map_err(|_| "G7 supervisor could not read /boot/qosys-boot-graph.v0")??;
        let mut graph_handles = [(0u64, 0u64, 0u32); 8];
        for (idx, (object_id, sender, receiver)) in graph_channels.iter().copied().enumerate() {
            let admitted = runtime
                .admit_ipc_endpoint(object_id, receiver, sender, receiver)
                .map_err(|_| "G7 supervisor could not grant graph channel endpoint")?;
            graph_handles[idx] = admitted;
            if admitted.2 == 0
                || runtime.resolve_ipc_endpoint(sender, admitted.0, crate::capability::RIGHT_SEND)
                    != Ok((object_id, receiver))
                || runtime.resolve_ipc_endpoint(
                    receiver,
                    admitted.1,
                    crate::capability::RIGHT_RECEIVE,
                ) != Ok((object_id, receiver))
                || runtime.resolve_ipc_endpoint(
                    sender,
                    admitted.0,
                    crate::capability::RIGHT_RECEIVE,
                ) != Err(ProcessError::Capability(
                    crate::capability::CapabilityError::AccessDenied,
                ))
                || runtime.resolve_ipc_endpoint(
                    receiver,
                    admitted.1,
                    crate::capability::RIGHT_SEND,
                ) != Err(ProcessError::Capability(
                    crate::capability::CapabilityError::AccessDenied,
                ))
            {
                return Err("G7 graph channel capabilities did not resolve with least rights");
            }
        }
        let (primary_qexecd_send, qexecd_primary_receive, primary_qexecd_generation) =
            graph_handles[0];
        let (qexecd_primary_send, primary_qexecd_receive, qexecd_primary_generation) =
            graph_handles[1];
        if graph_handles[2].0 != 0x0000_0001_0000_0003
            || graph_handles[2].1 != 0x0000_0001_0000_0003
            || graph_handles[3].0 != 0x0000_0001_0000_0004
            || graph_handles[3].1 != 0x0000_0001_0000_0004
            || graph_handles[4].0 != 0x0000_0001_0000_0005
            || graph_handles[4].1 != 0x0000_0001_0000_0001
            || graph_handles[5].0 != 0x0000_0001_0000_0002
            || graph_handles[5].1 != 0x0000_0001_0000_0006
            || graph_handles[6].0 != 0x0000_0001_0000_0007
            || graph_handles[6].1 != 0x0000_0001_0000_0001
            || graph_handles[7].0 != 0x0000_0001_0000_0002
            || graph_handles[7].1 != 0x0000_0001_0000_0008
        {
            return Err("G7 graph channel handle tokens did not match service slot contract");
        }
        let (boot_policy_send, boot_policy_receive, boot_policy_generation) = runtime
            .admit_ipc_endpoint(
                G7_ENDPOINT_BOOT_POLICY_OBJECT_ID,
                processes[4],
                processes[0],
                processes[4],
            )
            .map_err(|_| "G7 supervisor could not grant boot-policy endpoint")?;
        if boot_policy_generation == 0
            || boot_policy_receive != 0x0000_0001_0000_0009
            || runtime.resolve_ipc_endpoint(
                processes[0],
                boot_policy_send,
                crate::capability::RIGHT_SEND,
            ) != Ok((G7_ENDPOINT_BOOT_POLICY_OBJECT_ID, processes[4]))
            || runtime.resolve_ipc_endpoint(
                processes[4],
                boot_policy_receive,
                crate::capability::RIGHT_RECEIVE,
            ) != Ok((G7_ENDPOINT_BOOT_POLICY_OBJECT_ID, processes[4]))
        {
            return Err("G7 boot-policy endpoint capability check failed");
        }
        let mut boot_policy_wire = [0u8; 16];
        boot_policy_wire[0..4].copy_from_slice(b"QCFG");
        boot_policy_wire[4] = 1;
        boot_policy_wire[5] = active_profile;
        boot_policy_wire[8..16].copy_from_slice(&boot_graph_generation.to_le_bytes());
        let policy_payload =
            crate::ipc::FramePayload::copy_from_kernel_slice(hhdm_offset, &boot_policy_wire)
                .map_err(|_| "G7 supervisor could not allocate boot-policy frame")?;
        if let Err(mut failure) =
            runtime.send_ipc_message(processes[0], boot_policy_send, policy_payload, &[])
        {
            let _ = failure.payload.release();
            return Err("G7 supervisor could not enqueue boot-policy message");
        }
        if fixture_send != G7_FIXTURE_SEND_HANDLE
            || dynamic_receive != G7_DYNAMIC_RECEIVE_HANDLE
            || dynamic_send != G7_DYNAMIC_SEND_HANDLE
            || fixture_receive != G7_FIXTURE_RECEIVE_HANDLE
            || primary_receive_secondary != G7_PRIMARY_RECEIVE_SECONDARY_HANDLE
            || primary_send_secondary != G7_PRIMARY_SEND_SECONDARY_HANDLE
            || secondary_send != G7_SECONDARY_SEND_PRIMARY_HANDLE
            || secondary_receive != G7_SECONDARY_RECEIVE_PRIMARY_HANDLE
            || primary_qexecd_send != G7_PRIMARY_QEXECD_SEND_HANDLE
            || primary_qexecd_receive != G7_PRIMARY_QEXECD_RESULT_HANDLE
            || qexecd_primary_receive != G7_QEXECD_PRIMARY_RECEIVE_HANDLE
            || qexecd_primary_send != G7_QEXECD_PRIMARY_SEND_HANDLE
            || dynamic_endpoint_generation == 0
            || fixture_endpoint_generation == 0
            || primary_endpoint_generation == 0
            || secondary_endpoint_generation == 0
            || primary_qexecd_generation == 0
            || qexecd_primary_generation == 0
            || runtime.resolve_ipc_endpoint(
                processes[1],
                fixture_send,
                crate::capability::RIGHT_SEND,
            ) != Ok((G7_ENDPOINT_TO_DYNAMIC_OBJECT_ID, processes[2]))
            || runtime.resolve_ipc_endpoint(
                processes[1],
                fixture_receive,
                crate::capability::RIGHT_RECEIVE,
            ) != Ok((G7_ENDPOINT_TO_FIXTURE_OBJECT_ID, processes[1]))
            || runtime.resolve_ipc_endpoint(
                processes[2],
                dynamic_send,
                crate::capability::RIGHT_SEND,
            ) != Ok((G7_ENDPOINT_TO_FIXTURE_OBJECT_ID, processes[1]))
            || runtime.resolve_ipc_endpoint(
                processes[2],
                dynamic_receive,
                crate::capability::RIGHT_RECEIVE,
            ) != Ok((G7_ENDPOINT_TO_DYNAMIC_OBJECT_ID, processes[2]))
            || runtime.resolve_ipc_endpoint(
                processes[3],
                secondary_send,
                crate::capability::RIGHT_SEND,
            ) != Ok((G7_ENDPOINT_TO_PRIMARY_OBJECT_ID, processes[2]))
            || runtime.resolve_ipc_endpoint(
                processes[2],
                primary_receive_secondary,
                crate::capability::RIGHT_RECEIVE,
            ) != Ok((G7_ENDPOINT_TO_PRIMARY_OBJECT_ID, processes[2]))
            || runtime.resolve_ipc_endpoint(
                processes[2],
                primary_send_secondary,
                crate::capability::RIGHT_SEND,
            ) != Ok((G7_ENDPOINT_TO_SECONDARY_OBJECT_ID, processes[3]))
            || runtime.resolve_ipc_endpoint(
                processes[3],
                secondary_receive,
                crate::capability::RIGHT_RECEIVE,
            ) != Ok((G7_ENDPOINT_TO_SECONDARY_OBJECT_ID, processes[3]))
            || runtime.resolve_ipc_endpoint(
                processes[1],
                fixture_send,
                crate::capability::RIGHT_RECEIVE,
            ) != Err(ProcessError::Capability(
                crate::capability::CapabilityError::AccessDenied,
            ))
            || runtime.resolve_ipc_endpoint(
                processes[3],
                secondary_send,
                crate::capability::RIGHT_RECEIVE,
            ) != Err(ProcessError::Capability(
                crate::capability::CapabilityError::AccessDenied,
            ))
            || runtime.resolve_ipc_endpoint(
                processes[2],
                primary_receive_secondary,
                crate::capability::RIGHT_SEND,
            ) != Err(ProcessError::Capability(
                crate::capability::CapabilityError::AccessDenied,
            ))
            || runtime.resolve_ipc_endpoint(
                processes[2],
                dynamic_receive,
                crate::capability::RIGHT_SEND,
            ) != Err(ProcessError::Capability(
                crate::capability::CapabilityError::AccessDenied,
            ))
        {
            return Err("G7 reciprocal endpoint capabilities did not resolve with least rights");
        }
        if runtime.create_wait_object() != Ok(TIMER_WAIT_OBJECT) {
            return Err("scheduler failed to create the APIC timer wait object");
        }
        if runtime.create_wait_object() != Ok(TIMEOUT_WAIT_OBJECT) {
            return Err("scheduler failed to create the timeout wait object");
        }
        if runtime.create_wait_object() != Ok(IDLE_PROBE_WAIT_OBJECT) {
            return Err("scheduler failed to create the idle-probe wait object");
        }
        for task in 0..PREEMPTIBLE_TASK_COUNT {
            let process = task / TASKS_PER_PROCESS;
            runtime
                .spawn_task(processes[process], task)
                .map_err(|_| "kernel process rejected one of its scheduler tasks")?;
        }
        unsafe {
            task_execution_record_prepare_abort_smoke(
                runtime,
                processes[0],
                process_roots[0],
                hhdm_offset,
            )
        }?;
        unsafe {
            task_execution_multi_process_store_smoke(
                runtime,
                processes[1],
                process_roots[1],
                processes[2],
                process_roots[2],
                hhdm_offset,
            )
        }?;
        if !matches!(
            unsafe {
                admit_live_cpl3_record_task(
                    runtime,
                    processes[2],
                    DYNAMIC_CPL3_TASK_SLOT,
                    b"qexecd",
                    crate::boot_manifest::ServiceRole::Executive,
                    processes[0],
                    hhdm_offset,
                    true,
                )
            },
            Err("expected foreign-owner commit rejection rolled back atomically")
        ) {
            return Err("live CPL3 foreign-owner commit rejection was not failure-atomic");
        }
        let rejected_generation = PREEMPTIBLE_REJECTED_TASK_GENERATION.load(Ordering::Acquire);
        let retry_reservation = runtime
            .reserve_task(processes[2])
            .map_err(|_| "live CPL3 rejection did not release its task slot")?;
        if retry_reservation.slot() != DYNAMIC_CPL3_TASK_SLOT
            || retry_reservation.generation() as u64 != rejected_generation + 1
            || !runtime.reservation_is_pending(retry_reservation)
        {
            return Err("live CPL3 rejected reservation did not advance generation on reuse");
        }
        runtime
            .abort_task(processes[2], retry_reservation)
            .map_err(|_| "live CPL3 rejected-slot generation probe could not abort")?;
        crate::serial_write("QOSys: live CPL3 foreign-owner commit rejection rollback passed; selected_service=qexecd; selected_role=executive; rejected=StaleTaskToken; runnable_publication=none; task_record_and_image=cleared; stack_mappings_and_frames=released; rejected_generation=");
        crate::serial_write_u64(rejected_generation);
        crate::serial_write("; next_generation=");
        crate::serial_write_u64(retry_reservation.generation() as u64);
        crate::serial_write("; context_and_root_binding=cleared.\n");
        let _ = unsafe {
            admit_live_cpl3_record_task(
                runtime,
                processes[2],
                DYNAMIC_CPL3_TASK_SLOT,
                b"app.primary",
                crate::boot_manifest::ServiceRole::Application,
                processes[0],
                hhdm_offset,
                false,
            )
        }?;
        let _ = unsafe {
            admit_live_cpl3_record_task(
                runtime,
                processes[3],
                DYNAMIC_CPL3_SECONDARY_TASK_SLOT,
                b"app.secondary",
                crate::boot_manifest::ServiceRole::Application,
                processes[0],
                hhdm_offset,
                false,
            )
        }?;
        let _ = unsafe {
            admit_live_cpl3_record_task(
                runtime,
                processes[4],
                DYNAMIC_CPL3_QEXECD_TASK_SLOT,
                b"qexecd",
                crate::boot_manifest::ServiceRole::Executive,
                processes[0],
                hhdm_offset,
                false,
            )
        }?;
        let _ = unsafe {
            admit_live_cpl3_record_task(
                runtime,
                processes[5],
                DYNAMIC_CPL3_QDRIVER_IDEAL_TASK_SLOT,
                b"qdriver.ideal",
                crate::boot_manifest::ServiceRole::Driver,
                processes[0],
                hhdm_offset,
                false,
            )
        }?;
        let _ = unsafe {
            admit_live_cpl3_record_task(
                runtime,
                processes[6],
                DYNAMIC_CPL3_QDRIVER_ALTERNATE_TASK_SLOT,
                b"qdriver.alternate",
                crate::boot_manifest::ServiceRole::Driver,
                processes[0],
                hhdm_offset,
                false,
            )
        }?;
        for process in processes {
            if runtime.begin_exit_if_quiescent(process) != Err(ProcessError::ProcessNotQuiescent) {
                return Err("process exit was not rejected while its runtime task was READY");
            }
        }
        if runtime.dispatch_next() != Ok(Some(0)) || !runtime.validate() {
            return Err("scheduler queue failed initial task dispatch");
        }
        if runtime.begin_exit_with_teardown(processes[0]) != Err(ProcessError::ProcessNotQuiescent)
            || runtime.process_state(processes[0]) != Ok(ProcessState::Active)
            || runtime.current_task() != Some(0)
        {
            return Err("running runtime process exit did not fail atomically");
        }
        (
            processes,
            task_stack_frames,
            task_stack_bases,
            process_roots,
        )
    };
    for (index, process) in processes.iter().copied().enumerate() {
        PREEMPTIBLE_PROCESS_TOKENS[index].store(process, Ordering::Release);
    }
    unsafe {
        crate::user_mode::process_root_mapping_smoke(
            hhdm_offset,
            stack_root,
            process_roots[0],
            process_roots[1],
        )
    }?;
    for task in 0..PREEMPTIBLE_TASK_COUNT {
        PREEMPTIBLE_PROGRESS[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_DONE[task].store(false, Ordering::Relaxed);
    }
    for task in 0..PREEMPTIBLE_CONTEXT_CAPACITY {
        PREEMPTIBLE_VOLUNTARY_DISPATCH_NS[task].store(0, Ordering::Relaxed);
        PREEMPTIBLE_VOLUNTARY_GRACE_ARMED[task].store(false, Ordering::Relaxed);
    }
    PREEMPTIBLE_SWITCHES.store(0, Ordering::Relaxed);
    PREEMPTIBLE_FPU_ERRORS.store(0, Ordering::Relaxed);
    PREEMPTIBLE_SCHEDULER_ERRORS.store(0, Ordering::Relaxed);
    PREEMPTIBLE_SCHEDULER_ERROR_FIRST_SITE.store(0, Ordering::Relaxed);
    PREEMPTIBLE_SCHEDULER_ERROR_LAST_SITE.store(0, Ordering::Relaxed);
    PREEMPTIBLE_TIMER_WAKEUPS.store(0, Ordering::Relaxed);
    PREEMPTIBLE_TIMEOUT_WAKEUPS.store(0, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_TICKS.store(0, Ordering::Relaxed);
    PREEMPTIBLE_IDLE_WAKEUPS.store(0, Ordering::Relaxed);
    PREEMPTIBLE_MAIN_RSP = 0;
    PREEMPTIBLE_IDLE_CONTEXT_RSP = 0;
    PREEMPTIBLE_IDLE_INTERRUPT_RSP = 0;
    QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);

    let main_fpu = core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_FPU_STATE);
    asm!("fxsave64 [{}]", in(reg) main_fpu, options(nostack, preserves_flags));
    for task in 0..PREEMPTIBLE_TASK_COUNT {
        core::ptr::copy_nonoverlapping(
            main_fpu.cast::<u8>(),
            core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[task].fpu_state).cast::<u8>(),
            512,
        );
    }
    core::ptr::copy_nonoverlapping(
        main_fpu.cast::<u8>(),
        core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE).cast::<u8>(),
        512,
    );
    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
        core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[0].fpu_state) as u64,
        Ordering::Release,
    );

    let trampoline = qosys_preemptible_task_trampoline as *const () as usize as u64;
    for task in 0..PREEMPTIBLE_TASK_COUNT {
        let stack_top = task_stack_bases[task] + PREEMPTION_STACK_BYTES as u64;
        let initial_rsp = stack_top - (7 * core::mem::size_of::<u64>()) as u64;
        let frame = initial_rsp as *mut u64;
        for slot in 0..6 {
            frame.add(slot).write(0);
        }
        frame.add(6).write(trampoline);
        PREEMPTIBLE_CONTEXTS[task].kernel_rsp = initial_rsp;
    }
    let idle_trampoline = qosys_preemptible_idle_trampoline as *const () as usize as u64;
    let idle_stack_start = core::ptr::addr_of!(PREEMPTIBLE_IDLE_STACK) as u64;
    let idle_stack_top = idle_stack_start + PREEMPTION_STACK_BYTES as u64;
    let idle_initial_rsp = idle_stack_top - (7 * core::mem::size_of::<u64>()) as u64;
    let idle_frame = idle_initial_rsp as *mut u64;
    for slot in 0..6 {
        idle_frame.add(slot).write(0);
    }
    idle_frame.add(6).write(idle_trampoline);
    PREEMPTIBLE_IDLE_CONTEXT_RSP = idle_initial_rsp;

    let initial_process_root = unsafe {
        let runtime = PREEMPTIBLE_PROCESS_RUNTIME.get_mut();
        let root = runtime
            .address_space_for_task(0)
            .map_err(|_| "first kernel task has no process-owned CR3 root")?;
        activate_preemptible_task_root(0, root).and_then(|active_root| {
            crate::syscall::activate_thread_entry_stack(0)
                .map(|_| active_root)
                .map_err(|_| ProcessError::InvalidAddressSpaceRoot)
        })
    }
    .map_err(|_| "first kernel task has no process-owned CR3 root")?;
    if initial_process_root != process_roots[0] || process_roots[0] == process_roots[1] {
        return Err("process-generation tokens do not own distinct page-table roots");
    }
    let coordinator_fpu_value = qosys_context_switch_with_fpu_marker(
        core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_RSP),
        PREEMPTIBLE_CONTEXTS[0].kernel_rsp,
        main_fpu,
        COORDINATOR_FPU_MARKER,
    );
    if coordinator_fpu_value != COORDINATOR_FPU_MARKER {
        PREEMPTIBLE_FPU_ERRORS.fetch_add(1, Ordering::Relaxed);
    }
    unsafe { activate_preemptible_kernel_root() }
        .map_err(|_| "coordinator could not activate the kernel page-table root")?;
    unsafe { crate::syscall::activate_bootstrap_entry_stack() }
        .map_err(|_| "scheduler could not restore coordinator entry stack")?;
    if unsafe { crate::page_table::active_root() } != stack_root {
        return Err("scheduler did not restore the kernel CR3 before coordinator resume");
    }

    let dynamic_state = &PREEMPTIBLE_DYNAMIC_TASK_STATES[DYNAMIC_CPL3_TASK_SLOT];
    let secondary_state = &PREEMPTIBLE_DYNAMIC_TASK_STATES[DYNAMIC_CPL3_SECONDARY_TASK_SLOT];
    let qexecd_state = &PREEMPTIBLE_DYNAMIC_TASK_STATES[DYNAMIC_CPL3_QEXECD_TASK_SLOT];
    let qdriver_ideal_state =
        &PREEMPTIBLE_DYNAMIC_TASK_STATES[DYNAMIC_CPL3_QDRIVER_IDEAL_TASK_SLOT];
    let qdriver_alternate_state =
        &PREEMPTIBLE_DYNAMIC_TASK_STATES[DYNAMIC_CPL3_QDRIVER_ALTERNATE_TASK_SLOT];
    let dynamic_task_reservation = if dynamic_state.returned.load(Ordering::Acquire)
        && dynamic_state.timer_preemptions.load(Ordering::Acquire) > 0
        && secondary_state.returned.load(Ordering::Acquire)
        && secondary_state.timer_preemptions.load(Ordering::Acquire) > 0
        && qexecd_state.returned.load(Ordering::Acquire)
        && qdriver_ideal_state.returned.load(Ordering::Acquire)
        && qdriver_alternate_state.returned.load(Ordering::Acquire)
    {
        let runtime = unsafe { PREEMPTIBLE_PROCESS_RUNTIME.get_mut() };
        for process in processes.iter().skip(PROCESS_COUNT).copied() {
            if runtime.process_state(process) != Ok(ProcessState::Exiting)
                || runtime.process_tasks_quiescent(process) != Ok(true)
            {
                return Err(
                    "dynamic record teardown began before its process switched out and quiesced",
                );
            }
        }
        // Exit status 42 is reached only after the CPL3 fixture checks exact
        // QOSY copyout, ENOSPC preservation, return lengths, zero handles,
        // and a retrying empty poll after injected committed-receive cleanup.
        let payload_verified = dynamic_state.exit_status.load(Ordering::Acquire) == 42;
        let secondary_payload_verified = secondary_state.exit_status.load(Ordering::Acquire) == 44;
        let qexecd_verified = qexecd_state.exit_status.load(Ordering::Acquire) == 51;
        let qdriver_ideal_verified =
            qdriver_ideal_state.exit_status.load(Ordering::Acquire) == 52;
        let qdriver_alternate_verified =
            qdriver_alternate_state.exit_status.load(Ordering::Acquire) == 53;
        let reclaim_retry_verified = dynamic_state
            .ipc_reclaim_failure_observed
            .load(Ordering::Acquire)
            && secondary_state
                .ipc_reclaim_failure_observed
                .load(Ordering::Acquire)
            && runtime
                .deferred_ipc_payload_reclaims
                .iter()
                .all(Option::is_none);
        let fixture_ipc_verified =
            PREEMPTIBLE_G7_CROSS_PROCESS_IPC_VERIFIED.load(Ordering::Acquire);
        let all_endpoint_ids: [u64; 13] = [
            G7_ENDPOINT_TO_FIXTURE_OBJECT_ID,
            G7_ENDPOINT_TO_DYNAMIC_OBJECT_ID,
            G7_ENDPOINT_TO_PRIMARY_OBJECT_ID,
            G7_ENDPOINT_TO_SECONDARY_OBJECT_ID,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 1,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 2,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 3,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 4,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 5,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 6,
            G7_ENDPOINT_PRIMARY_QEXECD_SUBMIT_OBJECT_ID + 7,
            G7_ENDPOINT_BOOT_POLICY_OBJECT_ID,
        ];
        let queues_drained = all_endpoint_ids.iter().all(|object_id| {
            runtime
                .ipc_endpoint_queue(*object_id)
                .map(|queue| queue.len())
                == Ok(0)
        });
        let roots_are_distinct = (2..PROCESS_REGISTRY_CAPACITY).all(|i| {
            (i + 1..PROCESS_REGISTRY_CAPACITY).all(|j| process_roots[i] != process_roots[j])
        });
        let endpoints_retired = queues_drained
            && all_endpoint_ids
                .iter()
                .all(|object_id| runtime.unregister_ipc_endpoint(*object_id).is_ok());
        if !payload_verified
            || !secondary_payload_verified
            || !qexecd_verified
            || !qdriver_ideal_verified
            || !qdriver_alternate_verified
            || !reclaim_retry_verified
            || !fixture_ipc_verified
            || !roots_are_distinct
            || !queues_drained
            || !endpoints_retired
        {
            return Err(
                "G7 five-process CPL3 IPC ownership, message exchange, reclaim retry, queue drain, or endpoint retirement failed",
            );
        }
        crate::serial_write("QOSys: G7 two manifest-selected CPL3 apps passed; primary_token=");
        crate::serial_write_u64(processes[2]);
        crate::serial_write("; secondary_token=");
        crate::serial_write_u64(processes[3]);
        crate::serial_write("; qexecd_token=");
        crate::serial_write_u64(processes[4]);
        crate::serial_write("; qdriver_ideal_token=");
        crate::serial_write_u64(processes[5]);
        crate::serial_write("; qdriver_alternate_token=");
        crate::serial_write_u64(processes[6]);
        crate::serial_write("; task_slots=4,5,6,7,8; process_roots=distinct; graph_services=app.primary,app.secondary,qexecd,qdriver.ideal,qdriver.alternate; application_image_sha256=verified; endpoint_grants=separate_send_receive; graph_channels=8_drained; app_payloads=QOSY,QOSZ_bidirectional; fixture_ipc=verified; reclaim_retry=verified; all_queues_drained=verified; endpoints_retired=verified.\n");
        let failed_cleanup = unsafe {
            release_reaped_cpl3_task_record(
                runtime,
                processes[2],
                DYNAMIC_CPL3_TASK_SLOT,
                hhdm_offset,
                crate::task_execution::CleanupFault::AfterUserStackUnmap,
            )
        };
        let retryable_cleanup_state = {
            let mut store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
            let record = store.record_for_slot(DYNAMIC_CPL3_TASK_SLOT);
            match record {
                Ok(record) => {
                    let reservation = record.reservation();
                    let user_stack_page = record.user_stack_page();
                    let borrowed_image_unload_rejected =
                        unsafe { store.unload_image_for_process(processes[2], hhdm_offset) }
                            .is_err();
                    reservation.process() == processes[2]
                        && reservation.slot() == DYNAMIC_CPL3_TASK_SLOT
                        && PREEMPTIBLE_DYNAMIC_LAUNCHES
                            .lock()
                            .for_task_slot(DYNAMIC_CPL3_TASK_SLOT)
                            .is_some_and(|launch| launch.reservation == reservation)
                        && user_stack_page != 0
                        && unsafe {
                            crate::page_table::lookup(
                                process_roots[2],
                                user_stack_page,
                                hhdm_offset,
                            )
                        } == Err(PageTableError::MissingEntry)
                        && store.image_for_process(processes[2]).is_ok()
                        && borrowed_image_unload_rejected
                }
                Err(_) => false,
            }
        };
        if failed_cleanup.is_ok()
            || unsafe { crate::page_table::active_root() } != stack_root
            || !retryable_cleanup_state
        {
            return Err(
                "injected coordinator cleanup failure lost its record or failed to restore the kernel root",
            );
        }
        let primary_reservation = unsafe {
            release_reaped_cpl3_task_record(
                runtime,
                processes[2],
                DYNAMIC_CPL3_TASK_SLOT,
                hhdm_offset,
                crate::task_execution::CleanupFault::None,
            )?
        };
        unsafe {
            release_reaped_cpl3_task_record(
                runtime,
                processes[3],
                DYNAMIC_CPL3_SECONDARY_TASK_SLOT,
                hhdm_offset,
                crate::task_execution::CleanupFault::None,
            )?;
            release_reaped_cpl3_task_record(
                runtime,
                processes[4],
                DYNAMIC_CPL3_QEXECD_TASK_SLOT,
                hhdm_offset,
                crate::task_execution::CleanupFault::None,
            )?;
            release_reaped_cpl3_task_record(
                runtime,
                processes[5],
                DYNAMIC_CPL3_QDRIVER_IDEAL_TASK_SLOT,
                hhdm_offset,
                crate::task_execution::CleanupFault::None,
            )?;
            release_reaped_cpl3_task_record(
                runtime,
                processes[6],
                DYNAMIC_CPL3_QDRIVER_ALTERNATE_TASK_SLOT,
                hhdm_offset,
                crate::task_execution::CleanupFault::None,
            )?;
        }
        primary_reservation
    } else {
        return Err("record-backed CPL3 task did not return through timer and syscall validation");
    };

    {
        let runtime = unsafe { PREEMPTIBLE_PROCESS_RUNTIME.get_mut() };
        for process_index in 0..PROCESS_REGISTRY_CAPACITY {
            let process = processes[process_index];
            let root = runtime
                .detach_quiescent_address_space(process)
                .map_err(|_| "process root detached before its task set became quiescent")?;
            let destroyed = unsafe { crate::page_table::destroy_cloned_root(root, hhdm_offset) }
                .map_err(|_| "coordinator could not destroy the exiting process page tables")?;
            if root != process_roots[process_index] || destroyed == 0 {
                return Err("process-owned root identity or teardown count mismatch");
            }
        }
    }

    for task in 0..PREEMPTIBLE_TASK_COUNT {
        for page in 0..PREEMPTION_STACK_PAGE_COUNT {
            let virtual_address = task_stack_bases[task] + (page as u64 * 4096);
            let physical =
                unsafe { crate::page_table::unmap_page(stack_root, virtual_address, hhdm_offset) }
                    .map_err(|_| "coordinator could not unmap an exited task stack")?;
            if physical != task_stack_frames[task][page]
                || unsafe { crate::boot_frame_reference_count(physical) } != Some(1)
                || unsafe { crate::page_table::lookup(stack_root, virtual_address, hhdm_offset) }
                    != Err(crate::page_table::PageTableError::MissingEntry)
            {
                return Err(
                    "exited task stack mapping/refcount did not return to owner-only state",
                );
            }
        }
    }

    {
        let runtime = unsafe { PREEMPTIBLE_PROCESS_RUNTIME.get_mut() };
        for process in processes {
            if runtime.process_state(process) != Ok(ProcessState::Exiting)
                || runtime.process_tasks_quiescent(process) != Ok(true)
            {
                return Err("coordinator resumed before both deferred processes were quiescent");
            }
        }
        let mut reaped = 0;
        while let Some(reap_request) = PREEMPTIBLE_REAP_REQUESTS.pop() {
            let Some(process_index) = processes
                .iter()
                .position(|process| *process == reap_request)
            else {
                return Err("reaper queue contained an unknown process token");
            };
            let first_task = if process_index < PROCESS_COUNT {
                process_index * TASKS_PER_PROCESS
            } else {
                DYNAMIC_CPL3_TASK_SLOT + (process_index - PROCESS_COUNT)
            };
            let exits = PREEMPTIBLE_CPL3_EXIT_SYSCALLS[first_task].load(Ordering::Acquire);
            let faults = PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS[first_task].load(Ordering::Acquire);
            let valid_origin = if first_task == 0 {
                exits == 0 && faults == 1
            } else {
                exits == 1 && faults == 0
            };
            if !valid_origin {
                return Err(
                    "CPL3 owner process exit origin did not match the fault/syscall contract",
                );
            }
            let expected_termination = if first_task == 0 {
                ProcessTermination::UserException {
                    vector: 6,
                    error_code: 0,
                    fault_address: 0,
                    instruction_pointer: crate::user_mode::CPL3_TIMER_EXCEPTION_RIP,
                }
            } else if process_index == 2 {
                ProcessTermination::SyscallExit { status: 42 }
            } else if process_index == 3 {
                ProcessTermination::SyscallExit { status: 44 }
            } else if process_index == 4 {
                ProcessTermination::SyscallExit { status: 51 }
            } else if process_index == 5 {
                ProcessTermination::SyscallExit { status: 52 }
            } else if process_index == 6 {
                ProcessTermination::SyscallExit { status: 53 }
            } else {
                ProcessTermination::SyscallExit { status: 0 }
            };
            if runtime.process_termination(reap_request) != Ok(Some(expected_termination)) {
                return Err("process table lost or corrupted the owner termination record");
            }
            let frame = PREEMPTIBLE_EXIT_FRAMES[process_index].load(Ordering::Acquire);
            if frame == 0 || !unsafe { crate::boot_frame_is_allocated(frame) } {
                return Err("owned frame disappeared before deferred process reclaim");
            }
            if process_index < PROCESS_COUNT {
                for task in first_task..first_task + TASKS_PER_PROCESS {
                    for stack_frame in &task_stack_frames[task] {
                        if !unsafe { crate::boot_frame_is_allocated(*stack_frame) }
                            || unsafe { crate::boot_frame_reference_count(*stack_frame) } != Some(1)
                        {
                            return Err("stack owner frame was lost before injected reclaim retry");
                        }
                    }
                }
            }
            let mut injected_failure = |_frame| Err(());
            if runtime.reap_exit(reap_request, &mut injected_failure)
                != Err(ProcessError::Capability(
                    crate::capability::CapabilityError::ReclaimFailed,
                ))
                || runtime.process_state(reap_request) != Ok(ProcessState::Exiting)
                || runtime.process_termination(reap_request) != Ok(Some(expected_termination))
                || (process_index < PROCESS_COUNT
                    && runtime.object_reference_count(
                        PREEMPTIBLE_STACK_OBJECT_BASE
                            + (first_task * PREEMPTION_STACK_PAGE_COUNT) as u64,
                    ) != Ok(1))
                || !unsafe { crate::boot_frame_is_allocated(frame) }
            {
                return Err(
                    "injected deferred-reaper failure did not preserve retryable ownership",
                );
            }
            let mut frame_manager = crate::BootFrameManager;
            let reap = runtime
                .reap_exit(reap_request, &mut frame_manager)
                .map_err(|_| "coordinator could not retry deferred frame reclaim")?;
            let expected_handles = if process_index == 0 {
                TASKS_PER_PROCESS * PREEMPTION_STACK_PAGE_COUNT + 1 + 1 // Kernel-0 stacks, exit frame, boot-policy SEND handle.
            } else if process_index < PROCESS_COUNT {
                TASKS_PER_PROCESS * PREEMPTION_STACK_PAGE_COUNT + 1 + 2 // Kernel-1 stacks, exit frame, legacy fixture endpoints.
            } else if process_index == 2 {
                7 // Exit frame, four legacy fixture/app-peer endpoints, and two qexecd endpoints.
            } else if process_index == 3 {
                5 // Secondary app owns its exit handle, two app-peer endpoints, and two qexecd endpoints.
            } else if process_index == 4 {
                10 // qexecd owns its exit frame, eight graph-channel endpoints, and one boot-policy RECV handle.
            } else {
                3 // Driver owns its exit frame and one submit RECV / result SEND endpoint pair.
            };
            // Creator references are released by the first (injected-failure)
            // reap attempt; the retry result reports only additional releases.
            let expected_creator_references = 0;
            let zombie_released = runtime.release_zombie(reap_request).is_ok();
            if reap.creator_references_released != expected_creator_references
                || reap.handles_closed != expected_handles
                || reap.state != ProcessState::Zombie
                || reap.termination != expected_termination
                || !zombie_released
                || runtime.process_state(reap_request) != Err(ProcessError::Stale)
                || unsafe { crate::boot_frame_is_allocated(frame) }
                || (process_index < PROCESS_COUNT
                    && task_stack_frames[first_task..first_task + TASKS_PER_PROCESS]
                        .iter()
                        .flatten()
                        .any(|stack_frame| unsafe { crate::boot_frame_is_allocated(*stack_frame) }))
            {
                crate::serial_write("QOSys: G7 reaper audit; process_index=");
                crate::serial_write_u64(process_index as u64);
                crate::serial_write("; creator_refs=");
                crate::serial_write_u64(reap.creator_references_released as u64);
                crate::serial_write("/");
                crate::serial_write_u64(expected_creator_references as u64);
                crate::serial_write("; handles_closed=");
                crate::serial_write_u64(reap.handles_closed as u64);
                crate::serial_write("/");
                crate::serial_write_u64(expected_handles as u64);
                crate::serial_write("; zombie_released=");
                crate::serial_write(if zombie_released { "true" } else { "false" });
                crate::serial_write("; process_stale=");
                crate::serial_write(
                    if runtime.process_state(reap_request) == Err(ProcessError::Stale) {
                        "true"
                    } else {
                        "false"
                    },
                );
                crate::serial_write("; exit_frame_allocated=");
                crate::serial_write(if unsafe { crate::boot_frame_is_allocated(frame) } {
                    "true"
                } else {
                    "false"
                });
                crate::serial_write(".\n");
                return Err(
                    "post-switch reaper did not release stack frames and invalidate ownership",
                );
            }
            if process_index >= PROCESS_COUNT
                && runtime.release_finished_task_slots(reap_request) != Ok(1)
            {
                return Err("reaped application task slot was not released with a new generation");
            }
            match reap.termination {
                ProcessTermination::KernelRequest => {
                    PREEMPTIBLE_REAP_TERMINATION_KIND[process_index].store(1, Ordering::Release);
                }
                ProcessTermination::SyscallExit { status } => {
                    PREEMPTIBLE_REAP_TERMINATION_STATUS[process_index]
                        .store(status as u64, Ordering::Relaxed);
                    PREEMPTIBLE_REAP_TERMINATION_KIND[process_index].store(2, Ordering::Release);
                }
                ProcessTermination::UserException {
                    vector,
                    error_code,
                    fault_address,
                    instruction_pointer,
                } => {
                    PREEMPTIBLE_REAP_TERMINATION_VECTOR[process_index]
                        .store(vector as u64, Ordering::Relaxed);
                    PREEMPTIBLE_REAP_TERMINATION_ERROR[process_index]
                        .store(error_code, Ordering::Relaxed);
                    PREEMPTIBLE_REAP_TERMINATION_ADDRESS[process_index]
                        .store(fault_address, Ordering::Relaxed);
                    PREEMPTIBLE_REAP_TERMINATION_RIP[process_index]
                        .store(instruction_pointer, Ordering::Relaxed);
                    PREEMPTIBLE_REAP_TERMINATION_KIND[process_index].store(3, Ordering::Release);
                }
            }
            let reused = unsafe { crate::allocate_boot_frame() }
                .map_err(|_| "reclaimed process frame was not reusable")?;
            if reused != frame || unsafe { crate::boot_frame_release(reused) }.is_err() {
                return Err("post-switch process frame was not released and reused exactly");
            }
            PREEMPTIBLE_EXIT_FRAMES[process_index].store(0, Ordering::Release);
            PREEMPTIBLE_CPL3_EXIT_REAPED_MASK.fetch_or(1 << process_index, Ordering::AcqRel);
            PREEMPTIBLE_CPL3_REAP_ORDER[reaped].store(reap_request, Ordering::Release);
            reaped += 1;
        }
        if reaped != PROCESS_REGISTRY_CAPACITY {
            return Err("deferred process reaper queue did not consume every process token");
        }

        let old_reservation = dynamic_task_reservation;
        if runtime.commit_task(processes[2], old_reservation) != Err(ProcessError::Stale) {
            return Err("reaped dynamic task reservation remained committable");
        }
        let replacement_process = runtime
            .create_process()
            .map_err(|_| "process registry did not reuse a reaped generation slot")?;
        let replacement_root = unsafe { crate::page_table::clone_root(stack_root, hhdm_offset) }
            .map_err(|_| "could not create a root for committed task-slot reuse")?
            .new_root;
        runtime
            .attach_address_space(replacement_process, replacement_root)
            .map_err(|_| "could not bind the replacement process root")?;
        let replacement_reservation = runtime
            .reserve_task(replacement_process)
            .map_err(|_| "scheduler did not reserve the released dynamic task slot")?;
        if replacement_reservation.slot() != old_reservation.slot()
            || replacement_reservation.generation() <= old_reservation.generation()
            || runtime.task_owner(replacement_reservation.slot()) != Ok(replacement_process)
            || runtime.commit_task(replacement_process, replacement_reservation)
                != Ok(DYNAMIC_CPL3_TASK_SLOT)
            || runtime.commit_task(replacement_process, replacement_reservation)
                != Err(ProcessError::StaleTaskToken)
        {
            return Err(
                "committed task-slot reuse did not advance generation or reject stale commit",
            );
        }
        dynamic_state.reuse_generation.store(
            replacement_reservation.generation() as u64,
            Ordering::Release,
        );
        runtime
            .begin_exit_with_teardown(replacement_process)
            .map_err(|_| "replacement process did not quiesce its committed READY task")?;
        let replacement_root = runtime
            .detach_quiescent_address_space(replacement_process)
            .map_err(|_| "replacement process root detached before quiescence")?;
        if unsafe { crate::page_table::destroy_cloned_root(replacement_root, hhdm_offset) }.is_err()
            || runtime.process_state(replacement_process) != Ok(ProcessState::Exiting)
            || runtime.process_tasks_quiescent(replacement_process) != Ok(true)
        {
            return Err("replacement process cleanup did not preserve quiescent root ownership");
        }
        let mut no_owned_frames = crate::BootFrameManager;
        let replacement_reap = runtime
            .reap_exit(replacement_process, &mut no_owned_frames)
            .map_err(|_| "replacement process could not be reaped")?;
        if replacement_reap.handles_closed != 0
            || replacement_reap.state != ProcessState::Zombie
            || runtime.release_zombie(replacement_process).is_err()
            || runtime.release_finished_task_slots(replacement_process) != Ok(1)
            || runtime.commit_task(replacement_process, replacement_reservation)
                != Err(ProcessError::Stale)
        {
            return Err("replacement task/process tokens remained valid after cleanup");
        }
        for process in processes.iter().take(PROCESS_COUNT) {
            if runtime.release_finished_task_slots(*process) != Ok(TASKS_PER_PROCESS) {
                return Err("finished fixture task slots were not released after process reap");
            }
        }
        if !runtime.validate() {
            return Err("run queue/wait table invalid after task-slot generation reuse");
        }
    }
    let expected_reaped_mask = (1u64 << PROCESS_REGISTRY_CAPACITY) - 1;
    if PREEMPTIBLE_CPL3_EXIT_REAPED_MASK.load(Ordering::Acquire) != expected_reaped_mask {
        return Err("CPL3 exit did not lead to every owner-process reap");
    }

    if QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) != 0 {
        return Err("scheduler remained active after completion");
    }
    if PREEMPTIBLE_CPL3_TIMER_PREEMPTIONS.load(Ordering::Acquire) == 0 {
        return Err("APIC timer did not preempt and restore the CPL3 fixture");
    }
    if PREEMPTIBLE_CPL3_TASK_MASK.load(Ordering::Acquire) != ((1 << 0) | (1 << TASKS_PER_PROCESS)) {
        return Err("CPL3 timer frames did not occur for both process fixture tasks");
    }
    if !dynamic_state.returned.load(Ordering::Acquire)
        || dynamic_state.timer_preemptions.load(Ordering::Acquire) == 0
        || dynamic_state.exit_status.load(Ordering::Acquire) != 42
    {
        return Err("record-backed task lacked timer, validated syscall exit, or return evidence");
    }
    if PREEMPTIBLE_CPL3_FIXTURE_RETURNED.load(Ordering::Acquire) != 2 {
        return Err("both process-owned CPL3 fixtures did not return to kernel cleanup");
    }
    for task in [0, TASKS_PER_PROCESS] {
        let loop_frames = PREEMPTIBLE_CPL3_LOOP_FRAMES[task].load(Ordering::Acquire);
        let signals_sent = PREEMPTIBLE_CPL3_SIGNALS_SENT[task].load(Ordering::Acquire);
        let signal_at_return = PREEMPTIBLE_CPL3_SIGNAL_AT_RETURN[task].load(Ordering::Acquire);
        let resumed_syscalls = PREEMPTIBLE_CPL3_RESUME_SYSCALLS[task].load(Ordering::Acquire);
        let expected_resume_syscalls = if task == 0 { 0 } else { 1 };
        let expected_exit_syscalls = if task == 0 { 0 } else { 1 };
        let expected_fault_exit_requests = if task == 0 { 1 } else { 0 };
        // The idle-probe can wake a fixture before it consumes the second
        // timer signal. Any later timer frame is still a valid preemption; the
        // contract is at least two delivered-and-observed frames, not exactly
        // two under every QEMU scheduling interleaving.
        if loop_frames < 2
            || signals_sent != loop_frames
            || signal_at_return != signals_sent
            || resumed_syscalls != expected_resume_syscalls
            || PREEMPTIBLE_CPL3_EXIT_SYSCALLS[task].load(Ordering::Acquire)
                != expected_exit_syscalls
            || PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS[task].load(Ordering::Acquire)
                != expected_fault_exit_requests
        {
            return Err("per-task CPL3 frame, signal and return counts disagree");
        }
    }
    for task in 0..PREEMPTIBLE_TASK_COUNT {
        if PREEMPTIBLE_PROGRESS[task].load(Ordering::Relaxed) == 0 {
            return Err(match task {
                0 => "APIC-preemptive task 0 did not execute its quantum",
                1 => "APIC-preemptive task 1 did not execute its quantum",
                2 => "APIC-preemptive task 2 did not execute its quantum",
                _ => "APIC-preemptive task 3 did not execute its quantum",
            });
        }
    }
    if PREEMPTIBLE_SWITCHES.load(Ordering::Relaxed) < 4 {
        return Err("timer-preemptive task switch count below minimum");
    }
    if PREEMPTIBLE_FPU_ERRORS.load(Ordering::Relaxed) != 0 {
        return Err("timer-preemptive FPU context verification failed");
    }
    if PREEMPTIBLE_SCHEDULER_ERRORS.load(Ordering::Relaxed) != 0 {
        return Err("timer-preemptive scheduler dispatch error recorded");
    }
    let timer_signals = PREEMPTIBLE_TIMER_WAKEUPS.load(Ordering::Relaxed);
    let timer_timeouts = PREEMPTIBLE_TIMEOUT_WAKEUPS.load(Ordering::Relaxed);
    // Task 1 consumes the live timer signal. After the CPL3 tasks return,
    // all five tasks block on the dedicated idle-probe object and resume from
    // one idle-context timer interrupt; task 0 consumes its separate timeout.
    if timer_signals != 1 || timer_timeouts != 1 {
        return Err("APIC timer signal/deadline did not wake each blocked task exactly once");
    }
    if PREEMPTIBLE_IDLE_TICKS.load(Ordering::Relaxed) == 0
        || PREEMPTIBLE_IDLE_WAKEUPS.load(Ordering::Relaxed) != 1
    {
        return Err("scheduler did not observe and resume the idle loop");
    }
    if unsafe { crate::page_table::active_root() } != stack_root
        || process_roots[0] == process_roots[1]
        || PREEMPTIBLE_CR3_SWITCHES.load(Ordering::Relaxed) < 2
    {
        return Err("process CR3 switching or kernel-root restoration was not observed");
    }
    for task in 0..PREEMPTIBLE_TASK_COUNT {
        let expected_root = process_roots[task / TASKS_PER_PROCESS];
        if PREEMPTIBLE_TASK_ROOTS_OBSERVED[task].load(Ordering::Acquire) != expected_root {
            return Err("a scheduled task did not resume on its process-owned CR3 root");
        }
    }
    if PREEMPTIBLE_TASK_ROOTS_OBSERVED[DYNAMIC_CPL3_TASK_SLOT].load(Ordering::Acquire)
        != process_roots[2]
        || process_roots[2] == process_roots[0]
        || process_roots[2] == process_roots[1]
    {
        return Err("record-backed task did not retain its distinct third process root");
    }
    if PREEMPTIBLE_TASK_ROOTS_OBSERVED[DYNAMIC_CPL3_QEXECD_TASK_SLOT].load(Ordering::Acquire)
        != process_roots[4]
        || PREEMPTIBLE_TASK_ROOTS_OBSERVED[DYNAMIC_CPL3_QDRIVER_IDEAL_TASK_SLOT]
            .load(Ordering::Acquire)
            != process_roots[5]
        || PREEMPTIBLE_TASK_ROOTS_OBSERVED[DYNAMIC_CPL3_QDRIVER_ALTERNATE_TASK_SLOT]
            .load(Ordering::Acquire)
            != process_roots[6]
        || process_roots[4] == process_roots[2]
        || process_roots[4] == process_roots[3]
        || process_roots[5] == process_roots[4]
        || process_roots[6] == process_roots[4]
        || process_roots[5] == process_roots[6]
    {
        return Err("qexecd or qdriver did not execute under a distinct process-owned root");
    }
    if PREEMPTIBLE_CPL3_PROCESS_MASK.load(Ordering::Acquire) != 0b11 {
        return Err("CPL3 did not execute from both scheduled process-owned roots");
    }
    if !crate::syscall::thread_entry_contract_passes(0, TASKS_PER_PROCESS) {
        return Err("per-thread CPL3 entry-stack or syscall ownership invariant failed");
    }
    {
        let runtime = unsafe { PREEMPTIBLE_PROCESS_RUNTIME.get_mut() };
        if runtime.current_task().is_some() || !runtime.validate() {
            return Err("scheduler queue final task states are inconsistent");
        }
        if runtime.destroy_wait_object(TIMER_WAIT_OBJECT).is_err()
            || runtime.destroy_wait_object(TIMEOUT_WAIT_OBJECT).is_err()
            || runtime.destroy_wait_object(IDLE_PROBE_WAIT_OBJECT).is_err()
        {
            return Err("process scheduler runtime retained a waiter at task exit");
        }
        if processes
            .iter()
            .any(|process| runtime.process_state(*process) != Err(ProcessError::Stale))
        {
            return Err("post-switch reaper did not invalidate all four process tokens");
        }
    }
    let dynamic_token = dynamic_state.process.load(Ordering::Acquire);
    let secondary_token = secondary_state.process.load(Ordering::Acquire);
    if dynamic_token != processes[2]
        || dynamic_state.generation.load(Ordering::Acquire) == 0
        || dynamic_state.exit_status.load(Ordering::Acquire) != 42
        || PREEMPTIBLE_CPL3_EXIT_SYSCALLS[DYNAMIC_CPL3_TASK_SLOT].load(Ordering::Acquire) != 1
        || crate::syscall::stale_handle_close_count(DYNAMIC_CPL3_TASK_SLOT) != Some(1)
        || dynamic_state.timer_preemptions.load(Ordering::Acquire) == 0
        || PREEMPTIBLE_REAP_TERMINATION_STATUS[2].load(Ordering::Acquire) != 42
        || secondary_token != processes[3]
        || secondary_state.generation.load(Ordering::Acquire) == 0
        || secondary_state.exit_status.load(Ordering::Acquire) != 44
        || PREEMPTIBLE_CPL3_EXIT_SYSCALLS[DYNAMIC_CPL3_SECONDARY_TASK_SLOT].load(Ordering::Acquire)
            != 1
        || crate::syscall::stale_handle_close_count(DYNAMIC_CPL3_SECONDARY_TASK_SLOT) != Some(1)
        || secondary_state.timer_preemptions.load(Ordering::Acquire) == 0
        || PREEMPTIBLE_REAP_TERMINATION_STATUS[3].load(Ordering::Acquire) != 44
        || !qexecd_state.returned.load(Ordering::Acquire)
        || qexecd_state.exit_status.load(Ordering::Acquire) != 51
        || PREEMPTIBLE_CPL3_EXIT_SYSCALLS[DYNAMIC_CPL3_QEXECD_TASK_SLOT].load(Ordering::Acquire)
            != 1
        || PREEMPTIBLE_REAP_TERMINATION_STATUS[4].load(Ordering::Acquire) != 51
        || !qdriver_ideal_state.returned.load(Ordering::Acquire)
        || qdriver_ideal_state.exit_status.load(Ordering::Acquire) != 52
        || PREEMPTIBLE_CPL3_EXIT_SYSCALLS[DYNAMIC_CPL3_QDRIVER_IDEAL_TASK_SLOT]
            .load(Ordering::Acquire)
            != 1
        || PREEMPTIBLE_REAP_TERMINATION_STATUS[5].load(Ordering::Acquire) != 52
        || !qdriver_alternate_state.returned.load(Ordering::Acquire)
        || qdriver_alternate_state.exit_status.load(Ordering::Acquire) != 53
        || PREEMPTIBLE_CPL3_EXIT_SYSCALLS[DYNAMIC_CPL3_QDRIVER_ALTERNATE_TASK_SLOT]
            .load(Ordering::Acquire)
            != 1
        || PREEMPTIBLE_REAP_TERMINATION_STATUS[6].load(Ordering::Acquire) != 53
        || !crate::task_execution::TASK_EXECUTION_RECORD_STORE
            .lock()
            .is_empty()
        || !PREEMPTIBLE_DYNAMIC_LAUNCHES.lock().is_empty()
        || !PREEMPTIBLE_DYNAMIC_LAUNCHES.lock().validate()
    {
        return Err("dynamic CPL3 owner/status was not preserved through record and process reap");
    }
    let after_flags: u64;
    asm!("pushfq; pop {}", out(reg) after_flags, options(preserves_flags));
    if after_flags & (1 << 9) != 0 {
        return Err("timer-preemption scheduler returned with IF enabled");
    }

    crate::serial_write("QOSys: G6 live task lifecycle passed; task_slot=");
    crate::serial_write_u64(DYNAMIC_CPL3_TASK_SLOT as u64);
    crate::serial_write("; process_token=");
    crate::serial_write_u64(dynamic_token);
    crate::serial_write("; process_generation=");
    crate::serial_write_u64(dynamic_token >> 32);
    crate::serial_write("; task_generation=");
    crate::serial_write_u64(dynamic_state.generation.load(Ordering::Acquire));
    crate::serial_write("; syscalls=");
    crate::serial_write_u64(
        crate::syscall::thread_syscall_count(DYNAMIC_CPL3_TASK_SLOT).unwrap_or(0),
    );
    crate::serial_write("; abi_info=verified; stale_handle=ESTALE; ipc_send_recv=verified; reclaim_retry=injected_failure_then_success; empty_poll=EAGAIN; timer_preemptions=");
    crate::serial_write_u64(dynamic_state.timer_preemptions.load(Ordering::Acquire));
    crate::serial_write("; exit_status=42; process_exit_cause=syscall_exit; switched_before_reap=verified; task_record_released=after_switch; image_unloaded=after_record_release; process_root_destroyed=verified; token_invalidated=verified; slot_reuse=verified; old_task_generation=");
    crate::serial_write_u64(dynamic_state.generation.load(Ordering::Acquire));
    crate::serial_write("; reused_task_generation=");
    crate::serial_write_u64(dynamic_state.reuse_generation.load(Ordering::Acquire));
    crate::serial_write("; stale_commit=rejected.\n");
    crate::serial_write("QOSys: dynamic launch owner registration/reap lifecycle passed; service_id=app.primary; admission=precommit_registered; foreign_commit_rollback=removed; injected_reap_failure=retained; successful_reap=removed; slot=4; owner_generation=verified.\n");
    crate::serial_write("QOSys: two manifest-selected CPL3 app lifecycles passed; services=app.primary,app.secondary; slots=4,5; distinct_tokens_and_roots=verified; endpoint_grants=SEND_RECEIVE_per_process; IPC=QOSY_QOSZ_bidirectional; foreign_commit_rollback=removed; reap_failure_retry=retained_then_removed; exit_status=42,44; records_images=cleared.\n");

    Ok((
        PREEMPTIBLE_SWITCHES.load(Ordering::Relaxed),
        PREEMPTIBLE_PROGRESS[0].load(Ordering::Relaxed),
        PREEMPTIBLE_PROGRESS[1].load(Ordering::Relaxed),
        PREEMPTIBLE_PROGRESS[2].load(Ordering::Relaxed),
        PREEMPTIBLE_PROGRESS[3].load(Ordering::Relaxed),
        PREEMPTIBLE_FPU_ERRORS.load(Ordering::Relaxed),
        PREEMPTIBLE_SCHEDULER_ERRORS.load(Ordering::Relaxed),
        timer_signals + timer_timeouts,
        timer_timeouts,
        PREEMPTIBLE_IDLE_TICKS.load(Ordering::Relaxed),
        PREEMPTIBLE_IDLE_WAKEUPS.load(Ordering::Relaxed),
        true,
    ))
}

/// Called from the APIC ISR with interrupts disabled and a complete GPR frame
/// already on the interrupted task's stack. Low return bits encode the
/// assembly restore path: 0=context-switch frame, 1=IRET frame, 2=task frame+STI;
/// bit 2 requests a destination-stack then destination-address-space switch.
unsafe fn activate_preemptible_task_root(task: usize, root: u64) -> Result<u64, ProcessError> {
    if root == 0 || task >= PREEMPTIBLE_CONTEXT_CAPACITY {
        return Err(ProcessError::AddressSpaceNotAttached);
    }
    let active = crate::page_table::active_root();
    if active != root {
        crate::page_table::activate_root(root);
        PREEMPTIBLE_CR3_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }
    PREEMPTIBLE_TASK_ROOTS_OBSERVED[task].store(root, Ordering::Release);
    Ok(root)
}

unsafe fn activate_preemptible_kernel_root() -> Result<u64, &'static str> {
    let root = PREEMPTIBLE_KERNEL_ROOT.load(Ordering::Acquire);
    if root == 0 {
        return Err("kernel CR3 was not registered for the process scheduler");
    }
    if crate::page_table::active_root() != root {
        crate::page_table::activate_root(root);
        PREEMPTIBLE_CR3_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }
    Ok(root)
}

unsafe fn preemptible_resume_task(task: usize, rsp: u64, root: Result<u64, ProcessError>) -> u64 {
    match root.and_then(|root| {
        if root == 0 || task >= PREEMPTIBLE_CONTEXT_CAPACITY {
            return Err(ProcessError::AddressSpaceNotAttached);
        }
        // Do not change CR3 while Rust is still using the interrupted task's
        // stack: that stack may not be mapped in the destination process root.
        // The timer ISR installs the saved destination RSP before loading this
        // root, using the tagged return value below.
        QOSYS_PREEMPTIBLE_NEXT_ROOT.store(root, Ordering::Release);
        PREEMPTIBLE_TASK_ROOTS_OBSERVED[task].store(root, Ordering::Release);
        if crate::page_table::active_root() != root {
            PREEMPTIBLE_CR3_SWITCHES.fetch_add(1, Ordering::Relaxed);
        }
        crate::syscall::activate_thread_entry_stack(task)
            .map_err(|_| ProcessError::InvalidAddressSpaceRoot)
    }) {
        Ok(_) => rsp | 4,
        Err(_) => {
            record_preemptible_scheduler_error!();
            let _ = crate::syscall::activate_bootstrap_entry_stack();
            preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP)
        }
    }
}

unsafe fn preemptible_resume_kernel(rsp: u64) -> u64 {
    if crate::syscall::activate_bootstrap_entry_stack().is_err() {
        record_preemptible_scheduler_error!();
    }
    let root = PREEMPTIBLE_KERNEL_ROOT.load(Ordering::Acquire);
    if root == 0 {
        record_preemptible_scheduler_error!();
    } else {
        QOSYS_PREEMPTIBLE_NEXT_ROOT.store(root, Ordering::Release);
        if crate::page_table::active_root() != root {
            PREEMPTIBLE_CR3_SWITCHES.fetch_add(1, Ordering::Relaxed);
        }
    }
    // The selected kernel/coordinator stack may not be mapped in the current
    // process root. The interrupt assembly installs that RSP before CR3.
    rsp | 4
}

#[no_mangle]
pub extern "C" fn qosys_preemptive_timer_dispatch(interrupt_rsp: u64) -> u64 {
    unsafe {
        let runtime = PREEMPTIBLE_PROCESS_RUNTIME.get_mut();
        let Some(current) = runtime.current_task() else {
            PREEMPTIBLE_IDLE_INTERRUPT_RSP = interrupt_rsp;
            PREEMPTIBLE_IDLE_TICKS.fetch_add(1, Ordering::Relaxed);
            let tick = crate::interrupts::QOSYS_TIMER_TICKS.load(Ordering::Relaxed);
            match runtime.expire_waits(tick) {
                Ok(expired) => {
                    PREEMPTIBLE_TIMEOUT_WAKEUPS.fetch_add(expired as u64, Ordering::Relaxed);
                }
                Err(_) => {
                    record_preemptible_scheduler_error!();
                }
            }
            if runtime.has_timed_ipc_waiters() {
                if let Some(now_ns) = crate::acpi_clock::now_ns() {
                    if runtime.expire_ipc_waits(now_ns).is_err() {
                        record_preemptible_scheduler_error!();
                    }
                }
            }
            if tick >= 2 {
                match runtime.wake_one(TIMER_WAIT_OBJECT) {
                    Ok(Some(_task)) => {
                        PREEMPTIBLE_TIMER_WAKEUPS.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(None) => {}
                    Err(_) => {
                        record_preemptible_scheduler_error!();
                    }
                }
            }
            if PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.load(Ordering::Acquire) != 0 {
                let mut woken = 0_u64;
                loop {
                    match runtime.wake_one(IDLE_PROBE_WAIT_OBJECT) {
                        Ok(Some(task)) => {
                            if runtime.take_wait_completion(task)
                                != Ok(Some(WaitCompletion {
                                    object: IDLE_PROBE_WAIT_OBJECT,
                                    reason: WaitReason::Signaled,
                                }))
                            {
                                record_preemptible_scheduler_error!();
                            }
                            woken |= 1 << task;
                        }
                        Ok(None) => break,
                        Err(_) => {
                            record_preemptible_scheduler_error!();
                            break;
                        }
                    }
                }
                let expected_probe_mask =
                    PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.load(Ordering::Acquire);
                PREEMPTIBLE_IDLE_PROBE_LAST_EXPECTED_MASK
                    .store(expected_probe_mask, Ordering::Release);
                PREEMPTIBLE_IDLE_PROBE_LAST_WOKEN_MASK.store(woken, Ordering::Release);
                PREEMPTIBLE_IDLE_PROBE_LAST_CPL3_ACTIVE_MASK.store(
                    QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire),
                    Ordering::Release,
                );
                if expected_probe_mask & !woken & 1 != 0 {
                    PREEMPTIBLE_IDLE_PROBE_TASK0_STATE_WAIT_DIAG
                        .store(runtime.task_wait_state_diagnostic(0), Ordering::Release);
                    for task in 0..=DYNAMIC_CPL3_TASK_SLOT {
                        PREEMPTIBLE_IDLE_PROBE_TASK_STATE_DIAGS[task]
                            .store(runtime.task_wait_state_diagnostic(task), Ordering::Release);
                        PREEMPTIBLE_IDLE_PROBE_TASK_OWNER_DIAGS[task]
                            .store(runtime.task_owner(task).unwrap_or(0), Ordering::Release);
                    }
                }
                if expected_probe_mask == 0 || woken != expected_probe_mask {
                    record_preemptible_scheduler_error!();
                }
                PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.store(0, Ordering::Release);
                PREEMPTIBLE_IDLE_PROBE_COMPLETED.store(true, Ordering::Release);
            }
            match runtime.dispatch_next() {
                Ok(Some(next)) => {
                    PREEMPTIBLE_IDLE_WAKEUPS.fetch_add(1, Ordering::Relaxed);
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[next].fpu_state) as u64,
                        Ordering::Release,
                    );
                    return preemptible_resume_task(
                        next,
                        PREEMPTIBLE_CONTEXTS[next].kernel_rsp
                            | PREEMPTIBLE_CONTEXTS[next].resume_mode,
                        runtime.address_space_for_task(next),
                    );
                }
                Ok(None) if runtime.has_waiters() || runtime.has_timed_ipc_waiters() => {
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE) as u64,
                        Ordering::Release,
                    );
                    return preemptible_resume_kernel(interrupt_rsp | 1);
                }
                Ok(None) => {
                    record_preemptible_scheduler_error!();
                }
                Err(_) => {
                    record_preemptible_scheduler_error!();
                }
            }
            QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
            QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_FPU_STATE) as u64,
                Ordering::Release,
            );
            return preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP);
        };
        let interrupted_cs = (interrupt_rsp as *const u64).add(16).read();
        let mut is_fixture_loop = false;
        if interrupted_cs & 3 == 3 {
            PREEMPTIBLE_CPL3_TIMER_PREEMPTIONS.fetch_add(1, Ordering::Relaxed);
            let interrupted_rip = (interrupt_rsp as *const u64).add(15).read();
            if dynamic_launch_for_slot(current).is_some() {
                let previous = PREEMPTIBLE_DYNAMIC_TASK_STATES[current]
                    .timer_preemptions
                    .fetch_add(1, Ordering::AcqRel);
                if previous < 4 {
                    crate::serial_write("QOSys: G7 CPL3 progress timer_preempt=");
                    crate::serial_write_u64(previous + 1);
                    crate::serial_write("; rip=");
                    crate::serial_write_hex(interrupted_rip);
                    crate::serial_write("\n");
                }
            }
            is_fixture_loop = crate::user_mode::is_cpl3_timer_fixture_loop_rip(interrupted_rip);
            if is_fixture_loop {
                PREEMPTIBLE_CPL3_TASK_MASK.fetch_or(1 << current, Ordering::AcqRel);
                PREEMPTIBLE_CPL3_LOOP_FRAMES[current].fetch_add(1, Ordering::Relaxed);
            }
            if is_fixture_loop && QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) != 0 {
                let flag_address =
                    PREEMPTIBLE_CPL3_TIMER_FLAG_HHDM_ADDRESS[current].load(Ordering::Acquire);
                if flag_address != 0 {
                    let signal = flag_address as *mut u64;
                    let signal_count = core::ptr::read_volatile(signal).saturating_add(1);
                    core::ptr::write_volatile(signal, signal_count);
                    PREEMPTIBLE_CPL3_SIGNALS_SENT[current].store(signal_count, Ordering::Release);
                }
            }
        }
        let interrupted_frame = interrupt_rsp as *const u64;
        if interrupted_cs & 3 == 3 {
            // A CPL3 IRET frame includes the user RSP/SS, so it can be copied
            // to scheduler-owned storage and resumed from there. A CPL0 IRET
            // frame must stay on its interrupted kernel stack: same-CPL IRET
            // does not restore RSP, and the Rust continuation depends on that
            // original stack.
            for word in 0..20 {
                PREEMPTIBLE_CONTEXTS[current].interrupt_frame[word] =
                    interrupted_frame.add(word).read();
            }
            PREEMPTIBLE_CONTEXTS[current].kernel_rsp =
                core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[current].interrupt_frame) as *mut u64
                    as u64;
        } else {
            PREEMPTIBLE_CONTEXTS[current].kernel_rsp = interrupt_rsp;
        }
        PREEMPTIBLE_CONTEXTS[current].resume_mode = 1;
        let tick = crate::interrupts::QOSYS_TIMER_TICKS.load(Ordering::Relaxed);
        match runtime.expire_waits(tick) {
            Ok(expired) => {
                PREEMPTIBLE_TIMEOUT_WAKEUPS.fetch_add(expired as u64, Ordering::Relaxed);
            }
            Err(_) => {
                record_preemptible_scheduler_error!();
            }
        }
        if runtime.has_timed_ipc_waiters() {
            if let Some(now_ns) = crate::acpi_clock::now_ns() {
                if runtime.expire_ipc_waits(now_ns).is_err() {
                    record_preemptible_scheduler_error!();
                }
            }
        }
        if tick >= 2 {
            match runtime.wake_one(TIMER_WAIT_OBJECT) {
                Ok(Some(_task)) => {
                    PREEMPTIBLE_TIMER_WAKEUPS.fetch_add(1, Ordering::Relaxed);
                }
                Ok(None) => {}
                _ => {
                    record_preemptible_scheduler_error!();
                }
            }
        }
        let cpl3_idle_probe_ready = PREEMPTIBLE_CPL3_LOOP_FRAMES[0].load(Ordering::Acquire) >= 2
            && PREEMPTIBLE_CPL3_LOOP_FRAMES[TASKS_PER_PROCESS].load(Ordering::Acquire) >= 2;
        let current_second_cpl3_frame =
            is_fixture_loop && PREEMPTIBLE_CPL3_LOOP_FRAMES[current].load(Ordering::Acquire) == 2;
        let current_exit_pending = matches!(runtime.current_exit_pending(), Ok(Some(_)));
        if !current_exit_pending
            && !PREEMPTIBLE_IDLE_PROBE_COMPLETED.load(Ordering::Acquire)
            && PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.load(Ordering::Acquire) & (1 << current) == 0
            && (current_second_cpl3_frame || cpl3_idle_probe_ready)
        {
            match runtime.block_current(IDLE_PROBE_WAIT_OBJECT) {
                Ok(Some(next)) => {
                    PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.fetch_or(1 << current, Ordering::AcqRel);
                    PREEMPTIBLE_SWITCHES.fetch_add(1, Ordering::Relaxed);
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[next].fpu_state) as u64,
                        Ordering::Release,
                    );
                    return preemptible_resume_task(
                        next,
                        PREEMPTIBLE_CONTEXTS[next].kernel_rsp
                            | PREEMPTIBLE_CONTEXTS[next].resume_mode,
                        runtime.address_space_for_task(next),
                    );
                }
                Ok(None) if runtime.has_blocked_tasks() => {
                    PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.fetch_or(1 << current, Ordering::AcqRel);
                    if PREEMPTIBLE_IDLE_PROBE_BLOCKED_MASK.load(Ordering::Acquire) == 0 {
                        record_preemptible_scheduler_error!();
                        return preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP);
                    }
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE) as u64,
                        Ordering::Release,
                    );
                    return preemptible_resume_kernel(PREEMPTIBLE_IDLE_CONTEXT_RSP | 2);
                }
                _ => {
                    record_preemptible_scheduler_error!();
                    return preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP);
                }
            }
        }
        match runtime.current_exit_pending() {
            Ok(Some(_)) => {
                PREEMPTIBLE_DONE[current].store(true, Ordering::Release);
                match runtime.finish_deferred_current_exit() {
                    Ok((process, _, Some(next))) => {
                        if PREEMPTIBLE_REAP_REQUESTS.push(process).is_err() {
                            record_preemptible_scheduler_error!();
                            QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
                            return preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP);
                        }
                        PREEMPTIBLE_SWITCHES.fetch_add(1, Ordering::Relaxed);
                        QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                            core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[next].fpu_state) as u64,
                            Ordering::Release,
                        );
                        return preemptible_resume_task(
                            next,
                            PREEMPTIBLE_CONTEXTS[next].kernel_rsp
                                | PREEMPTIBLE_CONTEXTS[next].resume_mode,
                            runtime.address_space_for_task(next),
                        );
                    }
                    Ok((process, _, None)) => {
                        if PREEMPTIBLE_REAP_REQUESTS.push(process).is_err() {
                            record_preemptible_scheduler_error!();
                        }
                        if runtime.has_blocked_tasks() && PREEMPTIBLE_IDLE_INTERRUPT_RSP != 0 {
                            QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                                core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE) as u64,
                                Ordering::Release,
                            );
                            return preemptible_resume_kernel(PREEMPTIBLE_IDLE_INTERRUPT_RSP | 1);
                        }
                        if runtime.has_blocked_tasks() {
                            record_preemptible_scheduler_error!();
                        }
                        QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
                        QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                            core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_FPU_STATE) as u64,
                            Ordering::Release,
                        );
                        return preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP);
                    }
                    Err(_) => {
                        record_preemptible_scheduler_error!();
                        QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
                        QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                            core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_FPU_STATE) as u64,
                            Ordering::Release,
                        );
                        return preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP);
                    }
                }
            }
            Ok(None) => {}
            Err(_) => {
                record_preemptible_scheduler_error!();
            }
        }
        let current_done = PREEMPTIBLE_DONE[current].load(Ordering::Acquire);
        if !current_done
            && PREEMPTIBLE_VOLUNTARY_GRACE_ARMED[current].swap(false, Ordering::AcqRel)
        {
            let dispatch_ns = PREEMPTIBLE_VOLUNTARY_DISPATCH_NS[current].load(Ordering::Acquire);
            let within_min_quantum = crate::acpi_clock::now_ns()
                .map(|now_ns| now_ns.saturating_sub(dispatch_ns) < VOLUNTARY_MIN_QUANTUM_NS)
                .unwrap_or(false);
            if within_min_quantum {
                QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                    core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[current].fpu_state) as u64,
                    Ordering::Release,
                );
                return preemptible_resume_task(
                    current,
                    PREEMPTIBLE_CONTEXTS[current].kernel_rsp | 1,
                    runtime.address_space_for_task(current),
                );
            }
        }
        let transition = if current_done {
            runtime.finish_current()
        } else {
            runtime.yield_current()
        };
        match transition {
            Ok(Some(next)) => {
                if next != current {
                    PREEMPTIBLE_SWITCHES.fetch_add(1, Ordering::Relaxed);
                }
                QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                    core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[next].fpu_state) as u64,
                    Ordering::Release,
                );
                if next == current {
                    preemptible_resume_task(
                        current,
                        PREEMPTIBLE_CONTEXTS[current].kernel_rsp | 1,
                        runtime.address_space_for_task(current),
                    )
                } else {
                    preemptible_resume_task(
                        next,
                        PREEMPTIBLE_CONTEXTS[next].kernel_rsp
                            | PREEMPTIBLE_CONTEXTS[next].resume_mode,
                        runtime.address_space_for_task(next),
                    )
                }
            }
            Ok(None) if current_done => {
                if runtime.has_blocked_tasks() && PREEMPTIBLE_IDLE_INTERRUPT_RSP != 0 {
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE) as u64,
                        Ordering::Release,
                    );
                    return preemptible_resume_kernel(PREEMPTIBLE_IDLE_INTERRUPT_RSP | 1);
                }
                if runtime.has_blocked_tasks() {
                    record_preemptible_scheduler_error!();
                }
                QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
                QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                    core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_FPU_STATE) as u64,
                    Ordering::Release,
                );
                preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP)
            }
            Ok(None) | Err(_) => {
                record_preemptible_scheduler_error!();
                QOSYS_PREEMPTIVE_ACTIVE.store(0, Ordering::Release);
                QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                    core::ptr::addr_of_mut!(PREEMPTIBLE_MAIN_FPU_STATE) as u64,
                    Ordering::Release,
                );
                preemptible_resume_kernel(PREEMPTIBLE_MAIN_RSP)
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn qosys_preemptible_task_bootstrap() -> ! {
    unsafe {
        // Initial tasks resumed from an IRQ-selected context may arrive here
        // with IF restored by the bootstrap-frame trampoline. Establish the
        // scheduler's entry invariant before touching CPU-local stack state.
        asm!("cli", options(nomem, nostack));
        let Some(task) = PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| runtime.current_task())
        else {
            record_preemptible_scheduler_error!();
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        };
        if crate::syscall::activate_thread_entry_stack(task).is_err() {
            record_preemptible_scheduler_error!();
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
        if dynamic_launch_for_slot(task).is_some() {
            let launch = dynamic_launch_for_slot(task).unwrap_or_else(|| {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            });
            if launch.service_id_len == 0
                || launch.service_id_len > DYNAMIC_LAUNCH_SERVICE_ID_CAPACITY
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            let service_id = &launch.service_id[..launch.service_id_len];
            let is_primary_app = service_id == b"app.primary";
            let is_secondary_app = service_id == b"app.secondary";
            let is_qexecd = service_id == b"qexecd";
            let is_qdriver_ideal = service_id == b"qdriver.ideal";
            let is_qdriver_alternate = service_id == b"qdriver.alternate";
            let role_supported = dynamic_service_role_matches_id(service_id, launch.service_role)
                && ((launch.service_role == crate::boot_manifest::ServiceRole::Application
                    && (is_primary_app || is_secondary_app))
                    || (launch.service_role == crate::boot_manifest::ServiceRole::Executive
                        && is_qexecd)
                    || (launch.service_role == crate::boot_manifest::ServiceRole::Driver
                        && (is_qdriver_ideal || is_qdriver_alternate)));
            if !role_supported {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            let expected_exit_status = if is_primary_app {
                42
            } else if is_secondary_app {
                44
            } else if is_qexecd {
                51
            } else if is_qdriver_ideal {
                52
            } else {
                53
            };
            let minimum_syscalls = if is_primary_app {
                10
            } else if is_secondary_app {
                7
            } else if is_qexecd {
                4
            } else if is_qdriver_ideal || is_qdriver_alternate {
                3
            } else {
                1
            };
            let process = PREEMPTIBLE_PROCESS_RUNTIME
                .with_mut(|runtime| runtime.task_owner(task))
                .unwrap_or_else(|_| {
                    record_preemptible_scheduler_error!();
                    0
                });
            let (context, record_process, record_generation, root) = {
                let store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
                let record = store.record_for_slot(task).unwrap_or_else(|_| {
                    record_preemptible_scheduler_error!();
                    loop {
                        asm!("cli; hlt", options(nomem, nostack));
                    }
                });
                let reservation = record.reservation();
                let image = store.image_for_process(process).unwrap_or_else(|_| {
                    record_preemptible_scheduler_error!();
                    loop {
                        asm!("cli; hlt", options(nomem, nostack));
                    }
                });
                (
                    record.initial_context(),
                    record.process(),
                    reservation.generation(),
                    image.root(),
                )
            };
            let runtime_identity_matches = PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
                runtime.current_task() == Some(task)
                    && runtime.task_owner(task) == Ok(process)
                    && runtime.address_space_for_task(task) == Ok(root)
            });
            if process == 0
                || process
                    != PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                        .process
                        .load(Ordering::Acquire)
                || record_process != process
                || record_generation as u64
                    != PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                        .generation
                        .load(Ordering::Acquire)
                || !runtime_identity_matches
                || crate::page_table::active_root() != root
                || context.instruction_pointer == 0
                || context.user_stack_pointer == 0
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            let status = crate::interrupts::user_exit_status_slot(task).unwrap_or_else(|| {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            });
            status.store(u64::MAX, Ordering::Relaxed);
            let syscall_before = crate::syscall::thread_syscall_count(task).unwrap_or(0);
            PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                .exit_status
                .store(u64::MAX, Ordering::Relaxed);
            QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_or(1 << task, Ordering::AcqRel);
            crate::serial_write("QOSys: scheduler entering record-backed CPL3 ELF; task=");
            crate::serial_write_u64(task as u64);
            crate::serial_write("; process_token=");
            crate::serial_write_u64(process);
            crate::serial_write(".\n");
            crate::interrupts::enter_user_mode_preemptible(
                context.instruction_pointer,
                context.user_stack_pointer,
            );
            let exit_status = status.load(Ordering::Acquire);
            let syscall_after = crate::syscall::thread_syscall_count(task).unwrap_or(0);
            let timer_preemptions = PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                .timer_preemptions
                .load(Ordering::Acquire);
            let exit_process = PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                .exit_status
                .load(Ordering::Acquire);
            let ownership_checks = PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
                (
                    runtime.current_task() == Some(task),
                    runtime.task_owner(task) == Ok(process),
                    runtime.process_state(process) == Ok(ProcessState::ExitPending),
                    crate::page_table::active_root() == root,
                    !matches!(
                        launch.service_role,
                        crate::boot_manifest::ServiceRole::Application
                    ) || PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                        .ipc_reclaim_failure_observed
                        .load(Ordering::Acquire),
                    runtime
                        .deferred_ipc_payload_reclaims
                        .iter()
                        .all(Option::is_none),
                )
            });
            let still_owned = ownership_checks.0
                && ownership_checks.1
                && ownership_checks.2
                && ownership_checks.3
                && ownership_checks.4
                && ownership_checks.5;
            let syscall_delta = syscall_after.wrapping_sub(syscall_before);
            if exit_status != expected_exit_status
                || exit_process != expected_exit_status
                || syscall_delta < minimum_syscalls
                || (launch.service_role == crate::boot_manifest::ServiceRole::Application
                    && crate::syscall::stale_handle_close_count(task) != Some(1))
                || (launch.service_role == crate::boot_manifest::ServiceRole::Application
                    && timer_preemptions == 0)
                || !still_owned
            {
                crate::serial_write("QOSys: CPL3 task result mismatch; task=");
                crate::serial_write_u64(task as u64);
                crate::serial_write("; expected_exit=");
                crate::serial_write_u64(expected_exit_status);
                crate::serial_write("; actual_exit=");
                crate::serial_write_u64(exit_status);
                crate::serial_write("; syscall_delta=");
                crate::serial_write_u64(syscall_delta);
                crate::serial_write("; owner_flags=");
                for value in [
                    ownership_checks.0,
                    ownership_checks.1,
                    ownership_checks.2,
                    ownership_checks.3,
                    ownership_checks.4,
                    ownership_checks.5,
                ] {
                    crate::serial_write(if value { "1" } else { "0" });
                }
                crate::serial_write("\n");
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                .returned
                .store(true, Ordering::Release);
            if is_qexecd {
                crate::serial_write(
                    "QOSys: G7 qexecd CPL3 request/response fixture passed; task_slot=",
                );
                crate::serial_write_u64(task as u64);
                crate::serial_write("; process_token=");
                crate::serial_write_u64(process);
                crate::serial_write("; role=executive; owner_record=matched; image_sha256=graph_pinned; request_contract=qosys.exec.v0; request_bytes=257; ipc_receive=verified; parser=bounded_json_v0; parser_negative_cases=6; response=qosys.exec.result.v0; ipc_send=verified; empty_poll=EAGAIN; syscall_exit=accepted; exit_status=51; qhal_dispatch=verified.\n");
                loop {
                    asm!("sti; hlt", options(nomem, nostack));
                }
            }
            if is_qdriver_ideal || is_qdriver_alternate {
                crate::serial_write("QOSys: G7 qdriver identity accepted; service=");
                crate::serial_write(if is_qdriver_ideal {
                    "qdriver.ideal"
                } else {
                    "qdriver.alternate"
                });
                crate::serial_write("; task_slot=");
                crate::serial_write_u64(task as u64);
                crate::serial_write("; process_token=");
                crate::serial_write_u64(process);
                crate::serial_write("; process_generation=");
                crate::serial_write_u64(process >> 32);
                crate::serial_write("; task_generation=");
                crate::serial_write_u64(record_generation as u64);
                crate::serial_write("; exit_status=");
                crate::serial_write_u64(exit_status);
                crate::serial_write("; syscall_delta=");
                crate::serial_write_u64(syscall_delta);
                crate::serial_write("; owner_record=matched; role=driver; qhal=verified.\n");
                loop {
                    asm!("sti; hlt", options(nomem, nostack));
                }
            }
            if !is_primary_app {
                crate::serial_write("QOSys: G7 secondary app identity accepted; task_slot=");
                crate::serial_write_u64(task as u64);
                crate::serial_write("; process_token=");
                crate::serial_write_u64(process);
                crate::serial_write("; process_generation=");
                crate::serial_write_u64(process >> 32);
                crate::serial_write("; task_generation=");
                crate::serial_write_u64(record_generation as u64);
                crate::serial_write("; exit_status=");
                crate::serial_write_u64(exit_status);
                crate::serial_write("; owner_record=matched; abi_info=verified; stale_handle=ESTALE; ipc_send_recv=verified; timer_preemptions=");
                crate::serial_write_u64(timer_preemptions);
                crate::serial_write(
                    "; reclaim_retry=injected_failure_then_success; empty_poll=EAGAIN.\n",
                );
                loop {
                    asm!("sti; hlt", options(nomem, nostack));
                }
            }
            crate::serial_write("QOSys: G6 live task identity accepted; task_slot=");
            crate::serial_write_u64(task as u64);
            crate::serial_write("; process_token=");
            crate::serial_write_u64(process);
            crate::serial_write("; process_generation=");
            crate::serial_write_u64(process >> 32);
            crate::serial_write("; task_generation=");
            crate::serial_write_u64(record_generation as u64);
            crate::serial_write("; exit_status=");
            crate::serial_write_u64(exit_status);
            crate::serial_write(
                "; owner_record=matched; abi_info=verified; stale_handle=ESTALE; ipc_send_recv=verified; syscall_delta=",
            );
            crate::serial_write_u64(syscall_after.wrapping_sub(syscall_before));
            crate::serial_write("; timer_preemptions=");
            crate::serial_write_u64(timer_preemptions);
            crate::serial_write(
                "; reclaim_retry=injected_failure_then_success; empty_poll=EAGAIN; reclaim=deferred_until_scheduler_switch.\n",
            );
            loop {
                asm!("sti; hlt", options(nomem, nostack));
            }
        }
        if task % TASKS_PER_PROCESS == 0 {
            let process_index = task / TASKS_PER_PROCESS;
            crate::serial_write("QOSys: scheduler process fixtures starting; task=");
            crate::serial_write_u64(task as u64);
            crate::serial_write(".\n");
            let process_root = PREEMPTIBLE_PROCESS_RUNTIME
                .with_mut(|runtime| runtime.address_space_for_task(task))
                .unwrap_or_else(|_| {
                    record_preemptible_scheduler_error!();
                    0
                });
            let hhdm_offset = crate::limine_hhdm_offset().unwrap_or(0);
            if process_root == 0
                || crate::page_table::active_root() != process_root
                || hhdm_offset == 0
                || crate::user_mode::self_test(hhdm_offset, process_root).is_err()
                || crate::elf_loader::boot_module_process_smoke(process_root, hhdm_offset).is_err()
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            crate::serial_write("QOSys: scheduler process fixtures passed; task=");
            crate::serial_write_u64(task as u64);
            crate::serial_write(".\n");
            PREEMPTIBLE_CPL3_PROCESS_MASK.fetch_or(1 << process_index, Ordering::AcqRel);
        }
        if task == 0 {
            let peer_root = PREEMPTIBLE_PROCESS_RUNTIME
                .with_mut(|runtime| runtime.address_space_for_task(TASKS_PER_PROCESS))
                .unwrap_or_else(|_| {
                    record_preemptible_scheduler_error!();
                    0
                });
            let owner_root = PREEMPTIBLE_PROCESS_RUNTIME
                .with_mut(|runtime| runtime.address_space_for_task(task))
                .unwrap_or_else(|_| {
                    record_preemptible_scheduler_error!();
                    0
                });
            let hhdm_offset = crate::limine_hhdm_offset().unwrap_or(0);
            if peer_root == 0
                || owner_root == 0
                || crate::page_table::active_root() != owner_root
                || hhdm_offset == 0
                || crate::user_mode::process_peer_user_va_fault_smoke(
                    owner_root,
                    peer_root,
                    hhdm_offset,
                )
                .is_err()
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            crate::serial_write("QOSys: CPL3 peer-VA probe completed in task 0.\n");
            asm!("cli", options(nomem, nostack));
            // Keep the sibling task from tearing down process 0 before task 0
            // is woken and runs its CPL3 timer-preemption fixture.
            QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_or(1 << 0, Ordering::AcqRel);
            let now = crate::interrupts::QOSYS_TIMER_TICKS.load(Ordering::Relaxed);
            let next = PREEMPTIBLE_PROCESS_RUNTIME
                .with_mut(|runtime| runtime.block_current_for(TIMEOUT_WAIT_OBJECT, now, 2))
                .ok()
                .flatten();
            if next != Some(1) {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[1].fpu_state) as u64,
                Ordering::Release,
            );
            let task_root =
                PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| runtime.address_space_for_task(1));
            if task_root
                .and_then(|root| activate_preemptible_task_root(1, root))
                .and_then(|_| {
                    crate::syscall::activate_thread_entry_stack(1)
                        .map_err(|_| ProcessError::InvalidAddressSpaceRoot)
                })
                .is_err()
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            qosys_context_switch(
                core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[0].kernel_rsp),
                PREEMPTIBLE_CONTEXTS[1].kernel_rsp,
            );
            if PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| runtime.take_wait_completion(0))
                != Ok(Some(WaitCompletion {
                    object: TIMEOUT_WAIT_OBJECT,
                    reason: WaitReason::TimedOut,
                }))
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            asm!("cli", options(nomem, nostack));
            crate::serial_write("QOSys: scheduler entering CPL3 timer fixture; task=");
            crate::serial_write_u64(task as u64);
            crate::serial_write(".\n");
            if let Err(reason) = crate::user_mode::scheduler_cpl3_timer_preemption_smoke(task) {
                crate::serial_write("QOSys: CPL3 timer fixture failed; task=");
                crate::serial_write_u64(task as u64);
                crate::serial_write("; reason=");
                crate::serial_write(reason);
                crate::serial_write(".\n");
                QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_and(!(1 << task), Ordering::AcqRel);
                record_preemptible_scheduler_error!();
                emit_cpl3_fixture_failure_diagnostics(task);
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            if !cpl3_exit_is_pending(task) {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            PREEMPTIBLE_CPL3_FIXTURE_RETURNED.fetch_add(1, Ordering::AcqRel);
            PREEMPTIBLE_PROGRESS[0].fetch_add(1, Ordering::Relaxed);
            // The user fixture has returned to this bounded kernel cleanup
            // continuation. Leave process/task resources untouched and let the
            // next APIC frame perform deferred teardown after a switch.
            loop {
                asm!("sti; hlt", options(nomem, nostack));
            }
        } else if task == TASKS_PER_PROCESS {
            // Exercise an independent user context under process 1's CR3.
            // Each task owns its own signal page so a timer delivered while
            // either process is in CPL3 cannot wake the other fixture.
            asm!("cli", options(nomem, nostack));
            QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_or(1 << task, Ordering::AcqRel);
            crate::serial_write("QOSys: scheduler entering CPL3 timer fixture; task=");
            crate::serial_write_u64(task as u64);
            crate::serial_write(".\n");
            if let Err(reason) = crate::user_mode::scheduler_cpl3_timer_preemption_smoke(task) {
                crate::serial_write("QOSys: CPL3 timer fixture failed; task=");
                crate::serial_write_u64(task as u64);
                crate::serial_write("; reason=");
                crate::serial_write(reason);
                crate::serial_write(".\n");
                QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_and(!(1 << task), Ordering::AcqRel);
                record_preemptible_scheduler_error!();
                emit_cpl3_fixture_failure_diagnostics(task);
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            PREEMPTIBLE_G7_CROSS_PROCESS_IPC_VERIFIED.store(true, Ordering::Release);
            if !cpl3_exit_is_pending(task) {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            PREEMPTIBLE_CPL3_FIXTURE_RETURNED.fetch_add(1, Ordering::AcqRel);
            PREEMPTIBLE_PROGRESS[task].fetch_add(1, Ordering::Relaxed);
            loop {
                asm!("sti; hlt", options(nomem, nostack));
            }
        } else if task == PREEMPTIBLE_TASK_COUNT - 1 {
            // Task 3 waits in its scheduler context while the two CPL3 timer
            // frames are parked and the APIC idle probe reaches all waiters.
            PREEMPTIBLE_PROGRESS[task].fetch_add(1, Ordering::Relaxed);
            QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_or(1 << task, Ordering::AcqRel);
            while !PREEMPTIBLE_IDLE_PROBE_COMPLETED.load(Ordering::Acquire) {
                asm!("sti; hlt", options(nomem, nostack));
            }
            QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.fetch_and(!(1 << task), Ordering::AcqRel);
        } else {
            if task == 1 {
                QOSYS_PREEMPTIVE_ACTIVE.store(1, Ordering::Release);
            }
            asm!("cli", options(nomem, nostack));
            let next = PREEMPTIBLE_PROCESS_RUNTIME
                .with_mut(|runtime| runtime.block_current(TIMER_WAIT_OBJECT))
                .ok()
                .flatten();
            let next_rsp = match next {
                Some(next) => {
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[next].fpu_state) as u64,
                        Ordering::Release,
                    );
                    PREEMPTIBLE_CONTEXTS[next].kernel_rsp
                }
                None if task + 1 == PREEMPTIBLE_TASK_COUNT => {
                    if activate_preemptible_kernel_root().is_err() {
                        record_preemptible_scheduler_error!();
                        loop {
                            asm!("cli; hlt", options(nomem, nostack));
                        }
                    }
                    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(
                        core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE) as u64,
                        Ordering::Release,
                    );
                    PREEMPTIBLE_IDLE_CONTEXT_RSP
                }
                None => {
                    record_preemptible_scheduler_error!();
                    loop {
                        asm!("cli; hlt", options(nomem, nostack));
                    }
                }
            };
            if let Some(next_task) = next {
                let task_root = PREEMPTIBLE_PROCESS_RUNTIME
                    .with_mut(|runtime| runtime.address_space_for_task(next_task));
                if task_root
                    .and_then(|root| activate_preemptible_task_root(next_task, root))
                    .and_then(|_| {
                        crate::syscall::activate_thread_entry_stack(next_task)
                            .map_err(|_| ProcessError::InvalidAddressSpaceRoot)
                    })
                    .is_err()
                {
                    record_preemptible_scheduler_error!();
                    loop {
                        asm!("cli; hlt", options(nomem, nostack));
                    }
                }
            } else if crate::syscall::activate_bootstrap_entry_stack().is_err() {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            qosys_context_switch(
                core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[task].kernel_rsp),
                next_rsp,
            );
            if PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| runtime.take_wait_completion(task))
                != Ok(Some(WaitCompletion {
                    object: TIMER_WAIT_OBJECT,
                    reason: WaitReason::Signaled,
                }))
            {
                record_preemptible_scheduler_error!();
                loop {
                    asm!("cli; hlt", options(nomem, nostack));
                }
            }
            asm!("sti", options(nomem, nostack));
        }

        qosys_preemptible_task_run(task, 0x51a7_0000 + task as u32)
    }
}

pub(crate) fn cpl3_timer_preemption_count() -> u64 {
    PREEMPTIBLE_CPL3_TIMER_PREEMPTIONS.load(Ordering::Acquire)
}

/// Emit a bounded progress breadcrumb for the record-backed G7 fixture only.
/// This is diagnostic serial evidence; it does not affect syscall results or
/// scheduler state. The fixed budget prevents an accidental log loop.
pub(crate) fn trace_g7_syscall_progress(task: usize, number: u64, phase: u64, result: u64) {
    if task != DYNAMIC_CPL3_TASK_SLOT
        || G7_PROGRESS_SYSCALL_TRACE_COUNT.fetch_add(1, Ordering::Relaxed) >= 32
    {
        return;
    }
    unsafe {
        crate::serial_write("QOSys: G7 CPL3 progress syscall=");
        crate::serial_write_u64(number);
        crate::serial_write(if phase == 0 {
            "; phase=enter; result=na\n"
        } else {
            "; phase=return; result="
        });
        if phase != 0 {
            crate::serial_write_u64(result);
            crate::serial_write("\n");
        }
    }
}

/// Scheduler-owned CPL3 tasks may return to userspace with IF restored so the
/// APIC timer can preempt them. Synchronous, non-scheduled CPL3 fixtures keep
/// interrupts masked on SYSRET.
pub(crate) fn cpl3_syscall_may_restore_if(task: usize) -> bool {
    task < PREEMPTIBLE_CONTEXT_CAPACITY
        && QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) != 0
        && QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) != 0
}

pub(crate) fn request_cpl3_exit_from_syscall(task: usize, status: u32) -> bool {
    if task >= PREEMPTIBLE_CONTEXT_CAPACITY
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) == 0
    {
        return false;
    }
    let fixture_task = matches!(task, 0 | TASKS_PER_PROCESS);
    let dynamic_identity = if let Some(launch) = dynamic_launch_for_slot(task) {
        let store = crate::task_execution::TASK_EXECUTION_RECORD_STORE.lock();
        let owner =
            unsafe { PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| runtime.task_owner(task)) };
        match owner.ok().and_then(|process| {
            store.record_for_slot(task).ok().and_then(|record| {
                store
                    .image_for_process(process)
                    .ok()
                    .map(|image| (record, image))
            })
        }) {
            Some((record, image)) => {
                let reservation = record.reservation();
                launch.reservation == reservation
                    && dynamic_service_role_matches_id(
                        &launch.service_id[..launch.service_id_len],
                        launch.service_role,
                    )
                    && reservation.slot() == task
                    && reservation.generation() as u64
                        == PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                            .generation
                            .load(Ordering::Acquire)
                    && reservation.process()
                        == PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                            .process
                            .load(Ordering::Acquire)
                    && record.process() == reservation.process()
                    && image.process() == reservation.process()
                    && image.root() == unsafe { crate::page_table::active_root() }
            }
            None => false,
        }
    } else {
        false
    };
    if !fixture_task && !dynamic_identity {
        return false;
    }
    let accepted = unsafe {
        PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
            runtime.current_task() == Some(task)
                && (fixture_task
                    || (runtime.task_owner(task)
                        == Ok(PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                            .process
                            .load(Ordering::Acquire))
                        && runtime.address_space_for_task(task)
                            == Ok(crate::page_table::active_root())))
                && runtime
                    .request_current_process_exit_with_termination(
                        ProcessTermination::SyscallExit { status },
                    )
                    .is_ok()
        })
    };
    if accepted {
        PREEMPTIBLE_CPL3_EXIT_SYSCALLS[task].fetch_add(1, Ordering::AcqRel);
        if dynamic_launch_for_slot(task).is_some() {
            PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                .exit_status
                .store(status as u64, Ordering::Release);
        }
    }
    accepted
}

/// Close one generation-checked handle owned by the calling scheduled CPL3
/// process. Ownership comes from the kernel scheduler, never from userspace.
pub(crate) fn cpl3_close_handle_from_syscall(task: usize, handle: u64) -> Result<(), i64> {
    if task >= PREEMPTIBLE_CONTEXT_CAPACITY
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) == 0
    {
        return Err(7); // ENOTSUP outside the scheduler-owned CPL3 service path.
    }

    // SAFETY: SYSRET entry masks IF, and this path is only admitted for the
    // current scheduler-owned CPL3 task. The runtime enforces its single-core
    // interrupt-disabled mutation contract.
    unsafe {
        PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
            if runtime.current_task() != Some(task) {
                return Err(6); // ESTALE: the syscall task is not the current owner.
            }
            let mut reclaimer = crate::BootFrameManager;
            runtime
                .close_handle_for_task(task, handle, &mut reclaimer)
                .map_err(|error| match error {
                    ProcessError::Capability(crate::capability::CapabilityError::Invalid) => 1,
                    ProcessError::Capability(crate::capability::CapabilityError::Pending) => 9,
                    ProcessError::Capability(crate::capability::CapabilityError::Stale)
                    | ProcessError::Stale => 6,
                    ProcessError::Capability(crate::capability::CapabilityError::AccessDenied)
                    | ProcessError::ProcessNotActive => 5,
                    ProcessError::Capability(crate::capability::CapabilityError::NoSpace) => 8,
                    ProcessError::Capability(
                        crate::capability::CapabilityError::ReferenceOverflow
                        | crate::capability::CapabilityError::ReclaimFailed,
                    )
                    | ProcessError::SchedulerQueueInvalid
                    | ProcessError::ProcessNotQuiescent => 13,
                    _ => 7,
                })
        })
    }
}

/// Move an attenuated capability from the calling process to an active target
/// process. The caller's process token is derived from scheduler ownership.
pub(crate) fn cpl3_transfer_handle_from_syscall(
    task: usize,
    handle: u64,
    target_process: u64,
    rights_subset: u64,
) -> Result<u64, i64> {
    if task >= PREEMPTIBLE_CONTEXT_CAPACITY
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) == 0
    {
        return Err(7);
    }
    if rights_subset > u32::MAX as u64 {
        return Err(1);
    }
    unsafe {
        PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
            if runtime.current_task() != Some(task) {
                return Err(6);
            }
            runtime
                .transfer_handle_for_task(task, handle, target_process, rights_subset as u32)
                .map_err(|error| match error {
                    ProcessError::Capability(crate::capability::CapabilityError::Invalid) => 1,
                    ProcessError::Capability(crate::capability::CapabilityError::Pending) => 9,
                    ProcessError::Capability(crate::capability::CapabilityError::Stale)
                    | ProcessError::Stale => 6,
                    ProcessError::Capability(crate::capability::CapabilityError::AccessDenied)
                    | ProcessError::ProcessNotActive => 5,
                    ProcessError::Capability(crate::capability::CapabilityError::NoSpace)
                    | ProcessError::NoSpace => 8,
                    ProcessError::Capability(
                        crate::capability::CapabilityError::ReferenceOverflow
                        | crate::capability::CapabilityError::ReclaimFailed,
                    )
                    | ProcessError::SchedulerQueueInvalid
                    | ProcessError::ProcessNotQuiescent => 13,
                    _ => 7,
                })
        })
    }
}

struct VoluntarySwitchTarget {
    next_rsp_tagged: u64,
    next_fpu: *const u8,
    next_cr3: u64,
}

unsafe fn prepare_voluntary_switch_to_task(
    runtime: &LiveProcessTaskRuntime,
    current: usize,
    next: usize,
) -> Result<VoluntarySwitchTarget, ()> {
    let next_root = runtime.address_space_for_task(next).map_err(|_| ())?;
    if next_root == 0 || next >= PREEMPTIBLE_CONTEXT_CAPACITY {
        return Err(());
    }
    crate::syscall::activate_thread_entry_stack(next).map_err(|_| ())?;
    PREEMPTIBLE_TASK_ROOTS_OBSERVED[next].store(next_root, Ordering::Release);
    if crate::page_table::active_root() != next_root {
        PREEMPTIBLE_CR3_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }
    PREEMPTIBLE_SWITCHES.fetch_add(1, Ordering::Relaxed);
    PREEMPTIBLE_CONTEXTS[current].resume_mode = 0;
    PREEMPTIBLE_VOLUNTARY_GRACE_ARMED[current].store(false, Ordering::Release);
    if let Some(now_ns) = crate::acpi_clock::now_ns() {
        PREEMPTIBLE_VOLUNTARY_DISPATCH_NS[next].store(now_ns, Ordering::Release);
        PREEMPTIBLE_VOLUNTARY_GRACE_ARMED[next].store(true, Ordering::Release);
    } else {
        PREEMPTIBLE_VOLUNTARY_GRACE_ARMED[next].store(false, Ordering::Release);
    }
    let next_fpu = core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[next].fpu_state) as *const u8;
    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(next_fpu as u64, Ordering::Release);
    let next_rsp_tagged =
        PREEMPTIBLE_CONTEXTS[next].kernel_rsp | PREEMPTIBLE_CONTEXTS[next].resume_mode;
    Ok(VoluntarySwitchTarget {
        next_rsp_tagged,
        next_fpu,
        next_cr3: next_root,
    })
}

unsafe fn prepare_voluntary_switch_to_idle(current: usize) -> Result<VoluntarySwitchTarget, ()> {
    let kernel_root = PREEMPTIBLE_KERNEL_ROOT.load(Ordering::Acquire);
    let idle_rsp_tagged = if PREEMPTIBLE_IDLE_INTERRUPT_RSP != 0 {
        PREEMPTIBLE_IDLE_INTERRUPT_RSP | 1
    } else if PREEMPTIBLE_IDLE_CONTEXT_RSP != 0 {
        PREEMPTIBLE_IDLE_CONTEXT_RSP | 2
    } else {
        return Err(());
    };
    if kernel_root == 0 {
        return Err(());
    }
    crate::syscall::activate_bootstrap_entry_stack().map_err(|_| ())?;
    if crate::page_table::active_root() != kernel_root {
        PREEMPTIBLE_CR3_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }
    PREEMPTIBLE_SWITCHES.fetch_add(1, Ordering::Relaxed);
    PREEMPTIBLE_CONTEXTS[current].resume_mode = 0;
    PREEMPTIBLE_VOLUNTARY_GRACE_ARMED[current].store(false, Ordering::Release);
    let idle_fpu = core::ptr::addr_of_mut!(PREEMPTIBLE_IDLE_FPU_STATE) as *const u8;
    QOSYS_PREEMPTIVE_FPU_CONTEXT_ADDRESS.store(idle_fpu as u64, Ordering::Release);
    Ok(VoluntarySwitchTarget {
        next_rsp_tagged: idle_rsp_tagged,
        next_fpu: idle_fpu,
        next_cr3: kernel_root,
    })
}

/// Send one bounded IPC message from a scheduler-owned CPL3 task. User memory
/// and transfer descriptors are copied before the endpoint queue or capability
/// state is changed; the runtime then commits queue publication, handle
/// transfer, and immediate wakeup/handoff of any waiting receiver.
#[inline(never)]
pub(crate) fn cpl3_ipc_send_from_syscall(
    task: usize,
    endpoint_handle: u64,
    user_payload: u64,
    payload_len: u64,
    user_transfers: u64,
    transfer_count: u64,
    root: u64,
    hhdm: u64,
) -> Result<(), i64> {
    if task >= PREEMPTIBLE_CONTEXT_CAPACITY
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) == 0
    {
        return Err(7); // ENOTSUP outside scheduler-owned CPL3 execution.
    }
    if transfer_count > crate::ipc::USER_IPC_MAX_HANDLES as u64
        || payload_len > crate::ipc::USER_IPC_MAX_PAYLOAD as u64
    {
        return Err(1); // EINVAL
    }
    let mut transfers = [(0_u64, 0_u32); crate::ipc::USER_IPC_MAX_HANDLES];
    if transfer_count != 0 {
        let descriptor_bytes = (transfer_count as usize).checked_mul(16).ok_or(1_i64)?;
        let mut wire = [0_u8; crate::ipc::USER_IPC_MAX_HANDLES * 16];
        crate::user_copy::copy_from_user(root, hhdm, user_transfers, &mut wire[..descriptor_bytes])
            .map_err(|_| 2_i64)?; // EFAULT
        for index in 0..transfer_count as usize {
            let base = index * 16;
            let handle = u64::from_le_bytes(wire[base..base + 8].try_into().unwrap());
            let rights = u32::from_le_bytes(wire[base + 8..base + 12].try_into().unwrap());
            let flags = u32::from_le_bytes(wire[base + 12..base + 16].try_into().unwrap());
            if flags != 0 || rights & crate::capability::RIGHT_CLOSE == 0 {
                return Err(1); // EINVAL; reserved flags and uncloseable handles fail closed.
            }
            transfers[index] = (handle, rights);
        }
    }
    let payload = match crate::ipc::FramePayload::copy_from_user(
        root,
        hhdm,
        user_payload,
        payload_len as usize,
    ) {
        Ok(payload) => payload,
        Err(mut failure) => {
            let released = failure.payload.release().is_ok();
            let error = match failure.error {
                crate::ipc::PayloadStorageError::TooLarge
                | crate::ipc::PayloadStorageError::AddressOverflow => 1,
                crate::ipc::PayloadStorageError::UserCopy(_) => 2,
                crate::ipc::PayloadStorageError::NoFrames => 8,
                crate::ipc::PayloadStorageError::HhdmOverflow
                | crate::ipc::PayloadStorageError::FrameRelease => 13,
            };
            return Err(if released { error } else { 13 });
        }
    };

    let handoff = unsafe {
        PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
            if runtime.current_task() != Some(task) {
                let mut payload = payload;
                return Err(if payload.release().is_ok() { 6 } else { 13 }); // ESTALE/EIO
            }
            let sender = match runtime.task_owner(task) {
                Ok(sender) => sender,
                Err(_) => {
                    let mut payload = payload;
                    return Err(if payload.release().is_ok() { 6 } else { 13 }); // ESTALE/EIO
                }
            };
            match runtime.send_ipc_message_with_wake(
                sender,
                endpoint_handle,
                payload,
                &transfers[..transfer_count as usize],
            ) {
                Ok(Some(target)) if target != task => {
                    if runtime.address_space_for_task(target).is_ok()
                        && runtime.handoff_current_to_ready(target).is_ok()
                    {
                        match prepare_voluntary_switch_to_task(runtime, task, target) {
                            Ok(switch_target) => Ok(Some(switch_target)),
                            Err(()) => {
                                record_preemptible_scheduler_error!();
                                Ok(None)
                            }
                        }
                    } else {
                        Ok(None)
                    }
                }
                Ok(_) => Ok(None),
                Err(failure) => {
                    let mut payload = failure.payload;
                    let released = payload.release().is_ok();
                    let error = match failure.error {
                        crate::ipc::ServiceSendError::Invalid => 1,
                        crate::ipc::ServiceSendError::Queue(crate::ipc::IpcError::Full) => 9,
                        crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                            crate::capability::CapabilityError::NoSpace,
                        )) => 8, // ENOSPC: receiver table has no free handle slot.
                        crate::ipc::ServiceSendError::Queue(crate::ipc::IpcError::Closed) => 12,
                        crate::ipc::ServiceSendError::Queue(
                            crate::ipc::IpcError::MessageTooLarge
                            | crate::ipc::IpcError::QueuedBytesExceeded
                            | crate::ipc::IpcError::InvalidSender
                            | crate::ipc::IpcError::InvalidHandleSet,
                        ) => 1,
                        crate::ipc::ServiceSendError::Endpoint(ProcessError::Capability(
                            crate::capability::CapabilityError::Stale,
                        )) => 6,
                        crate::ipc::ServiceSendError::Endpoint(ProcessError::Capability(
                            crate::capability::CapabilityError::AccessDenied,
                        ))
                        | crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                            crate::capability::CapabilityError::AccessDenied,
                        )) => 5,
                        crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                            crate::capability::CapabilityError::Invalid,
                        )) => 1,
                        crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                            crate::capability::CapabilityError::Stale,
                        )) => 6,
                        crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                            crate::capability::CapabilityError::Pending,
                        )) => 9,
                        crate::ipc::ServiceSendError::Capability(ProcessError::Capability(
                            crate::capability::CapabilityError::ReferenceOverflow
                            | crate::capability::CapabilityError::ReclaimFailed,
                        )) => 13,
                        _ => 7,
                    };
                    Err(if released { error } else { 13 })
                }
            }
        })
    }?;
    if let Some(target) = handoff {
        unsafe {
            qosys_voluntary_switch(
                core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[task].kernel_rsp),
                core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[task].fpu_state).cast::<u8>(),
                target.next_rsp_tagged,
                target.next_fpu,
                target.next_cr3,
            );
        }
    }
    Ok(())
}

/// Receive one message from a scheduler-owned IPC endpoint from CPL3.
/// Supports non-blocking poll (`timeout_ns == 0`), indefinite blocking wait
/// (`timeout_ns == u64::MAX`), and monotonic HPET-backed relative timeout waits
/// (`0 < timeout_ns < 2^63`). Capabilities and output ranges are re-checked
/// after every wakeup before copyout and dequeue.
#[inline(never)]
pub(crate) fn cpl3_ipc_recv_from_syscall(
    task: usize,
    endpoint_handle: u64,
    user_payload: u64,
    payload_capacity: u64,
    user_handles: u64,
    handle_capacity: u64,
    timeout_ns: u64,
    root: u64,
    hhdm: u64,
) -> Result<(u64, u64), (i64, u64, u64)> {
    if task >= PREEMPTIBLE_CONTEXT_CAPACITY
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) == 0
    {
        return Err((7, 0, 0)); // ENOTSUP outside scheduler-owned CPL3 execution.
    }
    if payload_capacity > crate::ipc::USER_IPC_MAX_PAYLOAD as u64
        || handle_capacity > crate::ipc::USER_IPC_MAX_HANDLES as u64
    {
        return Err((1, 0, 0)); // EINVAL
    }
    let deadline_ns = if timeout_ns == 0 || timeout_ns == u64::MAX {
        None
    } else if timeout_ns >= (1_u64 << 63) {
        return Err((1, 0, 0)); // EINVAL: relative timeout exceeds wrap-safe horizon.
    } else {
        let Some(now_ns) = crate::acpi_clock::now_ns() else {
            return Err((7, 0, 0)); // ENOTSUP: monotonic clock unavailable for timed wait.
        };
        Some(now_ns.wrapping_add(timeout_ns))
    };

    enum RecvStep {
        Done(Result<(u64, u64), (i64, u64, u64)>),
        Switch(VoluntarySwitchTarget),
    }

    loop {
        let step = unsafe {
            PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| -> RecvStep {
                if runtime.current_task() != Some(task) {
                    return RecvStep::Done(Err((6, 0, 0))); // ESTALE
                }
                let wake_reason = runtime.take_ipc_wake_reason(task).ok().flatten();
                // Reserve bounded cleanup capacity before any user copyout or
                // capability activation. A delivered message must not be
                // reported as failed solely because its backing frames need a
                // retryable post-commit reclaim.
                let reclaim_capacity = runtime.retry_deferred_ipc_payload_reclaims(|frame| {
                    crate::boot_frame_release(frame).map_err(|_| ())
                });
                if !reclaim_capacity {
                    return RecvStep::Done(Err((11, 0, 0)));
                }
                let receiver = match runtime.task_owner(task) {
                    Ok(receiver) => receiver,
                    Err(_) => return RecvStep::Done(Err((6, 0, 0))),
                };
                let (object_id, registered_receiver) = match runtime.resolve_ipc_endpoint(
                    receiver,
                    endpoint_handle,
                    crate::capability::RIGHT_RECEIVE,
                ) {
                    Ok(resolved) => resolved,
                    Err(error) => {
                        let errno = match error {
                            ProcessError::Capability(crate::capability::CapabilityError::Stale)
                            | ProcessError::Stale => 6,
                            ProcessError::Capability(
                                crate::capability::CapabilityError::AccessDenied,
                            ) => 5,
                            ProcessError::Capability(
                                crate::capability::CapabilityError::Pending,
                            ) => 9,
                            _ => 1,
                        };
                        return RecvStep::Done(Err((errno, 0, 0)));
                    }
                };
                if registered_receiver != receiver {
                    return RecvStep::Done(Err((5, 0, 0))); // Endpoint RECEIVE authority is receiver-bound.
                }

                let queued = {
                    let queue = match runtime.ipc_endpoint_queue(object_id) {
                        Ok(queue) => queue,
                        Err(_) => return RecvStep::Done(Err((6, 0, 0))),
                    };
                    if let Some(message) = queue.front() {
                        let count = message.handles().len();
                        let mut tokens = [0_u64; crate::ipc::USER_IPC_MAX_HANDLES];
                        tokens[..count].copy_from_slice(message.handles());
                        Some((message.payload_len(), count, tokens))
                    } else {
                        if queue.is_closed() || wake_reason == Some(IpcWakeReason::Closed) {
                            return RecvStep::Done(Err((12, 0, 0))); // ECANCELED
                        }
                        None
                    }
                };

                let Some((payload_len, handles, copied_handles)) = queued else {
                    if timeout_ns == 0 {
                        return RecvStep::Done(Err((9, 0, 0))); // EAGAIN: poll found no message.
                    }
                    if wake_reason == Some(IpcWakeReason::TimedOut) {
                        return RecvStep::Done(Err((11, 0, 0))); // ETIMEDOUT
                    }
                    if let Some(deadline) = deadline_ns {
                        if let Some(now_ns) = crate::acpi_clock::now_ns() {
                            if deadline_reached(now_ns, deadline) {
                                return RecvStep::Done(Err((11, 0, 0))); // ETIMEDOUT
                            }
                        }
                    }
                    // Fail closed rather than halting forever if no runnable task,
                    // wait-table waiter, or timed IPC waiter exists to wake us.
                    if !runtime.has_ready_tasks()
                        && !runtime.has_waiters()
                        && deadline_ns.is_none()
                        && !runtime.has_timed_ipc_waiters()
                    {
                        return RecvStep::Done(Err((12, 0, 0))); // ECANCELED
                    }
                    return match runtime.block_current_ipc_recv(object_id, deadline_ns) {
                        Ok(Some(next)) => match prepare_voluntary_switch_to_task(runtime, task, next)
                        {
                            Ok(switch_target) => RecvStep::Switch(switch_target),
                            Err(()) => {
                                record_preemptible_scheduler_error!();
                                RecvStep::Done(Err((13, 0, 0)))
                            }
                        },
                        Ok(None) => match prepare_voluntary_switch_to_idle(task) {
                            Ok(switch_target) => RecvStep::Switch(switch_target),
                            Err(()) => {
                                record_preemptible_scheduler_error!();
                                RecvStep::Done(Err((13, 0, 0)))
                            }
                        },
                        Err(_) => {
                            record_preemptible_scheduler_error!();
                            RecvStep::Done(Err((13, 0, 0)))
                        }
                    };
                };

                if payload_capacity < payload_len as u64 || handle_capacity < handles as u64 {
                    return RecvStep::Done(Err((8, payload_len as u64, handles as u64))); // ENOSPC; leave queued.
                }
                if runtime
                    .processes
                    .validate_pending(receiver, &copied_handles[..handles])
                    .is_err()
                {
                    return RecvStep::Done(Err((13, 0, 0)));
                }
                let Some(handle_bytes) = handles.checked_mul(core::mem::size_of::<u64>()) else {
                    return RecvStep::Done(Err((1, 0, 0)));
                };
                if crate::user_copy::validate_user_write_range(root, hhdm, user_payload, payload_len)
                    .is_err()
                    || crate::user_copy::validate_user_write_range(
                        root,
                        hhdm,
                        user_handles,
                        handle_bytes,
                    )
                    .is_err()
                {
                    return RecvStep::Done(Err((2, 0, 0)));
                }

                let queue = match runtime.ipc_endpoint_queue_mut(object_id) {
                    Ok(queue) => queue,
                    Err(_) => return RecvStep::Done(Err((6, 0, 0))),
                };
                let Some(message) = queue.front() else {
                    return RecvStep::Done(Err((6, 0, 0)));
                };
                if message.payload().copy_to_user(root, hhdm, user_payload).is_err() {
                    return RecvStep::Done(Err((2, 0, 0)));
                }
                if handle_bytes != 0 {
                    let mut wire = [0_u8; crate::ipc::USER_IPC_MAX_HANDLES * 8];
                    for (index, token) in copied_handles.iter().take(handles).enumerate() {
                        wire[index * 8..index * 8 + 8].copy_from_slice(&token.to_le_bytes());
                    }
                    if crate::user_copy::copy_to_user(root, hhdm, user_handles, &wire[..handle_bytes])
                        .is_err()
                    {
                        return RecvStep::Done(Err((2, 0, 0)));
                    }
                }
                if runtime
                    .processes
                    .activate_pending(receiver, &copied_handles[..handles])
                    .is_err()
                {
                    return RecvStep::Done(Err((13, 0, 0)));
                }
                let message = match runtime
                    .ipc_endpoint_queue_mut(object_id)
                    .ok()
                    .and_then(|queue| queue.dequeue())
                {
                    Some(message) => message,
                    None => return RecvStep::Done(Err((6, 0, 0))),
                };
                // Output, capability activation and dequeue are committed. Keep
                // any frames that the allocator refused to reclaim in a bounded
                // runtime-owned retry slot; the user-visible receive still
                // returns success and never contradicts its completed delivery.
                let mut payload = message.into_payload();
                let inject_reclaim_failure = PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                    .ipc_reclaim_fail_next
                    .swap(false, Ordering::AcqRel);
                let mut injected_failure_observed = false;
                let release_result = if inject_reclaim_failure {
                    payload.release_with(|frame| {
                        if !injected_failure_observed {
                            injected_failure_observed = true;
                            PREEMPTIBLE_DYNAMIC_TASK_STATES[task]
                                .ipc_reclaim_failure_observed
                                .store(true, Ordering::Release);
                            Err(())
                        } else {
                            crate::boot_frame_release(frame).map_err(|_| ())
                        }
                    })
                } else {
                    payload.release()
                };
                if release_result.is_err() && !runtime.defer_ipc_payload_reclaim(payload) {
                    // Single-core execution and the capacity preflight above make
                    // this unreachable absent a runtime invariant violation.
                    return RecvStep::Done(Err((13, 0, 0))); // EIO
                }
                RecvStep::Done(Ok((payload_len as u64, handles as u64)))
            })
        };
        match step {
            RecvStep::Done(result) => return result,
            RecvStep::Switch(target) => unsafe {
                qosys_voluntary_switch(
                    core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[task].kernel_rsp),
                    core::ptr::addr_of_mut!(PREEMPTIBLE_CONTEXTS[task].fpu_state).cast::<u8>(),
                    target.next_rsp_tagged,
                    target.next_fpu,
                    target.next_cr3,
                );
            },
        }
    }
}

pub(crate) fn request_cpl3_fault_exit(
    task: usize,
    vector: u8,
    error_code: u64,
    fault_address: u64,
    instruction_pointer: u64,
) -> bool {
    if task != 0
        || QOSYS_PREEMPTIVE_ACTIVE.load(Ordering::Acquire) == 0
        || QOSYS_PREEMPTIBLE_CPL3_TEST_ACTIVE.load(Ordering::Acquire) & (1 << task) == 0
    {
        return false;
    }
    let accepted = unsafe {
        PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
            runtime.current_task() == Some(task)
                && runtime
                    .request_current_process_exit_with_termination(
                        ProcessTermination::UserException {
                            vector,
                            error_code,
                            fault_address,
                            instruction_pointer,
                        },
                    )
                    .is_ok()
        })
    };
    if accepted {
        PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS[task].fetch_add(1, Ordering::AcqRel);
    }
    accepted
}

pub(crate) fn cpl3_exit_syscall_count(task: usize) -> u64 {
    PREEMPTIBLE_CPL3_EXIT_SYSCALLS
        .get(task)
        .map(|count| count.load(Ordering::Acquire))
        .unwrap_or(0)
}

pub(crate) fn cpl3_fault_exit_request_count(task: usize) -> u64 {
    PREEMPTIBLE_CPL3_FAULT_EXIT_REQUESTS
        .get(task)
        .map(|count| count.load(Ordering::Acquire))
        .unwrap_or(0)
}

pub(crate) fn cpl3_process_token(task: usize) -> u64 {
    let process_index = if (DYNAMIC_CPL3_TASK_SLOT..LIVE_SCHEDULED_TASK_COUNT).contains(&task) {
        PROCESS_COUNT + (task - DYNAMIC_CPL3_TASK_SLOT)
    } else {
        task / TASKS_PER_PROCESS
    };
    PREEMPTIBLE_PROCESS_TOKENS
        .get(process_index)
        .map(|token| token.load(Ordering::Acquire))
        .unwrap_or(0)
}

pub(crate) fn cpl3_reap_order_token(index: usize) -> u64 {
    PREEMPTIBLE_CPL3_REAP_ORDER
        .get(index)
        .map(|token| token.load(Ordering::Acquire))
        .unwrap_or(0)
}

pub(crate) fn cpl3_reap_termination(index: usize) -> Option<ProcessTermination> {
    let kind = PREEMPTIBLE_REAP_TERMINATION_KIND
        .get(index)?
        .load(Ordering::Acquire);
    match kind {
        1 => Some(ProcessTermination::KernelRequest),
        2 => Some(ProcessTermination::SyscallExit {
            status: PREEMPTIBLE_REAP_TERMINATION_STATUS[index].load(Ordering::Acquire) as u32,
        }),
        3 => Some(ProcessTermination::UserException {
            vector: PREEMPTIBLE_REAP_TERMINATION_VECTOR[index].load(Ordering::Acquire) as u8,
            error_code: PREEMPTIBLE_REAP_TERMINATION_ERROR[index].load(Ordering::Acquire),
            fault_address: PREEMPTIBLE_REAP_TERMINATION_ADDRESS[index].load(Ordering::Acquire),
            instruction_pointer: PREEMPTIBLE_REAP_TERMINATION_RIP[index].load(Ordering::Acquire),
        }),
        _ => None,
    }
}

pub(crate) fn cpl3_exit_reaped_mask() -> u64 {
    PREEMPTIBLE_CPL3_EXIT_REAPED_MASK.load(Ordering::Acquire)
}

pub(crate) fn cpl3_exit_is_pending(task: usize) -> bool {
    unsafe {
        PREEMPTIBLE_PROCESS_RUNTIME.with_mut(|runtime| {
            runtime.current_task() == Some(task)
                && matches!(runtime.current_exit_pending(), Ok(Some(_)))
        })
    }
}

pub(crate) fn set_cpl3_timer_flag_address(task: usize, address: u64) -> Result<(), &'static str> {
    if address == 0 || address & 7 != 0 {
        return Err("CPL3 timer flag address must be nonzero and naturally aligned");
    }
    let Some(slot) = PREEMPTIBLE_CPL3_TIMER_FLAG_HHDM_ADDRESS.get(task) else {
        return Err("CPL3 timer flag task index is out of range");
    };
    if slot
        .compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err("CPL3 timer flag address for task is already armed");
    }
    Ok(())
}

pub(crate) fn clear_cpl3_timer_flag_address(task: usize) {
    if let Some(slot) = PREEMPTIBLE_CPL3_TIMER_FLAG_HHDM_ADDRESS.get(task) {
        slot.store(0, Ordering::Release);
    }
}

pub(crate) fn record_cpl3_signal_at_fixture_return(task: usize, signal_count: u64) {
    if let Some(slot) = PREEMPTIBLE_CPL3_SIGNAL_AT_RETURN.get(task) {
        slot.store(signal_count, Ordering::Release);
    }
}

pub(crate) fn record_cpl3_resume_syscall(task: usize, count: u64) {
    if let Some(slot) = PREEMPTIBLE_CPL3_RESUME_SYSCALLS.get(task) {
        slot.store(count, Ordering::Release);
    }
}

pub(crate) fn cpl3_resume_syscall_count(task: usize) -> u64 {
    PREEMPTIBLE_CPL3_RESUME_SYSCALLS
        .get(task)
        .map_or(0, |count| count.load(Ordering::Acquire))
}

pub(crate) fn cpl3_loop_frame_count(task: usize) -> u64 {
    PREEMPTIBLE_CPL3_LOOP_FRAMES
        .get(task)
        .map_or(0, |count| count.load(Ordering::Acquire))
}

pub(crate) fn cpl3_signals_sent(task: usize) -> u64 {
    PREEMPTIBLE_CPL3_SIGNALS_SENT
        .get(task)
        .map_or(0, |count| count.load(Ordering::Acquire))
}

pub(crate) fn cpl3_signal_at_return(task: usize) -> u64 {
    PREEMPTIBLE_CPL3_SIGNAL_AT_RETURN
        .get(task)
        .map_or(u64::MAX, |count| count.load(Ordering::Acquire))
}

pub(crate) fn cpl3_task_diagnostics(task: usize) -> (u64, u64, u64) {
    (
        cpl3_loop_frame_count(task),
        cpl3_signals_sent(task),
        cpl3_signal_at_return(task),
    )
}

pub(crate) fn preemptible_scheduler_error_sites() -> (u64, u64) {
    (
        PREEMPTIBLE_SCHEDULER_ERROR_FIRST_SITE.load(Ordering::Acquire),
        PREEMPTIBLE_SCHEDULER_ERROR_LAST_SITE.load(Ordering::Acquire),
    )
}

pub(crate) fn idle_probe_wake_masks() -> (u64, u64) {
    (
        PREEMPTIBLE_IDLE_PROBE_LAST_EXPECTED_MASK.load(Ordering::Acquire),
        PREEMPTIBLE_IDLE_PROBE_LAST_WOKEN_MASK.load(Ordering::Acquire),
    )
}

pub(crate) fn idle_probe_task0_state_wait_diagnostic() -> u64 {
    PREEMPTIBLE_IDLE_PROBE_TASK0_STATE_WAIT_DIAG.load(Ordering::Acquire)
}

pub(crate) fn idle_probe_task_state_diagnostic(task: usize) -> (u64, u64) {
    let state = PREEMPTIBLE_IDLE_PROBE_TASK_STATE_DIAGS
        .get(task)
        .map_or(0, |diagnostic| diagnostic.load(Ordering::Acquire));
    let owner = PREEMPTIBLE_IDLE_PROBE_TASK_OWNER_DIAGS
        .get(task)
        .map_or(0, |diagnostic| diagnostic.load(Ordering::Acquire));
    (state, owner)
}

pub(crate) fn process_exit_request_diagnostic(process_slot: usize) -> u64 {
    PREEMPTIBLE_PROCESS_EXIT_REQUEST_DIAGS
        .get(process_slot)
        .map_or(0, |diagnostic| diagnostic.load(Ordering::Acquire))
}

pub(crate) fn process_exit_event_diagnostic(index: usize) -> u64 {
    PREEMPTIBLE_PROCESS_EXIT_EVENTS
        .get(index)
        .map_or(0, |event| event.load(Ordering::Acquire))
}

pub(crate) fn process_exit_event_sequence() -> u64 {
    PREEMPTIBLE_PROCESS_EXIT_EVENT_SEQUENCE.load(Ordering::Acquire)
}

pub(crate) fn idle_probe_last_cpl3_active_mask() -> u64 {
    PREEMPTIBLE_IDLE_PROBE_LAST_CPL3_ACTIVE_MASK.load(Ordering::Acquire)
}

unsafe fn emit_cpl3_fixture_failure_diagnostics(task: usize) {
    let (loop_frames, signals_sent, signal_at_return) = cpl3_task_diagnostics(task);
    let (first_error_site, last_error_site) = preemptible_scheduler_error_sites();
    crate::serial_write("QOSys: CPL3 fixture failure diagnostics; task=");
    crate::serial_write_u64(task as u64);
    crate::serial_write("; loop_frames=");
    crate::serial_write_u64(loop_frames);
    crate::serial_write("; signals_sent=");
    crate::serial_write_u64(signals_sent);
    crate::serial_write("; signal_at_return=");
    crate::serial_write_u64(signal_at_return);
    crate::serial_write("; scheduler_error_first_site=");
    crate::serial_write_u64(first_error_site);
    crate::serial_write("; scheduler_error_last_site=");
    crate::serial_write_u64(last_error_site);
    crate::serial_write(".\n");
}

pub(crate) fn cpl3_fixture_returned() -> bool {
    PREEMPTIBLE_CPL3_FIXTURE_RETURNED.load(Ordering::Acquire) != 0
}

pub(crate) fn cpl3_fixture_return_count() -> u64 {
    PREEMPTIBLE_CPL3_FIXTURE_RETURNED.load(Ordering::Acquire)
}

pub(crate) fn cpl3_preempted_task_mask() -> u64 {
    PREEMPTIBLE_CPL3_TASK_MASK.load(Ordering::Acquire)
}

pub(crate) fn preemptible_task0_progress() -> u64 {
    PREEMPTIBLE_PROGRESS[0].load(Ordering::Acquire)
}

#[no_mangle]
pub extern "C" fn qosys_preemptible_idle_bootstrap() -> ! {
    loop {
        unsafe { asm!("sti; hlt", options(nomem, nostack)) };
    }
}

/// Execute two fixed kernel tasks in deterministic cooperative round-robin order.
/// Caller must keep local interrupts disabled for the entire call.
pub unsafe fn self_test() -> Result<(), &'static str> {
    let saved_flags: u64;
    asm!("pushfq; pop {}", out(reg) saved_flags, options(preserves_flags));
    if saved_flags & (1 << 9) != 0 {
        return Err("cooperative scheduler self-test requires IF=0");
    }

    TASK_RSP = [0; TASK_COUNT];
    TASK_RUNS = [0; TASK_COUNT];
    TASK_FINISHED = [false; TASK_COUNT];
    ROUND_ROBIN_TRACE = 0;

    let trampoline = qosys_scheduler_task_trampoline as *const () as usize as u64;
    for task in 0..TASK_COUNT {
        let stack_start = core::ptr::addr_of!(TASK_STACKS[task]) as u64;
        let stack_top = stack_start + STACK_BYTES as u64;
        let initial_rsp = stack_top - (7 * core::mem::size_of::<u64>()) as u64;
        let frame = initial_rsp as *mut u64;
        // Context-switch pop order: r15, r14, r13, r12, rbp, rbx, ret.
        for slot in 0..6 {
            frame.add(slot).write(0);
        }
        frame.add(6).write(trampoline);
        TASK_RSP[task] = initial_rsp;
    }

    // Three quanta per task; each task yields between quanta and exits after
    // its final one. The fixed two-task loop is intentionally non-preemptive.
    for turn in 0..(TASK_COUNT * TASK_STEPS) {
        let task = turn % TASK_COUNT;
        if TASK_FINISHED[task] {
            return Err("cooperative scheduler resumed a finished task");
        }
        CURRENT_TASK = task;
        qosys_context_switch(core::ptr::addr_of_mut!(SCHEDULER_RSP), TASK_RSP[task]);
    }

    if TASK_RUNS != [TASK_STEPS as u64; TASK_COUNT]
        || TASK_FINISHED != [true; TASK_COUNT]
        || ROUND_ROBIN_TRACE != 121_212
    {
        return Err("cooperative scheduler trace or task completion mismatch");
    }
    let after_flags: u64;
    asm!("pushfq; pop {}", out(reg) after_flags, options(preserves_flags));
    if after_flags & (1 << 9) != 0 {
        return Err("cooperative scheduler changed IF state");
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn qosys_scheduler_task_bootstrap() -> ! {
    unsafe {
        let task = CURRENT_TASK;
        for step in 0..TASK_STEPS {
            TASK_RUNS[task] += 1;
            ROUND_ROBIN_TRACE = ROUND_ROBIN_TRACE * 10 + task as u64 + 1;
            if step + 1 != TASK_STEPS {
                qosys_context_switch(core::ptr::addr_of_mut!(TASK_RSP[task]), SCHEDULER_RSP);
            }
        }
        TASK_FINISHED[task] = true;
        qosys_context_switch(core::ptr::addr_of_mut!(TASK_RSP[task]), SCHEDULER_RSP);
        loop {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}
