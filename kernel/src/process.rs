//! Bounded process-lifecycle registry coupled to its capability/object table.
//!
//! This is a single-kernel-instance lifecycle control plane, not a scheduler,
//! address space, executable context, or user-mode process implementation.

use crate::capability::{
    CapabilityDomain, CapabilityError, FrameOwnership, FrameReclaimer, ProcessToken,
};
use crate::scheduler::{QueueError, RunQueue, TaskReservation, WaitTable};
use crate::sync::IrqSpinLock;

const FREE: u8 = 0;
const ACTIVE: u8 = 1;
const EXITING: u8 = 2;
const ZOMBIE: u8 = 3;
const RETIRED: u8 = 4;
const EXIT_PENDING: u8 = 5;

fn map_task_queue_error(error: QueueError) -> ProcessError {
    match error {
        QueueError::TaskCapacityExhausted => ProcessError::TaskCapacityExhausted,
        QueueError::StaleTaskToken => ProcessError::StaleTaskToken,
        _ => ProcessError::SchedulerQueueInvalid,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProcessState {
    Active,
    ExitPending,
    Exiting,
    Zombie,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProcessTermination {
    KernelRequest,
    SyscallExit {
        status: u32,
    },
    UserException {
        vector: u8,
        error_code: u64,
        fault_address: u64,
        instruction_pointer: u64,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProcessError {
    Stale,
    NoSpace,
    ProcessNotActive,
    ProcessNotExiting,
    ProcessNotQuiescent,
    SchedulerQueueInvalid,
    InvalidAddressSpaceRoot,
    AddressSpaceAlreadyAttached,
    AddressSpaceNotAttached,
    AddressSpaceStillAttached,
    TaskCapacityExhausted,
    StaleTaskToken,
    Capability(CapabilityError),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReapSummary {
    pub creator_references_released: usize,
    pub handles_closed: usize,
    pub state: ProcessState,
    pub termination: ProcessTermination,
}

#[derive(Clone, Copy)]
struct ProcessEntry {
    generation: u32,
    state: u8,
    address_space_root: u64,
    termination: Option<ProcessTermination>,
}

impl ProcessEntry {
    const EMPTY: Self = Self {
        generation: 1,
        state: FREE,
        address_space_root: 0,
        termination: None,
    };
}

struct KernelState<const P: usize, const H: usize, const O: usize> {
    processes: [ProcessEntry; P],
    capabilities: CapabilityDomain<P, H, O>,
}

/// One lock protects process states and the corresponding capability/object
/// registry. Process task admission and exit checks also occur under this lock
/// with local interrupts disabled, so the single-core scheduler cannot make a
/// task runnable between the quiescence check and EXITING transition. Reclaim
/// callbacks may acquire the frame allocator lock, so the lock order is
/// process/capability -> frame allocator; callbacks may not re-enter this table.
pub struct ProcessKernel<const P: usize, const H: usize, const O: usize> {
    inner: IrqSpinLock<KernelState<P, H, O>>,
}

impl<const P: usize, const H: usize, const O: usize> ProcessKernel<P, H, O> {
    pub const fn new() -> Self {
        Self {
            inner: IrqSpinLock::new(KernelState {
                processes: [ProcessEntry::EMPTY; P],
                capabilities: CapabilityDomain::new(),
            }),
        }
    }

    fn token(index: usize, generation: u32) -> ProcessToken {
        ((generation as u64) << 32) | index as u32 as u64
    }

    fn locate(state: &KernelState<P, H, O>, token: ProcessToken) -> Result<usize, ProcessError> {
        let index = token as u32 as usize;
        let generation = (token >> 32) as u32;
        if generation == 0 || index >= P {
            return Err(ProcessError::Stale);
        }
        let entry = state.processes[index];
        if entry.generation != generation || entry.state == FREE || entry.state == RETIRED {
            return Err(ProcessError::Stale);
        }
        Ok(index)
    }

    fn require_active(
        state: &KernelState<P, H, O>,
        token: ProcessToken,
    ) -> Result<usize, ProcessError> {
        let index = Self::locate(state, token)?;
        if state.processes[index].state != ACTIVE {
            return Err(ProcessError::ProcessNotActive);
        }
        Ok(index)
    }

    pub fn create_process(&self) -> Result<ProcessToken, ProcessError> {
        let mut state = self.inner.lock();
        let index = state
            .processes
            .iter()
            .position(|entry| entry.state == FREE && entry.generation != 0)
            .ok_or(ProcessError::NoSpace)?;
        state.processes[index].state = ACTIVE;
        state.processes[index].address_space_root = 0;
        state.processes[index].termination = None;
        Ok(Self::token(index, state.processes[index].generation))
    }

    /// Attach one cloned four-level root to an active process token. The
    /// caller owns its creation and must detach/destroy it after quiescence.
    pub fn attach_address_space(
        &self,
        process: ProcessToken,
        root_physical: u64,
    ) -> Result<(), ProcessError> {
        if root_physical == 0 || root_physical & 0xfff != 0 {
            return Err(ProcessError::InvalidAddressSpaceRoot);
        }
        let mut state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        if state.processes[index].address_space_root != 0 {
            return Err(ProcessError::AddressSpaceAlreadyAttached);
        }
        state.processes[index].address_space_root = root_physical;
        Ok(())
    }

    pub fn address_space_root(&self, process: ProcessToken) -> Result<u64, ProcessError> {
        let state = self.inner.lock();
        let index = Self::locate(&state, process)?;
        let root = state.processes[index].address_space_root;
        if root == 0 {
            return Err(ProcessError::AddressSpaceNotAttached);
        }
        Ok(root)
    }

    /// Detach an exiting process root only after its scheduler-owned tasks are
    /// all finished. Page-table destruction happens after releasing the lock.
    pub fn detach_quiescent_address_space<const N: usize>(
        &self,
        process: ProcessToken,
        queue: &RunQueue<N>,
    ) -> Result<u64, ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::locate(&state, process)?;
        if state.processes[index].state != EXITING {
            return Err(ProcessError::ProcessNotExiting);
        }
        match queue.process_is_quiescent(process) {
            Ok(true) => {}
            Ok(false) => return Err(ProcessError::ProcessNotQuiescent),
            Err(_) => return Err(ProcessError::SchedulerQueueInvalid),
        }
        let root = state.processes[index].address_space_root;
        if root == 0 {
            return Err(ProcessError::AddressSpaceNotAttached);
        }
        state.processes[index].address_space_root = 0;
        Ok(root)
    }

    pub fn process_state(&self, token: ProcessToken) -> Result<ProcessState, ProcessError> {
        let state = self.inner.lock();
        let index = Self::locate(&state, token)?;
        match state.processes[index].state {
            ACTIVE => Ok(ProcessState::Active),
            EXIT_PENDING => Ok(ProcessState::ExitPending),
            EXITING => Ok(ProcessState::Exiting),
            ZOMBIE => Ok(ProcessState::Zombie),
            _ => Err(ProcessError::Stale),
        }
    }

    pub fn termination(
        &self,
        token: ProcessToken,
    ) -> Result<Option<ProcessTermination>, ProcessError> {
        let state = self.inner.lock();
        let index = Self::locate(&state, token)?;
        Ok(state.processes[index].termination)
    }

    /// Admit a process-owned scheduler task while holding the process lock.
    /// This is a single-core scheduler contract; SMP queue mutation remains
    /// unsupported and must not be inferred from the IRQ spin lock.
    pub fn spawn_scheduler_task<const T: usize>(
        &self,
        process: ProcessToken,
        task: usize,
        queue: &mut RunQueue<T>,
    ) -> Result<(), ProcessError> {
        let state = self.inner.lock();
        Self::require_active(&state, process)?;
        queue
            .enqueue_process_task(task, process)
            .map_err(|_| ProcessError::SchedulerQueueInvalid)
    }

    /// Reserve a bounded task slot while the owning process is still active.
    /// The caller must commit only after constructing the task context, or
    /// abort and release every partially allocated resource.
    pub fn reserve_scheduler_task<const T: usize>(
        &self,
        process: ProcessToken,
        queue: &mut RunQueue<T>,
    ) -> Result<TaskReservation, ProcessError> {
        let state = self.inner.lock();
        Self::require_active(&state, process)?;
        queue
            .reserve_process_task(process)
            .map_err(map_task_queue_error)
    }

    /// Publish a fully initialized task into the ready queue. The process lock
    /// serializes commit with process exit admission.
    pub fn commit_scheduler_task<const T: usize>(
        &self,
        process: ProcessToken,
        reservation: TaskReservation,
        queue: &mut RunQueue<T>,
    ) -> Result<usize, ProcessError> {
        let state = self.inner.lock();
        Self::require_active(&state, process)?;
        if reservation.process() != process {
            return Err(ProcessError::StaleTaskToken);
        }
        queue
            .commit_process_task(reservation)
            .map_err(map_task_queue_error)
    }

    /// Cancel a reservation and invalidate its generation token. The caller
    /// must first roll back resources allocated outside the queue.
    pub fn abort_scheduler_task<const T: usize>(
        &self,
        process: ProcessToken,
        reservation: TaskReservation,
        queue: &mut RunQueue<T>,
    ) -> Result<(), ProcessError> {
        let state = self.inner.lock();
        Self::require_active(&state, process)?;
        if reservation.process() != process {
            return Err(ProcessError::StaleTaskToken);
        }
        queue
            .abort_process_task(reservation)
            .map_err(map_task_queue_error)
    }

    pub fn create_object(
        &self,
        creator: ProcessToken,
        object_id: u64,
        allowed_rights: u32,
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        Self::require_active(&state, creator)?;
        state
            .capabilities
            .create_object_for_process(creator, object_id, allowed_rights)
            .map_err(ProcessError::Capability)
    }

    /// Atomically create an IPC endpoint object and grant one SEND handle and
    /// one RECEIVE handle to their separately identified process owners.
    pub fn create_ipc_endpoint_handles(
        &self,
        creator: ProcessToken,
        sender: ProcessToken,
        receiver: ProcessToken,
        object_id: u64,
    ) -> Result<(u64, u64), ProcessError> {
        let mut state = self.inner.lock();
        let creator_index = Self::require_active(&state, creator)?;
        let sender_index = Self::require_active(&state, sender)?;
        let receiver_index = Self::require_active(&state, receiver)?;
        state
            .capabilities
            .create_ipc_endpoint_handles(
                creator_index,
                creator,
                sender_index,
                receiver_index,
                object_id,
            )
            .map_err(ProcessError::Capability)
    }

    pub fn create_frame_object(
        &self,
        creator: ProcessToken,
        object_id: u64,
        allowed_rights: u32,
        physical_frame: u64,
        ownership: &impl FrameOwnership,
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        Self::require_active(&state, creator)?;
        state
            .capabilities
            .create_frame_object_for_process(
                creator,
                object_id,
                allowed_rights,
                physical_frame,
                ownership,
            )
            .map_err(ProcessError::Capability)
    }

    pub fn open_handle(
        &self,
        process: ProcessToken,
        object_id: u64,
        rights: u32,
    ) -> Result<u64, ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        state
            .capabilities
            .open_handle(index, object_id, rights)
            .map_err(ProcessError::Capability)
    }

    pub fn resolve(
        &self,
        process: ProcessToken,
        token: u64,
        required: u32,
    ) -> Result<u64, ProcessError> {
        let state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        state
            .capabilities
            .resolve(index, token, required)
            .map_err(ProcessError::Capability)
    }

    pub fn close_handle<R: FrameReclaimer>(
        &self,
        process: ProcessToken,
        token: u64,
        reclaimer: &mut R,
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        state
            .capabilities
            .close(index, token, reclaimer)
            .map_err(ProcessError::Capability)
    }

    pub fn transfer(
        &self,
        source: ProcessToken,
        token: u64,
        target: ProcessToken,
        rights_subset: u32,
    ) -> Result<u64, ProcessError> {
        let mut state = self.inner.lock();
        let source_index = Self::require_active(&state, source)?;
        let target_index = Self::require_active(&state, target)?;
        state
            .capabilities
            .transfer(source_index, token, target_index, rights_subset)
            .map_err(ProcessError::Capability)
    }

    /// Atomically move multiple attenuated handles as one capability-table
    /// transaction. The source and target processes must both be ACTIVE.
    pub fn transfer_many(
        &self,
        source: ProcessToken,
        target: ProcessToken,
        transfers: &[(u64, u32)],
        target_tokens: &mut [u64],
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let source_index = Self::require_active(&state, source)?;
        let target_index = Self::require_active(&state, target)?;
        state
            .capabilities
            .transfer_many(source_index, target_index, transfers, target_tokens)
            .map_err(ProcessError::Capability)
    }

    /// Atomically move handles into an inaccessible receiver state for IPC.
    /// The receiver must activate the returned tokens only after dequeue.
    pub fn transfer_many_pending(
        &self,
        source: ProcessToken,
        target: ProcessToken,
        transfers: &[(u64, u32)],
        target_tokens: &mut [u64],
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let source_index = Self::require_active(&state, source)?;
        let target_index = Self::require_active(&state, target)?;
        state
            .capabilities
            .transfer_many_pending(source_index, target_index, transfers, target_tokens)
            .map_err(ProcessError::Capability)
    }

    /// Activate IPC-transferred handles as one batch after the user output
    /// buffers have passed full-range preflight and the message is consumed.
    pub fn activate_pending(
        &self,
        process: ProcessToken,
        handles: &[u64],
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        state
            .capabilities
            .activate_pending(index, handles)
            .map_err(ProcessError::Capability)
    }

    /// Check that a queued IPC handle batch can be activated without changing
    /// the receiver's authority. Called before any receive copyout begins.
    pub fn validate_pending(
        &self,
        process: ProcessToken,
        handles: &[u64],
    ) -> Result<(), ProcessError> {
        let state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        state
            .capabilities
            .validate_pending(index, handles)
            .map_err(ProcessError::Capability)
    }

    /// Marks a process EXITING only when the authoritative run queue contains
    /// at least one task owned by this process and all such tasks are FINISHED.
    /// The process lock disables local interrupts across the queue check and
    /// state transition, preventing single-core scheduler dispatch/admission
    /// from racing this decision.
    pub fn begin_exit_if_quiescent<const T: usize>(
        &self,
        process: ProcessToken,
        queue: &RunQueue<T>,
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        match queue.process_is_quiescent(process) {
            Ok(true) => {}
            Ok(false) => return Err(ProcessError::ProcessNotQuiescent),
            Err(_) => return Err(ProcessError::SchedulerQueueInvalid),
        }
        state.processes[index].termination = Some(ProcessTermination::KernelRequest);
        crate::scheduler::record_preemptible_process_exit_event(
            queue.current(),
            Some(process),
            1,
            6,
        );
        state.processes[index].state = EXITING;
        Ok(())
    }

    /// Request exit from a running task without reclaiming its stack or other
    /// resources in that task's context. The scheduler must switch away, mark
    /// the task finished, and call `begin_exit_with_teardown` later.
    pub(crate) fn request_exit_from_current<const T: usize>(
        &self,
        process: ProcessToken,
        queue: &RunQueue<T>,
    ) -> Result<(), ProcessError> {
        self.request_exit_from_current_with_termination(
            process,
            queue,
            ProcessTermination::KernelRequest,
        )
    }

    pub(crate) fn request_exit_from_current_with_termination<const T: usize>(
        &self,
        process: ProcessToken,
        queue: &RunQueue<T>,
        termination: ProcessTermination,
    ) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::require_active(&state, process)?;
        match queue.current_process() {
            Some((_, owner)) if owner == process => {
                state.processes[index].termination = Some(termination);
                let (kind, _) = match termination {
                    ProcessTermination::KernelRequest => (1, 0),
                    ProcessTermination::SyscallExit { status } => (2, status as u64),
                    ProcessTermination::UserException { vector, .. } => (3, vector as u64),
                };
                crate::scheduler::record_preemptible_process_exit_event(
                    queue.current(),
                    Some(process),
                    kind,
                    5,
                );
                state.processes[index].state = EXIT_PENDING;
                Ok(())
            }
            Some(_) | None => Err(ProcessError::ProcessNotQuiescent),
        }
    }

    /// Stop all queued and blocked tasks before marking the process EXITING.
    /// A currently running owner task is rejected without partial teardown;
    /// for a self-exit request, the scheduler first finishes/switches away
    /// from that task and then calls here from the new context.
    pub(crate) fn begin_exit_with_teardown<const T: usize, const W: usize>(
        &self,
        process: ProcessToken,
        queue: &mut RunQueue<T>,
        waits: &mut WaitTable<T, W>,
    ) -> Result<usize, ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::locate(&state, process)?;
        if !matches!(state.processes[index].state, ACTIVE | EXIT_PENDING) {
            return Err(ProcessError::ProcessNotActive);
        }
        let finished = match waits.finish_process_tasks(queue, process) {
            Ok(finished) => finished,
            Err(QueueError::ProcessTaskRunning) => return Err(ProcessError::ProcessNotQuiescent),
            Err(_) => return Err(ProcessError::SchedulerQueueInvalid),
        };
        match queue.process_is_quiescent(process) {
            Ok(true) => {}
            Ok(false) => return Err(ProcessError::ProcessNotQuiescent),
            Err(_) => return Err(ProcessError::SchedulerQueueInvalid),
        }
        if state.processes[index].termination.is_none() {
            state.processes[index].termination = Some(ProcessTermination::KernelRequest);
            crate::scheduler::record_preemptible_process_exit_event(
                queue.current(),
                Some(process),
                1,
                7,
            );
        }
        state.processes[index].state = EXITING;
        Ok(finished)
    }

    /// Releases process-owned creator references, then drains its handles.
    /// Successful earlier releases remain committed if a later reclaimer call
    /// fails; the process remains EXITING and this method can be retried. A
    /// successful run moves the process to ZOMBIE. Reclaim is only complete
    /// when all relevant frame-release calls succeeded.
    pub fn reap_exit<R: FrameReclaimer>(
        &self,
        process: ProcessToken,
        reclaimer: &mut R,
    ) -> Result<ReapSummary, ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::locate(&state, process)?;
        if state.processes[index].state == ZOMBIE {
            return Ok(ReapSummary {
                creator_references_released: 0,
                handles_closed: 0,
                state: ProcessState::Zombie,
                termination: state.processes[index]
                    .termination
                    .unwrap_or(ProcessTermination::KernelRequest),
            });
        }
        if state.processes[index].state != EXITING {
            return Err(ProcessError::ProcessNotExiting);
        }
        let creators_released = state
            .capabilities
            .release_creator_references_for(process, reclaimer)
            .map_err(ProcessError::Capability)?;
        let handles_closed = state
            .capabilities
            .drain_process_handles(index, reclaimer)
            .map_err(ProcessError::Capability)?;
        let termination = state.processes[index]
            .termination
            .unwrap_or(ProcessTermination::KernelRequest);
        state.processes[index].termination = Some(termination);
        let (kind, _) = match termination {
            ProcessTermination::KernelRequest => (1, 0),
            ProcessTermination::SyscallExit { status } => (2, status as u64),
            ProcessTermination::UserException { vector, .. } => (3, vector as u64),
        };
        crate::scheduler::record_preemptible_process_exit_event(None, Some(process), kind, 8);
        state.processes[index].state = ZOMBIE;
        Ok(ReapSummary {
            creator_references_released: creators_released,
            handles_closed,
            state: ProcessState::Zombie,
            termination,
        })
    }

    pub fn release_zombie(&self, process: ProcessToken) -> Result<(), ProcessError> {
        let mut state = self.inner.lock();
        let index = Self::locate(&state, process)?;
        if state.processes[index].state != ZOMBIE {
            return Err(ProcessError::ProcessNotExiting);
        }
        if state.processes[index].address_space_root != 0 {
            return Err(ProcessError::AddressSpaceStillAttached);
        }
        if state.processes[index].generation == u32::MAX {
            state.processes[index].state = RETIRED;
        } else {
            state.processes[index].generation += 1;
            state.processes[index].state = FREE;
        }
        Ok(())
    }

    pub fn object_reference_count(&self, object_id: u64) -> Result<u32, ProcessError> {
        self.inner
            .lock()
            .capabilities
            .object_reference_count(object_id)
            .map_err(ProcessError::Capability)
    }
}

/// Exercise the process-token wrapper for multi-handle transfer, including
/// destination-capacity rollback and successful attenuated authority movement.
pub fn transfer_many_self_test() -> bool {
    use crate::capability::{RIGHT_CLOSE, RIGHT_READ_RESULT, RIGHT_TRANSFER, RIGHT_WAIT};

    let processes = ProcessKernel::<2, 4, 2>::new();
    let Ok(source_process) = processes.create_process() else {
        return false;
    };
    let Ok(target_process) = processes.create_process() else {
        return false;
    };
    let all = RIGHT_TRANSFER | RIGHT_READ_RESULT | RIGHT_WAIT | RIGHT_CLOSE;
    if processes.create_object(source_process, 201, all).is_err()
        || processes.create_object(source_process, 202, all).is_err()
    {
        return false;
    }
    let Ok(read_handle) = processes.open_handle(source_process, 201, all) else {
        return false;
    };
    let Ok(wait_handle) = processes.open_handle(source_process, 202, all) else {
        return false;
    };
    let Ok(filler_a) = processes.open_handle(target_process, 201, RIGHT_CLOSE) else {
        return false;
    };
    if processes
        .open_handle(target_process, 201, RIGHT_CLOSE)
        .is_err()
        || processes
            .open_handle(target_process, 202, RIGHT_CLOSE)
            .is_err()
    {
        return false;
    }
    let transfers = [
        (read_handle, RIGHT_READ_RESULT | RIGHT_CLOSE),
        (wait_handle, RIGHT_WAIT | RIGHT_CLOSE),
    ];
    let mut received = [u64::MAX; 2];
    if processes.transfer_many(source_process, target_process, &transfers, &mut received)
        != Err(ProcessError::Capability(CapabilityError::NoSpace))
        || received != [u64::MAX; 2]
        || processes.resolve(source_process, read_handle, RIGHT_TRANSFER) != Ok(201)
        || processes.resolve(source_process, wait_handle, RIGHT_TRANSFER) != Ok(202)
    {
        return false;
    }
    let mut no_frame_reclaim = |_frame| Ok(());
    if processes
        .close_handle(target_process, filler_a, &mut no_frame_reclaim)
        .is_err()
        || processes
            .transfer_many_pending(source_process, target_process, &transfers, &mut received)
            .is_err()
        || processes.resolve(source_process, read_handle, RIGHT_CLOSE)
            != Err(ProcessError::Capability(CapabilityError::Stale))
        || processes.resolve(source_process, wait_handle, RIGHT_CLOSE)
            != Err(ProcessError::Capability(CapabilityError::Stale))
        || processes.resolve(target_process, received[0], RIGHT_READ_RESULT)
            != Err(ProcessError::Capability(CapabilityError::Pending))
        || processes.activate_pending(target_process, &[received[0], received[0]])
            != Err(ProcessError::Capability(CapabilityError::Invalid))
        || processes.resolve(target_process, received[1], RIGHT_WAIT)
            != Err(ProcessError::Capability(CapabilityError::Pending))
        || processes.close_handle(target_process, received[0], &mut no_frame_reclaim)
            != Err(ProcessError::Capability(CapabilityError::Pending))
        || processes
            .activate_pending(target_process, &received)
            .is_err()
        || processes.resolve(target_process, received[0], RIGHT_READ_RESULT) != Ok(201)
        || processes.resolve(target_process, received[0], RIGHT_WAIT)
            != Err(ProcessError::Capability(CapabilityError::AccessDenied))
        || processes.resolve(target_process, received[1], RIGHT_WAIT) != Ok(202)
        || processes.resolve(target_process, received[1], RIGHT_READ_RESULT)
            != Err(ProcessError::Capability(CapabilityError::AccessDenied))
    {
        return false;
    }
    true
}
