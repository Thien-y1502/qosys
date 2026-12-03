//! Bounded single-core kernel object and capability-lifetime primitive.
//!
//! Handles are process-local slot/generation lookup keys. Rights are held in
//! handle entries and attenuated from the object's authority ceiling. Object
//! references count the creator plus live handles. The raw bounded domain is
//! used by boot self-checks; a lock-protected facade provides the capability
//! -> allocator order, but process/syscall/IPC integration and SMP testing are
//! still absent.

use crate::sync::IrqSpinLock;

pub const RIGHT_SEND: u32 = 1 << 0;
pub const RIGHT_RECEIVE: u32 = 1 << 1;
pub const RIGHT_WAIT: u32 = 1 << 2;
pub const RIGHT_CANCEL: u32 = 1 << 3;
pub const RIGHT_READ_RESULT: u32 = 1 << 4;
pub const RIGHT_TRANSFER: u32 = 1 << 5;
pub const RIGHT_CLOSE: u32 = 1 << 6;
pub type ProcessToken = u64;
const KNOWN_RIGHTS: u32 = RIGHT_SEND
    | RIGHT_RECEIVE
    | RIGHT_WAIT
    | RIGHT_CANCEL
    | RIGHT_READ_RESULT
    | RIGHT_TRANSFER
    | RIGHT_CLOSE;

const FREE: u8 = 0;
const ACTIVE: u8 = 1;
const RETIRED: u8 = 2;
const PENDING: u8 = 3;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapabilityError {
    Invalid,
    Stale,
    Pending,
    AccessDenied,
    NoSpace,
    ReferenceOverflow,
    ReclaimFailed,
}

/// A failed reclaim must leave the resource owned and unchanged, allowing the
/// caller to retry without losing the last reference.
pub trait FrameReclaimer {
    fn release_frame(&mut self, physical_address: u64) -> Result<(), ()>;
}

pub trait FrameOwnership {
    fn owns_allocated_frame(&self, physical_address: u64) -> bool;
}

impl<F> FrameReclaimer for F
where
    F: FnMut(u64) -> Result<(), ()>,
{
    fn release_frame(&mut self, physical_address: u64) -> Result<(), ()> {
        self(physical_address)
    }
}

#[derive(Clone, Copy)]
struct ObjectEntry {
    object_id: u64,
    allowed_rights: u32,
    references: u32,
    generation: u32,
    state: u8,
    creator_reference: bool,
    creator_process: Option<ProcessToken>,
    backing_frame: u64,
    has_backing_frame: bool,
}

impl ObjectEntry {
    const EMPTY: Self = Self {
        object_id: 0,
        allowed_rights: 0,
        references: 0,
        generation: 1,
        state: FREE,
        creator_reference: false,
        creator_process: None,
        backing_frame: 0,
        has_backing_frame: false,
    };
}

#[derive(Clone, Copy)]
struct HandleEntry {
    object_index: u32,
    object_generation: u32,
    rights: u32,
    generation: u32,
    state: u8,
}

impl HandleEntry {
    const EMPTY: Self = Self {
        object_index: 0,
        object_generation: 0,
        rights: 0,
        generation: 1,
        state: FREE,
    };
}

#[derive(Clone, Copy)]
struct TransferPlan {
    source_slot: usize,
    source_generation: u32,
    object_slot: usize,
    object_generation: u32,
    rights: u32,
    target_slot: usize,
    target_generation: u32,
}

impl TransferPlan {
    const EMPTY: Self = Self {
        source_slot: 0,
        source_generation: 0,
        object_slot: 0,
        object_generation: 0,
        rights: 0,
        target_slot: 0,
        target_generation: 0,
    };
}

pub struct CapabilityDomain<const P: usize, const H: usize, const O: usize> {
    processes: [[HandleEntry; H]; P],
    objects: [ObjectEntry; O],
}

/// Lock-protected facade for sharing a capability/object registry across
/// kernel execution contexts. Resource callbacks execute while this lock is
/// held, so callers must preserve the capability -> allocator lock order and
/// callbacks must not re-enter this domain.
pub struct SharedCapabilityDomain<const P: usize, const H: usize, const O: usize> {
    inner: IrqSpinLock<CapabilityDomain<P, H, O>>,
}

impl<const P: usize, const H: usize, const O: usize> SharedCapabilityDomain<P, H, O> {
    pub const fn new() -> Self {
        Self {
            inner: IrqSpinLock::new(CapabilityDomain::new()),
        }
    }

    pub fn create_object(
        &self,
        object_id: u64,
        allowed_rights: u32,
    ) -> Result<(), CapabilityError> {
        self.inner.lock().create_object(object_id, allowed_rights)
    }

    pub fn create_frame_object(
        &self,
        object_id: u64,
        allowed_rights: u32,
        physical_frame: u64,
        ownership: &impl FrameOwnership,
    ) -> Result<(), CapabilityError> {
        self.inner
            .lock()
            .create_frame_object(object_id, allowed_rights, physical_frame, ownership)
    }

    pub fn open_handle(
        &self,
        process: usize,
        object_id: u64,
        rights: u32,
    ) -> Result<u64, CapabilityError> {
        self.inner.lock().open_handle(process, object_id, rights)
    }

    pub fn resolve(
        &self,
        process: usize,
        token: u64,
        required: u32,
    ) -> Result<u64, CapabilityError> {
        self.inner.lock().resolve(process, token, required)
    }

    pub fn object_reference_count(&self, object_id: u64) -> Result<u32, CapabilityError> {
        self.inner.lock().object_reference_count(object_id)
    }

    pub fn release_creator_reference<R: FrameReclaimer>(
        &self,
        object_id: u64,
        reclaimer: &mut R,
    ) -> Result<(), CapabilityError> {
        self.inner
            .lock()
            .release_creator_reference(object_id, reclaimer)
    }

    pub fn close<R: FrameReclaimer>(
        &self,
        process: usize,
        token: u64,
        reclaimer: &mut R,
    ) -> Result<(), CapabilityError> {
        self.inner.lock().close(process, token, reclaimer)
    }

    pub fn drain_process_handles<R: FrameReclaimer>(
        &self,
        process: usize,
        reclaimer: &mut R,
    ) -> Result<usize, CapabilityError> {
        self.inner.lock().drain_process_handles(process, reclaimer)
    }

    pub fn transfer(
        &self,
        source_process: usize,
        token: u64,
        target_process: usize,
        rights_subset: u32,
    ) -> Result<u64, CapabilityError> {
        self.inner
            .lock()
            .transfer(source_process, token, target_process, rights_subset)
    }
}

impl<const P: usize, const H: usize, const O: usize> CapabilityDomain<P, H, O> {
    pub const fn new() -> Self {
        Self {
            processes: [[HandleEntry::EMPTY; H]; P],
            objects: [ObjectEntry::EMPTY; O],
        }
    }

    fn validate_rights(rights: u32) -> Result<(), CapabilityError> {
        if rights & !KNOWN_RIGHTS != 0 || rights & RIGHT_CLOSE == 0 {
            return Err(CapabilityError::Invalid);
        }
        Ok(())
    }

    /// Activate receiver-side handles that were committed into a message
    /// queue but remain inaccessible until the receiver dequeues that message.
    pub fn activate_pending(
        &mut self,
        process: usize,
        tokens: &[u64],
    ) -> Result<(), CapabilityError> {
        self.validate_pending(process, tokens)?;
        let mut slots = [0usize; H];
        for (index, token) in tokens.iter().copied().enumerate() {
            let (slot, _) = self.decode_handle(process, token)?;
            slots[index] = slot;
        }
        for slot in slots.iter().take(tokens.len()) {
            self.processes[process][*slot].state = ACTIVE;
        }
        Ok(())
    }

    /// Validate a complete pending-handle batch without changing authority.
    /// Receive paths use this before copying any user-visible output.
    pub fn validate_pending(&self, process: usize, tokens: &[u64]) -> Result<(), CapabilityError> {
        if tokens.len() > H {
            return Err(CapabilityError::Invalid);
        }
        let entries = self.process(process)?;
        for (index, token) in tokens.iter().copied().enumerate() {
            if tokens[..index].contains(&token) {
                return Err(CapabilityError::Invalid);
            }
            let (slot, generation) = self.decode_handle(process, token)?;
            let entry = entries[slot];
            if entry.generation != generation || entry.state != PENDING {
                return Err(CapabilityError::Stale);
            }
            let object = self
                .objects
                .get(entry.object_index as usize)
                .ok_or(CapabilityError::Stale)?;
            if object.state != ACTIVE || object.generation != entry.object_generation {
                return Err(CapabilityError::Stale);
            }
        }
        Ok(())
    }

    /// Reclaim one queued-but-not-yet-delivered receiver handle during process
    /// teardown. Normal close intentionally rejects PENDING handles.
    fn close_pending<R: FrameReclaimer>(
        &mut self,
        process: usize,
        token: u64,
        reclaimer: &mut R,
    ) -> Result<(), CapabilityError> {
        let (handle_index, generation) = self.decode_handle(process, token)?;
        let handle = self.process(process)?[handle_index];
        if handle.generation != generation || handle.state != PENDING {
            return Err(CapabilityError::Stale);
        }
        if handle.rights & RIGHT_CLOSE == 0 {
            return Err(CapabilityError::AccessDenied);
        }
        let object_index = handle.object_index as usize;
        let object = *self
            .objects
            .get(object_index)
            .ok_or(CapabilityError::Stale)?;
        if object.state != ACTIVE
            || object.generation != handle.object_generation
            || object.references == 0
        {
            return Err(CapabilityError::Stale);
        }
        if object.references == 1 && object.has_backing_frame {
            reclaimer
                .release_frame(object.backing_frame)
                .map_err(|_| CapabilityError::ReclaimFailed)?;
        }
        let entry = &mut self.process_mut(process)?[handle_index];
        entry.object_index = 0;
        entry.object_generation = 0;
        entry.rights = 0;
        if entry.generation == u32::MAX {
            entry.state = RETIRED;
        } else {
            entry.generation += 1;
            entry.state = FREE;
        }
        self.objects[object_index].references -= 1;
        self.retire_or_free_object(object_index);
        Ok(())
    }

    fn process(&self, process: usize) -> Result<&[HandleEntry; H], CapabilityError> {
        self.processes.get(process).ok_or(CapabilityError::Invalid)
    }

    fn process_mut(&mut self, process: usize) -> Result<&mut [HandleEntry; H], CapabilityError> {
        self.processes
            .get_mut(process)
            .ok_or(CapabilityError::Invalid)
    }

    fn find_free_handle(&self, process: usize) -> Result<usize, CapabilityError> {
        self.process(process)?
            .iter()
            .position(|entry| entry.state == FREE && entry.generation != 0)
            .ok_or(CapabilityError::NoSpace)
    }

    fn find_object(&self, object_id: u64) -> Result<usize, CapabilityError> {
        self.objects
            .iter()
            .position(|entry| entry.state == ACTIVE && entry.object_id == object_id)
            .ok_or(CapabilityError::Stale)
    }

    fn handle_token(slot: usize, generation: u32) -> u64 {
        ((generation as u64) << 32) | slot as u32 as u64
    }

    fn decode_handle(&self, process: usize, token: u64) -> Result<(usize, u32), CapabilityError> {
        self.process(process)?;
        let index = token as u32 as usize;
        let generation = (token >> 32) as u32;
        if generation == 0 || index >= H {
            return Err(CapabilityError::Stale);
        }
        Ok((index, generation))
    }

    fn object_for_handle(
        &self,
        process: usize,
        token: u64,
        required: u32,
    ) -> Result<(usize, usize), CapabilityError> {
        if required & !KNOWN_RIGHTS != 0 {
            return Err(CapabilityError::Invalid);
        }
        let (handle_index, generation) = self.decode_handle(process, token)?;
        let handle = &self.process(process)?[handle_index];
        if handle.generation != generation {
            return Err(CapabilityError::Stale);
        }
        if handle.state == PENDING {
            return Err(CapabilityError::Pending);
        }
        if handle.state != ACTIVE {
            return Err(CapabilityError::Stale);
        }
        if handle.rights & required != required {
            return Err(CapabilityError::AccessDenied);
        }
        let object_index = handle.object_index as usize;
        let object = self
            .objects
            .get(object_index)
            .ok_or(CapabilityError::Stale)?;
        if object.state != ACTIVE || object.generation != handle.object_generation {
            return Err(CapabilityError::Stale);
        }
        Ok((handle_index, object_index))
    }

    fn retire_or_free_object(&mut self, object_index: usize) {
        let object = &mut self.objects[object_index];
        if object.references != 0 {
            return;
        }
        object.object_id = 0;
        object.allowed_rights = 0;
        object.creator_reference = false;
        object.creator_process = None;
        object.backing_frame = 0;
        object.has_backing_frame = false;
        if object.generation == u32::MAX {
            object.state = RETIRED;
        } else {
            object.generation += 1;
            object.state = FREE;
        }
    }

    /// Creates an object with one creator-owned reference and an authority
    /// ceiling. Each live handle receives a subset of this ceiling.
    pub fn create_object(
        &mut self,
        object_id: u64,
        allowed_rights: u32,
    ) -> Result<(), CapabilityError> {
        self.create_object_inner(object_id, allowed_rights, None, None)
    }

    pub(crate) fn create_object_for_process(
        &mut self,
        creator: ProcessToken,
        object_id: u64,
        allowed_rights: u32,
    ) -> Result<(), CapabilityError> {
        if creator == 0 {
            return Err(CapabilityError::Invalid);
        }
        self.create_object_inner(object_id, allowed_rights, None, Some(creator))
    }

    /// Create one endpoint object and atomically grant a send-only handle to
    /// `sender` and a receive-only handle to `receiver`. Capacity, rights,
    /// duplicate identity and reference overflow are checked before mutation.
    pub fn create_ipc_endpoint_handles(
        &mut self,
        creator: usize,
        creator_token: ProcessToken,
        sender: usize,
        receiver: usize,
        object_id: u64,
    ) -> Result<(u64, u64), CapabilityError> {
        let allowed = RIGHT_SEND | RIGHT_RECEIVE | RIGHT_CLOSE;
        Self::validate_rights(allowed)?;
        if creator_token == 0 {
            return Err(CapabilityError::Invalid);
        }
        self.process(creator)?;
        self.process(sender)?;
        self.process(receiver)?;
        if object_id == 0
            || self
                .objects
                .iter()
                .any(|object| object.state == ACTIVE && object.object_id == object_id)
        {
            return Err(CapabilityError::Invalid);
        }
        let object_index = self
            .objects
            .iter()
            .position(|object| object.state == FREE && object.generation != 0)
            .ok_or(CapabilityError::NoSpace)?;
        let sender_slot = self.find_free_handle(sender)?;
        let receiver_slot = if sender == receiver {
            self.process(receiver)?
                .iter()
                .enumerate()
                .find(|(slot, entry)| {
                    *slot != sender_slot && entry.state == FREE && entry.generation != 0
                })
                .map(|(slot, _)| slot)
                .ok_or(CapabilityError::NoSpace)?
        } else {
            self.find_free_handle(receiver)?
        };
        let references = 3_u32; // creator reference plus one handle per endpoint side.

        let object = &mut self.objects[object_index];
        object.object_id = object_id;
        object.allowed_rights = allowed;
        object.references = references;
        object.creator_reference = true;
        object.creator_process = Some(creator_token);
        object.has_backing_frame = false;
        object.backing_frame = 0;
        object.state = ACTIVE;

        let sender_entry = &mut self.processes[sender][sender_slot];
        sender_entry.object_index = object_index as u32;
        sender_entry.object_generation = object.generation;
        sender_entry.rights = RIGHT_SEND | RIGHT_CLOSE;
        sender_entry.state = ACTIVE;
        let sender_token = Self::handle_token(sender_slot, sender_entry.generation);

        let receiver_entry = &mut self.processes[receiver][receiver_slot];
        receiver_entry.object_index = object_index as u32;
        receiver_entry.object_generation = object.generation;
        receiver_entry.rights = RIGHT_RECEIVE | RIGHT_CLOSE;
        receiver_entry.state = ACTIVE;
        let receiver_token = Self::handle_token(receiver_slot, receiver_entry.generation);
        Ok((sender_token, receiver_token))
    }

    /// Transfers one existing allocator reference into an object. On error,
    /// the caller retains ownership of the frame. On success, object lifetime
    /// controls when the supplied reclaimer is asked to release it. The ownership
    /// check is a snapshot: callers must serialize the check/adoption with all
    /// allocator mutations; this boot-only caller runs with interrupts disabled.
    pub fn create_frame_object(
        &mut self,
        object_id: u64,
        allowed_rights: u32,
        physical_frame: u64,
        ownership: &impl FrameOwnership,
    ) -> Result<(), CapabilityError> {
        if physical_frame == 0
            || physical_frame & 0xfff != 0
            || !ownership.owns_allocated_frame(physical_frame)
        {
            return Err(CapabilityError::Invalid);
        }
        self.create_object_inner(object_id, allowed_rights, Some(physical_frame), None)
    }

    pub(crate) fn create_frame_object_for_process(
        &mut self,
        creator: ProcessToken,
        object_id: u64,
        allowed_rights: u32,
        physical_frame: u64,
        ownership: &impl FrameOwnership,
    ) -> Result<(), CapabilityError> {
        if creator == 0
            || physical_frame == 0
            || physical_frame & 0xfff != 0
            || !ownership.owns_allocated_frame(physical_frame)
        {
            return Err(CapabilityError::Invalid);
        }
        self.create_object_inner(
            object_id,
            allowed_rights,
            Some(physical_frame),
            Some(creator),
        )
    }

    fn create_object_inner(
        &mut self,
        object_id: u64,
        allowed_rights: u32,
        backing_frame: Option<u64>,
        creator_process: Option<ProcessToken>,
    ) -> Result<(), CapabilityError> {
        Self::validate_rights(allowed_rights)?;
        if object_id == 0
            || self
                .objects
                .iter()
                .any(|o| o.state == ACTIVE && o.object_id == object_id)
        {
            return Err(CapabilityError::Invalid);
        }
        let index = self
            .objects
            .iter()
            .position(|object| object.state == FREE && object.generation != 0)
            .ok_or(CapabilityError::NoSpace)?;
        self.objects[index].object_id = object_id;
        self.objects[index].allowed_rights = allowed_rights;
        self.objects[index].references = 1;
        self.objects[index].creator_reference = true;
        self.objects[index].creator_process = creator_process;
        self.objects[index].has_backing_frame = backing_frame.is_some();
        self.objects[index].backing_frame = backing_frame.unwrap_or(0);
        self.objects[index].state = ACTIVE;
        Ok(())
    }

    /// Opens a process handle and adds one object reference after all capacity,
    /// rights-ceiling, and overflow checks have succeeded.
    pub fn open_handle(
        &mut self,
        process: usize,
        object_id: u64,
        rights: u32,
    ) -> Result<u64, CapabilityError> {
        Self::validate_rights(rights)?;
        let object_index = self.find_object(object_id)?;
        let handle_index = self.find_free_handle(process)?;
        let object = self.objects[object_index];
        if rights & !object.allowed_rights != 0 {
            return Err(CapabilityError::AccessDenied);
        }
        let new_references = object
            .references
            .checked_add(1)
            .ok_or(CapabilityError::ReferenceOverflow)?;
        let handle = &mut self.process_mut(process)?[handle_index];
        handle.object_index = object_index as u32;
        handle.object_generation = object.generation;
        handle.rights = rights;
        handle.state = ACTIVE;
        let token = Self::handle_token(handle_index, handle.generation);
        self.objects[object_index].references = new_references;
        Ok(token)
    }

    pub fn resolve(
        &self,
        process: usize,
        token: u64,
        required: u32,
    ) -> Result<u64, CapabilityError> {
        let (_, object_index) = self.object_for_handle(process, token, required)?;
        Ok(self.objects[object_index].object_id)
    }

    pub fn object_reference_count(&self, object_id: u64) -> Result<u32, CapabilityError> {
        let index = self.find_object(object_id)?;
        Ok(self.objects[index].references)
    }

    /// Releases the creator's reference; process handles may keep the object alive.
    pub fn release_creator_reference<R: FrameReclaimer>(
        &mut self,
        object_id: u64,
        reclaimer: &mut R,
    ) -> Result<(), CapabilityError> {
        let index = self.find_object(object_id)?;
        let object = self.objects[index];
        if !object.creator_reference || object.references == 0 {
            return Err(CapabilityError::Stale);
        }
        if object.references == 1 && object.has_backing_frame {
            reclaimer
                .release_frame(object.backing_frame)
                .map_err(|_| CapabilityError::ReclaimFailed)?;
        }
        self.objects[index].creator_reference = false;
        self.objects[index].creator_process = None;
        self.objects[index].references -= 1;
        self.retire_or_free_object(index);
        Ok(())
    }

    pub fn close<R: FrameReclaimer>(
        &mut self,
        process: usize,
        token: u64,
        reclaimer: &mut R,
    ) -> Result<(), CapabilityError> {
        let (handle_index, object_index) = self.object_for_handle(process, token, RIGHT_CLOSE)?;
        let object = self.objects[object_index];
        if object.references == 0 {
            return Err(CapabilityError::Stale);
        }
        if object.references == 1 && object.has_backing_frame {
            reclaimer
                .release_frame(object.backing_frame)
                .map_err(|_| CapabilityError::ReclaimFailed)?;
        }
        let handle = &mut self.process_mut(process)?[handle_index];
        handle.object_index = 0;
        handle.object_generation = 0;
        handle.rights = 0;
        if handle.generation == u32::MAX {
            handle.state = RETIRED;
        } else {
            handle.generation += 1;
            handle.state = FREE;
        }
        self.objects[object_index].references -= 1;
        self.retire_or_free_object(object_index);
        Ok(())
    }

    /// Closes every live handle in a quiesced process table.
    ///
    /// Each successful close is committed before the next slot is visited. If
    /// a resource reclaimer fails, the failed handle and all later handles are
    /// left intact and a later call may resume. The caller must first make the
    /// process non-runnable and serialize access to this domain; process state
    /// and creator-reference ownership are not modeled by this primitive.
    pub fn drain_process_handles<R: FrameReclaimer>(
        &mut self,
        process: usize,
        reclaimer: &mut R,
    ) -> Result<usize, CapabilityError> {
        self.process(process)?;
        let mut closed = 0;
        for index in 0..H {
            let entry = self.process(process)?[index];
            if entry.state != ACTIVE && entry.state != PENDING {
                continue;
            }
            let token = Self::handle_token(index, entry.generation);
            if entry.state == PENDING {
                self.close_pending(process, token, reclaimer)?;
            } else {
                self.close(process, token, reclaimer)?;
            }
            closed += 1;
        }
        Ok(closed)
    }

    pub(crate) fn release_creator_references_for<R: FrameReclaimer>(
        &mut self,
        process: ProcessToken,
        reclaimer: &mut R,
    ) -> Result<usize, CapabilityError> {
        let mut released = 0;
        for index in 0..O {
            let object = self.objects[index];
            if object.state != ACTIVE
                || !object.creator_reference
                || object.creator_process != Some(process)
            {
                continue;
            }
            self.release_creator_reference(object.object_id, reclaimer)?;
            released += 1;
        }
        Ok(released)
    }

    /// Moves one handle reference between process tables. Object reference
    /// count is conserved; destination capacity is checked before either table
    /// changes. This primitive assumes the current boot-time single-core path.
    pub fn transfer(
        &mut self,
        source_process: usize,
        token: u64,
        target_process: usize,
        rights_subset: u32,
    ) -> Result<u64, CapabilityError> {
        Self::validate_rights(rights_subset)?;
        let (source_index, object_index) =
            self.object_for_handle(source_process, token, RIGHT_TRANSFER)?;
        let source = self.process(source_process)?[source_index];
        if rights_subset & !source.rights != 0 {
            return Err(CapabilityError::AccessDenied);
        }
        let target_index = self.find_free_handle(target_process)?;
        let object_generation = self.objects[object_index].generation;
        let target = &mut self.process_mut(target_process)?[target_index];
        target.object_index = object_index as u32;
        target.object_generation = object_generation;
        target.rights = rights_subset;
        target.state = ACTIVE;
        let target_token = Self::handle_token(target_index, target.generation);

        let source = &mut self.process_mut(source_process)?[source_index];
        source.object_index = 0;
        source.object_generation = 0;
        source.rights = 0;
        if source.generation == u32::MAX {
            source.state = RETIRED;
        } else {
            source.generation += 1;
            source.state = FREE;
        }
        Ok(target_token)
    }

    /// Atomically moves a bounded set of attenuated handles between process
    /// tables. Every token, right, source/destination slot and output capacity
    /// is validated before either process table is changed. Duplicate source
    /// tokens and same-process moves are rejected.
    pub fn transfer_many(
        &mut self,
        source_process: usize,
        target_process: usize,
        transfers: &[(u64, u32)],
        target_tokens: &mut [u64],
    ) -> Result<(), CapabilityError> {
        self.transfer_many_to_state(
            source_process,
            target_process,
            transfers,
            target_tokens,
            ACTIVE,
        )
    }

    /// Move handles into an inaccessible receiver-side state. The queue owner
    /// activates these tokens only after a successful RECEIVE copy-out.
    pub fn transfer_many_pending(
        &mut self,
        source_process: usize,
        target_process: usize,
        transfers: &[(u64, u32)],
        target_tokens: &mut [u64],
    ) -> Result<(), CapabilityError> {
        self.transfer_many_to_state(
            source_process,
            target_process,
            transfers,
            target_tokens,
            PENDING,
        )
    }

    fn transfer_many_to_state(
        &mut self,
        source_process: usize,
        target_process: usize,
        transfers: &[(u64, u32)],
        target_tokens: &mut [u64],
        target_state: u8,
    ) -> Result<(), CapabilityError> {
        if source_process == target_process
            || transfers.len() > H
            || target_tokens.len() != transfers.len()
            || (target_state != ACTIVE && target_state != PENDING)
        {
            return Err(CapabilityError::Invalid);
        }
        self.process(source_process)?;
        self.process(target_process)?;

        let mut reserved_targets = [false; H];
        let mut plan = [TransferPlan::EMPTY; H];
        for (index, (token, rights_subset)) in transfers.iter().copied().enumerate() {
            Self::validate_rights(rights_subset)?;
            if transfers[..index].iter().any(|(prior, _)| *prior == token) {
                return Err(CapabilityError::Invalid);
            }
            let (source_slot, object_slot) =
                self.object_for_handle(source_process, token, RIGHT_TRANSFER)?;
            let source = self.process(source_process)?[source_slot];
            if rights_subset & !source.rights != 0 {
                return Err(CapabilityError::AccessDenied);
            }
            let object = self.objects[object_slot];
            let target_slot = self
                .process(target_process)?
                .iter()
                .enumerate()
                .find_map(|(slot, entry)| {
                    (entry.state == FREE && entry.generation != 0 && !reserved_targets[slot])
                        .then_some(slot)
                })
                .ok_or(CapabilityError::NoSpace)?;
            reserved_targets[target_slot] = true;
            let target_generation = self.process(target_process)?[target_slot].generation;
            plan[index] = TransferPlan {
                source_slot,
                source_generation: source.generation,
                object_slot,
                object_generation: object.generation,
                rights: rights_subset,
                target_slot,
                target_generation,
            };
        }

        // No operation below this point can fail: all slots and generations
        // were checked above while the caller holds the process-domain lock.
        for (index, entry) in plan.iter().take(transfers.len()).enumerate() {
            let target = &mut self.processes[target_process][entry.target_slot];
            target.object_index = entry.object_slot as u32;
            target.object_generation = entry.object_generation;
            target.rights = entry.rights;
            target.state = target_state;
            target_tokens[index] = Self::handle_token(entry.target_slot, entry.target_generation);

            let source = &mut self.processes[source_process][entry.source_slot];
            debug_assert_eq!(source.state, ACTIVE);
            debug_assert_eq!(source.generation, entry.source_generation);
            source.object_index = 0;
            source.object_generation = 0;
            source.rights = 0;
            if source.generation == u32::MAX {
                source.state = RETIRED;
            } else {
                source.generation += 1;
                source.state = FREE;
            }
        }
        Ok(())
    }
}

/// Boot-time checks for object lifetime, authority ceilings, process-local
/// rights, transfer, failed-transfer rollback, reference conservation, and
/// permanent retirement at handle/object generation wrap.
pub fn self_test() -> bool {
    let authority = RIGHT_TRANSFER | RIGHT_READ_RESULT | RIGHT_WAIT | RIGHT_CLOSE;
    let mut domain = CapabilityDomain::<2, 3, 1>::new();
    let mut no_frame_reclaim = |_frame| Ok(());
    if domain.create_object(42, authority).is_err()
        || domain.create_object(43, authority | (1 << 31)) != Err(CapabilityError::Invalid)
        || domain.create_object(44, RIGHT_READ_RESULT) != Err(CapabilityError::Invalid)
        || domain.object_reference_count(42) != Ok(1)
    {
        return false;
    }
    let source_token = match domain.open_handle(0, 42, authority) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if domain.object_reference_count(42) != Ok(2)
        || domain
            .release_creator_reference(42, &mut no_frame_reclaim)
            .is_err()
        || domain.object_reference_count(42) != Ok(1)
        || domain.open_handle(1, 42, RIGHT_RECEIVE | RIGHT_CLOSE)
            != Err(CapabilityError::AccessDenied)
        || domain.object_reference_count(42) != Ok(1)
    {
        return false;
    }

    let target_a = match domain.open_handle(1, 42, RIGHT_READ_RESULT | RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let target_b = match domain.open_handle(1, 42, RIGHT_WAIT | RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let target_c = match domain.open_handle(1, 42, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if domain.object_reference_count(42) != Ok(4)
        || domain.transfer(0, source_token, 1, RIGHT_READ_RESULT | RIGHT_CLOSE)
            != Err(CapabilityError::NoSpace)
        || domain.object_reference_count(42) != Ok(4)
        || domain.resolve(0, source_token, RIGHT_TRANSFER) != Ok(42)
        || domain.close(1, target_a, &mut no_frame_reclaim).is_err()
        || domain.object_reference_count(42) != Ok(3)
    {
        return false;
    }

    let moved = match domain.transfer(0, source_token, 1, RIGHT_READ_RESULT | RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if domain.object_reference_count(42) != Ok(3)
        || domain.resolve(0, source_token, RIGHT_CLOSE) != Err(CapabilityError::Stale)
        || domain.resolve(1, moved, RIGHT_READ_RESULT) != Ok(42)
        || domain.resolve(1, moved, RIGHT_WAIT) != Err(CapabilityError::AccessDenied)
        || domain.close(1, moved, &mut no_frame_reclaim).is_err()
        || domain.object_reference_count(42) != Ok(2)
        || domain.close(1, target_b, &mut no_frame_reclaim).is_err()
        || domain.close(1, target_c, &mut no_frame_reclaim).is_err()
        || domain.object_reference_count(42) != Err(CapabilityError::Stale)
    {
        return false;
    }

    let mut draining = CapabilityDomain::<1, 3, 1>::new();
    if draining.create_object(77, RIGHT_CLOSE).is_err() {
        return false;
    }
    let mut drain_tokens = [0; 3];
    for token in &mut drain_tokens {
        *token = match draining.open_handle(0, 77, RIGHT_CLOSE) {
            Ok(token) => token,
            Err(_) => return false,
        };
    }
    if draining
        .release_creator_reference(77, &mut no_frame_reclaim)
        .is_err()
        || draining.drain_process_handles(0, &mut no_frame_reclaim) != Ok(3)
        || draining.drain_process_handles(0, &mut no_frame_reclaim) != Ok(0)
        || draining.object_reference_count(77) != Err(CapabilityError::Stale)
        || drain_tokens
            .iter()
            .any(|token| draining.resolve(0, *token, RIGHT_CLOSE) != Err(CapabilityError::Stale))
    {
        return false;
    }

    let shared = SharedCapabilityDomain::<2, 2, 1>::new();
    let transferable = RIGHT_TRANSFER | RIGHT_READ_RESULT | RIGHT_CLOSE;
    if shared.create_object(88, transferable).is_err() {
        return false;
    }
    let shared_source = match shared.open_handle(0, 88, transferable) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let shared_target = match shared.transfer(0, shared_source, 1, RIGHT_READ_RESULT | RIGHT_CLOSE)
    {
        Ok(token) => token,
        Err(_) => return false,
    };
    if shared.resolve(0, shared_source, RIGHT_CLOSE) != Err(CapabilityError::Stale)
        || shared.resolve(1, shared_target, RIGHT_READ_RESULT) != Ok(88)
        || shared.object_reference_count(88) != Ok(2)
        || shared
            .close(1, shared_target, &mut no_frame_reclaim)
            .is_err()
        || shared
            .release_creator_reference(88, &mut no_frame_reclaim)
            .is_err()
        || shared.object_reference_count(88) != Err(CapabilityError::Stale)
    {
        return false;
    }

    let mut multi = CapabilityDomain::<2, 4, 2>::new();
    let transferable = RIGHT_TRANSFER | RIGHT_READ_RESULT | RIGHT_WAIT | RIGHT_CLOSE;
    if multi.create_object(91, transferable).is_err()
        || multi.create_object(92, transferable).is_err()
    {
        return false;
    }
    let source_read = match multi.open_handle(0, 91, transferable) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let source_wait = match multi.open_handle(0, 92, transferable) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let filler_a = match multi.open_handle(1, 91, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if multi.open_handle(1, 91, RIGHT_CLOSE).is_err()
        || multi.open_handle(1, 92, RIGHT_CLOSE).is_err()
    {
        return false;
    }
    let batch = [
        (source_read, RIGHT_READ_RESULT | RIGHT_CLOSE),
        (source_wait, RIGHT_WAIT | RIGHT_CLOSE),
    ];
    let mut batch_result = [u64::MAX; 2];
    if multi.transfer_many(0, 1, &batch, &mut batch_result) != Err(CapabilityError::NoSpace)
        || batch_result != [u64::MAX; 2]
        || multi.resolve(0, source_read, RIGHT_TRANSFER) != Ok(91)
        || multi.resolve(0, source_wait, RIGHT_TRANSFER) != Ok(92)
        || multi.close(1, filler_a, &mut no_frame_reclaim).is_err()
    {
        return false;
    }
    if multi.transfer_many(
        0,
        1,
        &[
            (source_read, RIGHT_READ_RESULT | RIGHT_CLOSE),
            (source_read, RIGHT_CLOSE),
        ],
        &mut batch_result,
    ) != Err(CapabilityError::Invalid)
        || multi.resolve(0, source_read, RIGHT_TRANSFER) != Ok(91)
    {
        return false;
    }
    if multi
        .transfer_many(0, 1, &batch, &mut batch_result)
        .is_err()
        || multi.resolve(0, source_read, RIGHT_CLOSE) != Err(CapabilityError::Stale)
        || multi.resolve(0, source_wait, RIGHT_CLOSE) != Err(CapabilityError::Stale)
        || multi.resolve(1, batch_result[0], RIGHT_READ_RESULT) != Ok(91)
        || multi.resolve(1, batch_result[0], RIGHT_WAIT) != Err(CapabilityError::AccessDenied)
        || multi.resolve(1, batch_result[1], RIGHT_WAIT) != Ok(92)
        || multi.resolve(1, batch_result[1], RIGHT_READ_RESULT)
            != Err(CapabilityError::AccessDenied)
    {
        return false;
    }

    let mut pending = CapabilityDomain::<2, 2, 1>::new();
    let pending_rights = RIGHT_TRANSFER | RIGHT_READ_RESULT | RIGHT_CLOSE;
    if pending.create_object(93, pending_rights).is_err() {
        return false;
    }
    let pending_source = match pending.open_handle(0, 93, pending_rights) {
        Ok(token) => token,
        Err(_) => return false,
    };
    let mut pending_target = [u64::MAX; 1];
    if pending.transfer_many_pending(
        0,
        1,
        &[(pending_source, RIGHT_READ_RESULT | RIGHT_CLOSE)],
        &mut pending_target,
    ) != Ok(())
        || pending.resolve(1, pending_target[0], RIGHT_READ_RESULT) != Err(CapabilityError::Pending)
        || pending.close(1, pending_target[0], &mut no_frame_reclaim)
            != Err(CapabilityError::Pending)
        || pending.drain_process_handles(1, &mut no_frame_reclaim) != Ok(1)
        || pending.resolve(1, pending_target[0], RIGHT_CLOSE) != Err(CapabilityError::Stale)
        || pending.resolve(0, pending_source, RIGHT_CLOSE) != Err(CapabilityError::Stale)
        || pending.object_reference_count(93) != Ok(1)
    {
        return false;
    }

    let mut wrapping = CapabilityDomain::<1, 1, 1>::new();
    wrapping.objects[0].generation = u32::MAX;
    wrapping.processes[0][0].generation = u32::MAX;
    if wrapping.create_object(9, RIGHT_CLOSE).is_err() {
        return false;
    }
    let last = match wrapping.open_handle(0, 9, RIGHT_CLOSE) {
        Ok(token) => token,
        Err(_) => return false,
    };
    if wrapping.close(0, last, &mut no_frame_reclaim).is_err()
        || wrapping.processes[0][0].state != RETIRED
    {
        return false;
    }
    if wrapping
        .release_creator_reference(9, &mut no_frame_reclaim)
        .is_err()
        || wrapping.objects[0].state != RETIRED
    {
        return false;
    }
    wrapping.objects[0].state == RETIRED
        && wrapping.create_object(10, RIGHT_CLOSE) == Err(CapabilityError::NoSpace)
}
