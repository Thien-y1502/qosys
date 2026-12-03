//! Fixed-capacity, kernel-resident message queue primitive.
//!
//! This provides bounded kernel and process-runtime IPC queues, scheduler-owned
//! CPL3 SEND and poll-RECV syscall glue, and capability-bound endpoint admission.
//! Boot-supervised cross-process services, blocking/deadline/cancellation, and
//! SMP synchronization remain incomplete.

use crate::user_copy::{
    copy_from_user, copy_to_user, validate_user_read_range, validate_user_write_range,
    UserCopyError, MAX_USER_COPY_BYTES,
};
use crate::vm_layout::PAGE_SIZE;

pub const USER_IPC_MAX_PAYLOAD: usize = 1 << 20;
pub const USER_IPC_MAX_FRAMES: usize = USER_IPC_MAX_PAYLOAD / PAGE_SIZE as usize + 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PayloadStorageError {
    TooLarge,
    AddressOverflow,
    UserCopy(UserCopyError),
    NoFrames,
    HhdmOverflow,
    FrameRelease,
}

/// A lazily allocated, page-backed IPC payload. Keeping physical frame
/// addresses instead of a `[u8; 1 MiB]` in every queue slot bounds static
/// kernel memory while preserving the frozen message-size limit. Callers own
/// explicit release; no frame is silently dropped on an error path.
pub struct FramePayload {
    frames: [u64; USER_IPC_MAX_FRAMES],
    frame_lengths: [u16; USER_IPC_MAX_FRAMES],
    frame_count: usize,
    length: usize,
}

impl FramePayload {
    pub const fn empty() -> Self {
        Self {
            frames: [0; USER_IPC_MAX_FRAMES],
            frame_lengths: [0; USER_IPC_MAX_FRAMES],
            frame_count: 0,
            length: 0,
        }
    }

    pub(crate) fn single_frame_self_test_payload(frame: u64) -> Self {
        let mut payload = Self::empty();
        payload.frames[0] = frame;
        payload.frame_lengths[0] = 1;
        payload.frame_count = 1;
        payload.length = 1;
        payload
    }

    pub fn copy_from_kernel_slice(hhdm: u64, bytes: &[u8]) -> Result<Self, PayloadBuildFailure> {
        let mut payload = Self::empty();
        if bytes.len() > PAGE_SIZE as usize {
            return Err(PayloadBuildFailure {
                payload,
                error: PayloadStorageError::TooLarge,
            });
        }
        if bytes.is_empty() {
            return Ok(payload);
        }
        let frame = match unsafe { crate::allocate_boot_frame() } {
            Ok(frame) => frame,
            Err(_) => {
                return Err(payload.fail_with(PayloadStorageError::NoFrames));
            }
        };
        payload.frames[0] = frame;
        payload.frame_lengths[0] = bytes.len() as u16;
        payload.frame_count = 1;
        let destination = match hhdm.checked_add(frame) {
            Some(address) => address as *mut u8,
            None => {
                return Err(payload.fail_with(PayloadStorageError::HhdmOverflow));
            }
        };
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
        }
        payload.length = bytes.len();
        Ok(payload)
    }

    pub const fn len(&self) -> usize {
        self.length
    }

    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Validate the complete user range before allocating or copying. The
    /// returned error owns any frames acquired during a later partial failure,
    /// allowing the caller to retry reclamation without losing ownership.
    #[inline(never)]
    pub fn copy_from_user(
        root: u64,
        hhdm: u64,
        user_source: u64,
        length: usize,
    ) -> Result<Self, PayloadBuildFailure> {
        let mut payload = Self::empty();
        if length > USER_IPC_MAX_PAYLOAD || length > MAX_USER_COPY_BYTES {
            return Err(PayloadBuildFailure {
                payload,
                error: PayloadStorageError::TooLarge,
            });
        }
        if let Err(error) = validate_user_read_range(root, hhdm, user_source, length) {
            return Err(PayloadBuildFailure {
                payload,
                error: PayloadStorageError::UserCopy(error),
            });
        }

        let mut source = user_source;
        let mut remaining = length;
        let mut staging = [0u8; PAGE_SIZE as usize];
        while remaining != 0 {
            let page_offset = (source & (PAGE_SIZE - 1)) as usize;
            let count = core::cmp::min(PAGE_SIZE as usize - page_offset, remaining);
            let frame = match unsafe { crate::allocate_boot_frame() } {
                Ok(frame) => frame,
                Err(_) => {
                    return Err(payload.fail_with(PayloadStorageError::NoFrames));
                }
            };
            let frame_index = payload.frame_count;
            payload.frames[frame_index] = frame;
            payload.frame_lengths[frame_index] = 0;
            payload.frame_count += 1;
            let destination = match hhdm.checked_add(frame) {
                Some(address) => address as *mut u8,
                None => {
                    return Err(payload.fail_with(PayloadStorageError::HhdmOverflow));
                }
            };
            if let Err(error) = copy_from_user(root, hhdm, source, &mut staging[..count]) {
                return Err(payload.fail_with(PayloadStorageError::UserCopy(error)));
            }
            unsafe {
                core::ptr::copy_nonoverlapping(staging.as_ptr(), destination, count);
            }
            payload.frame_lengths[frame_index] = count as u16;
            payload.length += count;
            source = match source.checked_add(count as u64) {
                Some(next) => next,
                None => return Err(payload.fail_with(PayloadStorageError::AddressOverflow)),
            };
            remaining -= count;
        }
        Ok(payload)
    }

    /// Copy into a user output range after validating its full extent. The
    /// caller must keep the active address space and IF=0 for the operation.
    #[inline(never)]
    pub fn copy_to_user(
        &self,
        root: u64,
        hhdm: u64,
        user_destination: u64,
    ) -> Result<(), PayloadStorageError> {
        validate_user_write_range(root, hhdm, user_destination, self.length)
            .map_err(PayloadStorageError::UserCopy)?;
        let mut destination = user_destination;
        let mut staging = [0u8; PAGE_SIZE as usize];
        for index in 0..self.frame_count {
            let count = self.frame_lengths[index] as usize;
            let source = hhdm
                .checked_add(self.frames[index])
                .ok_or(PayloadStorageError::HhdmOverflow)? as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(source, staging.as_mut_ptr(), count);
            }
            copy_to_user(root, hhdm, destination, &staging[..count])
                .map_err(PayloadStorageError::UserCopy)?;
            destination = destination
                .checked_add(count as u64)
                .ok_or(PayloadStorageError::AddressOverflow)?;
        }
        Ok(())
    }

    /// Copy the complete owned payload into a kernel buffer for a trusted
    /// receiver path. The destination must be at least `len()` bytes.
    pub fn copy_to_slice(
        &self,
        hhdm: u64,
        destination: &mut [u8],
    ) -> Result<(), PayloadStorageError> {
        if destination.len() < self.length {
            return Err(PayloadStorageError::TooLarge);
        }
        let mut copied = 0usize;
        for index in 0..self.frame_count {
            let count = self.frame_lengths[index] as usize;
            let source = hhdm
                .checked_add(self.frames[index])
                .ok_or(PayloadStorageError::HhdmOverflow)? as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(source, destination[copied..].as_mut_ptr(), count);
            }
            copied += count;
        }
        if copied != self.length {
            return Err(PayloadStorageError::AddressOverflow);
        }
        Ok(())
    }

    /// Release all backing frames. On partial reclaim failure this object is
    /// compacted to retain exactly the frames still owned by the caller.
    pub fn release(&mut self) -> Result<(), PayloadStorageError> {
        self.release_with(|frame| unsafe { crate::boot_frame_release(frame).map_err(|_| ()) })
    }

    /// Reclaim through an injected release boundary so kernel self-tests can
    /// verify partial-failure ownership without touching the frame allocator.
    #[inline(never)]
    pub(crate) fn release_with<F>(
        &mut self,
        mut release_frame: F,
    ) -> Result<(), PayloadStorageError>
    where
        F: FnMut(u64) -> Result<(), ()>,
    {
        let mut retained_frames = [0u64; USER_IPC_MAX_FRAMES];
        let mut retained_lengths = [0u16; USER_IPC_MAX_FRAMES];
        let mut retained = 0;
        let mut failed = false;
        for index in 0..self.frame_count {
            if release_frame(self.frames[index]).is_ok() {
                continue;
            }
            failed = true;
            retained_frames[retained] = self.frames[index];
            retained_lengths[retained] = self.frame_lengths[index];
            retained += 1;
        }
        self.frames = retained_frames;
        self.frame_lengths = retained_lengths;
        self.frame_count = retained;
        if failed {
            Err(PayloadStorageError::FrameRelease)
        } else {
            self.length = 0;
            Ok(())
        }
    }

    fn fail_with(mut self, error: PayloadStorageError) -> PayloadBuildFailure {
        match self.release() {
            Ok(()) => PayloadBuildFailure {
                payload: Self::empty(),
                error,
            },
            Err(_) => PayloadBuildFailure {
                payload: self,
                error: PayloadStorageError::FrameRelease,
            },
        }
    }
}

pub struct PayloadBuildFailure {
    pub payload: FramePayload,
    pub error: PayloadStorageError,
}

pub const USER_IPC_QUEUE_DEPTH: usize = 4;
pub const USER_IPC_MAX_HANDLES: usize = 16;
pub const USER_IPC_MAX_QUEUED_BYTES: usize = 4 << 20;
const _: () = assert!(USER_IPC_MAX_QUEUED_BYTES == USER_IPC_QUEUE_DEPTH * USER_IPC_MAX_PAYLOAD);

/// Copied user-service message metadata with frame-backed payload ownership.
/// Transferred target tokens remain associated with the queue entry until the
/// receiver successfully consumes it.
pub struct ServiceMessage {
    sender_process: u64,
    payload: FramePayload,
    handles: [u64; USER_IPC_MAX_HANDLES],
    handle_count: usize,
}

impl ServiceMessage {
    pub fn new(
        sender_process: u64,
        payload: FramePayload,
        handles: &[u64],
    ) -> Result<Self, (FramePayload, IpcError)> {
        if sender_process == 0 {
            return Err((payload, IpcError::InvalidSender));
        }
        if handles.len() > USER_IPC_MAX_HANDLES || handles.contains(&0) {
            return Err((payload, IpcError::InvalidHandleSet));
        }
        let mut copied_handles = [0; USER_IPC_MAX_HANDLES];
        copied_handles[..handles.len()].copy_from_slice(handles);
        Ok(Self {
            sender_process,
            payload,
            handles: copied_handles,
            handle_count: handles.len(),
        })
    }

    pub(crate) fn from_validated_transfers(
        sender_process: u64,
        payload: FramePayload,
        handles: &[u64],
    ) -> Self {
        debug_assert_ne!(sender_process, 0);
        debug_assert!(handles.len() <= USER_IPC_MAX_HANDLES);
        debug_assert!(handles.iter().all(|handle| *handle != 0));
        let mut copied_handles = [0; USER_IPC_MAX_HANDLES];
        copied_handles[..handles.len()].copy_from_slice(handles);
        Self {
            sender_process,
            payload,
            handles: copied_handles,
            handle_count: handles.len(),
        }
    }

    pub const fn sender_process(&self) -> u64 {
        self.sender_process
    }

    pub const fn payload_len(&self) -> usize {
        self.payload.len()
    }

    pub fn handles(&self) -> &[u64] {
        &self.handles[..self.handle_count]
    }

    pub fn payload(&self) -> &FramePayload {
        &self.payload
    }

    pub fn payload_mut(&mut self) -> &mut FramePayload {
        &mut self.payload
    }

    pub(crate) fn into_payload(self) -> FramePayload {
        self.payload
    }
}

/// Bounded service endpoint mailbox. The queue owns each message and its
/// backing frames until dequeue; all methods are intended to run under the
/// endpoint's IRQ-disabled serialization boundary.
pub struct ServiceEndpointQueue<const N: usize> {
    entries: [Option<ServiceMessage>; N],
    head: usize,
    len: usize,
    queued_bytes: usize,
    closed: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EndpointRegistryError {
    Invalid,
    Duplicate,
    NoSpace,
    Busy,
    Stale,
}

struct ServiceEndpoint {
    object_id: u64,
    receiver_process: u64,
    generation: u32,
    active: bool,
    queue: ServiceEndpointQueue<USER_IPC_QUEUE_DEPTH>,
}

impl ServiceEndpoint {
    const fn empty() -> Self {
        Self {
            object_id: 0,
            receiver_process: 0,
            generation: 1,
            active: false,
            queue: ServiceEndpointQueue::new(),
        }
    }
}

/// Fixed-capacity endpoint-object map owned by the scheduler's process
/// runtime. It carries the receiving process token independently of user
/// handles; syscall dispatch must still resolve SEND/RECEIVE rights through
/// the process capability table before obtaining an entry.
pub struct UserEndpointRegistry<const N: usize> {
    entries: [ServiceEndpoint; N],
}

impl<const N: usize> UserEndpointRegistry<N> {
    pub const fn new() -> Self {
        Self {
            entries: [const { ServiceEndpoint::empty() }; N],
        }
    }

    pub fn register(
        &mut self,
        object_id: u64,
        receiver_process: u64,
    ) -> Result<u32, EndpointRegistryError> {
        if object_id == 0 || receiver_process == 0 {
            return Err(EndpointRegistryError::Invalid);
        }
        if self
            .entries
            .iter()
            .any(|entry| entry.active && entry.object_id == object_id)
        {
            return Err(EndpointRegistryError::Duplicate);
        }
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| !entry.active && entry.generation != 0)
            .ok_or(EndpointRegistryError::NoSpace)?;
        entry.object_id = object_id;
        entry.receiver_process = receiver_process;
        entry.queue = ServiceEndpointQueue::new();
        entry.active = true;
        Ok(entry.generation)
    }

    pub fn get(
        &self,
        object_id: u64,
    ) -> Result<&ServiceEndpointQueue<USER_IPC_QUEUE_DEPTH>, EndpointRegistryError> {
        self.entries
            .iter()
            .find(|entry| entry.active && entry.object_id == object_id)
            .map(|entry| &entry.queue)
            .ok_or(EndpointRegistryError::Stale)
    }

    pub fn get_mut(
        &mut self,
        object_id: u64,
    ) -> Result<&mut ServiceEndpointQueue<USER_IPC_QUEUE_DEPTH>, EndpointRegistryError> {
        self.entries
            .iter_mut()
            .find(|entry| entry.active && entry.object_id == object_id)
            .map(|entry| &mut entry.queue)
            .ok_or(EndpointRegistryError::Stale)
    }

    pub fn receiver(&self, object_id: u64) -> Result<u64, EndpointRegistryError> {
        self.entries
            .iter()
            .find(|entry| entry.active && entry.object_id == object_id)
            .map(|entry| entry.receiver_process)
            .ok_or(EndpointRegistryError::Stale)
    }

    pub fn unregister(&mut self, object_id: u64) -> Result<(), EndpointRegistryError> {
        let entry = self
            .entries
            .iter_mut()
            .find(|entry| entry.active && entry.object_id == object_id)
            .ok_or(EndpointRegistryError::Stale)?;
        if entry.queue.len() != 0 {
            return Err(EndpointRegistryError::Busy);
        }
        entry.active = false;
        entry.object_id = 0;
        entry.receiver_process = 0;
        if entry.generation == u32::MAX {
            entry.generation = 0;
        } else {
            entry.generation += 1;
        }
        Ok(())
    }
}

impl<const N: usize> ServiceEndpointQueue<N> {
    pub const fn new() -> Self {
        assert!(N > 0 && N <= USER_IPC_QUEUE_DEPTH);
        Self {
            entries: [const { None }; N],
            head: 0,
            len: 0,
            queued_bytes: 0,
            closed: false,
        }
    }

    /// Check queue admission before a caller changes capability ownership.
    /// The single-core runtime keeps this queue serialized with IF=0 through
    /// the subsequent ownership transfer and enqueue commit.
    pub fn can_enqueue_len(&self, payload_len: usize) -> Result<(), IpcError> {
        if self.closed {
            return Err(IpcError::Closed);
        }
        if payload_len > USER_IPC_MAX_PAYLOAD {
            return Err(IpcError::MessageTooLarge);
        }
        if self.len == N {
            return Err(IpcError::Full);
        }
        let Some(new_total) = self.queued_bytes.checked_add(payload_len) else {
            return Err(IpcError::QueuedBytesExceeded);
        };
        if new_total > USER_IPC_MAX_QUEUED_BYTES {
            return Err(IpcError::QueuedBytesExceeded);
        }
        let tail = (self.head + self.len) % N;
        if self.entries[tail].is_some() {
            return Err(IpcError::Full);
        }
        Ok(())
    }

    /// Reserve the queue slot before capability mutation. Holding this permit
    /// keeps the endpoint queue mutably borrowed until either commit or drop,
    /// so a successful capability transfer cannot be followed by queue-full.
    pub fn reserve_enqueue(
        &mut self,
        payload_len: usize,
    ) -> Result<QueueAdmission<'_, N>, IpcError> {
        self.can_enqueue_len(payload_len)?;
        Ok(QueueAdmission {
            queue: self,
            payload_len,
        })
    }

    pub fn enqueue(&mut self, message: ServiceMessage) -> Result<(), (ServiceMessage, IpcError)> {
        if let Err(error) = self.can_enqueue_len(message.payload_len()) {
            return Err((message, error));
        }
        let new_total = self.queued_bytes + message.payload_len();
        let tail = (self.head + self.len) % N;
        debug_assert!(self.entries[tail].is_none());
        self.entries[tail] = Some(message);
        self.len += 1;
        self.queued_bytes = new_total;
        Ok(())
    }

    pub fn front(&self) -> Option<&ServiceMessage> {
        self.entries[self.head].as_ref()
    }

    pub fn dequeue(&mut self) -> Option<ServiceMessage> {
        if self.len == 0 {
            return None;
        }
        let message = self.entries[self.head].take()?;
        self.queued_bytes -= message.payload_len();
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(message)
    }

    pub fn close(&mut self) -> bool {
        let changed = !self.closed;
        self.closed = true;
        changed
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn queued_bytes(&self) -> usize {
        self.queued_bytes
    }

    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn validate(&self) -> bool {
        if self.len > N || self.head >= N || self.queued_bytes > USER_IPC_MAX_QUEUED_BYTES {
            return false;
        }
        let mut observed_len = 0usize;
        let mut observed_bytes = 0usize;
        for (slot, entry) in self.entries.iter().enumerate() {
            let distance = (slot + N - self.head) % N;
            let expected = distance < self.len;
            if entry.is_some() != expected {
                return false;
            }
            if let Some(message) = entry {
                if message.sender_process == 0
                    || message.handle_count > USER_IPC_MAX_HANDLES
                    || message.payload_len() > USER_IPC_MAX_PAYLOAD
                {
                    return false;
                }
                observed_len += 1;
                let Some(total) = observed_bytes.checked_add(message.payload_len()) else {
                    return false;
                };
                observed_bytes = total;
            }
        }
        observed_len == self.len && observed_bytes == self.queued_bytes
    }
}

pub struct QueueAdmission<'a, const N: usize> {
    queue: &'a mut ServiceEndpointQueue<N>,
    payload_len: usize,
}

impl<const N: usize> QueueAdmission<'_, N> {
    /// Commit a message into the already validated slot. The caller reserves
    /// with the same payload owned by the message; a mismatch is an internal
    /// invariant violation and cannot arise from user-controlled metadata.
    pub fn commit(self, message: ServiceMessage) {
        assert_eq!(message.payload_len(), self.payload_len);
        let queue = self.queue;
        let new_total = queue.queued_bytes + self.payload_len;
        let tail = (queue.head + queue.len) % N;
        assert!(queue.entries[tail].is_none());
        queue.entries[tail] = Some(message);
        queue.len += 1;
        queue.queued_bytes = new_total;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServiceSendError {
    Invalid,
    Endpoint(crate::process::ProcessError),
    Queue(IpcError),
    Capability(crate::process::ProcessError),
}

pub struct ServiceSendFailure {
    pub payload: FramePayload,
    pub error: ServiceSendError,
}

pub const IPC_MAX_PAYLOAD: usize = 512;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IpcError {
    InvalidSender,
    MessageTooLarge,
    InvalidHandleSet,
    QueuedBytesExceeded,
    Full,
    Closed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Message {
    sender: u64,
    tag: u32,
    length: u16,
    payload: [u8; IPC_MAX_PAYLOAD],
}

impl Message {
    fn new(sender: u64, tag: u32, payload: &[u8]) -> Result<Self, IpcError> {
        if sender == 0 {
            return Err(IpcError::InvalidSender);
        }
        if payload.len() > IPC_MAX_PAYLOAD {
            return Err(IpcError::MessageTooLarge);
        }
        let mut copied = [0; IPC_MAX_PAYLOAD];
        copied[..payload.len()].copy_from_slice(payload);
        Ok(Self {
            sender,
            tag,
            length: payload.len() as u16,
            payload: copied,
        })
    }

    pub fn payload(&self) -> &[u8] {
        &self.payload[..self.length as usize]
    }

    pub const fn sender(&self) -> u64 {
        self.sender
    }

    pub const fn tag(&self) -> u32 {
        self.tag
    }

    pub const fn length(&self) -> usize {
        self.length as usize
    }
}

/// A bounded FIFO. Closing rejects future sends while allowing queued messages
/// to drain; a closed and empty queue returns `None` from receive.
pub struct IpcQueue<const N: usize> {
    entries: [Option<Message>; N],
    head: usize,
    len: usize,
    closed: bool,
}

impl<const N: usize> IpcQueue<N> {
    pub const fn new() -> Self {
        assert!(N > 0);
        Self {
            entries: [None; N],
            head: 0,
            len: 0,
            closed: false,
        }
    }

    pub fn send(&mut self, sender: u64, tag: u32, payload: &[u8]) -> Result<(), IpcError> {
        if self.closed {
            return Err(IpcError::Closed);
        }
        let message = Message::new(sender, tag, payload)?;
        if self.len == N {
            return Err(IpcError::Full);
        }
        let tail = (self.head + self.len) % N;
        if self.entries[tail].is_some() {
            return Err(IpcError::Full);
        }
        self.entries[tail] = Some(message);
        self.len += 1;
        Ok(())
    }

    pub fn receive(&mut self) -> Option<Message> {
        if self.len == 0 {
            return None;
        }
        let message = self.entries[self.head].take()?;
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(message)
    }

    pub fn close(&mut self) -> bool {
        let changed = !self.closed;
        self.closed = true;
        changed
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn validate(&self) -> bool {
        if self.len > N || self.head >= N {
            return false;
        }
        self.entries.iter().enumerate().all(|(slot, entry)| {
            let distance = (slot + N - self.head) % N;
            entry.is_some() == (distance < self.len)
                && entry.map_or(true, |message| message.sender != 0)
        })
    }
}

pub fn self_test() -> Result<(), &'static str> {
    let mut reclaim_fixture = FramePayload::empty();
    reclaim_fixture.frames[0] = 0x1000;
    reclaim_fixture.frame_lengths[0] = 3;
    reclaim_fixture.frames[1] = 0x2000;
    reclaim_fixture.frame_lengths[1] = 5;
    reclaim_fixture.frame_count = 2;
    reclaim_fixture.length = 8;
    let mut released = [0u64; 2];
    let mut released_count = 0usize;
    if reclaim_fixture.release_with(|frame| {
        if frame == 0x1000 {
            released[released_count] = frame;
            released_count += 1;
            Ok(())
        } else {
            Err(())
        }
    }) != Err(PayloadStorageError::FrameRelease)
        || released_count != 1
        || released[0] != 0x1000
        || reclaim_fixture.frame_count != 1
        || reclaim_fixture.frames[0] != 0x2000
        || reclaim_fixture.frame_lengths[0] != 5
        || reclaim_fixture.length != 8
        || reclaim_fixture.release_with(|frame| {
            if frame == 0x2000 {
                released[released_count] = frame;
                released_count += 1;
                Ok(())
            } else {
                Err(())
            }
        }) != Ok(())
        || released_count != 2
        || released[1] != 0x2000
        || reclaim_fixture.frame_count != 0
        || reclaim_fixture.length != 0
    {
        return Err(
            "IPC payload partial reclaim failure did not preserve exactly retryable ownership",
        );
    }

    let mut queue = IpcQueue::<2>::new();
    let alpha = [0x10, 0x20, 0x30];
    let beta = [0xaa, 0xbb];
    if !queue.validate()
        || queue.receive().is_some()
        || queue.send(0, 1, &alpha) != Err(IpcError::InvalidSender)
        || queue.send(1, 2, &[0; IPC_MAX_PAYLOAD + 1]) != Err(IpcError::MessageTooLarge)
    {
        return Err("IPC queue did not reject invalid messages on an empty channel");
    }
    queue
        .send(11, 0x101, &alpha)
        .map_err(|_| "IPC queue rejected a valid first message")?;
    queue
        .send(22, 0x202, &beta)
        .map_err(|_| "IPC queue rejected a valid second message")?;
    if queue.len() != 2 || !queue.validate() || queue.send(33, 0x303, &[]) != Err(IpcError::Full) {
        return Err("IPC queue capacity or full rejection invariant failed");
    }
    let first = queue
        .receive()
        .ok_or("IPC queue lost its first FIFO message")?;
    if first.sender() != 11 || first.tag() != 0x101 || first.payload() != alpha {
        return Err("IPC queue changed the first message or violated FIFO order");
    }
    queue
        .send(33, 0x303, &[])
        .map_err(|_| "IPC queue failed to reuse a drained slot")?;
    let second = queue
        .receive()
        .ok_or("IPC queue lost its second FIFO message")?;
    let third = queue
        .receive()
        .ok_or("IPC queue lost its wrapped FIFO message")?;
    if second.sender() != 22
        || second.tag() != 0x202
        || second.payload() != beta
        || third.sender() != 33
        || third.tag() != 0x303
        || !third.payload().is_empty()
        || queue.receive().is_some()
        || queue.len() != 0
        || !queue.validate()
    {
        return Err("IPC queue FIFO wraparound, copied payload or empty invariant failed");
    }
    if !queue.close()
        || queue.close()
        || queue.send(44, 4, &[]) != Err(IpcError::Closed)
        || !queue.is_closed()
        || !queue.validate()
    {
        return Err("IPC queue close did not reject subsequent sends idempotently");
    }

    let maximum = [0x5a; IPC_MAX_PAYLOAD];
    let mut boundary = IpcQueue::<1>::new();
    boundary
        .send(45, 0x404, &maximum)
        .map_err(|_| "IPC queue rejected a maximum-size payload")?;
    let maximum_message = boundary
        .receive()
        .ok_or("IPC queue lost its maximum-size payload")?;
    if maximum_message.length() != IPC_MAX_PAYLOAD
        || maximum_message.payload() != maximum
        || !boundary.validate()
    {
        return Err("IPC queue maximum payload boundary was not preserved");
    }

    let mut draining = IpcQueue::<1>::new();
    draining
        .send(55, 5, &alpha)
        .map_err(|_| "IPC drain fixture send failed")?;
    if !draining.close() {
        return Err("IPC queue close transition failed");
    }
    let drained = draining
        .receive()
        .ok_or("closed IPC queue lost its buffered message")?;
    if drained.sender() != 55
        || drained.tag() != 5
        || drained.payload() != alpha
        || draining.receive().is_some()
        || !draining.validate()
    {
        return Err("IPC queue close discarded buffered messages instead of draining them");
    }
    Ok(())
}
