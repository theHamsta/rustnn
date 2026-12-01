// SPDX-FileCopyrightText: 2026 NVIDIA
//
// SPDX-License-Identifier: Apache-2.0

//! Context-associated host storage for tensor transfers.
//!
//! Create buffers with [`MLContext::rustnn_create_host_buffer`](crate::mlcontext::MLContext::rustnn_create_host_buffer).
//! Clones share a fixed allocation. Host reads wait for device writes; host writes wait
//! for all device access. TensorRT registers the allocation with CUDA and queues
//! transfers without waiting. Conflicting TensorRT transfers are ordered by device
//! events; host guards synchronize on the CPU. Other backends complete transfers
//! synchronously.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::{any::Any, cell::UnsafeCell, fmt};

use crate::error::{Error, Result};

/// Completion notification must not acquire any buffer locks.
pub(crate) trait Completion: Any + Send + Sync {
    fn wait(&self) -> Result<()>;

    /// True only when successful completion is known without blocking.
    fn is_complete(&self) -> bool {
        false
    }
}

/// Establish a dependency in the submitting device queue. Synchronous queues
/// may use the default host wait; asynchronous backends override it.
#[cfg(any(feature = "trtx-runtime", test))]
pub(crate) trait TransferQueue {
    fn wait_for(&self, completion: &dyn Completion) -> Result<()> {
        completion.wait()
    }
}

/// Runs before freeing the allocation; the closure retains its backend resources.
pub(crate) type UnregisterCallback = Box<dyn FnOnce(&mut [u8]) + Send + Sync>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
}

#[derive(Default)]
struct PendingAccess {
    device_reads: Vec<Arc<dyn Completion>>,
    device_writes: Vec<Arc<dyn Completion>>,
}

struct Storage {
    // Device writes are interior mutations. Submission must not create Rust
    // references to these bytes while earlier device accesses are still active.
    data: Box<[UnsafeCell<u8>]>,
    unregister: Option<UnregisterCallback>,
}

// SAFETY: Allocation metadata never changes. Host references are exposed only
// under the admission gate after conflicting device operations finish. Deferred
// submissions use raw pointers and order conflicting device accesses in queues.
unsafe impl Sync for Storage {}

impl Storage {
    fn as_ptr(&self) -> *mut u8 {
        UnsafeCell::raw_get(self.data.as_ptr())
    }

    /// Caller holds host read access and has waited for device writes.
    unsafe fn host_slice(&self) -> &[u8] {
        // SAFETY: The caller guarantees that no device or host can write the
        // allocation while this reference exists. UnsafeCell<u8> has u8 layout.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.data.len()) }
    }

    /// Caller holds exclusive host access and has waited for all device access.
    unsafe fn host_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: The caller guarantees exclusive access for the reference's
        // lifetime, and the allocation is fixed-size and initialized.
        unsafe { std::slice::from_raw_parts_mut(self.as_ptr(), self.data.len()) }
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Some(unregister) = self.unregister.take() {
            // SAFETY: HostBufferInner waits for all pending access before storage
            // is dropped, or leaks storage and the callback if completion fails.
            unregister(unsafe { self.host_slice_mut() });
        }
    }
}

struct HostBufferInner {
    context: Arc<()>,
    len: usize,
    // Also the admission gate: submission holds this exclusively until its
    // completion is published. Host guards retain it while exposing bytes.
    storage: RwLock<Storage>,
    pending: Mutex<PendingAccess>,
}

impl Drop for HostBufferInner {
    fn drop(&mut self) {
        let pending = self.pending.get_mut().unwrap_or_else(|e| e.into_inner());
        let error = pending
            .device_reads
            .iter()
            .chain(&pending.device_writes)
            .find_map(|completion| completion.wait().err());
        if let Some(error) = error {
            log::error!("Cannot release host buffer after transfer failure: {error}");
            let storage = self.storage.get_mut().unwrap_or_else(|e| e.into_inner());
            // Completion is unknown. Retain the allocation, completion objects and
            // registration resources rather than freeing anything still in use.
            std::mem::forget(std::mem::take(&mut storage.data));
            std::mem::forget(storage.unregister.take());
            std::mem::forget(std::mem::take(&mut pending.device_reads));
            std::mem::forget(std::mem::take(&mut pending.device_writes));
        }
    }
}

/// Cloneable, fixed-size host allocation associated with its creating context.
///
/// Pass `&HostBuffer` to [`MLContext::read_tensor`](crate::mlcontext::MLContext::read_tensor)
/// or [`MLContext::write_tensor`](crate::mlcontext::MLContext::write_tensor).
/// Clones share access restrictions. A buffer may outlive its context, but transfers
/// require the original context. Drop host guards before submitting another transfer
/// involving the same buffer, since submission requires exclusive access to its gate.
/// TensorRT enqueues event dependencies between conflicting transfers without waiting
/// on the CPU. Reads of the same host allocation by the device may run concurrently.
#[derive(Clone)]
pub struct HostBuffer {
    inner: Arc<HostBufferInner>,
}

impl fmt::Debug for HostBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Never inspect bytes: the device may be writing them.
        f.debug_struct("HostBuffer")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// Shared host access after pending device writes finish.
pub struct HostBufferReadGuard<'a>(RwLockReadGuard<'a, Storage>);

impl Deref for HostBufferReadGuard<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: Constructing this guard waited for device writes, and its
        // admission gate prevents new submissions until all host guards drop.
        unsafe { self.0.host_slice() }
    }
}

/// Exclusive host access after all pending device accesses finish.
pub struct HostBufferWriteGuard<'a>(RwLockWriteGuard<'a, Storage>);

impl Deref for HostBufferWriteGuard<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: This guard holds exclusive access after all device work ends.
        unsafe { self.0.host_slice() }
    }
}

impl DerefMut for HostBufferWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: This guard holds exclusive access after all device work ends.
        unsafe { self.0.host_slice_mut() }
    }
}

impl HostBuffer {
    pub(crate) fn new(
        context: Arc<()>,
        data: Box<[u8]>,
        unregister: Option<UnregisterCallback>,
    ) -> Self {
        // SAFETY: UnsafeCell<u8> has exactly u8's layout and alignment. Retyping
        // the allocation preserves its address, bytes and deallocation layout,
        // including any existing backend host-memory registration.
        let data = unsafe { Box::from_raw(Box::into_raw(data) as *mut [UnsafeCell<u8>]) };
        Self {
            inner: Arc::new(HostBufferInner {
                context,
                len: data.len(),
                storage: RwLock::new(Storage { data, unregister }),
                pending: Mutex::new(PendingAccess::default()),
            }),
        }
    }

    pub(crate) fn validate_context(&self, context: &Arc<()>) -> Result<()> {
        if !Arc::ptr_eq(&self.inner.context, context) {
            return Err(Error::HostBufferContextMismatch);
        }
        Ok(())
    }

    /// Allocation length in bytes, without waiting for transfers.
    pub fn len(&self) -> usize {
        self.inner.len
    }

    /// Whether this allocation has zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Acquire shared host access, waiting for device writes, but not device reads.
    ///
    /// Returns an error without exposing bytes if synchronization fails or a lock
    /// was poisoned.
    pub fn read(&self) -> Result<HostBufferReadGuard<'_>> {
        let storage = self.inner.storage.read().map_err(lock_error)?;
        self.wait(Access::Read)?;
        Ok(HostBufferReadGuard(storage))
    }

    /// Acquire exclusive host access, waiting for device reads and writes.
    ///
    /// Returns an error without exposing bytes if synchronization fails or a lock
    /// was poisoned.
    pub fn write(&self) -> Result<HostBufferWriteGuard<'_>> {
        let storage = self.inner.storage.write().map_err(lock_error)?;
        self.wait(Access::Write)?;
        Ok(HostBufferWriteGuard(storage))
    }

    // Caller holds the admission gate, so no submission can publish new work.
    fn wait(&self, access: Access) -> Result<()> {
        let completions = {
            let mut pending = self.inner.pending.lock().map_err(lock_error)?;
            // Repeated uploads of immutable storage must not accumulate one
            // CUDA event per submission until the next host mutation.
            pending
                .device_reads
                .retain(|completion| !completion.is_complete());
            pending
                .device_writes
                .retain(|completion| !completion.is_complete());
            let mut completions = pending.device_writes.clone();
            if access == Access::Write {
                completions.extend(pending.device_reads.iter().cloned());
            }
            completions
        };
        // Never hold the metadata mutex while waiting for backend completion.
        for completion in completions {
            completion.wait()?;
        }
        let mut pending = self.inner.pending.lock().map_err(lock_error)?;
        pending.device_writes.clear();
        if access == Access::Write {
            pending.device_reads.clear();
        }
        Ok(())
    }

    /// Submit an upload. Deferred backends return a completion and retain a buffer
    /// clone and device resources until completion. On error, submission must have
    /// stopped accessing the bytes. Synchronous backends return `None`.
    pub(crate) fn device_read(
        &self,
        submit: impl FnOnce(&[u8]) -> Result<Option<Arc<dyn Completion>>>,
    ) -> Result<()> {
        let storage = self.inner.storage.write().map_err(lock_error)?;
        self.wait(Access::Read)?;
        // SAFETY: The gate is exclusive and all earlier device writes finished.
        if let Some(completion) = submit(unsafe { storage.host_slice() })? {
            self.inner
                .pending
                .lock()
                // Once submitted, retaining completion cannot fail. Storage lock
                // poisoning still prevents further access if submission panics.
                .unwrap_or_else(|e| e.into_inner())
                .device_reads
                .push(completion);
        }
        Ok(())
    }

    /// Submit a download, with the same ownership/error requirements as uploads.
    pub(crate) fn device_write(
        &self,
        submit: impl FnOnce(&mut [u8]) -> Result<Option<Arc<dyn Completion>>>,
    ) -> Result<()> {
        let mut storage = self.inner.storage.write().map_err(lock_error)?;
        self.wait(Access::Write)?;
        // SAFETY: The gate is exclusive and all earlier device accesses finished.
        if let Some(completion) = submit(unsafe { storage.host_slice_mut() })? {
            self.inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .device_writes
                .push(completion);
        }
        Ok(())
    }

    /// Order device access through queue dependencies, without creating host
    /// references or waiting on the CPU. Submission must record the completion
    /// on success; on error or unwind it must still cover any partially queued
    /// work. Backends retain the buffer and device resources until completion.
    #[cfg(any(feature = "trtx-runtime", test))]
    fn submit_device(
        &self,
        access: Access,
        queue: &dyn TransferQueue,
        completion: Arc<dyn Completion>,
        submit: impl FnOnce(*mut u8, usize) -> Result<()>,
    ) -> Result<()> {
        let storage = self.inner.storage.write().map_err(lock_error)?;
        let dependencies = {
            let mut pending = self.inner.pending.lock().map_err(lock_error)?;
            pending.device_reads.retain(|c| !c.is_complete());
            pending.device_writes.retain(|c| !c.is_complete());
            let mut dependencies = pending.device_writes.clone();
            if access == Access::Write {
                dependencies.extend(pending.device_reads.iter().cloned());
            }
            dependencies
        };
        // Insert waits before publishing the new completion, so the queue cannot
        // accidentally depend on its own unrecorded event. No metadata lock is
        // held during backend calls; the admission gate excludes new accesses.
        for dependency in dependencies {
            queue.wait_for(dependency.as_ref())?;
        }
        {
            let mut pending = self.inner.pending.lock().map_err(lock_error)?;
            match access {
                Access::Read => pending.device_reads.push(completion.clone()),
                Access::Write => pending.device_writes.push(completion.clone()),
            }
        }
        // Publish before enqueueing, including for errors after partial work.
        // Raw pointers deliberately avoid creating slices before queued waits
        // have executed on the device.
        submit(storage.as_ptr(), self.len())?;
        if access == Access::Write {
            let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
            // A successful writer's event transitively covers the prior writer
            // and all preceding reads. Failed submissions retain the old frontier.
            pending.device_reads.clear();
            pending.device_writes.clear();
            pending.device_writes.push(completion);
        }
        Ok(())
    }

    #[cfg(any(feature = "trtx-runtime", test))]
    pub(crate) fn device_read_with_completion(
        &self,
        queue: &dyn TransferQueue,
        completion: Arc<dyn Completion>,
        submit: impl FnOnce(*const u8, usize) -> Result<()>,
    ) -> Result<()> {
        self.submit_device(Access::Read, queue, completion, |ptr, len| submit(ptr, len))
    }

    #[cfg(any(feature = "trtx-runtime", test))]
    pub(crate) fn device_write_with_completion(
        &self,
        queue: &dyn TransferQueue,
        completion: Arc<dyn Completion>,
        submit: impl FnOnce(*mut u8, usize) -> Result<()>,
    ) -> Result<()> {
        self.submit_device(Access::Write, queue, completion, submit)
    }
}

fn lock_error<T>(_: std::sync::PoisonError<T>) -> Error {
    Error::HostBufferError {
        source: "host buffer lock poisoned".into(),
    }
}

/// Upload source accepted by [`IntoWriteBuffer`].
pub enum WriteBuffer<'a> {
    /// Borrowed bytes that can be reused when `write_tensor` returns.
    Borrowed(&'a [u8]),
    /// Shared storage whose ownership can be retained by the backend.
    Shared(HostBuffer),
}

/// Download destination accepted by [`IntoReadBuffer`].
pub enum ReadBuffer<'a> {
    /// Borrowed bytes whose download finishes before `read_tensor` returns.
    Borrowed(&'a mut [u8]),
    /// Shared storage with synchronization enforced by its host guards.
    Shared(HostBuffer),
}

mod sealed {
    pub trait Sealed {}
    impl<T: bytemuck::Pod> Sealed for &[T] {}
    impl<T: bytemuck::Pod, const N: usize> Sealed for &[T; N] {}
    impl<T: bytemuck::Pod> Sealed for &Vec<T> {}
    impl<T: bytemuck::Pod> Sealed for &mut [T] {}
    impl<T: bytemuck::Pod, const N: usize> Sealed for &mut [T; N] {}
    impl<T: bytemuck::Pod> Sealed for &mut Vec<T> {}
    impl Sealed for &super::HostBuffer {}
    impl Sealed for super::HostBuffer {}
    impl Sealed for super::WriteBuffer<'_> {}
    impl Sealed for super::ReadBuffer<'_> {}
}

/// Convert typed slices, arrays, vectors or a host buffer into an upload source.
pub trait IntoWriteBuffer<'a>: sealed::Sealed {
    /// Convert without copying; typed borrowed data is viewed as bytes.
    fn into_write_buffer(self) -> WriteBuffer<'a>;
}

/// Convert mutable typed slices, arrays, vectors or a host buffer into a download destination.
pub trait IntoReadBuffer<'a>: sealed::Sealed {
    /// Convert without copying; typed borrowed data is viewed as bytes.
    fn into_read_buffer(self) -> ReadBuffer<'a>;
}

macro_rules! impl_borrowed_buffers {
    ($($ty:ty),+ $(,)?) => {$(
        impl<'a, T: bytemuck::Pod> IntoWriteBuffer<'a> for &'a $ty {
            fn into_write_buffer(self) -> WriteBuffer<'a> {
                WriteBuffer::Borrowed(bytemuck::cast_slice(self))
            }
        }
        impl<'a, T: bytemuck::Pod> IntoWriteBuffer<'a> for &'a mut $ty {
            fn into_write_buffer(self) -> WriteBuffer<'a> {
                WriteBuffer::Borrowed(bytemuck::cast_slice(self))
            }
        }
        impl<'a, T: bytemuck::Pod> IntoReadBuffer<'a> for &'a mut $ty {
            fn into_read_buffer(self) -> ReadBuffer<'a> {
                ReadBuffer::Borrowed(bytemuck::cast_slice_mut(self))
            }
        }
    )+};
}

impl_borrowed_buffers!([T], Vec<T>);

impl<'a, T: bytemuck::Pod, const N: usize> IntoWriteBuffer<'a> for &'a [T; N] {
    fn into_write_buffer(self) -> WriteBuffer<'a> {
        WriteBuffer::Borrowed(bytemuck::cast_slice(self))
    }
}
impl<'a, T: bytemuck::Pod, const N: usize> IntoWriteBuffer<'a> for &'a mut [T; N] {
    fn into_write_buffer(self) -> WriteBuffer<'a> {
        WriteBuffer::Borrowed(bytemuck::cast_slice(self))
    }
}
impl<'a, T: bytemuck::Pod, const N: usize> IntoReadBuffer<'a> for &'a mut [T; N] {
    fn into_read_buffer(self) -> ReadBuffer<'a> {
        ReadBuffer::Borrowed(bytemuck::cast_slice_mut(self))
    }
}
impl<'a> IntoWriteBuffer<'a> for &HostBuffer {
    fn into_write_buffer(self) -> WriteBuffer<'a> {
        WriteBuffer::Shared(self.clone())
    }
}
impl<'a> IntoReadBuffer<'a> for &HostBuffer {
    fn into_read_buffer(self) -> ReadBuffer<'a> {
        ReadBuffer::Shared(self.clone())
    }
}
impl<'a> IntoWriteBuffer<'a> for HostBuffer {
    fn into_write_buffer(self) -> WriteBuffer<'a> {
        WriteBuffer::Shared(self)
    }
}
impl<'a> IntoReadBuffer<'a> for HostBuffer {
    fn into_read_buffer(self) -> ReadBuffer<'a> {
        ReadBuffer::Shared(self)
    }
}
impl<'a> IntoWriteBuffer<'a> for WriteBuffer<'a> {
    fn into_write_buffer(self) -> WriteBuffer<'a> {
        self
    }
}
impl<'a> IntoReadBuffer<'a> for ReadBuffer<'a> {
    fn into_read_buffer(self) -> ReadBuffer<'a> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Default)]
    struct TestCompletion {
        id: usize,
        waits: AtomicUsize,
        fail: AtomicBool,
        complete: AtomicBool,
    }

    impl Completion for TestCompletion {
        fn is_complete(&self) -> bool {
            self.complete.load(Ordering::SeqCst)
        }

        fn wait(&self) -> Result<()> {
            self.waits.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(Error::HostBufferError {
                    source: "test transfer failure".into(),
                });
            }
            Ok(())
        }
    }

    fn buffer() -> HostBuffer {
        HostBuffer::new(Arc::new(()), vec![0; 4].into_boxed_slice(), None)
    }

    #[derive(Default)]
    struct TestQueue {
        dependencies: Mutex<Vec<usize>>,
        fail: AtomicBool,
    }

    impl TransferQueue for TestQueue {
        fn wait_for(&self, completion: &dyn Completion) -> Result<()> {
            if self.fail.load(Ordering::SeqCst) {
                return Err(Error::HostBufferError {
                    source: "test queue wait failure".into(),
                });
            }
            let completion = (completion as &dyn Any)
                .downcast_ref::<TestCompletion>()
                .unwrap();
            self.dependencies.lock().unwrap().push(completion.id);
            Ok(())
        }
    }

    fn completion(id: usize) -> Arc<TestCompletion> {
        Arc::new(TestCompletion {
            id,
            ..Default::default()
        })
    }

    #[test]
    fn device_dependencies_do_not_wait_on_host_and_writers_cover_prior_access() {
        let buffer = buffer();
        let queue = TestQueue::default();
        let writer = completion(1);
        let first_reader = completion(2);
        let second_reader = completion(3);
        let next_writer = completion(4);
        buffer
            .device_write_with_completion(&queue, writer.clone(), |_, _| Ok(()))
            .unwrap();
        buffer
            .device_read_with_completion(&queue, first_reader.clone(), |_, _| Ok(()))
            .unwrap();
        buffer
            .device_read_with_completion(&queue, second_reader.clone(), |_, _| Ok(()))
            .unwrap();
        buffer
            .device_write_with_completion(&queue, next_writer.clone(), |_, _| Ok(()))
            .unwrap();
        // Both readers depend on the writer, but not on each other. The next
        // writer depends on the old writer and both independent readers.
        assert_eq!(*queue.dependencies.lock().unwrap(), [1, 1, 1, 2, 3]);
        for completion in [&writer, &first_reader, &second_reader, &next_writer] {
            assert_eq!(completion.waits.load(Ordering::SeqCst), 0);
        }
        let pending = buffer.inner.pending.lock().unwrap();
        assert!(pending.device_reads.is_empty());
        assert_eq!(pending.device_writes.len(), 1);
        drop(pending);
        // The last writer transitively covers everything preceding it.
        drop(buffer.read().unwrap());
        assert_eq!(next_writer.waits.load(Ordering::SeqCst), 1);
        assert_eq!(writer.waits.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn host_read_waits_only_for_writer_even_with_queued_readers() {
        let buffer = buffer();
        let queue = TestQueue::default();
        let writer = completion(1);
        let reader = completion(2);
        buffer
            .device_write_with_completion(&queue, writer.clone(), |_, _| Ok(()))
            .unwrap();
        buffer
            .device_read_with_completion(&queue, reader.clone(), |_, _| Ok(()))
            .unwrap();
        drop(buffer.read().unwrap());
        assert_eq!(writer.waits.load(Ordering::SeqCst), 1);
        assert_eq!(reader.waits.load(Ordering::SeqCst), 0);
        drop(buffer.write().unwrap());
        assert_eq!(reader.waits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn queue_wait_failure_preserves_dependencies_and_does_not_submit_copy() {
        let buffer = buffer();
        let queue = TestQueue::default();
        let writer = completion(1);
        let next_writer = completion(2);
        buffer
            .device_write_with_completion(&queue, writer.clone(), |_, _| Ok(()))
            .unwrap();
        queue.fail.store(true, Ordering::SeqCst);
        let mut submitted = false;
        assert!(
            buffer
                .device_write_with_completion(&queue, next_writer.clone(), |_, _| {
                    submitted = true;
                    Ok(())
                })
                .is_err()
        );
        assert!(!submitted);
        drop(buffer.read().unwrap());
        assert_eq!(writer.waits.load(Ordering::SeqCst), 1);
        assert_eq!(next_writer.waits.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn failed_enqueue_preserves_old_and_new_completion_for_host_recovery() {
        let buffer = buffer();
        let queue = TestQueue::default();
        let writer = completion(1);
        let next_writer = completion(2);
        buffer
            .device_write_with_completion(&queue, writer.clone(), |_, _| Ok(()))
            .unwrap();
        assert!(
            buffer
                .device_write_with_completion(&queue, next_writer.clone(), |_, _| {
                    Err(Error::HostBufferError {
                        source: "failure after partial enqueue".into(),
                    })
                })
                .is_err()
        );
        drop(buffer.read().unwrap());
        assert_eq!(writer.waits.load(Ordering::SeqCst), 1);
        assert_eq!(next_writer.waits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn host_reads_allow_device_reads_but_host_writes_wait_for_all_of_them() {
        let buffer = buffer();
        let first = Arc::new(TestCompletion::default());
        let second = Arc::new(TestCompletion::default());
        buffer.device_read(|_| Ok(Some(first.clone()))).unwrap();
        buffer.device_read(|_| Ok(Some(second.clone()))).unwrap();
        assert_eq!(&*buffer.read().unwrap(), &[0; 4]);
        assert_eq!(first.waits.load(Ordering::SeqCst), 0);
        assert_eq!(second.waits.load(Ordering::SeqCst), 0);
        buffer.write().unwrap().copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(first.waits.load(Ordering::SeqCst), 1);
        assert_eq!(second.waits.load(Ordering::SeqCst), 1);
        drop(buffer.write().unwrap());
        assert_eq!(first.waits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn repeated_uploads_discard_completed_events_without_waiting() {
        let buffer = buffer();
        let first = Arc::new(TestCompletion::default());
        let second = Arc::new(TestCompletion::default());
        buffer.device_read(|_| Ok(Some(first.clone()))).unwrap();
        first.complete.store(true, Ordering::SeqCst);
        buffer.device_read(|_| Ok(Some(second.clone()))).unwrap();
        assert_eq!(buffer.inner.pending.lock().unwrap().device_reads.len(), 1);
        assert_eq!(first.waits.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn download_waits_for_uploads_and_host_read_waits_for_download() {
        let buffer = buffer();
        let upload = Arc::new(TestCompletion::default());
        let download = Arc::new(TestCompletion::default());
        buffer.device_read(|_| Ok(Some(upload.clone()))).unwrap();
        buffer
            .device_write(|data| {
                assert_eq!(upload.waits.load(Ordering::SeqCst), 1);
                data.copy_from_slice(&[1, 2, 3, 4]);
                Ok(Some(download.clone()))
            })
            .unwrap();
        assert_eq!(download.waits.load(Ordering::SeqCst), 0);
        assert_eq!(&*buffer.read().unwrap(), &[1, 2, 3, 4]);
        assert_eq!(download.waits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn upload_waits_for_prior_device_write() {
        let buffer = buffer();
        let download = Arc::new(TestCompletion::default());
        buffer.device_write(|_| Ok(Some(download.clone()))).unwrap();
        buffer
            .device_read(|_| {
                assert_eq!(download.waits.load(Ordering::SeqCst), 1);
                Ok(None)
            })
            .unwrap();
    }

    #[test]
    fn failed_wait_does_not_expose_bytes_or_discard_completion() {
        let buffer = buffer();
        let completion = Arc::new(TestCompletion::default());
        completion.fail.store(true, Ordering::SeqCst);
        buffer
            .device_write(|_| Ok(Some(completion.clone())))
            .unwrap();
        assert!(buffer.read().is_err());
        assert!(buffer.write().is_err());
        let mut submitted = false;
        assert!(
            buffer
                .device_read(|_| {
                    submitted = true;
                    Ok(None)
                })
                .is_err()
        );
        assert!(!submitted);
        completion.fail.store(false, Ordering::SeqCst);
        assert_eq!(&*buffer.read().unwrap(), &[0; 4]);
        assert_eq!(completion.waits.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn submission_error_still_retains_completion_for_partial_work() {
        let buffer = buffer();
        let completion = Arc::new(TestCompletion::default());
        struct HostQueue;
        impl TransferQueue for HostQueue {}
        let submitted =
            buffer.device_write_with_completion(&HostQueue, completion.clone(), |_, _| {
                Err(Error::HostBufferError {
                    source: "submission failed after enqueue".into(),
                })
            });
        assert!(submitted.is_err());
        assert_eq!(completion.waits.load(Ordering::SeqCst), 0);
        drop(buffer.read().unwrap());
        assert_eq!(completion.waits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn guards_exclude_submission_and_clones_share_storage() {
        let buffer = buffer();
        let clone = buffer.clone();
        let read = buffer.read().unwrap();
        assert!(clone.inner.storage.try_write().is_err());
        drop(read);
        let mut write = clone.write().unwrap();
        write[0] = 7;
        assert!(buffer.inner.storage.try_read().is_err());
        drop(write);
        assert_eq!(buffer.read().unwrap()[0], 7);
    }

    #[test]
    fn final_owner_waits_before_unregistering_once() {
        let completion = Arc::new(TestCompletion::default());
        let completion_at_drop = completion.clone();
        let unregistered = Arc::new(AtomicUsize::new(0));
        let unregister_count = unregistered.clone();
        let buffer = HostBuffer::new(
            Arc::new(()),
            vec![0; 4].into_boxed_slice(),
            Some(Box::new(move |_| {
                assert_eq!(completion_at_drop.waits.load(Ordering::SeqCst), 1);
                unregister_count.fetch_add(1, Ordering::SeqCst);
            })),
        );
        buffer
            .device_read(|_| Ok(Some(completion.clone())))
            .unwrap();
        let clone = buffer.clone();
        drop(buffer);
        assert_eq!(unregistered.load(Ordering::SeqCst), 0);
        drop(clone);
        assert_eq!(unregistered.load(Ordering::SeqCst), 1);
    }
}
