// SPDX-FileCopyrightText: 2026 NVIDIA
//
// SPDX-License-Identifier: Apache-2.0

//! Context-associated host storage for tensor transfers.
//!
//! Create buffers with [`MLContext::rustnn_create_host_buffer`](crate::mlcontext::MLContext::rustnn_create_host_buffer).
//! Clones share a fixed allocation. Host reads wait for device writes; host writes wait
//! for all device access. TensorRT registers the allocation with CUDA and queues
//! transfers without waiting. Other backends complete transfers synchronously.

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::error::{Error, Result};

/// Completion notification must not acquire any buffer locks.
pub(crate) trait Completion: Send + Sync {
    fn wait(&self) -> Result<()>;

    /// True only when successful completion is known without blocking.
    fn is_complete(&self) -> bool {
        false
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
    data: Box<[u8]>,
    unregister: Option<UnregisterCallback>,
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Some(unregister) = self.unregister.take() {
            unregister(&mut self.data);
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
        &self.0.data
    }
}

/// Exclusive host access after all pending device accesses finish.
pub struct HostBufferWriteGuard<'a>(RwLockWriteGuard<'a, Storage>);

impl Deref for HostBufferWriteGuard<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0.data
    }
}

impl DerefMut for HostBufferWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0.data
    }
}

impl HostBuffer {
    pub(crate) fn new(
        context: Arc<()>,
        data: Box<[u8]>,
        unregister: Option<UnregisterCallback>,
    ) -> Self {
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
        if let Some(completion) = submit(&storage.data)? {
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
        if let Some(completion) = submit(&mut storage.data)? {
            self.inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .device_writes
                .push(completion);
        }
        Ok(())
    }

    /// Publish completion before enqueueing, including when submission fails or
    /// unwinds after partially submitting work. The completion must then wait for
    /// any work actually submitted, even if its event could not be recorded.
    #[cfg(feature = "trtx-runtime")]
    pub(crate) fn device_read_with_completion(
        &self,
        completion: Arc<dyn Completion>,
        submit: impl FnOnce(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let storage = self.inner.storage.write().map_err(lock_error)?;
        self.wait(Access::Read)?;
        self.inner
            .pending
            .lock()
            .map_err(lock_error)?
            .device_reads
            .push(completion);
        submit(&storage.data)
    }

    /// Download counterpart of `device_read_with_completion`.
    #[cfg(feature = "trtx-runtime")]
    pub(crate) fn device_write_with_completion(
        &self,
        completion: Arc<dyn Completion>,
        submit: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let mut storage = self.inner.storage.write().map_err(lock_error)?;
        self.wait(Access::Write)?;
        self.inner
            .pending
            .lock()
            .map_err(lock_error)?
            .device_writes
            .push(completion);
        submit(&mut storage.data)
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

    #[cfg(feature = "trtx-runtime")]
    #[test]
    fn submission_error_still_retains_completion_for_partial_work() {
        let buffer = buffer();
        let completion = Arc::new(TestCompletion::default());
        let submitted = buffer.device_write_with_completion(completion.clone(), |_| {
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
