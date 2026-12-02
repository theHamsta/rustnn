// SPDX-FileCopyrightText: 2026 NVIDIA
// SPDX-License-Identifier: Apache-2.0

//! ID handles for host tensors owned by an execution backend.
//!
//! Create buffers with [`MLContext::rustnn_create_host_buffer`]. CPU access borrows
//! the creating context. Dropping the last handle makes storage eligible for
//! collection once its queued transfers finish.
//! TensorRT host tensors own pinned memory and a dedicated CUDA
//! stream which orders every access to the allocation.

use crate::{
    error::{Error, Result},
    mlcontext::MLContext,
};
use std::{
    collections::BTreeMap,
    fmt,
    ops::{Deref, DerefMut},
    sync::{Arc, Weak},
};

/// Cloneable ID handle to a host tensor owned by its creating context.
///
/// Clones identify the same allocation and share a lifetime token. Dropping the
/// last handle does not wait: the context collects its storage after pending
/// transfers finish. See [`MLContext::rustnn_collect_host_buffers`]. A handle may
/// outlive its context, but cannot access storage through another context.
#[derive(Clone, Debug)]
pub struct HostBuffer {
    pub(crate) id: usize,
    context: Arc<()>,
    _lifetime: Arc<()>,
    len: usize,
}

/// Host read access, borrowing the context after its buffer timeline finishes.
pub struct HostBufferReadGuard<'a>(&'a [u8]);
impl Deref for HostBufferReadGuard<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0
    }
}

/// Exclusive host access, borrowing the context after its buffer timeline finishes.
pub struct HostBufferWriteGuard<'a>(&'a mut [u8]);
impl Deref for HostBufferWriteGuard<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0
    }
}
impl DerefMut for HostBufferWriteGuard<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.0
    }
}

impl HostBuffer {
    pub(crate) fn new(id: usize, context: Arc<()>, len: usize, lifetime: Arc<()>) -> Self {
        Self {
            id,
            context,
            len,
            _lifetime: lifetime,
        }
    }
    pub(crate) fn validate_context(&self, context: &Arc<()>) -> Result<()> {
        if !Arc::ptr_eq(&self.context, context) {
            return Err(Error::HostBufferContextMismatch);
        }
        Ok(())
    }
    /// Logical allocation length in bytes, without waiting for transfers.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether this buffer has zero logical bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Wait for this buffer's timeline and borrow its bytes from the context.
    ///
    /// The context cannot submit transfers while a host guard is alive, including
    /// transfers involving other buffers. Unlike device submissions, host reads
    /// also wait for prior uploads because the buffer has one ordered timeline.
    ///
    /// A host reference prevents new submissions until its last use:
    ///
    /// ```compile_fail
    /// use rustnn::mlcontext::{HostBuffer, MLContext, MLTensor};
    /// fn submit(ctx: &mut MLContext<'_>, buffer: &HostBuffer, tensor: &MLTensor)
    ///     -> rustnn::error::Result<()> {
    ///     let bytes = buffer.read(ctx)?;
    ///     ctx.write_tensor(tensor, buffer)?; // ctx is still borrowed by bytes
    ///     assert_eq!(bytes.len(), buffer.len());
    ///     Ok(())
    /// }
    /// ```
    pub fn read<'a>(&self, context: &'a MLContext<'_>) -> Result<HostBufferReadGuard<'a>> {
        self.validate_context(&context.host_buffer_context)?;
        Ok(HostBufferReadGuard(
            context.backend.host_tensors().get(self.id)?.read()?,
        ))
    }
    /// Wait for this buffer's timeline and borrow mutable bytes from the context.
    ///
    /// Release the guard before submitting more work through the context. A
    /// synchronization error returns no host reference.
    pub fn write<'a>(&self, context: &'a mut MLContext<'_>) -> Result<HostBufferWriteGuard<'a>> {
        self.validate_context(&context.host_buffer_context)?;
        Ok(HostBufferWriteGuard(
            context
                .backend
                .host_tensors_mut()
                .get_mut(self.id)?
                .write()?,
        ))
    }
}

pub(crate) enum HostTensorStorage {
    Cpu(Box<[u8]>),
    #[cfg(feature = "trtx-runtime")]
    Cuda(crate::backends::trtx::HostTensor),
}
impl HostTensorStorage {
    fn try_reclaim(&mut self) -> Result<bool> {
        match self {
            Self::Cpu(_) => Ok(true),
            #[cfg(feature = "trtx-runtime")]
            Self::Cuda(tensor) => tensor.try_reclaim(),
        }
    }
    pub(crate) fn read(&self) -> Result<&[u8]> {
        match self {
            Self::Cpu(data) => Ok(data),
            #[cfg(feature = "trtx-runtime")]
            Self::Cuda(tensor) => tensor.read(),
        }
    }
    pub(crate) fn write(&mut self) -> Result<&mut [u8]> {
        match self {
            Self::Cpu(data) => Ok(data),
            #[cfg(feature = "trtx-runtime")]
            Self::Cuda(tensor) => tensor.write(),
        }
    }
}

/// Backend-owned host tensor table. IDs are stable and never reused.
#[derive(Default)]
pub(crate) struct HostTensorStore {
    entries: BTreeMap<usize, HostTensorEntry>,
    next_id: usize,
}
struct HostTensorEntry {
    storage: Option<HostTensorStorage>,
    lifetime: Weak<()>,
}
impl fmt::Debug for HostTensorStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostTensorStore")
            .field("len", &self.entries.len())
            .finish()
    }
}
impl HostTensorStore {
    pub(crate) fn insert(&mut self, storage: HostTensorStorage, lifetime: &Arc<()>) -> usize {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("host buffer ID overflow");
        self.entries.insert(
            id,
            HostTensorEntry {
                storage: Some(storage),
                lifetime: Arc::downgrade(lifetime),
            },
        );
        id
    }
    pub(crate) fn collect(&mut self) -> Result<usize> {
        let before = self.entries.len();
        let mut failure = None;
        // Removing map entries also releases their metadata, without retaining
        // tombstones or scanning IDs whose allocations were already collected.
        self.entries.retain(|_, entry| {
            // No public Weak references exist, so zero strong owners cannot
            // become nonzero again. Mutable context access excludes host guards
            // and new transfers while we query and release the allocation.
            if failure.is_some() || entry.lifetime.strong_count() != 0 {
                return true;
            }
            match entry.storage.as_mut().map(HostTensorStorage::try_reclaim) {
                Some(Ok(idle)) => !idle,
                Some(Err(error)) => {
                    failure = Some(error);
                    true
                }
                None => true,
            }
        });
        match failure {
            Some(error) => Err(error),
            None => Ok(before - self.entries.len()),
        }
    }
    fn get(&self, id: usize) -> Result<&HostTensorStorage> {
        self.entries
            .get(&id)
            .and_then(|entry| entry.storage.as_ref())
            .ok_or_else(missing_tensor)
    }
    pub(crate) fn get_mut(&mut self, id: usize) -> Result<&mut HostTensorStorage> {
        self.entries
            .get_mut(&id)
            .and_then(|entry| entry.storage.as_mut())
            .ok_or_else(missing_tensor)
    }
    // Synchronous fallback temporarily owns storage so it can call other backend
    // methods without aliasing a mutable borrow of its host tensor table.
    pub(crate) fn take(&mut self, id: usize) -> Result<HostTensorStorage> {
        self.entries
            .get_mut(&id)
            .and_then(|entry| entry.storage.take())
            .ok_or_else(missing_tensor)
    }
    pub(crate) fn put(&mut self, id: usize, storage: HostTensorStorage) {
        self.entries
            .get_mut(&id)
            .expect("host tensor entry")
            .storage = Some(storage);
    }
    #[cfg(feature = "trtx-runtime")]
    pub(crate) fn cuda_mut(&mut self, id: usize) -> Result<&mut crate::backends::trtx::HostTensor> {
        match self.get_mut(id)? {
            HostTensorStorage::Cuda(tensor) => Ok(tensor),
            _ => Err(Error::HostBufferError {
                source: "host tensor is not CUDA pinned memory".into(),
            }),
        }
    }
}
fn missing_tensor() -> Error {
    Error::HostBufferError {
        source: "host buffer tensor is unavailable".into(),
    }
}

/// Upload source accepted by [`IntoWriteBuffer`].
pub enum WriteBuffer<'a> {
    /// Borrowed bytes that can be reused when `write_tensor` returns.
    Borrowed(&'a [u8]),
    /// Handle to a host tensor already owned by the backend.
    Shared(HostBuffer),
}

/// Download destination accepted by [`IntoReadBuffer`].
pub enum ReadBuffer<'a> {
    /// Borrowed bytes whose download finishes before `read_tensor` returns.
    Borrowed(&'a mut [u8]),
    /// Handle to a backend host tensor with synchronized context-borrowed access.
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
