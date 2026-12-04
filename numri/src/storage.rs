//! Memory layer.
//!
//! * Every owned buffer is 64-byte aligned (one cache line / one AVX-512 register),
//!   so SIMD loads never straddle lines.
//! * Freed buffers go to a per-thread pool bucketed by size class (≤25% slack),
//!   so the temporaries created by `a * b + c` in a loop are recycled instead of
//!   hitting the system allocator each iteration.
//! * Storage can also *borrow* foreign memory (e.g. a NumPy buffer) without copying;
//!   the owner object is kept alive until the storage is dropped.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr::NonNull;

pub const ALIGN: usize = 64;
const MAX_PER_CLASS: usize = 8;
const MAX_POOLED_BYTES: usize = 512 << 20; // per thread

thread_local! {
    static STATS: Cell<PoolStats> = const { Cell::new(PoolStats { fresh_allocs: 0, fresh_bytes: 0, reused: 0 }) };
}

/// Allocation counters for the calling thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    /// Buffers obtained from the system allocator.
    pub fresh_allocs: usize,
    /// Bytes obtained from the system allocator.
    pub fresh_bytes: usize,
    /// Buffers served from the pool (no system call).
    pub reused: usize,
}

pub fn pool_stats() -> PoolStats {
    STATS.with(|s| s.get())
}

pub fn reset_pool_stats() {
    STATS.with(|s| s.set(PoolStats { fresh_allocs: 0, fresh_bytes: 0, reused: 0 }));
}

fn bump(f: impl FnOnce(&mut PoolStats)) {
    let _ = STATS.try_with(|s| {
        let mut v = s.get();
        f(&mut v);
        s.set(v);
    });
}

/// Release every cached buffer held by the calling thread.
pub fn trim_pool() {
    let _ = POOL.try_with(|p| p.borrow_mut().clear());
}

/// Round a byte count up to its size class: 4 classes per power of two,
/// so at most 25% slack (vs up to 100% for pure power-of-two bucketing).
pub(crate) fn size_class(bytes: usize) -> usize {
    if bytes <= ALIGN {
        return ALIGN;
    }
    let hb = usize::BITS - 1 - (bytes - 1).leading_zeros();
    let step = 1usize << hb.saturating_sub(2).max(6);
    (bytes + step - 1) & !(step - 1)
}

struct Pool {
    free: HashMap<usize, Vec<NonNull<u8>>>,
    bytes: usize,
}

impl Pool {
    fn take(&mut self, cap: usize) -> Option<NonNull<u8>> {
        let p = self.free.get_mut(&cap)?.pop()?;
        self.bytes -= cap;
        Some(p)
    }
    fn put(&mut self, p: NonNull<u8>, cap: usize) -> bool {
        if self.bytes + cap > MAX_POOLED_BYTES {
            return false;
        }
        let v = self.free.entry(cap).or_default();
        if v.len() >= MAX_PER_CLASS {
            return false;
        }
        v.push(p);
        self.bytes += cap;
        true
    }
    fn clear(&mut self) {
        for (cap, v) in self.free.drain() {
            for p in v {
                unsafe { dealloc(p.as_ptr(), Layout::from_size_align_unchecked(cap, ALIGN)) }
            }
        }
        self.bytes = 0;
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.clear();
    }
}

thread_local! {
    static POOL: RefCell<Pool> = RefCell::new(Pool { free: HashMap::new(), bytes: 0 });
}

fn raw_alloc(cap: usize) -> NonNull<u8> {
    if let Ok(Some(p)) = POOL.try_with(|p| p.borrow_mut().take(cap)) {
        bump(|s| s.reused += 1);
        return p;
    }
    bump(|s| {
        s.fresh_allocs += 1;
        s.fresh_bytes += cap;
    });
    let layout = Layout::from_size_align(cap, ALIGN).expect("bad layout");
    NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout))
}

fn raw_free(p: NonNull<u8>, cap: usize) {
    let pooled = POOL.try_with(|pool| pool.borrow_mut().put(p, cap)).unwrap_or(false);
    if !pooled {
        unsafe { dealloc(p.as_ptr(), Layout::from_size_align_unchecked(cap, ALIGN)) }
    }
}

enum Backing {
    Owned { cap: usize },
    Foreign { _owner: Box<dyn Any + Send + Sync> },
}

/// A flat, typed buffer. Arrays reference it through `Arc<Storage<T>>`.
pub struct Storage<T> {
    ptr: NonNull<T>,
    len: usize,
    backing: Backing,
    _p: PhantomData<T>,
}

unsafe impl<T: Send> Send for Storage<T> {}
unsafe impl<T: Sync> Sync for Storage<T> {}

impl<T: Copy> Storage<T> {
    /// Uninitialised owned buffer of `len` elements. Caller must write before reading.
    pub(crate) unsafe fn uninit(len: usize) -> Self {
        assert!(std::mem::align_of::<T>() <= ALIGN);
        let bytes = len.checked_mul(std::mem::size_of::<T>()).expect("size overflow");
        let cap = size_class(bytes.max(1));
        let p = raw_alloc(cap);
        Storage { ptr: p.cast(), len, backing: Backing::Owned { cap }, _p: PhantomData }
    }

    /// Borrow foreign memory without copying. `owner` is dropped with the storage.
    ///
    /// # Safety
    /// `ptr` must be valid for `len` reads for as long as `owner` lives, and
    /// must not be mutated by anyone else meanwhile.
    pub unsafe fn from_foreign(ptr: *const T, len: usize, owner: Box<dyn Any + Send + Sync>) -> Self {
        let ptr = NonNull::new(ptr as *mut T).unwrap_or(NonNull::dangling());
        Storage { ptr, len, backing: Backing::Foreign { _owner: owner }, _p: PhantomData }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }
    /// Mutable pointer. Only owned storage may be written.
    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        debug_assert!(self.is_owned());
        self.ptr.as_ptr()
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_owned(&self) -> bool {
        matches!(self.backing, Backing::Owned { .. })
    }
}

impl<T> Drop for Storage<T> {
    fn drop(&mut self) {
        if let Backing::Owned { cap } = self.backing {
            raw_free(self.ptr.cast(), cap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn size_classes_bound_slack() {
        for b in 1..200_000usize {
            let c = size_class(b);
            assert!(c >= b && c % ALIGN == 0);
            if b > 256 {
                assert!((c - b) * 4 <= b, "slack too big for {b}: {c}");
            }
        }
    }
}
