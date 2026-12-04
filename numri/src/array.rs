//! `Array<T>`: an n-dimensional strided view over shared storage.
//!
//! Memory model (mirrors NumPy, plus copy-on-write):
//! * `clone()`, `slice`, `transpose`, `flip`, `broadcast_to`, `reshape` (when
//!   contiguous) are **O(1) views** sharing one buffer through an `Arc`.
//! * Writes (`+=`, `fill`, `set`) are **copy-on-write**: if another view shares
//!   the buffer, the writer gets a private copy first. NumPy instead lets
//!   writes leak into every view; here aliasing bugs are impossible.
//! * `copy()` is the only explicit deep copy.

use std::sync::Arc;

use crate::element::{Element, Float};
use crate::kernel::{self, c_strides};
use crate::storage::Storage;

pub struct Array<T: Element> {
    pub(crate) data: Arc<Storage<T>>,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<isize>,
    pub(crate) offset: usize,
}

/// Cheap view clone (shares memory). Use `copy()` for a deep copy.
impl<T: Element> Clone for Array<T> {
    fn clone(&self) -> Self {
        Array { data: self.data.clone(), shape: self.shape.clone(), strides: self.strides.clone(), offset: self.offset }
    }
}

/// One entry of a slicing spec, like NumPy's `a[1:10:2, :, 3]`.
#[derive(Clone, Copy, Debug)]
pub enum Sl {
    /// `:`
    All,
    /// `start:end:step` (negative start/end count from the end; step ≥ 1).
    Range { start: isize, end: Option<isize>, step: usize },
    /// integer index — removes the axis.
    Index(isize),
}

impl Sl {
    pub fn r(start: isize, end: isize) -> Sl {
        Sl::Range { start, end: Some(end), step: 1 }
    }
    pub fn from(start: isize) -> Sl {
        Sl::Range { start, end: None, step: 1 }
    }
    pub fn step(start: isize, end: Option<isize>, step: usize) -> Sl {
        assert!(step >= 1, "step must be >= 1 (use flip for reversal)");
        Sl::Range { start, end, step }
    }
}

fn clamp_idx(i: isize, len: usize) -> usize {
    let len = len as isize;
    let j = if i < 0 { i + len } else { i };
    j.clamp(0, len) as usize
}

pub(crate) fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    let nd = a.len().max(b.len());
    (0..nd)
        .map(|i| {
            let x = if i + a.len() >= nd { a[i + a.len() - nd] } else { 1 };
            let y = if i + b.len() >= nd { b[i + b.len() - nd] } else { 1 };
            match (x, y) {
                _ if x == y => x,
                (1, _) => y,
                (_, 1) => x,
                _ => panic!("shapes {a:?} and {b:?} cannot be broadcast"),
            }
        })
        .collect()
}

impl<T: Element> Array<T> {
    // ---------- construction ----------

    pub(crate) unsafe fn uninit(shape: &[usize]) -> Self {
        let n = shape.iter().product();
        Array { data: Arc::new(Storage::uninit(n)), shape: shape.to_vec(), strides: c_strides(shape), offset: 0 }
    }

    pub fn full(shape: &[usize], v: T) -> Self {
        let mut a = unsafe { Self::uninit(shape) };
        let p = a.base_mut_ptr();
        unsafe { kernel::run::<T, T, 0, _>(p, shape, [], [], |_| v) };
        a
    }
    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, T::ZERO)
    }
    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, T::ONE)
    }
    pub fn from_slice(v: &[T], shape: &[usize]) -> Self {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "data length does not match shape");
        let mut a = unsafe { Self::uninit(shape) };
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), a.base_mut_ptr(), v.len()) };
        a
    }
    pub fn from_vec(v: Vec<T>, shape: &[usize]) -> Self {
        Self::from_slice(&v, shape)
    }
    pub fn arange(n: usize) -> Self {
        let mut a = unsafe { Self::uninit(&[n]) };
        let p = a.base_mut_ptr();
        for i in 0..n {
            unsafe { p.add(i).write(T::from_f64(i as f64)) };
        }
        a
    }
    pub fn eye(n: usize) -> Self {
        let mut a = Self::zeros(&[n, n]);
        let p = a.base_mut_ptr();
        for i in 0..n {
            unsafe { p.add(i * n + i).write(T::ONE) };
        }
        a
    }
    /// Wrap an existing storage (e.g. foreign memory) as an array.
    pub fn from_storage(data: Arc<Storage<T>>, shape: &[usize], strides: &[isize], offset: usize) -> Self {
        assert_eq!(shape.len(), strides.len());
        Array { data, shape: shape.to_vec(), strides: strides.to_vec(), offset }
    }

    // ---------- introspection ----------

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }
    /// Bytes this array's buffer occupies (shared by all its views).
    pub fn buffer_bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<T>()
    }
    pub fn shares_memory(&self, other: &Array<T>) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }
    pub fn is_contiguous(&self) -> bool {
        let cs = c_strides(&self.shape);
        self.shape.iter().zip(self.strides.iter().zip(cs.iter())).all(|(&n, (&s, &c))| n <= 1 || s == c)
    }
    /// Pointer to element `[0, 0, …]` (for FFI / buffer export).
    pub fn data_ptr(&self) -> *const T {
        self.base_ptr()
    }
    /// False when the buffer is borrowed foreign memory (e.g. a NumPy array).
    pub fn storage_is_owned(&self) -> bool {
        self.data.is_owned()
    }
    #[inline]
    pub(crate) fn base_ptr(&self) -> *const T {
        unsafe { self.data.as_ptr().add(self.offset) }
    }
    /// Only call on freshly created / uniquely owned arrays.
    pub(crate) fn base_mut_ptr(&mut self) -> *mut T {
        let off = self.offset;
        let s = Arc::get_mut(&mut self.data).expect("array is shared");
        unsafe { s.as_mut_ptr().add(off) }
    }
    pub fn as_slice(&self) -> Option<&[T]> {
        if self.is_contiguous() {
            Some(unsafe { std::slice::from_raw_parts(self.base_ptr(), self.size()) })
        } else {
            None
        }
    }
    pub fn get(&self, idx: &[usize]) -> T {
        assert_eq!(idx.len(), self.ndim());
        let mut off = self.offset as isize;
        for (a, (&i, &n)) in idx.iter().zip(&self.shape).enumerate() {
            assert!(i < n, "index {i} out of bounds for axis {a} with size {n}");
            off += i as isize * self.strides[a];
        }
        unsafe { *self.data.as_ptr().offset(off) }
    }
    pub fn to_vec(&self) -> Vec<T> {
        match self.as_slice() {
            Some(s) => s.to_vec(),
            None => self.copy().as_slice().unwrap().to_vec(),
        }
    }

    // ---------- zero-copy views ----------

    pub fn slice(&self, spec: &[Sl]) -> Self {
        assert!(spec.len() <= self.ndim(), "too many indices");
        let mut off = self.offset as isize;
        let (mut shape, mut strides) = (Vec::new(), Vec::new());
        for ax in 0..self.ndim() {
            let (len, st) = (self.shape[ax], self.strides[ax]);
            match spec.get(ax).copied().unwrap_or(Sl::All) {
                Sl::All => {
                    shape.push(len);
                    strides.push(st);
                }
                Sl::Index(i) => {
                    let j = if i < 0 { i + len as isize } else { i };
                    assert!(j >= 0 && (j as usize) < len, "index {i} out of bounds for axis {ax}");
                    off += j * st;
                }
                Sl::Range { start, end, step } => {
                    let s = clamp_idx(start, len);
                    let e = clamp_idx(end.unwrap_or(len as isize), len);
                    let n = if e > s { (e - s).div_ceil(step) } else { 0 };
                    if n > 0 {
                        off += s as isize * st;
                    }
                    shape.push(n);
                    strides.push(st * step as isize);
                }
            }
        }
        Array { data: self.data.clone(), shape, strides, offset: off as usize }
    }

    /// View of index `k` along `axis` (drops that axis).
    pub fn index_axis(&self, axis: usize, k: usize) -> Self {
        let mut spec = vec![Sl::All; axis + 1];
        spec[axis] = Sl::Index(k as isize);
        self.slice(&spec)
    }

    pub fn permute(&self, axes: &[usize]) -> Self {
        assert_eq!(axes.len(), self.ndim());
        let mut seen = vec![false; axes.len()];
        for &a in axes {
            assert!(!std::mem::replace(&mut seen[a], true), "repeated axis");
        }
        Array {
            data: self.data.clone(),
            shape: axes.iter().map(|&a| self.shape[a]).collect(),
            strides: axes.iter().map(|&a| self.strides[a]).collect(),
            offset: self.offset,
        }
    }
    /// Reverse all axes (`.T` in NumPy).
    pub fn t(&self) -> Self {
        let axes: Vec<usize> = (0..self.ndim()).rev().collect();
        self.permute(&axes)
    }
    pub fn flip(&self, axis: usize) -> Self {
        let mut v = self.clone();
        if v.shape[axis] > 0 {
            v.offset = (v.offset as isize + (v.shape[axis] as isize - 1) * v.strides[axis]) as usize;
        }
        v.strides[axis] = -v.strides[axis];
        v
    }
    /// Zero-copy when contiguous, otherwise copies once. One dim may be `usize::MAX` (= -1).
    pub fn reshape(&self, shape: &[usize]) -> Self {
        let mut shape = shape.to_vec();
        let known: usize = shape.iter().filter(|&&d| d != usize::MAX).product();
        if let Some(d) = shape.iter_mut().find(|d| **d == usize::MAX) {
            *d = self.size() / known.max(1);
        }
        assert_eq!(shape.iter().product::<usize>(), self.size(), "cannot reshape {:?} to {:?}", self.shape, shape);
        let src = if self.is_contiguous() { self.clone() } else { self.copy() };
        Array { strides: c_strides(&shape), shape, data: src.data, offset: src.offset }
    }
    /// Stride-0 broadcast view (no memory).
    pub fn broadcast_to(&self, shape: &[usize]) -> Self {
        let strides = self.broadcast_strides(shape);
        Array { data: self.data.clone(), shape: shape.to_vec(), strides, offset: self.offset }
    }
    pub(crate) fn broadcast_strides(&self, shape: &[usize]) -> Vec<isize> {
        assert!(shape.len() >= self.ndim(), "cannot broadcast {:?} to {:?}", self.shape, shape);
        let lead = shape.len() - self.ndim();
        (0..shape.len())
            .map(|i| {
                if i < lead {
                    return 0;
                }
                let (n, s) = (self.shape[i - lead], self.strides[i - lead]);
                if n == shape[i] {
                    s
                } else if n == 1 {
                    0
                } else {
                    panic!("cannot broadcast {:?} to {:?}", self.shape, shape)
                }
            })
            .collect()
    }

    // ---------- copies ----------

    pub fn copy(&self) -> Self {
        self.map(|x| x)
    }
    /// Self if already contiguous (O(1)), else a contiguous copy.
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            self.clone()
        } else {
            self.copy()
        }
    }

    /// Ensure this array solely owns a contiguous, writable buffer (copy-on-write).
    pub(crate) fn make_unique(&mut self) {
        let ok = self.is_contiguous() && Arc::get_mut(&mut self.data).map(|s| s.is_owned()).unwrap_or(false);
        if !ok {
            *self = self.copy();
        }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.make_unique();
        let n = self.size();
        unsafe { std::slice::from_raw_parts_mut(self.base_mut_ptr(), n) }
    }
    pub fn set(&mut self, idx: &[usize], v: T) {
        let cs = c_strides(&self.shape);
        let _ = self.get(idx); // bounds check
        self.make_unique();
        let lin: isize = idx.iter().zip(&cs).map(|(&i, &s)| i as isize * s).sum();
        unsafe { self.base_mut_ptr().offset(lin).write(v) };
    }
    pub fn fill(&mut self, v: T) {
        self.as_mut_slice().fill(v);
    }

    // ---------- elementwise (all via the fused kernel) ----------

    fn eval<O: Element, const N: usize>(inputs: [&Array<T>; N], f: impl Fn([T; N]) -> O + Sync) -> Array<O> {
        let shape = inputs.iter().fold(Vec::new(), |s, a| broadcast_shapes(&s, &a.shape));
        let strides: [Vec<isize>; N] = std::array::from_fn(|k| inputs[k].broadcast_strides(&shape));
        let bases: [*const T; N] = std::array::from_fn(|k| inputs[k].base_ptr());
        let mut out = unsafe { Array::<O>::uninit(&shape) };
        let p = out.base_mut_ptr();
        unsafe { kernel::run(p, &shape, strides, bases, f) };
        out
    }

    pub fn map<O: Element>(&self, f: impl Fn(T) -> O + Sync) -> Array<O> {
        Self::eval([self], |[x]| f(x))
    }
    /// Broadcasting binary op, one pass.
    pub fn zip_with<O: Element>(a: &Self, b: &Self, f: impl Fn(T, T) -> O + Sync) -> Array<O> {
        Self::eval([a, b], |[x, y]| f(x, y))
    }
    /// Fused ternary op: e.g. `a*b + c` in **one pass, zero temporaries**
    /// (NumPy allocates an intermediate for `a*b`).
    pub fn zip3_with<O: Element>(a: &Self, b: &Self, c: &Self, f: impl Fn(T, T, T) -> O + Sync) -> Array<O> {
        Self::eval([a, b, c], |[x, y, z]| f(x, y, z))
    }

    /// In-place broadcasting update `self[i] = f(self[i], other[i])` (copy-on-write).
    pub fn zip_mut_with(&mut self, other: &Self, f: impl Fn(T, T) -> T + Sync) {
        let shape = broadcast_shapes(&self.shape, &other.shape);
        assert_eq!(shape, self.shape, "in-place op cannot change shape {:?} -> {shape:?}", self.shape);
        // If `other` shares our buffer, our refcount > 1 so make_unique copies: no read/write hazard.
        self.make_unique();
        let so = other.broadcast_strides(&shape);
        let ss = self.strides.clone();
        let p = self.base_mut_ptr();
        unsafe { kernel::run(p, &shape, [ss, so], [p as *const T, other.base_ptr()], |[x, y]| f(x, y)) };
    }
    pub fn map_inplace(&mut self, f: impl Fn(T) -> T + Sync) {
        self.make_unique();
        let shape = self.shape.clone();
        let ss = self.strides.clone();
        let p = self.base_mut_ptr();
        unsafe { kernel::run(p, &shape, [ss], [p as *const T], |[x]| f(x)) };
    }

    pub fn ge(&self, other: &Self) -> Array<u8> {
        Self::zip_with(self, other, |a, b| (a >= b) as u8)
    }
}

impl<T: Float> Array<T> {
    /// On macOS: Apple Accelerate vForce (f32/f64, contiguous), parallel chunks.
    pub fn sqrt(&self) -> Self {
        crate::accel::apply(crate::accel::Fun::Sqrt, self).unwrap_or_else(|| self.map(|x| x.sqrt()))
    }
    /// On macOS: Apple Accelerate vForce (f32/f64, contiguous), parallel chunks.
    pub fn exp(&self) -> Self {
        crate::accel::apply(crate::accel::Fun::Exp, self).unwrap_or_else(|| self.map(|x| x.exp()))
    }
    /// On macOS: Apple Accelerate vForce (f32/f64, contiguous), parallel chunks.
    pub fn ln(&self) -> Self {
        crate::accel::apply(crate::accel::Fun::Ln, self).unwrap_or_else(|| self.map(|x| x.ln()))
    }
    /// On macOS: Apple Accelerate vForce (f32/f64, contiguous), parallel chunks.
    pub fn tanh(&self) -> Self {
        crate::accel::apply(crate::accel::Fun::Tanh, self).unwrap_or_else(|| self.map(|x| x.tanh()))
    }
    pub fn abs(&self) -> Self {
        self.map(|x| x.abs())
    }
    pub fn linspace(start: f64, stop: f64, n: usize) -> Self {
        let step = if n > 1 { (stop - start) / (n - 1) as f64 } else { 0.0 };
        Array::<T>::arange(n).map(move |i| T::from_f64(start + i.to_f64() * step))
    }
}

impl<T: Element> std::fmt::Debug for Array<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = self.to_vec();
        let shown: Vec<_> = v.iter().take(12).collect();
        write!(f, "Array(shape={:?}, data={:?}{})", self.shape, shown, if v.len() > 12 { " …" } else { "" })
    }
}
