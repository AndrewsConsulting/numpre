//! Python module `numpre`.
//!
//! * **In:** `numpre.asarray(x)` wraps any buffer-protocol object (NumPy array,
//!   memoryview, array.array…) **without copying** — the buffer export is held
//!   until the numpre array is dropped.
//! * **Out:** `NdArray` exports the buffer protocol, so `np.asarray(r)` is also
//!   **zero-copy** (read-only, preserving numpre's copy-on-write guarantee).
//! * Heavy kernels release the GIL.

use std::os::raw::{c_char, c_int, c_void};
use std::sync::Arc;

use ::numpre::{Array, Storage};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;

#[pyclass(frozen, name = "NdArray", module = "numpre")]
struct NdArray {
    a: Array<f64>,
    // Cached for the buffer protocol; immutable for the object's lifetime.
    shape_py: Vec<ffi::Py_ssize_t>,
    strides_bytes: Vec<ffi::Py_ssize_t>,
}

fn wrap(a: Array<f64>) -> NdArray {
    let shape_py = a.shape().iter().map(|&d| d as ffi::Py_ssize_t).collect();
    let strides_bytes = a.strides().iter().map(|&s| (s * 8) as ffi::Py_ssize_t).collect();
    NdArray { a, shape_py, strides_bytes }
}

/// Either an NdArray, a float, or any buffer object.
fn operand(obj: &Bound<'_, PyAny>) -> PyResult<Array<f64>> {
    if let Ok(x) = obj.cast::<NdArray>() {
        return Ok(x.get().a.clone());
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Array::full(&[], v));
    }
    import_buffer(obj)
}

fn import_buffer(obj: &Bound<'_, PyAny>) -> PyResult<Array<f64>> {
    let buf = PyBuffer::<f64>::get(obj)?;
    let shape: Vec<usize> = buf.shape().to_vec();
    let mut strides = Vec::with_capacity(shape.len());
    for &s in buf.strides() {
        if s % 8 != 0 {
            return Err(PyValueError::new_err("unaligned strides are not supported"));
        }
        strides.push(s / 8);
    }
    let base = buf.buf_ptr() as *const f64;
    // Span covered by the view (handles negative strides).
    let (mut lo, mut hi) = (0isize, 0isize);
    let empty = shape.contains(&0);
    if !empty {
        for (&n, &s) in shape.iter().zip(&strides) {
            let reach = (n as isize - 1) * s;
            if reach < 0 { lo += reach } else { hi += reach }
        }
    }
    let len = if empty { 0 } else { (hi - lo + 1) as usize };
    let start = unsafe { base.offset(lo) };
    // SAFETY: PyBuffer keeps the exporter alive and its memory pinned until dropped.
    let storage = unsafe { Storage::from_foreign(start, len, Box::new(buf)) };
    Ok(Array::from_storage(Arc::new(storage), &shape, &strides, (-lo) as usize))
}

#[pymethods]
impl NdArray {
    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.a.shape().to_vec()
    }
    #[getter]
    fn strides(&self) -> Vec<isize> {
        self.a.strides().iter().map(|s| s * 8).collect()
    }
    #[getter]
    fn ndim(&self) -> usize {
        self.a.ndim()
    }
    #[getter]
    fn size(&self) -> usize {
        self.a.size()
    }
    #[getter(T)]
    fn t(&self) -> NdArray {
        wrap(self.a.t())
    }
    /// True if this array is a view on a buffer owned by someone else (e.g. NumPy).
    #[getter]
    fn is_borrowed(&self) -> bool {
        !self.a.storage_is_owned()
    }
    fn shares_memory(&self, other: &NdArray) -> bool {
        self.a.shares_memory(&other.a)
    }
    fn reshape(&self, shape: Vec<isize>) -> NdArray {
        let s: Vec<usize> = shape.iter().map(|&d| if d < 0 { usize::MAX } else { d as usize }).collect();
        wrap(self.a.reshape(&s))
    }
    fn copy(&self, py: Python<'_>) -> NdArray {
        let a = self.a.clone();
        wrap(py.detach(move || a.copy()))
    }
    fn tolist(&self) -> Vec<f64> {
        self.a.to_vec()
    }
    #[pyo3(signature = (axis=None))]
    fn sum(&self, py: Python<'_>, axis: Option<usize>) -> PyResult<Py<PyAny>> {
        let a = self.a.clone();
        match axis {
            None => Ok(py.detach(move || a.sum()).into_pyobject(py)?.into_any().unbind()),
            Some(ax) => {
                if ax >= a.ndim() {
                    return Err(PyValueError::new_err("axis out of range"));
                }
                Ok(Py::new(py, wrap(py.detach(move || a.sum_axis(ax))))?.into_any())
            }
        }
    }
    /// exp / log / sqrt / tanh: Apple Accelerate vForce on macOS, multi-core.
    fn exp(&self, py: Python<'_>) -> NdArray {
        let a = self.a.clone();
        wrap(py.detach(move || a.exp()))
    }
    fn log(&self, py: Python<'_>) -> NdArray {
        let a = self.a.clone();
        wrap(py.detach(move || a.ln()))
    }
    fn sqrt(&self, py: Python<'_>) -> NdArray {
        let a = self.a.clone();
        wrap(py.detach(move || a.sqrt()))
    }
    fn tanh(&self, py: Python<'_>) -> NdArray {
        let a = self.a.clone();
        wrap(py.detach(move || a.tanh()))
    }
    fn mean(&self) -> f64 {
        self.a.mean()
    }
    fn max(&self) -> f64 {
        self.a.max()
    }
    fn min(&self) -> f64 {
        self.a.min()
    }
    fn __add__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| x + y)
    }
    fn __radd__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| y + x)
    }
    fn __sub__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| x - y)
    }
    fn __rsub__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| y - x)
    }
    fn __mul__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| x * y)
    }
    fn __rmul__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| y * x)
    }
    fn __truediv__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        binop(py, &self.a, o, |x, y| x / y)
    }
    fn __neg__(&self) -> NdArray {
        wrap(-&self.a)
    }
    fn __matmul__(&self, py: Python<'_>, o: &Bound<'_, PyAny>) -> PyResult<NdArray> {
        let (a, b) = (self.a.clone(), operand(o)?);
        if a.ndim() == 0 || b.ndim() == 0 || a.ndim() > 2 || b.ndim() > 2 {
            return Err(PyValueError::new_err("matmul supports 1-D/2-D operands"));
        }
        if a.shape()[a.ndim() - 1] != b.shape()[0] {
            return Err(PyValueError::new_err(format!("matmul: shapes {:?} and {:?} not aligned", a.shape(), b.shape())));
        }
        Ok(wrap(py.detach(move || a.matmul(&b))))
    }
    fn __len__(&self) -> usize {
        self.a.shape().first().copied().unwrap_or(0)
    }
    fn __repr__(&self) -> String {
        format!("numpre.{:?}", self.a)
    }

    // ----- buffer protocol export (zero-copy to NumPy) -----
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("view is null"));
        }
        if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("numpre arrays export read-only buffers (copy-on-write)"));
        }
        let me = slf.get();
        let a = &me.a;
        (*view).buf = a.data_ptr() as *mut c_void;
        (*view).len = (a.size() * 8) as ffi::Py_ssize_t;
        (*view).itemsize = 8;
        (*view).readonly = 1;
        (*view).ndim = a.ndim() as c_int;
        (*view).format = if (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT {
            c"d".as_ptr() as *mut c_char
        } else {
            std::ptr::null_mut()
        };
        (*view).shape = me.shape_py.as_ptr() as *mut _;
        (*view).strides = me.strides_bytes.as_ptr() as *mut _;
        (*view).suboffsets = std::ptr::null_mut();
        (*view).internal = std::ptr::null_mut();
        (*view).obj = slf.into_any().into_ptr(); // +1 ref, released by Python
        Ok(())
    }
    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}
}

fn binop(py: Python<'_>, a: &Array<f64>, o: &Bound<'_, PyAny>, f: fn(f64, f64) -> f64) -> PyResult<NdArray> {
    let a = a.clone();
    let b = operand(o)?;
    check_broadcast(&a, &b)?;
    Ok(wrap(py.detach(move || Array::zip_with(&a, &b, f))))
}

fn check_broadcast(a: &Array<f64>, b: &Array<f64>) -> PyResult<()> {
    let (x, y) = (a.shape(), b.shape());
    let nd = x.len().max(y.len());
    for i in 0..nd {
        let p = if i + x.len() >= nd { x[i + x.len() - nd] } else { 1 };
        let q = if i + y.len() >= nd { y[i + y.len() - nd] } else { 1 };
        if p != q && p != 1 && q != 1 {
            return Err(PyValueError::new_err(format!("operands could not be broadcast together with shapes {x:?} {y:?}")));
        }
    }
    Ok(())
}

/// Zero-copy wrap of any buffer object (NumPy array, memoryview, …) of float64.
#[pyfunction]
fn asarray(obj: &Bound<'_, PyAny>) -> PyResult<NdArray> {
    if let Ok(x) = obj.cast::<NdArray>() {
        return Ok(wrap(x.get().a.clone()));
    }
    Ok(wrap(import_buffer(obj)?))
}

/// Fused multiply-add `a*b + c` in one pass, no temporaries (broadcasting).
#[pyfunction]
fn fma(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>) -> PyResult<NdArray> {
    let (a, b, c) = (operand(a)?, operand(b)?, operand(c)?);
    check_broadcast(&a, &b)?;
    check_broadcast(&a, &c)?;
    check_broadcast(&b, &c)?;
    Ok(wrap(py.detach(move || Array::zip3_with(&a, &b, &c, |x, y, z| x * y + z))))
}

#[pyfunction]
fn zeros(shape: Vec<usize>) -> NdArray {
    wrap(Array::zeros(&shape))
}
#[pyfunction]
fn ones(shape: Vec<usize>) -> NdArray {
    wrap(Array::ones(&shape))
}
#[pyfunction]
fn arange(n: usize) -> NdArray {
    wrap(Array::arange(n))
}
#[pyfunction]
fn linspace(start: f64, stop: f64, num: usize) -> NdArray {
    wrap(Array::linspace(start, stop, num))
}
/// (fresh system allocations, pooled reuses, fresh bytes) for the calling thread.
#[pyfunction]
fn pool_stats() -> (usize, usize, usize) {
    let s = ::numpre::pool_stats();
    (s.fresh_allocs, s.reused, s.fresh_bytes)
}
/// Which Apple/BLAS accelerations are active: (matmul_blas, vforce_math).
#[pyfunction]
fn backends() -> (bool, bool) {
    (::numpre::blas_enabled(), ::numpre::accel_enabled())
}
#[pyfunction]
fn reset_pool_stats() {
    ::numpre::reset_pool_stats()
}

#[pymodule]
fn numpre(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NdArray>()?;
    for f in [
        wrap_pyfunction!(asarray, m)?,
        wrap_pyfunction!(fma, m)?,
        wrap_pyfunction!(zeros, m)?,
        wrap_pyfunction!(ones, m)?,
        wrap_pyfunction!(arange, m)?,
        wrap_pyfunction!(linspace, m)?,
        wrap_pyfunction!(pool_stats, m)?,
        wrap_pyfunction!(reset_pool_stats, m)?,
        wrap_pyfunction!(backends, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
