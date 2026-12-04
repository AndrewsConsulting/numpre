//! # numri — NumPy-style n-d arrays, native to Rust
//!
//! ```
//! use numri::{Array, Sl};
//! let a = Array::<f64>::arange(12).reshape(&[3, 4]);   // zero-copy reshape
//! let col = a.slice(&[Sl::All, Sl::Index(1)]);         // view, no copy
//! assert_eq!(col.to_vec(), vec![1.0, 5.0, 9.0]);
//! let b = &a * &Array::from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]); // broadcasting
//! let fused = Array::zip3_with(&a, &b, &a, |x, y, z| x * y + z); // one pass, no temporaries
//! assert_eq!(fused.shape(), &[3, 4]);
//! assert!(col.shares_memory(&a));
//! ```

pub mod array;
pub mod element;
mod kernel;
mod linalg;
mod ops;
mod reduce;
pub mod storage;

pub use array::{Array, Sl};
pub use element::{Element, Float};
pub use storage::{pool_stats, reset_pool_stats, trim_pool, PoolStats, Storage};
