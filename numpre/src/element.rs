//! Element types an `Array` can hold.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, Mul, Sub};

/// A plain numeric element: `Copy`, thread-safe, every bit pattern valid.
pub trait Element:
    Copy
    + Send
    + Sync
    + PartialOrd
    + Debug
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + AddAssign
{
    const ZERO: Self;
    const ONE: Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    /// Larger of two values (floats: IEEE maxNum, which vectorises to one instruction).
    fn maxv(self, o: Self) -> Self;
    /// Smaller of two values.
    fn minv(self, o: Self) -> Self;
}

/// Floating-point elements (adds transcendental functions).
pub trait Float: Element {
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn abs(self) -> Self;
    fn tanh(self) -> Self;
}

macro_rules! impl_element {
    ($($t:ty => $z:expr, $o:expr, $max:expr, $min:expr);*) => {$(
        impl Element for $t {
            const ZERO: Self = $z;
            const ONE: Self = $o;
            #[inline(always)] fn from_f64(v: f64) -> Self { v as $t }
            #[inline(always)] fn to_f64(self) -> f64 { self as f64 }
            #[inline(always)] fn maxv(self, o: Self) -> Self { $max(self, o) }
            #[inline(always)] fn minv(self, o: Self) -> Self { $min(self, o) }
        }
    )*};
}
// On ARM (Apple Silicon) IEEE maxNum/minNum is a single vector instruction
// (FMAXNM/FMINNM). On x86 it needs extra NaN fix-ups, so a compare+select is faster.
#[cfg(target_arch = "aarch64")]
mod fmm {
    #[inline(always)] pub fn max32(a: f32, b: f32) -> f32 { a.max(b) }
    #[inline(always)] pub fn min32(a: f32, b: f32) -> f32 { a.min(b) }
    #[inline(always)] pub fn max64(a: f64, b: f64) -> f64 { a.max(b) }
    #[inline(always)] pub fn min64(a: f64, b: f64) -> f64 { a.min(b) }
}
#[cfg(not(target_arch = "aarch64"))]
mod fmm {
    #[inline(always)] pub fn max32(a: f32, b: f32) -> f32 { if b > a { b } else { a } }
    #[inline(always)] pub fn min32(a: f32, b: f32) -> f32 { if b < a { b } else { a } }
    #[inline(always)] pub fn max64(a: f64, b: f64) -> f64 { if b > a { b } else { a } }
    #[inline(always)] pub fn min64(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
}

impl_element!(
    f32 => 0.0, 1.0, fmm::max32, fmm::min32;
    f64 => 0.0, 1.0, fmm::max64, fmm::min64;
    i32 => 0, 1, std::cmp::max, std::cmp::min;
    i64 => 0, 1, std::cmp::max, std::cmp::min;
    u8 => 0, 1, std::cmp::max, std::cmp::min
);

macro_rules! impl_float {
    ($($t:ty),*) => {$(
        impl Float for $t {
            #[inline(always)] fn sqrt(self) -> Self { <$t>::sqrt(self) }
            #[inline(always)] fn exp(self) -> Self { <$t>::exp(self) }
            #[inline(always)] fn ln(self) -> Self { <$t>::ln(self) }
            #[inline(always)] fn abs(self) -> Self { <$t>::abs(self) }
            #[inline(always)] fn tanh(self) -> Self { <$t>::tanh(self) }
        }
    )*};
}
impl_float!(f32, f64);
