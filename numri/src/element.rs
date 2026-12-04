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
}

/// Floating-point elements (adds transcendental functions).
pub trait Float: Element {
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn abs(self) -> Self;
}

macro_rules! impl_element {
    ($($t:ty => $z:expr, $o:expr);*) => {$(
        impl Element for $t {
            const ZERO: Self = $z;
            const ONE: Self = $o;
            #[inline(always)] fn from_f64(v: f64) -> Self { v as $t }
            #[inline(always)] fn to_f64(self) -> f64 { self as f64 }
        }
    )*};
}
impl_element!(f32 => 0.0, 1.0; f64 => 0.0, 1.0; i32 => 0, 1; i64 => 0, 1; u8 => 0, 1);

macro_rules! impl_float {
    ($($t:ty),*) => {$(
        impl Float for $t {
            #[inline(always)] fn sqrt(self) -> Self { <$t>::sqrt(self) }
            #[inline(always)] fn exp(self) -> Self { <$t>::exp(self) }
            #[inline(always)] fn ln(self) -> Self { <$t>::ln(self) }
            #[inline(always)] fn abs(self) -> Self { <$t>::abs(self) }
        }
    )*};
}
impl_float!(f32, f64);
