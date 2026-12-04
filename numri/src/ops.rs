//! Operator overloading: `&a + &b`, `&a * 2.0`, `a += &b`, `a *= 3.0`.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::array::Array;
use crate::element::Element;

macro_rules! binop {
    ($Tr:ident, $m:ident, $TrA:ident, $ma:ident, $op:tt) => {
        impl<T: Element> $Tr<&Array<T>> for &Array<T> {
            type Output = Array<T>;
            fn $m(self, rhs: &Array<T>) -> Array<T> {
                Array::zip_with(self, rhs, |a, b| a $op b)
            }
        }
        impl<T: Element> $Tr<T> for &Array<T> {
            type Output = Array<T>;
            fn $m(self, rhs: T) -> Array<T> {
                self.map(move |a| a $op rhs)
            }
        }
        /// Consuming form reuses `self`'s buffer when it is uniquely owned.
        impl<T: Element> $Tr<&Array<T>> for Array<T> {
            type Output = Array<T>;
            fn $m(mut self, rhs: &Array<T>) -> Array<T> {
                if crate::array::broadcast_shapes(&self.shape, &rhs.shape) == self.shape {
                    self.zip_mut_with(rhs, |a, b| a $op b);
                    self
                } else {
                    Array::zip_with(&self, rhs, |a, b| a $op b)
                }
            }
        }
        impl<T: Element> $Tr<T> for Array<T> {
            type Output = Array<T>;
            fn $m(mut self, rhs: T) -> Array<T> {
                self.map_inplace(move |a| a $op rhs);
                self
            }
        }
        impl<T: Element> $TrA<&Array<T>> for Array<T> {
            fn $ma(&mut self, rhs: &Array<T>) {
                self.zip_mut_with(rhs, |a, b| a $op b)
            }
        }
        impl<T: Element> $TrA<T> for Array<T> {
            fn $ma(&mut self, rhs: T) {
                self.map_inplace(move |a| a $op rhs)
            }
        }
    };
}

binop!(Add, add, AddAssign, add_assign, +);
binop!(Sub, sub, SubAssign, sub_assign, -);
binop!(Mul, mul, MulAssign, mul_assign, *);
binop!(Div, div, DivAssign, div_assign, /);

impl<T: Element> Neg for &Array<T> {
    type Output = Array<T>;
    fn neg(self) -> Array<T> {
        self.map(|a| T::ZERO - a)
    }
}
