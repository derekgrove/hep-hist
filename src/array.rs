//! An N-dimensional array of numbers as read from a file (nested JSON lists or a `.npy` entry), before it is
//! checked against the shape the axes give.

use crate::error::{invalid, Result};

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Numbers {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

/// Numbers in row-major order and their shape (empty for a single number).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Array {
    pub shape: Vec<usize>,
    pub numbers: Numbers,
}

impl Array {
    /// As floating-point numbers: integers are rounded to the nearest `f64` (exact up to 2^53).
    pub fn into_f64(self) -> Vec<f64> {
        match self.numbers {
            Numbers::Int(v) => v.into_iter().map(|x| x as f64).collect(),
            Numbers::Float(v) => v,
        }
    }

    /// As integers: floating-point numbers must be integral and within the `i64` range.
    pub fn into_i64(self, at: &str) -> Result<Vec<i64>> {
        match self.numbers {
            Numbers::Int(v) => Ok(v),
            Numbers::Float(v) => v
                .iter()
                .enumerate()
                .map(|(k, &x)| {
                    integer(x).ok_or_else(|| {
                        invalid(
                            at,
                            format!("number {k} is {x}, not an integer of an int storage (64-bit)"),
                        )
                    })
                })
                .collect(),
        }
    }
}

/// `x` as an `i64` if it is an integer from -2^63 to 2^63 (excluded), both exact in `f64`.
pub(crate) fn integer(x: f64) -> Option<i64> {
    let limit = -(i64::MIN as f64);
    (x.fract() == 0.0 && (-limit..limit).contains(&x)).then_some(x as i64)
}
