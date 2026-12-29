//! N-dimensional numeric arrays decoded from JSON or `.npy` entries, plus stride and cell-iteration helpers.

use crate::error::{invalid, Result};
use crate::storage::ArrayRef;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Numbers {
    Int(Vec<i64>),
    Float(Vec<f64>),
}

/// Row-major numeric values with their shape (empty for a scalar).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Array {
    pub shape: Vec<usize>,
    pub numbers: Numbers,
}

impl Numbers {
    pub fn as_ref(&self) -> ArrayRef<'_> {
        match self {
            Numbers::Int(v) => ArrayRef::Int(v),
            Numbers::Float(v) => ArrayRef::Float(v),
        }
    }

    /// Converts values to `f64`, rounding integers to the nearest `f64` (exact up to 2^53).
    pub fn into_f64(self) -> Vec<f64> {
        match self {
            Numbers::Int(v) => v.into_iter().map(|x| x as f64).collect(),
            Numbers::Float(v) => v,
        }
    }

    /// Converts values to `i64`, rejecting any float that is non-integral or outside `i64` range.
    pub fn into_i64(self, at: &str) -> Result<Vec<i64>> {
        match self {
            Numbers::Int(v) => Ok(v),
            Numbers::Float(v) => integers(v).map_err(|(k, x)| {
                let reason =
                    format!("number {k} is {x}, not an integer of an int storage (64-bit)");
                invalid(at, reason)
            }),
        }
    }

    /// Builds `Numbers` from `u64` values, falling back to `f64` if any value exceeds `i64::MAX` (which `int` storages
    /// will reject as out of range).
    pub fn from_u64(words: Vec<u64>) -> Numbers {
        if words.iter().all(|&w| w <= i64::MAX as u64) {
            Numbers::Int(words.into_iter().map(|w| w as i64).collect())
        } else {
            Numbers::Float(words.into_iter().map(|w| w as f64).collect())
        }
    }
}

/// Converts `x` to `i64` if it is an exact integer in `[-2^63, 2^63)` (both bounds are exact in `f64`).
pub(crate) fn integer(x: f64) -> Option<i64> {
    let limit = -(i64::MIN as f64);
    (x.fract() == 0.0 && (-limit..limit).contains(&x)).then_some(x as i64)
}

/// Converts all elements to `i64`, returning the index and value of the first element that cannot be converted.
pub(crate) fn integers(numbers: Vec<f64>) -> Result<Vec<i64>, (usize, f64)> {
    numbers
        .into_iter()
        .enumerate()
        .map(|(k, x)| integer(x).ok_or((k, x)))
        .collect()
}

/// Returns the total cell count for `shape` (`0` if any dimension is `0`, saturating at `usize::MAX` on overflow).
pub(crate) fn cell_count(shape: &[usize]) -> usize {
    shape.iter().fold(1usize, |n, &d| n.saturating_mul(d))
}

/// Computes row-major strides (last axis fastest), matching NumPy and UHI array layout.
pub(crate) fn row_major(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for d in (1..shape.len()).rev() {
        strides[d - 1] = strides[d].saturating_mul(shape[d]);
    }
    strides
}

/// Computes column-major strides (first axis fastest), matching Fortran and ROOT array layout.
pub(crate) fn column_major(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for d in 1..shape.len() {
        strides[d] = strides[d - 1].saturating_mul(shape[d - 1]);
    }
    strides
}

/// Visits every cell of `shape` in row-major order, passing its linear offset in a buffer laid out with `strides`
/// starting at `start`.
pub(crate) fn walk(
    shape: &[usize],
    strides: &[usize],
    start: usize,
    visit: &mut impl FnMut(usize),
) {
    match (shape, strides) {
        ([n], [stride]) => (0..*n).for_each(|i| visit(start + i * stride)),
        ([n, shape @ ..], [stride, strides @ ..]) if !shape.contains(&0) => {
            for i in 0..*n {
                walk(shape, strides, start + i * stride, visit);
            }
        }
        ([], _) => visit(start),
        _ => {}
    }
}

/// Gathers cells of `shape` in row-major order from `cells` using the layout given by `strides` and `start`.
pub(crate) fn gather<T: Copy>(
    cells: &[T],
    shape: &[usize],
    strides: &[usize],
    start: usize,
) -> Vec<T> {
    let mut out = Vec::with_capacity(cell_count(shape));
    walk(shape, strides, start, &mut |k| out.push(cells[k]));
    out
}
