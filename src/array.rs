//! An N-dimensional array of numbers as read from a file (nested JSON lists or a `.npy` entry), before it is
//! checked against the shape the axes give, and the walk over an array's cells that reordering them takes.

use crate::error::{invalid, Result};
use crate::storage::ArrayRef;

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

impl Numbers {
    pub fn as_ref(&self) -> ArrayRef<'_> {
        match self {
            Numbers::Int(v) => ArrayRef::Int(v),
            Numbers::Float(v) => ArrayRef::Float(v),
        }
    }

    /// As floating-point numbers: integers are rounded to the nearest `f64` (exact up to 2^53).
    pub fn into_f64(self) -> Vec<f64> {
        match self {
            Numbers::Int(v) => v.into_iter().map(|x| x as f64).collect(),
            Numbers::Float(v) => v,
        }
    }

    /// As integers: floating-point numbers must be integral and within the `i64` range.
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

    /// Unsigned integers. Beyond `i64` they are kept as the nearest `f64`, which an int storage then refuses as out
    /// of range.
    pub fn from_u64(words: Vec<u64>) -> Numbers {
        if words.iter().all(|&w| w <= i64::MAX as u64) {
            Numbers::Int(words.into_iter().map(|w| w as i64).collect())
        } else {
            Numbers::Float(words.into_iter().map(|w| w as f64).collect())
        }
    }
}

/// `x` as an `i64` if it is an integer from -2^63 to 2^63 (excluded), both exact in `f64`.
pub(crate) fn integer(x: f64) -> Option<i64> {
    let limit = -(i64::MIN as f64);
    (x.fract() == 0.0 && (-limit..limit).contains(&x)).then_some(x as i64)
}

/// The numbers as integers (in the same memory), or the first that is none and its index.
pub(crate) fn integers(numbers: Vec<f64>) -> Result<Vec<i64>, (usize, f64)> {
    let integers = numbers.into_iter().enumerate();
    integers.map(|(k, x)| integer(x).ok_or((k, x))).collect()
}

/// The cells of an array of this shape: 0 when a length is, whatever the others, and `usize::MAX` for more than that.
pub(crate) fn cell_count(shape: &[usize]) -> usize {
    shape.iter().fold(1usize, |n, &d| n.saturating_mul(d))
}

/// The distance between neighbours along each axis in row-major order (the last axis fastest), as NumPy and UHI
/// lay out an array.
pub(crate) fn row_major(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for d in (1..shape.len()).rev() {
        strides[d - 1] = strides[d].saturating_mul(shape[d]);
    }
    strides
}

/// The distance between neighbours along each axis with the first axis fastest, as Fortran and ROOT lay out an
/// array.
pub(crate) fn column_major(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for d in 1..shape.len() {
        strides[d] = strides[d - 1].saturating_mul(shape[d - 1]);
    }
    strides
}

/// Calls `visit` for every index of an array of this shape, in row-major order, with the position it has in a buffer
/// where neighbours along each axis are `strides` apart and the first cell is at `start`.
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

/// The cells of an array of this shape in row-major order, out of a buffer laid out as [`walk`] takes it.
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
