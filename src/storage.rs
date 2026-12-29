//! The five UHI storage types.
//!
//! Every storage array holds one value per histogram cell, including flow bins, in row-major order (last axis
//! fastest, matching NumPy and `boost-histogram` with `flow=True`).

use crate::metadata::slice_f64_eq_bits;

/// Storage type tag without bin data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageType {
    Int,
    Double,
    Weighted,
    Mean,
    WeightedMean,
}

impl StorageType {
    /// Returns the schema `type` name: `"int"`, `"double"`, `"weighted"`, `"mean"`, or `"weighted_mean"`.
    pub fn name(self) -> &'static str {
        match self {
            StorageType::Int => "int",
            StorageType::Double => "double",
            StorageType::Weighted => "weighted",
            StorageType::Mean => "mean",
            StorageType::WeightedMean => "weighted_mean",
        }
    }

    /// Returns the schema array keys for this storage type in canonical order.
    pub fn keys(self) -> &'static [&'static str] {
        match self {
            StorageType::Int | StorageType::Double => &["values"],
            StorageType::Weighted => &["values", "variances"],
            StorageType::Mean => &["counts", "values", "variances"],
            StorageType::WeightedMean => &[
                "sum_of_weights",
                "sum_of_weights_squared",
                "values",
                "variances",
            ],
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<StorageType> {
        use StorageType::*;
        [Int, Double, Weighted, Mean, WeightedMean]
            .into_iter()
            .find(|t| t.name() == name)
    }

    /// Returns the default value for an unfilled cell in array `key`: `NaN` for `weighted_mean.variances` (matching
    /// `boost-histogram`), and `0.0` otherwise.
    pub(crate) fn empty_cell(self, key: &str) -> f64 {
        if self == StorageType::WeightedMean && key == "variances" {
            f64::NAN
        } else {
            0.0
        }
    }
}

/// Bin storage for a histogram.
///
/// - `Mean` matches `boost-histogram`'s `Mean` profile storage: per-cell fill `counts`, sample means (`values`), and
///   sample `variances` (sum of squared deviations divided by `counts - 1`).
/// - `WeightedMean` matches `WeightedMean`: `sum_of_weights`, `sum_of_weights_squared`, weighted means (`values`), and
///   weighted `variances` (weighted sum of squared deviations divided by `sum_of_weights - sum_of_weights_squared /
///   sum_of_weights`, or `NaN` for an empty cell).
#[derive(Debug, Clone, PartialEq)]
pub enum Storage {
    /// Metadata-only storage carrying only its type and no bin arrays; accessors return zeros.
    Empty(StorageType),
    Int {
        values: Vec<i64>,
    },
    Double {
        values: Vec<f64>,
    },
    Weighted {
        values: Vec<f64>,
        variances: Vec<f64>,
    },
    Mean {
        counts: Vec<f64>,
        values: Vec<f64>,
        variances: Vec<f64>,
    },
    WeightedMean {
        sum_of_weights: Vec<f64>,
        sum_of_weights_squared: Vec<f64>,
        values: Vec<f64>,
        variances: Vec<f64>,
    },
}

/// Borrowed reference to a single storage array.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ArrayRef<'a> {
    Int(&'a [i64]),
    Float(&'a [f64]),
}

/// Mutable reference to a single storage array.
pub(crate) enum ArrayMut<'a> {
    Int(&'a mut Vec<i64>),
    Float(&'a mut Vec<f64>),
}

impl ArrayRef<'_> {
    pub fn len(&self) -> usize {
        match self {
            ArrayRef::Int(a) => a.len(),
            ArrayRef::Float(a) => a.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn eq_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (ArrayRef::Float(a), ArrayRef::Float(b)) => slice_f64_eq_bits(a, b),
            _ => self == other,
        }
    }

    /// Appends all values to `out` as 8-byte little-endian integers or floats.
    pub(crate) fn write_le_bytes(&self, out: &mut Vec<u8>) {
        out.reserve(8 * self.len());
        match self {
            ArrayRef::Int(a) => a.iter().for_each(|x| out.extend(x.to_le_bytes())),
            ArrayRef::Float(a) => a.iter().for_each(|x| out.extend(x.to_le_bytes())),
        }
    }
}

/// Returns `(key, array)` pairs for a storage in schema order, wrapped in `$array` (`ArrayRef` or `ArrayMut`).
macro_rules! arrays_of {
    ($storage:expr, $array:ident) => {
        match $storage {
            Storage::Empty(_) => vec![],
            Storage::Int { values } => vec![("values", $array::Int(values))],
            Storage::Double { values } => vec![("values", $array::Float(values))],
            Storage::Weighted { values, variances } => vec![
                ("values", $array::Float(values)),
                ("variances", $array::Float(variances)),
            ],
            Storage::Mean {
                counts,
                values,
                variances,
            } => vec![
                ("counts", $array::Float(counts)),
                ("values", $array::Float(values)),
                ("variances", $array::Float(variances)),
            ],
            Storage::WeightedMean {
                sum_of_weights,
                sum_of_weights_squared,
                values,
                variances,
            } => vec![
                ("sum_of_weights", $array::Float(sum_of_weights)),
                (
                    "sum_of_weights_squared",
                    $array::Float(sum_of_weights_squared),
                ),
                ("values", $array::Float(values)),
                ("variances", $array::Float(variances)),
            ],
        }
    };
}

impl Storage {
    /// Creates a zero-initialized storage of `cells` cells (`variances` are `NaN` for `WeightedMean`, matching
    /// `boost-histogram`).
    pub fn zeros(storage_type: StorageType, cells: usize) -> Storage {
        let zeros = || vec![0.0; cells];
        match storage_type {
            StorageType::Int => Storage::Int {
                values: vec![0; cells],
            },
            StorageType::Double => Storage::Double { values: zeros() },
            StorageType::Weighted => Storage::Weighted {
                values: zeros(),
                variances: zeros(),
            },
            StorageType::Mean => Storage::Mean {
                counts: zeros(),
                values: zeros(),
                variances: zeros(),
            },
            StorageType::WeightedMean => Storage::WeightedMean {
                sum_of_weights: zeros(),
                sum_of_weights_squared: zeros(),
                values: zeros(),
                variances: vec![f64::NAN; cells],
            },
        }
    }

    pub fn storage_type(&self) -> StorageType {
        match self {
            Storage::Empty(t) => *t,
            Storage::Int { .. } => StorageType::Int,
            Storage::Double { .. } => StorageType::Double,
            Storage::Weighted { .. } => StorageType::Weighted,
            Storage::Mean { .. } => StorageType::Mean,
            Storage::WeightedMean { .. } => StorageType::WeightedMean,
        }
    }

    /// Whether this is [`Storage::Empty`] (metadata-only, holding no bin arrays).
    pub fn is_empty(&self) -> bool {
        matches!(self, Storage::Empty(_))
    }

    /// Turns [`Storage::Empty`] into [`Storage::zeros`] of `cells` cells; returns a dense storage unchanged.
    pub fn into_dense(self, cells: usize) -> Storage {
        match self {
            Storage::Empty(t) => Storage::zeros(t, cells),
            dense => dense,
        }
    }

    /// Bit-exact equality: all `NaN` floats compare equal and non-NaN floats are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        self.storage_type() == other.storage_type()
            && self.is_empty() == other.is_empty()
            && self
                .arrays()
                .iter()
                .zip(other.arrays())
                .all(|((_, a), (_, b))| a.eq_bits(&b))
    }

    /// Returns each storage array paired with its schema key in `StorageType::keys` order (empty for
    /// [`Storage::Empty`]).
    pub fn arrays(&self) -> Vec<(&'static str, ArrayRef<'_>)> {
        arrays_of!(self, ArrayRef)
    }

    /// Mutable counterpart to [`Storage::arrays`].
    pub(crate) fn arrays_mut(&mut self) -> Vec<(&'static str, ArrayMut<'_>)> {
        arrays_of!(self, ArrayMut)
    }
}

/// Computes the Bessel-corrected denominator `Σw - Σw² / Σw` for a `weighted_mean` cell.
///
/// Uses `(w * w - w2) / w` when `w * w` is finite so that a single fill (`w2 == w * w`) evaluates to exact `0.0`
/// without rounding noise for non-dyadic weights.
pub(crate) fn weighted_denominator(w: f64, w2: f64) -> f64 {
    let ww = w * w;
    if w == 0.0 {
        0.0
    } else if ww.is_finite() {
        (ww - w2) / w
    } else {
        w - w2 / w
    }
}

/// Recovers the sum of squared deviations from a profile cell's `variance` and `denominator` (`counts - 1` for `mean`,
/// or [`weighted_denominator`] for `weighted_mean`).
///
/// Returns `0.0` when `denominator <= 0.0` or either input is non-finite so a single fill has zero deviation and
/// non-finite variances do not poison merged cells.
pub(crate) fn deviations(variance: f64, denominator: f64) -> f64 {
    if variance.is_finite() && denominator > 0.0 && denominator.is_finite() {
        variance * denominator
    } else {
        0.0
    }
}
