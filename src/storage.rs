//! The five storage types of the schema.
//!
//! Every array holds one number per cell of the histogram, flow bins included, in row-major order: the last axis
//! varies fastest, as NumPy lays out the arrays `hist` and `boost-histogram` return with `flow=True`.

use crate::metadata::slice_f64_eq_bits;

/// A storage type, without its data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageType {
    Int,
    Double,
    Weighted,
    Mean,
    WeightedMean,
}

impl StorageType {
    /// The schema's `type`: `int`, `double`, `weighted`, `mean` or `weighted_mean`.
    pub fn name(self) -> &'static str {
        match self {
            StorageType::Int => "int",
            StorageType::Double => "double",
            StorageType::Weighted => "weighted",
            StorageType::Mean => "mean",
            StorageType::WeightedMean => "weighted_mean",
        }
    }

    /// The schema's keys of this type's arrays, in the schema's order.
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

    /// What the array `key` holds in a cell without fills: 0, but NaN for the `variances` of a `weighted_mean`
    /// storage, as boost-histogram gives them.
    pub(crate) fn empty_cell(self, key: &str) -> f64 {
        if self == StorageType::WeightedMean && key == "variances" {
            f64::NAN
        } else {
            0.0
        }
    }
}

/// The bins of a histogram.
///
/// `mean` is boost-histogram's `Mean` storage (a profile): per cell the number of fills `counts`, the mean of the
/// samples `values`, and their sample variance `variances` (the sum of squared deviations over `counts - 1`).
/// `weighted_mean` is its `WeightedMean`: the sums of weights and of squared weights, the weighted mean, and the
/// weighted variance (the weighted sum of squared deviations over `sum_of_weights - sum_of_weights_squared /
/// sum_of_weights`, NaN for an empty cell).
#[derive(Debug, Clone, PartialEq)]
pub enum Storage {
    /// A storage with its type only and no bins (metadata-only): reading the values gives zeros.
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

/// One array of a storage, borrowed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ArrayRef<'a> {
    Int(&'a [i64]),
    Float(&'a [f64]),
}

/// One array of a storage, to fill in.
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

    /// Appends the numbers to `out`, 8 little-endian bytes each.
    pub(crate) fn write_le_bytes(&self, out: &mut Vec<u8>) {
        out.reserve(8 * self.len());
        match self {
            ArrayRef::Int(a) => a.iter().for_each(|x| out.extend(x.to_le_bytes())),
            ArrayRef::Float(a) => a.iter().for_each(|x| out.extend(x.to_le_bytes())),
        }
    }
}

/// The arrays of a borrowed storage under their schema keys, each as an `$array` (`ArrayRef` or `ArrayMut`).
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
    /// `cells` zeros of this type (a `weighted_mean` storage's `variances` are NaN, as boost-histogram's are for
    /// an empty cell).
    pub fn zeros(storage_type: StorageType, cells: usize) -> Storage {
        let z = || vec![0.0; cells];
        match storage_type {
            StorageType::Int => Storage::Int {
                values: vec![0; cells],
            },
            StorageType::Double => Storage::Double { values: z() },
            StorageType::Weighted => Storage::Weighted {
                values: z(),
                variances: z(),
            },
            StorageType::Mean => Storage::Mean {
                counts: z(),
                values: z(),
                variances: z(),
            },
            StorageType::WeightedMean => Storage::WeightedMean {
                sum_of_weights: z(),
                sum_of_weights_squared: z(),
                values: z(),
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

    /// Each array with its schema key, in the order of `StorageType::keys`; none for an empty storage.
    pub fn arrays(&self) -> Vec<(&'static str, ArrayRef<'_>)> {
        arrays_of!(self, ArrayRef)
    }

    /// As [`arrays`](Storage::arrays), to fill in.
    pub(crate) fn arrays_mut(&mut self) -> Vec<(&'static str, ArrayMut<'_>)> {
        arrays_of!(self, ArrayMut)
    }
}

/// What a `weighted_mean` cell's sum of squared deviations is divided by to give its variance: `Σw - Σw² / Σw`,
/// computed as `(w * w - w2) / w` so that a single fill (`w2 == w * w`) gives exactly 0 instead of the rounding noise
/// of non-dyadic weights.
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

/// The sum of squared deviations of a profile's cell from its variance, whose `denominator` is `counts - 1` (`mean`)
/// or [`weighted_denominator`] (`weighted_mean`). Where that is not positive or either is not finite it is 0: one
/// fill does not deviate from its own mean, and a non-finite variance must not spread to the cells it is added to.
pub(crate) fn deviations(variance: f64, denominator: f64) -> f64 {
    if variance.is_finite() && denominator > 0.0 && denominator.is_finite() {
        variance * denominator
    } else {
        0.0
    }
}
