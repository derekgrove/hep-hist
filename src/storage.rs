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
        Some(match name {
            "int" => StorageType::Int,
            "double" => StorageType::Double,
            "weighted" => StorageType::Weighted,
            "mean" => StorageType::Mean,
            "weighted_mean" => StorageType::WeightedMean,
            _ => return None,
        })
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
        match (self, other) {
            (Storage::Empty(a), Storage::Empty(b)) => a == b,
            (Storage::Int { values: a }, Storage::Int { values: b }) => a == b,
            (Storage::Double { values: a }, Storage::Double { values: b }) => {
                slice_f64_eq_bits(a, b)
            }
            (
                Storage::Weighted {
                    values: av,
                    variances: ae,
                },
                Storage::Weighted {
                    values: bv,
                    variances: be,
                },
            ) => slice_f64_eq_bits(av, bv) && slice_f64_eq_bits(ae, be),
            (
                Storage::Mean {
                    counts: ac,
                    values: av,
                    variances: ae,
                },
                Storage::Mean {
                    counts: bc,
                    values: bv,
                    variances: be,
                },
            ) => {
                slice_f64_eq_bits(ac, bc) && slice_f64_eq_bits(av, bv) && slice_f64_eq_bits(ae, be)
            }
            (
                Storage::WeightedMean {
                    sum_of_weights: aw,
                    sum_of_weights_squared: aw2,
                    values: av,
                    variances: ae,
                },
                Storage::WeightedMean {
                    sum_of_weights: bw,
                    sum_of_weights_squared: bw2,
                    values: bv,
                    variances: be,
                },
            ) => {
                slice_f64_eq_bits(aw, bw)
                    && slice_f64_eq_bits(aw2, bw2)
                    && slice_f64_eq_bits(av, bv)
                    && slice_f64_eq_bits(ae, be)
            }
            _ => false,
        }
    }

    /// Each array with its schema key, in the order of `StorageType::keys`; none for an empty storage.
    pub fn arrays(&self) -> Vec<(&'static str, ArrayRef<'_>)> {
        use ArrayRef::Float;
        match self {
            Storage::Empty(_) => vec![],
            Storage::Int { values } => vec![("values", ArrayRef::Int(values))],
            Storage::Double { values } => vec![("values", Float(values))],
            Storage::Weighted { values, variances } => {
                vec![("values", Float(values)), ("variances", Float(variances))]
            }
            Storage::Mean {
                counts,
                values,
                variances,
            } => {
                vec![
                    ("counts", Float(counts)),
                    ("values", Float(values)),
                    ("variances", Float(variances)),
                ]
            }
            Storage::WeightedMean {
                sum_of_weights,
                sum_of_weights_squared,
                values,
                variances,
            } => vec![
                ("sum_of_weights", Float(sum_of_weights)),
                ("sum_of_weights_squared", Float(sum_of_weights_squared)),
                ("values", Float(values)),
                ("variances", Float(variances)),
            ],
        }
    }
}
