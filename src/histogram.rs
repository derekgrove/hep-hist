//! Core [`Histogram`] type: axes, storage, metadata, writer info, slicing, and merging.

use crate::array::{cell_count, row_major, walk};
use crate::axis::Axis;
use crate::error::{invalid, join, Result};
use crate::metadata::{
    check_keys, metadata_eq_bits, set_info, text, writer_info_eq_bits, Metadata, MetadataValue,
    WriterInfo,
};
use crate::storage::{deviations, weighted_denominator, ArrayMut, ArrayRef, Storage, StorageType};

/// Maximum number of cells (flow bins included) allowed in a histogram: 2^28 (2 GiB for one `f64` array).
///
/// Files describing larger histograms are rejected before allocating storage. This also caps the total number of
/// dense elements expanded across all sparse storages in a single file (see crate-level "What reading allocates").
pub const MAX_CELLS: usize = 1 << 28;

/// Maximum number of axes allowed in a histogram: 64 (matching NumPy 2's dimension limit).
pub const MAX_AXES: usize = 64;

/// Library name recorded in `writer_info` by this crate.
pub const WRITER: &str = "hep-hist";

/// A UHI histogram with any number of axes (0 axes = 1 scalar cell).
///
/// Storage arrays hold all cells, including flow bins, in row-major order (last axis fastest) with shape
/// `shape(true)`. Calling `values(false)` or `variances(false)` strips flow bins, matching `hist`'s `h.values()`.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub axes: Vec<Axis>,
    pub storage: Storage,
    pub metadata: Metadata,
    pub writer_info: WriterInfo,
}

impl Histogram {
    /// Creates and validates a histogram, recording this crate and version in `writer_info`
    /// (`{"hep-hist": {"version": "0.3.0"}}`) as required by the UHI specification.
    pub fn new(axes: Vec<Axis>, storage: Storage) -> Result<Histogram> {
        let h = Histogram {
            axes,
            storage,
            metadata: Metadata::new(),
            writer_info: WriterInfo::new(),
        }
        .with_writer_info(WRITER, "version", env!("CARGO_PKG_VERSION"));
        h.validate()?;
        Ok(h)
    }

    /// Creates a zero-initialized histogram for `axes` and `storage_type` (see [`Storage::zeros`]).
    pub fn zeros(axes: Vec<Axis>, storage_type: StorageType) -> Result<Histogram> {
        let cells = checked_cells("axes", &axes)?;
        Histogram::new(axes, Storage::zeros(storage_type, cells))
    }

    /// Sets `metadata[key] = value` (`hist` reads `name` and `label`).
    pub fn with_metadata(mut self, key: &str, value: impl Into<MetadataValue>) -> Self {
        self.metadata.insert(key.to_string(), value.into());
        self
    }

    /// Sets `writer_info[library][key] = value`.
    pub fn with_writer_info(
        mut self,
        library: &str,
        key: &str,
        value: impl Into<MetadataValue>,
    ) -> Self {
        set_info(&mut self.writer_info, library, key, value);
        self
    }

    /// The `metadata["name"]` string, if present.
    pub fn name(&self) -> Option<&str> {
        text(&self.metadata, "name")
    }

    /// The `metadata["label"]` string, if present.
    pub fn label(&self) -> Option<&str> {
        text(&self.metadata, "label")
    }

    /// Validates every axis ([`Axis::validate`]), axis count (`<= MAX_AXES`), total cell count (`<= MAX_CELLS`),
    /// storage array lengths, and non-empty metadata keys.
    pub fn validate(&self) -> Result<()> {
        if self.axes.len() > MAX_AXES {
            return Err(invalid(
                "axes",
                format!("{} axes (at most {MAX_AXES})", self.axes.len()),
            ));
        }
        for (i, axis) in self.axes.iter().enumerate() {
            axis.check().map_err(|e| e.within(&format!("axes[{i}]")))?;
        }
        let cells = checked_cells("axes", &self.axes)?;
        for (key, array) in self.storage.arrays() {
            if array.len() != cells {
                return Err(invalid(
                    join("storage", key),
                    format!(
                        "{} numbers for the {cells} cells of shape {:?} (flow bins included)",
                        array.len(),
                        self.shape(true)
                    ),
                ));
            }
        }
        check_keys(&self.metadata, &self.writer_info)
    }

    /// Returns the length along each axis: storage extents (bins + flow) when `flow` is `true`, or bin counts alone
    /// when `flow` is `false`.
    pub fn shape(&self, flow: bool) -> Vec<usize> {
        self.axes
            .iter()
            .map(|a| if flow { a.extent() } else { a.bins() })
            .collect()
    }

    /// Returns the total number of cells, with or without flow bins (`1` for a 0D histogram, `0` if any axis has
    /// length `0`, saturating at `usize::MAX` on overflow).
    pub fn cells(&self, flow: bool) -> usize {
        cell_count(&self.shape(flow))
    }

    /// Returns the flat storage index for multi-dimensional `index` (one entry per axis).
    ///
    /// When `flow` is `true`, `0` addresses an axis's underflow bin (if enabled); when `flow` is `false`, `0`
    /// addresses its first non-flow bin. Returns `None` if `index.len() != self.axes.len()` or any coordinate is out
    /// of bounds.
    pub fn position(&self, index: &[usize], flow: bool) -> Option<usize> {
        if index.len() != self.axes.len() {
            return None;
        }
        let mut position = 0usize;
        for (axis, &i) in self.axes.iter().zip(index) {
            let (length, first) = if flow {
                (axis.extent(), 0)
            } else {
                (axis.bins(), axis.underflow() as usize)
            };
            if i >= length {
                return None;
            }
            position = position
                .checked_mul(axis.extent())?
                .checked_add(first + i)?;
        }
        Some(position)
    }

    /// Extracts cells from `array` (length `cells(true)`, flow bins included), stripping flow bins when `flow` is
    /// `false` (matching `hist`'s `values(flow=False)`).
    ///
    /// # Panics
    ///
    /// Panics if `array.len() != self.cells(true)`.
    pub fn select<T: Copy>(&self, array: &[T], flow: bool) -> Vec<T> {
        assert_eq!(
            array.len(),
            self.cells(true),
            "one number per cell, flow bins included"
        );
        let has_flow = |a: &Axis| a.underflow() || a.overflow();
        let last = self.axes.iter().rposition(has_flow);
        let (Some(last), false) = (last, flow) else {
            return array.to_vec();
        };
        let bins = self.shape(false);
        if bins.contains(&0) {
            return Vec::new();
        }
        let strides = row_major(&self.shape(true));
        let first_bin = |(a, stride): (&Axis, &usize)| a.underflow() as usize * stride;
        let start = self.axes.iter().zip(&strides).map(first_bin).sum();
        // Cells from the last axis with flow bins onward form contiguous runs.
        let run = bins[last] * strides[last];
        let mut out = Vec::with_capacity(cell_count(&bins));
        walk(&bins[..last], &strides[..last], start, &mut |k| {
            out.extend_from_slice(&array[k..k + run])
        });
        out
    }

    /// Returns storage array `key` as `Vec<f64>` if present for this storage type (allocating defaults for
    /// [`Storage::Empty`]).
    fn array(&self, key: &str, flow: bool) -> Option<Vec<f64>> {
        let storage_type = self.storage.storage_type();
        if self.storage.is_empty() {
            let has_key = storage_type.keys().contains(&key);
            return has_key.then(|| vec![storage_type.empty_cell(key); self.cells(flow)]);
        }
        let arrays = self.storage.arrays();
        Some(match arrays.iter().find(|(k, _)| *k == key)?.1 {
            ArrayRef::Int(a) => self.select(a, flow).iter().map(|&v| v as f64).collect(),
            ArrayRef::Float(a) => self.select(a, flow),
        })
    }

    /// The values: the counts of an `int` storage (as `f64`), the values of the others (the means of a `mean` or
    /// `weighted_mean` storage), zeros for an empty storage.
    ///
    /// # Panics
    ///
    /// If the storage is not [`Storage::Empty`] and its `values` array does not hold `cells(true)` numbers.
    pub fn values(&self, flow: bool) -> Vec<f64> {
        self.array("values", flow)
            .expect("every storage type has values")
    }

    /// The `variances` array of a `weighted`, `mean` or `weighted_mean` storage (zeros when it is empty, NaN for
    /// an empty `weighted_mean`); `None` for `int` and `double`, which store none.
    ///
    /// # Panics
    ///
    /// If the storage is not [`Storage::Empty`] and its `variances` array does not hold `cells(true)` numbers.
    pub fn variances(&self, flow: bool) -> Option<Vec<f64>> {
        self.array("variances", flow)
    }

    /// The exact `i64` values of an `int` storage (zeros when it is empty); `None` for other storage types.
    ///
    /// # Panics
    ///
    /// If the storage is [`Storage::Int`] and its `values` array does not hold `cells(true)` numbers.
    pub fn int_values(&self, flow: bool) -> Option<Vec<i64>> {
        match &self.storage {
            Storage::Empty(StorageType::Int) => Some(vec![0; self.cells(flow)]),
            Storage::Int { values } => Some(self.select(values, flow)),
            _ => None,
        }
    }

    /// The `counts` array of a `mean` storage (zeros when it is empty); `None` for other storage types.
    ///
    /// # Panics
    ///
    /// If the storage is [`Storage::Mean`] and its `counts` array does not hold `cells(true)` numbers.
    pub fn counts(&self, flow: bool) -> Option<Vec<f64>> {
        self.array("counts", flow)
    }

    /// The `sum_of_weights` array of a `weighted_mean` storage (zeros when it is empty); `None` for other storage
    /// types.
    ///
    /// # Panics
    ///
    /// If the storage is [`Storage::WeightedMean`] and its `sum_of_weights` array does not hold `cells(true)` numbers.
    pub fn sum_of_weights(&self, flow: bool) -> Option<Vec<f64>> {
        self.array("sum_of_weights", flow)
    }

    /// The `sum_of_weights_squared` array of a `weighted_mean` storage (zeros when it is empty); `None` for other
    /// storage types.
    ///
    /// # Panics
    ///
    /// If the storage is [`Storage::WeightedMean`] and its `sum_of_weights_squared` array does not hold `cells(true)`
    /// numbers.
    pub fn sum_of_weights_squared(&self, flow: bool) -> Option<Vec<f64>> {
        self.array("sum_of_weights_squared", flow)
    }

    /// Bit-exact equality of axes, storage, `metadata`, and `writer_info`: all `NaN` floats compare equal and non-NaN
    /// floats are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        self.axes.len() == other.axes.len()
            && self.axes.iter().zip(&other.axes).all(|(a, b)| a.eq_bits(b))
            && self.storage.eq_bits(&other.storage)
            && metadata_eq_bits(&self.metadata, &other.metadata)
            && writer_info_eq_bits(&self.writer_info, &other.writer_info)
    }

    /// Adds two histograms bin-by-bin, following UHI's `uhi.io.ops.add`. Equivalent to
    /// `Histogram::merge([self, other])`: axes (ignoring axis `metadata` and `writer_info`) and storage types must
    /// match, [`Storage::Empty`] counts as zero, and `self`'s axes, `metadata`, and `writer_info` are kept.
    pub fn add(&self, other: &Histogram) -> Result<Histogram> {
        Histogram::merge([self, other])
    }

    /// Merges one or more histograms bin-by-bin, following UHI's `uhi.io.ops.add`. Every histogram is validated; all
    /// must have identical axis kinds (ignoring axis `metadata` and `writer_info`) and the same [`StorageType`].
    /// [`Storage::Empty`] counts as zero (returning [`Storage::Empty`] when every input is empty); `int` addition is
    /// checked against overflow; `mean` and `weighted_mean` combine via the parallel-variance formulas. The result
    /// keeps the first histogram's axes, `metadata`, and `writer_info`.
    pub fn merge<'a>(histograms: impl IntoIterator<Item = &'a Histogram>) -> Result<Histogram> {
        let mut histograms = histograms.into_iter();
        let Some(first) = histograms.next() else {
            return Err(invalid(
                "histograms",
                "cannot merge an empty list of histograms",
            ));
        };
        first.validate()?;
        let storage_type = first.storage.storage_type();
        let mut merged = first.clone();
        for (i, h) in (1..).zip(histograms) {
            h.validate()?;
            if h.storage.storage_type() != storage_type {
                return Err(invalid(
                    "storage",
                    format!(
                        "histogram {i} has storage type {}, expected {}",
                        h.storage.storage_type().name(),
                        storage_type.name()
                    ),
                ));
            }
            let kinds = |h: &'a Histogram| h.axes.iter().map(|a| &a.kind);
            if !kinds(h).eq(kinds(first)) {
                return Err(invalid(
                    "axes",
                    format!("histogram {i} has axes that do not match histogram 0"),
                ));
            }
            if merged.storage.is_empty() {
                merged.storage = h.storage.clone();
            } else if !h.storage.is_empty() {
                add_storage(&mut merged.storage, &h.storage)?;
            }
        }
        Ok(merged)
    }
}

/// Adds cells of `other` into `sum` in place (same storage type and length, neither [`Storage::Empty`]).
fn add_storage(sum: &mut Storage, other: &Storage) -> Result<()> {
    match (sum, other) {
        (
            Storage::Mean {
                counts,
                values,
                variances,
            },
            Storage::Mean {
                counts: other_counts,
                values: other_values,
                variances: other_variances,
            },
        ) => merge_means(
            [counts, values, variances],
            [other_counts, other_values, other_variances],
        ),
        (
            Storage::WeightedMean {
                sum_of_weights,
                sum_of_weights_squared,
                values,
                variances,
            },
            Storage::WeightedMean {
                sum_of_weights: other_weights,
                sum_of_weights_squared: other_squares,
                values: other_values,
                variances: other_variances,
            },
        ) => merge_weighted_means(
            [sum_of_weights, sum_of_weights_squared, values, variances],
            [other_weights, other_squares, other_values, other_variances],
        ),
        (sum, other) => {
            for ((_, sum), (_, other)) in sum.arrays_mut().into_iter().zip(other.arrays()) {
                match (sum, other) {
                    (ArrayMut::Int(sum), ArrayRef::Int(other)) => {
                        for (k, (x, &y)) in sum.iter_mut().zip(other).enumerate() {
                            *x = x.checked_add(y).ok_or_else(|| {
                                invalid(
                                    format!("storage.values[{k}]"),
                                    format!("integer overflow adding {x} and {y}"),
                                )
                            })?;
                        }
                    }
                    (ArrayMut::Float(sum), ArrayRef::Float(other)) => {
                        sum.iter_mut().zip(other).for_each(|(x, y)| *x += y)
                    }
                    _ => unreachable!("storages of one type"),
                }
            }
        }
    }
    Ok(())
}

/// Running moments for a single profile cell: weight (or count), mean, and sum of squared deviations.
struct Moments {
    weight: f64,
    mean: f64,
    deviations: f64,
}

impl Moments {
    /// Constructs moments from a `mean` storage cell.
    fn counted(weight: f64, mean: f64, variance: f64) -> Moments {
        let deviations = if weight > 1.0 && variance.is_finite() {
            variance * (weight - 1.0)
        } else {
            0.0
        };
        Moments {
            weight,
            mean,
            deviations,
        }
    }

    /// Constructs moments from a `weighted_mean` storage cell.
    fn weighted(weight: f64, squares: f64, mean: f64, variance: f64) -> Moments {
        Moments {
            weight,
            mean,
            deviations: deviations(variance, weighted_denominator(weight, squares)),
        }
    }

    /// Combines two profile cells using the Chan/West parallel-variance formula.
    fn merge(self, other: Moments) -> Moments {
        let (a, b, weight) = (self.weight, other.weight, self.weight + other.weight);
        let mean = if weight == 0.0 {
            0.0
        } else if b == 0.0 {
            self.mean
        } else if a == 0.0 {
            other.mean
        } else {
            (a * self.mean + b * other.mean) / weight
        };
        let between = if a != 0.0 && b != 0.0 && weight != 0.0 {
            (self.mean - other.mean).powi(2) * a * b / weight
        } else {
            0.0
        };
        Moments {
            weight,
            mean,
            deviations: self.deviations + other.deviations + between,
        }
    }
}

// Keep these loops in separate functions; inlining them inside `add_storage`'s match causes LLVM to generate ~2x
// slower code.

/// Merges counts, means, and variances for `mean` storages in place.
fn merge_means(
    [counts, means, variances]: [&mut [f64]; 3],
    [other_counts, other_means, other_variances]: [&[f64]; 3],
) {
    for i in 0..counts.len() {
        let cell = Moments::counted(counts[i], means[i], variances[i]);
        let other = Moments::counted(other_counts[i], other_means[i], other_variances[i]);
        let cell = cell.merge(other);
        counts[i] = cell.weight;
        means[i] = cell.mean;
        variances[i] = if cell.weight == 0.0 {
            0.0
        } else if cell.weight > 1.0 {
            cell.deviations / (cell.weight - 1.0)
        } else {
            f64::NAN
        };
    }
}

/// Merges weight sums, squared-weight sums, means, and variances for `weighted_mean` storages in place.
fn merge_weighted_means(
    [weights, squares, means, variances]: [&mut [f64]; 4],
    [other_weights, other_squares, other_means, other_variances]: [&[f64]; 4],
) {
    for i in 0..weights.len() {
        let (w, w2) = (other_weights[i], other_squares[i]);
        let cell = Moments::weighted(weights[i], squares[i], means[i], variances[i]);
        let other = Moments::weighted(w, w2, other_means[i], other_variances[i]);
        let cell = cell.merge(other);
        weights[i] = cell.weight;
        squares[i] += w2;
        means[i] = cell.mean;
        let denominator = weighted_denominator(weights[i], squares[i]);
        variances[i] = if denominator > 0.0 && denominator.is_finite() {
            cell.deviations / denominator
        } else {
            f64::NAN
        };
    }
}

/// Computes the total cell count (flow bins included) for `axes`, rejecting any individual axis extent or product
/// above `MAX_CELLS`. `at` labels the axes in error messages.
pub(crate) fn checked_cells(at: &str, axes: &[Axis]) -> Result<usize> {
    let lengths: Vec<usize> = axes.iter().map(Axis::extent).collect();
    let cells = cell_count(&lengths);
    if cells > MAX_CELLS || lengths.iter().any(|&n| n > MAX_CELLS) {
        return Err(invalid(
            at,
            format!(
                "axes of lengths {lengths:?} (flow bins included) make more than {MAX_CELLS} cells"
            ),
        ));
    }
    Ok(cells)
}
