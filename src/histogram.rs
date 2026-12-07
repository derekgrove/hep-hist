//! A histogram: axes, storage, metadata and writer information, as one UHI histogram holds them.

use crate::axis::Axis;
use crate::error::{invalid, join, Result};
use crate::metadata::{
    check_metadata, check_writer_info, metadata_eq_bits, writer_info_eq_bits, Metadata,
    MetadataValue, WriterInfo,
};
use crate::storage::{Storage, StorageType};

/// The most cells (flow bins included) a histogram may have: 2^28, so 2 GiB for one `f64` array. A file whose
/// axes describe more is refused before its storage is read. It is also the most numbers the sparse storages of
/// one file may fill in, all together: a small file can make the reader allocate 2 GiB that way (see the crate
/// documentation, "What reading allocates").
pub const MAX_CELLS: usize = 1 << 28;

/// The most axes a histogram may have: 64, NumPy 2's limit on the dimensions of an array.
pub const MAX_AXES: usize = 64;

/// The name under which this crate records itself in `writer_info`.
pub const WRITER: &str = "hep-hist";

/// A histogram of any number of axes (none: one cell).
///
/// The storage's arrays hold every cell, flow bins included, in row-major order (the last axis fastest): the
/// shape is `shape(true)`. `values(false)` and `variances(false)` leave the flow bins out, as `h.values()` does in
/// hist.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    pub axes: Vec<Axis>,
    pub storage: Storage,
    pub metadata: Metadata,
    pub writer_info: WriterInfo,
}

impl Histogram {
    /// A histogram of these axes and this storage, checked with `validate`, with `writer_info` naming this crate
    /// and its version (`{"hep-hist": {"version": "0.2.0"}}`), as the specification asks of a library that
    /// creates a histogram.
    pub fn new(axes: Vec<Axis>, storage: Storage) -> Result<Histogram> {
        let mut writer_info = WriterInfo::new();
        writer_info
            .entry(WRITER.to_string())
            .or_default()
            .insert("version".into(), env!("CARGO_PKG_VERSION").into());
        let h = Histogram {
            axes,
            storage,
            metadata: Metadata::new(),
            writer_info,
        };
        h.validate()?;
        Ok(h)
    }

    /// A histogram of these axes with every cell zero (as `Storage::zeros`).
    pub fn zeros(axes: Vec<Axis>, storage_type: StorageType) -> Result<Histogram> {
        let cells = cell_count(&axes, true).ok_or_else(|| too_many("axes", &axes))?;
        Histogram::new(axes, Storage::zeros(storage_type, cells))
    }

    /// This histogram with `metadata[key] = value`: hist reads `name` and `label`.
    pub fn with_metadata(mut self, key: &str, value: impl Into<MetadataValue>) -> Self {
        self.metadata.insert(key.to_string(), value.into());
        self
    }

    /// This histogram with `writer_info[library][key] = value`.
    pub fn with_writer_info(
        mut self,
        library: &str,
        key: &str,
        value: impl Into<MetadataValue>,
    ) -> Self {
        self.writer_info
            .entry(library.to_string())
            .or_default()
            .insert(key.to_string(), value.into());
        self
    }

    /// The `metadata["name"]` string, if present.
    pub fn name(&self) -> Option<&str> {
        self.metadata.get("name").and_then(MetadataValue::as_str)
    }

    /// The `metadata["label"]` string, if present.
    pub fn label(&self) -> Option<&str> {
        self.metadata.get("label").and_then(MetadataValue::as_str)
    }

    /// Checks every axis (`Axis::validate`), the number of axes (at most `MAX_AXES`) and of cells (at most
    /// `MAX_CELLS`), that each storage array holds one number per cell, and that no metadata key is empty.
    pub fn validate(&self) -> Result<()> {
        if self.axes.len() > MAX_AXES {
            return Err(invalid(
                "axes",
                format!("{} axes (at most {MAX_AXES})", self.axes.len()),
            ));
        }
        for (i, axis) in self.axes.iter().enumerate() {
            axis.validate(&format!("axes[{i}]"))?;
        }
        let cells = cell_count(&self.axes, true).ok_or_else(|| too_many("axes", &self.axes))?;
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
        check_metadata(&self.metadata, "metadata")?;
        check_writer_info(&self.writer_info, "writer_info")
    }

    /// The length along each axis: with `flow`, of the storage (the bins and the flow bins each axis has),
    /// otherwise of the bins alone.
    pub fn shape(&self, flow: bool) -> Vec<usize> {
        self.axes
            .iter()
            .map(|a| if flow { a.extent() } else { a.bins() })
            .collect()
    }

    /// The number of cells, with or without the flow bins (1 for a histogram without axes; 0 if any axis has length
    /// 0; `usize::MAX` if the product overflows, which `validate` refuses).
    pub fn cells(&self, flow: bool) -> usize {
        let dims = self.shape(flow);
        if dims.contains(&0) {
            return 0;
        }
        dims.iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .unwrap_or(usize::MAX)
    }

    /// The position in the storage arrays of the cell at `index` (one index per axis). With `flow`, 0 is an
    /// axis's underflow bin when it has one; without, 0 is its first bin and flow bins cannot be named. `None` when
    /// there are not as many indices as axes or one is out of range.
    pub fn position(&self, index: &[usize], flow: bool) -> Option<usize> {
        if index.len() != self.axes.len() {
            return None;
        }
        let mut position = 0usize;
        for (axis, &i) in self.axes.iter().zip(index) {
            let i = if flow {
                (i < axis.extent()).then_some(i)?
            } else {
                (i < axis.bins()).then(|| i + axis.underflow() as usize)?
            };
            position = position.checked_mul(axis.extent())?.checked_add(i)?;
        }
        Some(position)
    }

    /// The cells of `array` (one number per cell, flow bins included, as the storage holds them), without the
    /// flow bins when `flow` is false: what hist's `values(flow=False)` keeps of `values(flow=True)`.
    ///
    /// # Panics
    ///
    /// If `array` does not hold `cells(true)` numbers.
    pub fn select<T: Copy>(&self, array: &[T], flow: bool) -> Vec<T> {
        assert_eq!(
            array.len(),
            self.cells(true),
            "one number per cell, flow bins included"
        );
        if flow {
            return array.to_vec();
        }
        let Some(split) = self
            .axes
            .iter()
            .rposition(|a| a.underflow() || a.overflow())
        else {
            return array.to_vec();
        };
        let out_cells = self.cells(false);
        if out_cells == 0 {
            return Vec::new();
        }
        let mut strides = vec![1usize; self.axes.len()];
        for i in (0..self.axes.len() - 1).rev() {
            strides[i] = strides[i + 1] * self.axes[i + 1].extent();
        }
        let mut out = Vec::with_capacity(out_cells);
        self.select_into(array, &strides, split, 0, 0, &mut out);
        out
    }

    fn select_into<T: Copy>(
        &self,
        array: &[T],
        strides: &[usize],
        split: usize,
        axis: usize,
        offset: usize,
        out: &mut Vec<T>,
    ) {
        let a = &self.axes[axis];
        let first = a.underflow() as usize;
        let stride = strides[axis];
        if axis == split {
            let start = offset + first * stride;
            out.extend_from_slice(&array[start..start + a.bins() * stride]);
            return;
        }
        for i in first..first + a.bins() {
            self.select_into(array, strides, split, axis + 1, offset + i * stride, out);
        }
    }

    /// The values: the counts of an `int` storage (as `f64`), the values of the others (the means of a `mean` or
    /// `weighted_mean` storage), zeros for an empty storage.
    ///
    /// # Panics
    ///
    /// If the storage is not [`Storage::Empty`] and its `values` array does not hold `cells(true)` numbers.
    pub fn values(&self, flow: bool) -> Vec<f64> {
        match &self.storage {
            Storage::Empty(_) => vec![0.0; self.cells(flow)],
            Storage::Int { values } => self
                .select(values, flow)
                .into_iter()
                .map(|v| v as f64)
                .collect(),
            Storage::Double { values }
            | Storage::Weighted { values, .. }
            | Storage::Mean { values, .. }
            | Storage::WeightedMean { values, .. } => self.select(values, flow),
        }
    }

    /// The `variances` array of a `weighted`, `mean` or `weighted_mean` storage (zeros when it is empty, NaN for
    /// an empty `weighted_mean`); `None` for `int` and `double`, which store none.
    ///
    /// # Panics
    ///
    /// If the storage is not [`Storage::Empty`] and its `variances` array does not hold `cells(true)` numbers.
    pub fn variances(&self, flow: bool) -> Option<Vec<f64>> {
        match &self.storage {
            Storage::Empty(StorageType::Int | StorageType::Double)
            | Storage::Int { .. }
            | Storage::Double { .. } => None,
            Storage::Empty(StorageType::WeightedMean) => Some(vec![f64::NAN; self.cells(flow)]),
            Storage::Empty(_) => Some(vec![0.0; self.cells(flow)]),
            Storage::Weighted { variances, .. }
            | Storage::Mean { variances, .. }
            | Storage::WeightedMean { variances, .. } => Some(self.select(variances, flow)),
        }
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
        match &self.storage {
            Storage::Empty(StorageType::Mean) => Some(vec![0.0; self.cells(flow)]),
            Storage::Mean { counts, .. } => Some(self.select(counts, flow)),
            _ => None,
        }
    }

    /// The `sum_of_weights` array of a `weighted_mean` storage (zeros when it is empty); `None` for other storage
    /// types.
    ///
    /// # Panics
    ///
    /// If the storage is [`Storage::WeightedMean`] and its `sum_of_weights` array does not hold `cells(true)` numbers.
    pub fn sum_of_weights(&self, flow: bool) -> Option<Vec<f64>> {
        match &self.storage {
            Storage::Empty(StorageType::WeightedMean) => Some(vec![0.0; self.cells(flow)]),
            Storage::WeightedMean { sum_of_weights, .. } => Some(self.select(sum_of_weights, flow)),
            _ => None,
        }
    }

    /// The `sum_of_weights_squared` array of a `weighted_mean` storage (zeros when it is empty); `None` for other
    /// storage types.
    ///
    /// # Panics
    ///
    /// If the storage is [`Storage::WeightedMean`] and its `sum_of_weights_squared` array does not hold `cells(true)`
    /// numbers.
    pub fn sum_of_weights_squared(&self, flow: bool) -> Option<Vec<f64>> {
        match &self.storage {
            Storage::Empty(StorageType::WeightedMean) => Some(vec![0.0; self.cells(flow)]),
            Storage::WeightedMean {
                sum_of_weights_squared,
                ..
            } => Some(self.select(sum_of_weights_squared, flow)),
            _ => None,
        }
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
        let mut iter = histograms.into_iter();
        let Some(first) = iter.next() else {
            return Err(invalid(
                "histograms",
                "cannot merge an empty list of histograms",
            ));
        };
        first.validate()?;
        let storage_type = first.storage.storage_type();
        let mut acc: Option<Storage> = (!first.storage.is_empty()).then(|| first.storage.clone());
        for (i, h) in iter.enumerate() {
            let idx = i + 1;
            h.validate()?;
            if h.storage.storage_type() != storage_type {
                return Err(invalid(
                    "storage",
                    format!(
                        "histogram {idx} has storage type {}, expected {}",
                        h.storage.storage_type().name(),
                        storage_type.name()
                    ),
                ));
            }
            if h.axes.len() != first.axes.len()
                || h.axes
                    .iter()
                    .zip(&first.axes)
                    .any(|(a, b)| a.kind != b.kind)
            {
                return Err(invalid(
                    "axes",
                    format!("histogram {idx} has axes that do not match histogram 0"),
                ));
            }
            if h.storage.is_empty() {
                continue;
            }
            match &mut acc {
                None => acc = Some(h.storage.clone()),
                Some(s) => add_storage_into(s, &h.storage)?,
            }
        }
        Ok(Histogram {
            axes: first.axes.clone(),
            storage: acc.unwrap_or(Storage::Empty(storage_type)),
            metadata: first.metadata.clone(),
            writer_info: first.writer_info.clone(),
        })
    }
}

fn wm_denom(w: f64, w2: f64) -> f64 {
    if w == 0.0 {
        0.0
    } else {
        let ww = w * w;
        if ww.is_finite() {
            (ww - w2) / w
        } else {
            w - w2 / w
        }
    }
}

fn add_storage_into(acc: &mut Storage, other: &Storage) -> Result<()> {
    match (acc, other) {
        (Storage::Int { values: a }, Storage::Int { values: b }) => {
            for (k, (x, &y)) in a.iter_mut().zip(b).enumerate() {
                *x = x.checked_add(y).ok_or_else(|| {
                    invalid(
                        format!("storage.values[{k}]"),
                        format!("integer overflow adding {x} and {y}"),
                    )
                })?;
            }
        }
        (Storage::Double { values: a }, Storage::Double { values: b }) => {
            for (x, &y) in a.iter_mut().zip(b) {
                *x += y;
            }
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
        ) => {
            for (x, &y) in av.iter_mut().zip(bv) {
                *x += y;
            }
            for (x, &y) in ae.iter_mut().zip(be) {
                *x += y;
            }
        }
        (
            Storage::Mean {
                counts: an,
                values: am,
                variances: av,
            },
            Storage::Mean {
                counts: bn,
                values: bm,
                variances: bv,
            },
        ) => {
            for i in 0..an.len() {
                let (n_a, n_b) = (an[i], bn[i]);
                let (m_a, m_b) = (am[i], bm[i]);
                let (v_a, v_b) = (av[i], bv[i]);
                let n = n_a + n_b;
                let m = if n == 0.0 {
                    0.0
                } else if n_b == 0.0 {
                    m_a
                } else if n_a == 0.0 {
                    m_b
                } else {
                    (n_a * m_a + n_b * m_b) / n
                };
                let m2_a = if n_a > 1.0 && v_a.is_finite() {
                    v_a * (n_a - 1.0)
                } else {
                    0.0
                };
                let m2_b = if n_b > 1.0 && v_b.is_finite() {
                    v_b * (n_b - 1.0)
                } else {
                    0.0
                };
                let delta = if n_a != 0.0 && n_b != 0.0 && n != 0.0 {
                    (m_a - m_b).powi(2) * n_a * n_b / n
                } else {
                    0.0
                };
                let m2 = m2_a + m2_b + delta;
                let var = if n == 0.0 {
                    0.0
                } else if n > 1.0 {
                    m2 / (n - 1.0)
                } else {
                    f64::NAN
                };
                an[i] = n;
                am[i] = m;
                av[i] = var;
            }
        }
        (
            Storage::WeightedMean {
                sum_of_weights: aw,
                sum_of_weights_squared: aw2,
                values: am,
                variances: av,
            },
            Storage::WeightedMean {
                sum_of_weights: bw,
                sum_of_weights_squared: bw2,
                values: bm,
                variances: bv,
            },
        ) => {
            for i in 0..aw.len() {
                let (w_a, w_b) = (aw[i], bw[i]);
                let (w2_a, w2_b) = (aw2[i], bw2[i]);
                let (m_a, m_b) = (am[i], bm[i]);
                let (v_a, v_b) = (av[i], bv[i]);
                let w = w_a + w_b;
                let w2 = w2_a + w2_b;
                let m = if w == 0.0 {
                    0.0
                } else if w_b == 0.0 {
                    m_a
                } else if w_a == 0.0 {
                    m_b
                } else {
                    (w_a * m_a + w_b * m_b) / w
                };
                let d_a = wm_denom(w_a, w2_a);
                let d_b = wm_denom(w_b, w2_b);
                let m2_a = if d_a > 0.0 && d_a.is_finite() && v_a.is_finite() {
                    v_a * d_a
                } else {
                    0.0
                };
                let m2_b = if d_b > 0.0 && d_b.is_finite() && v_b.is_finite() {
                    v_b * d_b
                } else {
                    0.0
                };
                let delta = if w_a != 0.0 && w_b != 0.0 && w != 0.0 {
                    (m_a - m_b).powi(2) * w_a * w_b / w
                } else {
                    0.0
                };
                let m2 = m2_a + m2_b + delta;
                let d = wm_denom(w, w2);
                let var = if d > 0.0 && d.is_finite() {
                    m2 / d
                } else {
                    f64::NAN
                };
                aw[i] = w;
                aw2[i] = w2;
                am[i] = m;
                av[i] = var;
            }
        }
        _ => unreachable!("validated non-empty storages of matching StorageType"),
    }
    Ok(())
}

/// The product of the axes' lengths, if every individual axis length and the total product are at most `MAX_CELLS`.
pub(crate) fn cell_count(axes: &[Axis], flow: bool) -> Option<usize> {
    let mut has_zero = false;
    for a in axes {
        let len = if flow { a.checked_extent()? } else { a.bins() };
        if len > MAX_CELLS {
            return None;
        }
        if len == 0 {
            has_zero = true;
        }
    }
    if has_zero {
        return Some(0);
    }
    axes.iter()
        .try_fold(1usize, |n, a| {
            n.checked_mul(if flow { a.extent() } else { a.bins() })
        })
        .filter(|&n| n <= MAX_CELLS)
}

pub(crate) fn too_many(at: &str, axes: &[Axis]) -> crate::Error {
    let lengths: Vec<usize> = axes.iter().map(Axis::extent).collect();
    invalid(
        at,
        format!(
            "axes of lengths {lengths:?} (flow bins included) make more than {MAX_CELLS} cells"
        ),
    )
}
