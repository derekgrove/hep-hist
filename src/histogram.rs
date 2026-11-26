//! A histogram: axes, storage, metadata and writer information, as one UHI histogram holds them.

use crate::axis::Axis;
use crate::error::{invalid, join, Result};
use crate::metadata::{check_metadata, check_writer_info, Metadata, MetadataValue, WriterInfo};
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
    /// and its version (`{"hep-hist": {"version": "0.1.0"}}`), as the specification asks of a library that
    /// creates a histogram.
    pub fn new(axes: Vec<Axis>, storage: Storage) -> Result<Histogram> {
        let mut writer_info = WriterInfo::new();
        writer_info.entry(WRITER.to_string()).or_default().insert("version".into(), env!("CARGO_PKG_VERSION").into());
        let h = Histogram { axes, storage, metadata: Metadata::new(), writer_info };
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

    /// Checks every axis (`Axis::validate`), the number of axes (at most `MAX_AXES`) and of cells (at most
    /// `MAX_CELLS`), that each storage array holds one number per cell, and that no metadata key is empty.
    pub fn validate(&self) -> Result<()> {
        if self.axes.len() > MAX_AXES {
            return Err(invalid("axes", format!("{} axes (at most {MAX_AXES})", self.axes.len())));
        }
        for (i, axis) in self.axes.iter().enumerate() {
            axis.validate(&format!("axes[{i}]"))?;
        }
        let cells = cell_count(&self.axes, true).ok_or_else(|| too_many("axes", &self.axes))?;
        for (key, array) in self.storage.arrays() {
            if array.len() != cells {
                return Err(invalid(
                    join("storage", key),
                    format!("{} numbers for the {cells} cells of shape {:?} (flow bins included)", array.len(), self.shape(true)),
                ));
            }
        }
        check_metadata(&self.metadata, "metadata")?;
        check_writer_info(&self.writer_info, "writer_info")
    }

    /// The length along each axis: with `flow`, of the storage (the bins and the flow bins each axis has),
    /// otherwise of the bins alone.
    pub fn shape(&self, flow: bool) -> Vec<usize> {
        self.axes.iter().map(|a| if flow { a.extent() } else { a.bins() }).collect()
    }

    /// The number of cells, with or without the flow bins (1 for a histogram without axes; `usize::MAX` if the
    /// product overflows, which `validate` refuses).
    pub fn cells(&self, flow: bool) -> usize {
        self.shape(flow).iter().try_fold(1usize, |n, &d| n.checked_mul(d)).unwrap_or(usize::MAX)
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
                (i < axis.bins()).then_some(i + axis.underflow() as usize)?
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
        assert_eq!(array.len(), self.cells(true), "one number per cell, flow bins included");
        if flow || self.axes.iter().all(|a| !a.underflow() && !a.overflow()) {
            return array.to_vec();
        }
        let mut out = Vec::with_capacity(self.cells(false));
        self.select_into(array, 0, 0, &mut out);
        out
    }

    fn select_into<T: Copy>(&self, array: &[T], axis: usize, offset: usize, out: &mut Vec<T>) {
        let Some(a) = self.axes.get(axis) else {
            out.push(array[offset]);
            return;
        };
        let stride: usize = self.axes[axis + 1..].iter().map(Axis::extent).product();
        let first = a.underflow() as usize;
        for i in first..first + a.bins() {
            self.select_into(array, axis + 1, offset + i * stride, out);
        }
    }

    /// The values: the counts of an `int` storage (as `f64`), the values of the others (the means of a `mean` or
    /// `weighted_mean` storage), zeros for an empty storage.
    pub fn values(&self, flow: bool) -> Vec<f64> {
        match &self.storage {
            Storage::Empty(_) => vec![0.0; self.cells(flow)],
            Storage::Int { values } => self.select(values, flow).into_iter().map(|v| v as f64).collect(),
            Storage::Double { values }
            | Storage::Weighted { values, .. }
            | Storage::Mean { values, .. }
            | Storage::WeightedMean { values, .. } => self.select(values, flow),
        }
    }

    /// The `variances` array of a `weighted`, `mean` or `weighted_mean` storage (zeros when it is empty, NaN for
    /// an empty `weighted_mean`); `None` for `int` and `double`, which store none.
    pub fn variances(&self, flow: bool) -> Option<Vec<f64>> {
        match &self.storage {
            Storage::Empty(StorageType::Int | StorageType::Double) | Storage::Int { .. } | Storage::Double { .. } => None,
            Storage::Empty(StorageType::WeightedMean) => Some(vec![f64::NAN; self.cells(flow)]),
            Storage::Empty(_) => Some(vec![0.0; self.cells(flow)]),
            Storage::Weighted { variances, .. } | Storage::Mean { variances, .. } | Storage::WeightedMean { variances, .. } => {
                Some(self.select(variances, flow))
            }
        }
    }
}

/// The product of the axes' lengths, if it is at most `MAX_CELLS`.
pub(crate) fn cell_count(axes: &[Axis], flow: bool) -> Option<usize> {
    axes.iter().try_fold(1usize, |n, a| n.checked_mul(if flow { a.extent() } else { a.bins() })).filter(|&n| n <= MAX_CELLS)
}

pub(crate) fn too_many(at: &str, axes: &[Axis]) -> crate::Error {
    let lengths: Vec<usize> = axes.iter().map(Axis::extent).collect();
    invalid(at, format!("axes of lengths {lengths:?} (flow bins included) make more than {MAX_CELLS} cells"))
}
