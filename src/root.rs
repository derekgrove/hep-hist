//! Conversions between hep-root's histograms, profiles and RNTuples and UHI histograms (the `root` feature).
//!
//! # From ROOT (`TryFrom`)
//!
//! `Histogram1D`, `Histogram2D`, `Histogram3D` (every content kind), `AnyHistogram`, `Profile`, `Profile2D`,
//! `Profile3D`, `NdHistogram` (`THn*`), and `SparseHistogram` (`THnSparse*`) become a [`Histogram`] laid out as
//! uproot 5.7's `to_hist()` lays out the same object, so that `hist` reads the same axes, values and variances
//! from either:
//!
//! - each axis is `variable` when ROOT stored its edges (`fXbins`), `regular` otherwise, with underflow and
//!   overflow, not circular; an axis with a label on every bin becomes `category_str` (the labels in bin order)
//!   with its flow bin, which holds ROOT's overflow cell, and ROOT's underflow cell along it is dropped (uproot
//!   drops it too). An axis with some bins labelled and others not is refused (`Error::Unsupported`), and so is one
//!   with a label given twice;
//! - the storage is `weighted` (values: the contents, variances: `fSumw2`) when the histogram keeps `fSumw2`,
//!   otherwise `int` for the integer kinds (`TH1C`, `TH1S`, `TH1I`, `TH1L`, their 2D/3D forms, `THnC/S/I/L`,
//!   `THnSparseC/S/I/L` and their template spellings) and `double` for `F` and `D`; every cell is kept, the flow
//!   cells too, in UHI's row-major order (the last axis fastest; reordered from x-fastest global-bin order for
//!   `TH1`–`TH3`, and already row-major for `THn`). An unfilled `THn` or `THnSparse` (no stored cells / no filled
//!   bins) becomes `Storage::Empty` of its class's type (`int` or `double`);
//! - a profile's storage is `mean` (counts: `fBinEntries`; values: the bin means, `TProfile::GetBinContent`;
//!   variances: the sample variance of y, the sum of squared deviations `max(Σwy² − Σw · mean², 0)` over
//!   `counts − 1`, `-0.0` when `counts == 0` and `NaN` when `counts - 1 <= 0`) or, when it keeps `fBinSumw2`
//!   (filled with weights), `weighted_mean` (sum_of_weights: `fBinEntries`, sum_of_weights_squared: `fBinSumw2`,
//!   the means, and the same sum of squared deviations over `(Σw²_total − Σw²) / Σw = (w * w - w2) / w`, `NaN`
//!   when that denominator is not positive or not finite), the variances boost-histogram's `Mean` and
//!   `WeightedMean` storages give;
//! - `metadata` holds `name` (the object's name) and `label` (its title), and each axis's `metadata` its `name`
//!   (`xaxis`, ...) and `label` (its title), as uproot sets them; `writer_info` names hep-hist and its version.
//!
//! Dropped: `fEntries` and the stored sums (`fTsumw`, `fTsumwx`, ...), the bin error option (Poisson errors), the
//! title of the axis that holds the values (the y axis of a TH1, the z axis of a TH2), the axes' drawing
//! attributes, a profile's error mode and y/z/t range and its `fTsumwy`, `fTsumwy2`; and the underflow cell
//! along a labelled axis.
//!
//! # To ROOT (`to_root`, `add`)
//!
//! [`to_root`] makes a [`RootObject`] (a `hep_root::write::Histogram` or `Profile`) and [`add`] adds it to a
//! `hep_root::write::Directory`. Each choice is what uproot 5.7 writes for the same `hist` object (as hist 2.12
//! makes it from the UHI histogram), as PyROOT 6.38 reads it; where uproot cannot write the object, it is the form
//! that `Histogram::try_from` reads back as the same histogram, as far as ROOT can hold it.
//!
//! - Class: `int` becomes `TH1L`, `TH2L` or `TH3L` (uproot 5.7.8 cannot write an int storage: "no TH1* subclasses
//!   correspond to TArrayL"; this class reads back as `int`), each value one that an `f64` holds exactly (all up to
//!   2^53, and beyond that the multiples of powers of two), since hep-root's writer holds contents as `f64`
//!   (refused otherwise); `double` a `TH1D`, `TH2D` or `TH3D` without `fSumw2`, `weighted` one
//!   with `fSumw2`, the variances. An empty storage gives zero contents (and a zero `fSumw2` when `weighted`).
//! - `mean` and `weighted_mean` of one, two, or three axes become a `TProfile`, `TProfile2D`, or `TProfile3D`.
//!   Per cell: `fBinEntries` the counts or sums of weights; when `w == 0.0`, both the content (Σwy) and `fSumw2`
//!   (Σwy²) are `0.0`; otherwise Σwy is `w * mean`, and Σwy² is the squared deviations plus `w * mean²`, the
//!   squared deviations being `variance * denominator` when both are finite and `denominator > 0.0` (else `0.0`),
//!   with `denominator` equal to `counts - 1` (`mean`) or `(w * w - w2) / w` (`weighted_mean`). `fBinSumw2` is the
//!   sums of squared weights of a `weighted_mean` storage and absent for `mean`. The error mode is ROOT's default,
//!   the error of the mean. The mean of a cell without fills is not kept: ROOT stores sums, and it reads back as 0.
//! - Axes: `regular` becomes equal bins (refused without a bin or with `upper <= lower`: a ROOT axis increases);
//!   `variable` its edges; `category_str` one bin per category, edges 0 to n, labelled in order, as uproot writes
//!   it; `category_int` the same with the integers as labels (it reads back as `category_str`); `boolean` two bins
//!   with edges 0, 1 and 2 and no labels, as uproot writes it (it reads back as `variable`). A category axis
//!   without categories is refused. A labelled axis is alphanumeric and extendable (`fBits2`), as
//!   `TAxis::SetBinLabel` leaves it; uproot sets no bits.
//! - Flow cells: a histogram keeps ROOT's underflow and overflow cells only when every axis has both, as regular
//!   and variable axes may; when one axis lacks one (a category or boolean axis, a circular axis, an axis without
//!   underflow or without overflow), every flow cell of the histogram is 0, the flow bin of a category axis
//!   included, as uproot writes `values(flow=False)` between zeros then. A profile keeps every cell, at its ROOT
//!   position (the flow bin of a category axis as ROOT's overflow), and a ROOT cell the axes do not have is 0, as
//!   uproot places them (it fails on a regular axis without a flow bin, which is placed the same way).
//! - The title is the histogram's `label` metadata, or else its `name`, or else empty. A `label` that is there
//!   but empty is the title, so that a ROOT object with an empty title (which `try_from` reads as an empty
//!   `label`) is written back with it.
//! - An axis title is the axis's `label` when it is not empty, or else its `name`, except that `xaxis`, `yaxis`
//!   and `zaxis` give no title.
//! - `fEntries` as uproot sets it: for a histogram the sum of the cells written, flow cells included; for a profile
//!   the sum of the entries of its bins, flow bins excluded. The other statistics (`fTsumw`, `fTsumw2`, `fTsumwx`,
//!   ...) are those ROOT's `TH1::ResetStats` computes from the bins.
//!
//! Dropped: the `circular` flag (ROOT has none), the flow cells of a histogram as above, the means of empty profile
//! cells, the metadata other than `name` and `label`, and `writer_info`. Refused (`Error::Unsupported`): no axis
//! or more than three, the axes above, an int value an `f64` does not hold, and an object whose arrays would take
//! more than hep-root writes in one object (`write::MAX_OBJECT_SIZE`, 1 GiB; refused before any array is made);
//! hep-root's writer checks the rest when the object is added (`Error::RootWrite`).
//!
//! # UHI in RNTuple
//!
//! Lossless UHI 1.2.1 serialization inside Format 1.0 `ROOT::RNTuple` objects (matching Python's `uhi.io.root` and
//! `uhi.io.uproot`): a single-entry RNTuple whose `"uhi"` (`std::string`) field holds the UHI JSON with storage
//! array keys replaced by their field names (`"values"`, `"variances"`, `"index"`, ...) and variable-axis edges
//! replaced by `"axis_{i}_edges"`, each stored as a flat 1D vector (`std::vector<T>` or `ROOT::VecOps::RVec<T>`).
//! Use [`read_rntuple`], [`read_rntuple_from`], [`read_rntuples`], [`read_rntuple_file`] to read, and
//! [`write_rntuple`], [`write_rntuple_file`], [`write_rntuples`], [`write_rntuples_file`] (with
//! [`RntupleOptions`]) to write.
//!
//! ```no_run
//! use hep_root::{LocalFile, RootFile};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let file = RootFile::open(LocalFile::open("shapes.root")?)?;
//!     let h = hep_hist::Histogram::try_from(&file.histogram_at("bin1/ttbar")?)?;
//!     std::fs::write("ttbar.json", hep_hist::json::to_string(&h)?)?;
//!     // In Python: hist.Hist(json.load(open("ttbar.json")))
//!     let mut out = hep_root::write::Directory::new();
//!     hep_hist::root::add(&mut out, "ttbar", &h)?;
//!     out.write_file("copy.root", &hep_root::write::Options::default())?;
//!     Ok(())
//! }
//! ```

use std::collections::{BTreeMap, HashSet};
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

use hep_root::columns::Kind;
use hep_root::rntuple::{
    FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions, Structure,
};
use hep_root::write::{self, HistogramClass, WriteError};
use hep_root::{
    classify, AnyHistogram, ByteSource, FieldData, Histogram1D, Histogram2D, Histogram3D,
    LocalFile, NdHistogram, ObjectKind, Profile, Profile2D, Profile3D, ProfileBins, RNTuple,
    RootFile, SparseHistogram, Values,
};

use crate::array::{cell_count, column_major, gather, integers, row_major, walk, Array};
use crate::axis::{Axis, AxisKind};
use crate::error::{invalid, join, Error, Result};
use crate::histogram::{checked_cells, Histogram, MAX_AXES, MAX_CELLS};
use crate::json::{self, Source};
use crate::npy;
use crate::storage::{deviations, weighted_denominator, ArrayRef, Storage, StorageType};
use crate::tree;

// ---------------------------------------------------------------------------------------------------------------
// From ROOT: TH1-TH3, TProfile-TProfile3D, THn, THnSparse

fn axis(a: &hep_root::Axis, at: &str) -> Result<Axis> {
    let refused = |why: String| Error::Unsupported(format!("{at}: axis {} {why}", a.name));
    let kind = if !a.labels.is_empty() {
        let one_each = "a category axis needs one label per bin";
        if a.labels.len() != a.bins {
            let (labels, bins) = (a.labels.len(), a.bins);
            return Err(refused(format!(
                "has {labels} labels for {bins} bins; {one_each}"
            )));
        }
        // There are as many labels as bins, so each bin has one when none has two.
        let mut categories = vec![None; a.bins];
        let mut seen = HashSet::with_capacity(a.bins);
        for (bin, label) in &a.labels {
            let slot = bin.checked_sub(1).and_then(|k| categories.get_mut(k));
            let slot = slot.ok_or_else(|| {
                refused(format!(
                    "labels bin {bin}, outside 1..={}; {one_each}",
                    a.bins
                ))
            })?;
            if slot.replace(label.clone()).is_some() {
                return Err(refused(format!(
                    "gives more than one label to bin {bin}; {one_each}"
                )));
            }
            if !seen.insert(label) {
                return Err(refused(format!("gives the label {label:?} to two bins")));
            }
        }
        AxisKind::CategoryStr {
            categories: categories.into_iter().flatten().collect(),
            flow: true,
        }
    } else if !a.edges.is_empty() {
        if a.bins.checked_add(1) != Some(a.edges.len()) {
            let (name, edges, bins) = (&a.name, a.edges.len(), a.bins);
            let reason = format!("axis {name} has {edges} edges for {bins} bins");
            return Err(invalid(at, reason));
        }
        AxisKind::Variable {
            edges: a.edges.clone(),
            underflow: true,
            overflow: true,
            circular: false,
        }
    } else {
        AxisKind::Regular {
            bins: a.bins,
            lower: a.min,
            upper: a.max,
            underflow: true,
            overflow: true,
            circular: false,
        }
    };
    Ok(Axis::new(kind)
        .with_metadata("name", a.name.as_str())
        .with_metadata("label", a.title.as_str()))
}

/// The axes of a ROOT object, and where the cells they have are among ROOT's: `bins + 2` along every axis, of which
/// a labelled axis has no underflow.
struct Layout<'a> {
    /// The object's name, for errors.
    name: &'a str,
    axes: Vec<Axis>,
    shape: Vec<usize>,
    cells: usize,
    /// ROOT's cells along each axis, and the distance between neighbours in its arrays.
    root_shape: Vec<usize>,
    root_strides: Vec<usize>,
}

impl<'a> Layout<'a> {
    /// `strides` gives the order of ROOT's cells: [`column_major`] for TH1-TH3 and the profiles, [`row_major`] for
    /// THn.
    fn new(
        axes: impl IntoIterator<Item = &'a hep_root::Axis>,
        name: &'a str,
        strides: fn(&[usize]) -> Vec<usize>,
    ) -> Result<Self> {
        let axes: Vec<_> = axes.into_iter().collect();
        if axes.len() > MAX_AXES {
            let reason = format!("{} axes (at most {MAX_AXES})", axes.len());
            return Err(invalid(name, reason));
        }
        let axes = axes
            .into_iter()
            .map(|a| axis(a, name))
            .collect::<Result<Vec<_>>>()?;
        let cells = checked_cells(name, &axes)?;
        let root_shape: Vec<usize> = axes.iter().map(|a| a.bins() + 2).collect();
        Ok(Layout {
            name,
            shape: axes.iter().map(Axis::extent).collect(),
            axes,
            cells,
            root_strides: strides(&root_shape),
            root_shape,
        })
    }

    /// How many of ROOT's cells along each axis come before the first of the histogram's.
    fn skipped(&self) -> impl Iterator<Item = usize> + '_ {
        self.axes.iter().map(|a| !a.underflow() as usize)
    }

    /// The histogram's cells, in its order, out of an array of ROOT's (`what` it is, for errors).
    fn cells(&self, root: &[f64], what: &str) -> Result<Vec<f64>> {
        if cell_count(&self.root_shape) != root.len() {
            let bins: Vec<usize> = self.axes.iter().map(Axis::bins).collect();
            let found = root.len();
            return Err(invalid(
                self.name,
                format!("{found} {what} for axes of {bins:?} bins (with underflow and overflow)"),
            ));
        }
        let first = self.skipped().zip(&self.root_strides);
        let first = first.map(|(skipped, stride)| skipped * stride).sum();
        Ok(gather(root, &self.shape, &self.root_strides, first))
    }

    /// The storage of a histogram of this class: `weighted` when it has sums of squared weights.
    fn storage(&self, class: &str, values: Vec<f64>, sumw2: Option<Vec<f64>>) -> Result<Storage> {
        if let Some(variances) = sumw2 {
            return Ok(Storage::Weighted { values, variances });
        }
        if unweighted(class) == StorageType::Double {
            return Ok(Storage::Double { values });
        }
        let values = integers(values).map_err(|(_, x)| {
            let reason = format!("the {class} content {x} is not a 64-bit integer");
            invalid(self.name, reason)
        })?;
        Ok(Storage::Int { values })
    }

    /// The storage of a histogram that keeps all of ROOT's cells.
    fn dense(&self, class: &str, contents: &[f64], sumw2: &[f64]) -> Result<Storage> {
        let values = self.cells(contents, "contents")?;
        let sumw2 = (!sumw2.is_empty()).then(|| self.cells(sumw2, "fSumw2 values"));
        self.storage(class, values, sumw2.transpose()?)
    }

    /// The storage of a profile: `weighted_mean` when it has sums of squared weights per bin.
    fn profile(&self, bins: &ProfileBins) -> Result<Storage> {
        let weights = self.cells(&bins.bin_entries, "bin entries")?;
        let sum_wy = self.cells(&bins.sum_wy, "bin contents")?;
        let sum_wy2 = self.cells(&bins.sum_wy2, "fSumw2 values")?;
        let squares = match &bins.bin_sumw2[..] {
            [] => None,
            squares => Some(self.cells(squares, "fBinSumw2 values")?),
        };
        let mut values = Vec::with_capacity(self.cells);
        let mut variances = Vec::with_capacity(self.cells);
        for (c, &w) in weights.iter().enumerate() {
            let mean = if w == 0.0 { 0.0 } else { sum_wy[c] / w };
            let deviations = (sum_wy2[c] - w * (mean * mean)).max(0.0);
            let denominator = match &squares {
                Some(w2) => weighted_denominator(w, w2[c]),
                None => w - 1.0,
            };
            values.push(mean);
            variances.push(if squares.is_none() && w == 0.0 {
                -0.0
            } else if denominator > 0.0 && denominator.is_finite() {
                deviations / denominator
            } else {
                f64::NAN
            });
        }
        Ok(match squares {
            None => Storage::Mean {
                counts: weights,
                values,
                variances,
            },
            Some(sum_of_weights_squared) => Storage::WeightedMean {
                sum_of_weights: weights,
                sum_of_weights_squared,
                values,
                variances,
            },
        })
    }

    fn histogram(self, storage: Storage, title: &str) -> Result<Histogram> {
        Ok(Histogram::new(self.axes, storage)?
            .with_metadata("name", self.name)
            .with_metadata("label", title))
    }
}

/// The storage of a histogram of this class without sums of squared weights: `int` for the kinds that hold integers,
/// such as `TH1I`, `THnL64`, `THnT<short>` and `THnSparseT<TArrayC>`.
fn unweighted(class: &str) -> StorageType {
    let class = class.trim();
    let element = class
        .split_once('<')
        .and_then(|(_, element)| element.strip_suffix('>'));
    let int = match element.map(str::trim) {
        Some(element) => matches!(
            element,
            "char"
                | "signed char"
                | "Char_t"
                | "int8_t"
                | "short"
                | "short int"
                | "Short_t"
                | "int16_t"
                | "int"
                | "Int_t"
                | "int32_t"
                | "long"
                | "long int"
                | "long long"
                | "Long_t"
                | "Long64_t"
                | "int64_t"
                | "TArrayC"
                | "TArrayS"
                | "TArrayI"
                | "TArrayL"
                | "TArrayL64"
        ),
        None => class.trim_end_matches("64").ends_with(['C', 'S', 'I', 'L']),
    };
    if int {
        StorageType::Int
    } else {
        StorageType::Double
    }
}

/// `TryFrom` for the histogram and the profile of each number of axes, whose fields have the same names.
macro_rules! try_from_root {
    ($($histogram:ident, $profile:ident: $($axis:ident),+;)+) => {$(
        impl TryFrom<&$histogram> for Histogram {
            type Error = Error;

            /// See the [module](self) for what is kept and dropped.
            fn try_from(h: &$histogram) -> Result<Histogram> {
                let layout = Layout::new([$(&h.$axis),+], &h.name, column_major)?;
                let storage = layout.dense(&h.class_name, &h.contents, &h.sumw2)?;
                layout.histogram(storage, &h.title)
            }
        }

        impl TryFrom<&$profile> for Histogram {
            type Error = Error;

            /// See the [module](self) for what is kept and dropped.
            fn try_from(p: &$profile) -> Result<Histogram> {
                let h = &p.histogram;
                let layout = Layout::new([$(&h.$axis),+], &h.name, column_major)?;
                let storage = layout.profile(&p.bins)?;
                layout.histogram(storage, &h.title)
            }
        }
    )+};
}

try_from_root! {
    Histogram1D, Profile: x_axis;
    Histogram2D, Profile2D: x_axis, y_axis;
    Histogram3D, Profile3D: x_axis, y_axis, z_axis;
}

impl TryFrom<&AnyHistogram> for Histogram {
    type Error = Error;

    fn try_from(h: &AnyHistogram) -> Result<Histogram> {
        match h {
            AnyHistogram::One(h) => h.try_into(),
            AnyHistogram::Two(h) => h.try_into(),
            AnyHistogram::Three(h) => h.try_into(),
        }
    }
}

impl TryFrom<&NdHistogram> for Histogram {
    type Error = Error;

    /// Converts a dense ROOT `THn*` histogram (row-major `TNDArray` storage) into a UHI [`Histogram`].
    ///
    /// An unfilled `THn` (`contents` and `sumw2` both empty) becomes [`Storage::Empty`] of the class's type
    /// (`int` or `double`). See the [module](self) for what is kept and dropped.
    fn try_from(h: &NdHistogram) -> Result<Histogram> {
        let layout = Layout::new(&h.axes, &h.name, row_major)?;
        let storage = if h.contents.is_empty() && h.sumw2.is_empty() {
            Storage::Empty(unweighted(&h.class_name))
        } else {
            layout.dense(&h.class_name, &h.contents, &h.sumw2)?
        };
        layout.histogram(storage, &h.title)
    }
}

impl TryFrom<&SparseHistogram> for Histogram {
    type Error = Error;

    /// Converts a ROOT `THnSparse*` histogram into a dense UHI [`Histogram`].
    ///
    /// An unfilled `THnSparse` (`bins` empty) becomes [`Storage::Empty`] of the class's type (`int` or `double`).
    /// Enforces `MAX_AXES` and `MAX_CELLS` before allocating storage arrays, and drops bins in the underflow of
    /// labelled axes (consistent with `TH1`–`TH3` and uproot).
    fn try_from(h: &SparseHistogram) -> Result<Histogram> {
        let layout = Layout::new(&h.axes, &h.name, row_major)?;
        if h.bins.is_empty() {
            let storage = Storage::Empty(unweighted(&h.class_name));
            return layout.histogram(storage, &h.title);
        }
        // Every bin's coordinates are checked before the arrays of all cells are made.
        let mut placed = Vec::with_capacity(h.bins.len());
        let mut seen = HashSet::with_capacity(h.bins.len());
        for (k, bin) in h.bins.iter().enumerate() {
            let bad = |what: String| invalid(layout.name, format!("sparse bin {k} {what}"));
            if bin.coords.len() != h.axes.len() {
                let (coordinates, axes) = (bin.coords.len(), h.axes.len());
                return Err(bad(format!(
                    "has {coordinates} coordinates for {axes} axes"
                )));
            }
            // None for a bin in the underflow of a labelled axis.
            let mut position = Some(0);
            for ((d, &coordinate), skipped) in bin.coords.iter().enumerate().zip(layout.skipped()) {
                let last = layout.root_shape[d] - 1;
                let c = usize::try_from(coordinate).ok().filter(|&c| c <= last);
                let c = c.ok_or_else(|| {
                    bad(format!(
                        "has coordinate {coordinate} on axis {d}, outside 0..={last}"
                    ))
                })?;
                position = position
                    .zip(c.checked_sub(skipped))
                    .map(|(p, c)| p * layout.shape[d] + c);
            }
            if let Some(position) = position {
                if !seen.insert(position) {
                    return Err(bad("repeats coordinates of an earlier bin".into()));
                }
                placed.push((position, bin));
            }
        }
        let weighted = h.bins.iter().any(|bin| bin.sumw2.is_some());
        let mut values = vec![0.0; layout.cells];
        let mut sumw2 = weighted.then(|| vec![0.0; layout.cells]);
        for (position, bin) in placed {
            values[position] = bin.content;
            if let Some(sumw2) = &mut sumw2 {
                sumw2[position] = bin.sumw2.unwrap_or(0.0);
            }
        }
        let storage = layout.storage(&h.class_name, values, sumw2)?;
        layout.histogram(storage, &h.title)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// To ROOT: TH1-TH3, TProfile-TProfile3D

/// What [`to_root`] makes: a histogram (`TH1L` ... `TH3D`) or a profile (`TProfile`, `TProfile2D`, `TProfile3D`),
/// as hep-root's writer takes them.
#[derive(Debug, Clone)]
pub enum RootObject {
    Histogram(write::Histogram),
    Profile(write::Profile),
}

impl RootObject {
    /// The key name.
    pub fn name(&self) -> &str {
        match self {
            RootObject::Histogram(h) => &h.name,
            RootObject::Profile(p) => &p.histogram.name,
        }
    }

    /// The class written: `TH1L`, `TH2D`, `TProfile`, `TProfile2D`, `TProfile3D`, ...
    pub fn class_name(&self) -> &'static str {
        match self {
            RootObject::Histogram(h) => h.class.name(),
            RootObject::Profile(p) => p.class_name(),
        }
    }

    /// Adds it to a directory of a file to write (`add_histogram` or `add_profile`, which check it again).
    pub fn add_to(self, directory: &mut write::Directory) -> Result<()> {
        match self {
            RootObject::Histogram(h) => directory.add_histogram(h)?,
            RootObject::Profile(p) => directory.add_profile(p)?,
        }
        Ok(())
    }
}

/// Converts `h` with [`to_root`] and adds it to `directory` under `name`.
pub fn add(directory: &mut write::Directory, name: &str, h: &Histogram) -> Result<()> {
    to_root(h, name)?.add_to(directory)
}

/// An axis title: the `label` when it is not empty, or else the `name` (what hist's `axis.label` gives), except
/// that ROOT's own axis names `xaxis`, `yaxis` and `zaxis`, which `try_from` gives every axis from ROOT, give no
/// title.
fn axis_title(axis: &Axis) -> String {
    let title = match (axis.label(), axis.name()) {
        (None | Some(""), Some("xaxis" | "yaxis" | "zaxis")) => "",
        (None | Some(""), name) => name.unwrap_or_default(),
        (Some(label), _) => label,
    };
    title.to_string()
}

/// The labels of a ROOT axis: (bin, label) pairs.
type Labels = Vec<(usize, String)>;

/// The bins of a ROOT axis, and its labels.
fn binning(axis: &Axis, at: &str) -> Result<(write::Axis, Labels)> {
    let counting = |bins: usize| write::Axis::Variable((0..=bins).map(|k| k as f64).collect());
    let labelled = |labels: Vec<String>| {
        if labels.is_empty() {
            let reason = "a category axis without categories; ROOT needs a bin";
            return Err(Error::Unsupported(format!("{at}: {reason}")));
        }
        Ok((counting(labels.len()), (1..).zip(labels).collect()))
    };
    match &axis.kind {
        AxisKind::Regular {
            bins, lower, upper, ..
        } => {
            if *bins == 0 || lower >= upper {
                return Err(Error::Unsupported(format!(
                    "{at}: a regular axis of {bins} bins from {lower} to {upper}; ROOT needs a bin and lower < upper"
                )));
            }
            let (bins, min, max) = (*bins, *lower, *upper);
            Ok((write::Axis::Fixed { bins, min, max }, vec![]))
        }
        AxisKind::Variable { edges, .. } => Ok((write::Axis::Variable(edges.clone()), vec![])),
        AxisKind::CategoryStr { categories, .. } => labelled(categories.clone()),
        AxisKind::CategoryInt { categories, .. } => {
            labelled(categories.iter().map(i64::to_string).collect())
        }
        AxisKind::Boolean => Ok((counting(2), vec![])),
    }
}

/// `h` as an object for hep-root's writer, named `name`; see the [module](self) for the rules, and what is kept,
/// dropped and refused.
pub fn to_root(h: &Histogram, name: &str) -> Result<RootObject> {
    use HistogramClass as C;
    h.validate()?;
    let dimension = h.axes.len();
    if !(1..=3).contains(&dimension) {
        return Err(Error::Unsupported(format!(
            "a histogram of {dimension} axes; ROOT's histograms have 1 to 3"
        )));
    }
    let binnings = h.axes.iter().enumerate();
    let (axes, labels): (Vec<_>, Vec<_>) = binnings
        .map(|(i, a)| binning(a, &format!("axes[{i}]")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let root_shape: Vec<usize> = h.axes.iter().map(|a| a.bins() + 2).collect();
    let cells = cell_count(&root_shape);
    if cells > i32::MAX as usize {
        return Err(Error::Unsupported(
            "more cells, underflow and overflow included, than a ROOT histogram holds (2^31 - 1)"
                .into(),
        ));
    }
    // hep-root writes an object of at most `MAX_OBJECT_SIZE` bytes, and its arrays take 8 bytes a cell each: an
    // object beyond that is refused here, before any array of it is made (an empty storage of 2^28 cells comes from
    // a file of a few hundred bytes).
    let storage_type = h.storage.storage_type();
    let arrays = storage_type.keys().len();
    if cells.saturating_mul(8 * arrays) > write::MAX_OBJECT_SIZE {
        return Err(Error::Unsupported(format!(
            "{cells} cells in {arrays} arrays of 8 bytes a cell: more than the {} bytes hep-root writes in one object",
            write::MAX_OBJECT_SIZE
        )));
    }
    if let Storage::Int { values } = &h.storage {
        // i64::MAX rounds to 2^63, which is not an i64: the comparison in i128 sees it.
        if let Some(v) = values.iter().find(|&&v| (v as f64) as i128 != v as i128) {
            return Err(Error::Unsupported(format!(
                "the int value {v}: hep-root's writer passes contents through f64, which does not hold it exactly"
            )));
        }
    }
    let is_profile = matches!(storage_type, StorageType::Mean | StorageType::WeightedMean);
    // uproot keeps the flow cells of a histogram only when every axis has both (otherwise all are 0), and those of a
    // profile always.
    let flow = is_profile || h.axes.iter().all(|a| a.underflow() && a.overflow());
    let shape = h.shape(flow);
    let strides = column_major(&root_shape);
    // Where the first cell goes: past ROOT's underflow along each axis whose underflow is not kept.
    let first = h.axes.iter().zip(&strides);
    let first = first.map(|(a, stride)| !(flow && a.underflow()) as usize * stride);
    let first = first.sum();
    // The cells of `h`, given in its order, where ROOT has them.
    let place = |cells_of_h: Vec<f64>| {
        let mut out = vec![0.0; cells];
        let mut next = cells_of_h.into_iter();
        walk(&shape, &strides, first, &mut |cell| {
            out[cell] = next.next().unwrap_or(0.0)
        });
        out
    };
    let class = match storage_type {
        StorageType::Int => [C::TH1L, C::TH2L, C::TH3L],
        _ => [C::TH1D, C::TH2D, C::TH3D],
    };
    let title = h.label().or(h.name()).unwrap_or_default();
    let mut out = write::Histogram::new(class[dimension - 1], name, title, axes[0].clone());
    let mut titles = h.axes.iter().map(axis_title);
    [out.x_title, out.y_title, out.z_title] = [(); 3].map(|()| titles.next().unwrap_or_default());
    for (of_axis, labels) in out.labels.iter_mut().zip(labels) {
        *of_axis = labels;
    }
    out.axes = axes;
    let values = h.values(flow);
    let variances = h.variances(flow);
    if !is_profile {
        out.contents = place(values);
        out.sumw2 = variances.map(place).unwrap_or_default();
        // fEntries as uproot sets it: the sum of every cell written, flow cells included.
        out.entries = Some(out.contents.iter().sum());
        return Ok(RootObject::Histogram(out));
    }
    let weights = |flow: bool| h.counts(flow).or_else(|| h.sum_of_weights(flow));
    let (w, w2) = (
        weights(true).unwrap_or_default(),
        h.sum_of_weights_squared(true),
    );
    let (mut sum_wy, mut sum_wy2) = (values, variances.unwrap_or_default());
    for (c, &w) in w.iter().enumerate() {
        let (mean, variance) = (sum_wy[c], sum_wy2[c]);
        let denominator = match &w2 {
            Some(w2) => weighted_denominator(w, w2[c]),
            None => w - 1.0,
        };
        (sum_wy[c], sum_wy2[c]) = if w == 0.0 {
            (0.0, 0.0)
        } else {
            let deviations = deviations(variance, denominator);
            (w * mean, deviations + w * (mean * mean))
        };
    }
    out.contents = place(sum_wy);
    out.sumw2 = place(sum_wy2);
    // fEntries as uproot sets it: the sum of weights of the bins, flow bins excluded.
    out.entries = weights(false).map(|w| w.iter().sum());
    let mut profile = write::Profile::new(name, title, write::Axis::Variable(vec![0.0, 1.0]));
    profile.histogram = out;
    profile.bin_entries = place(w);
    profile.bin_sumw2 = w2.map(place).unwrap_or_default();
    Ok(RootObject::Profile(profile))
}

// ---------------------------------------------------------------------------------------------------------------
// UHI in RNTuple (UHI 1.2.1 `uhi.io.root` / `uhi.io.uproot` spec)

/// Options for writing UHI histograms as Format 1.0 `ROOT::RNTuple` objects.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct RntupleOptions {
    /// Write storages in sparse UHI form (scalar histograms stay dense, empty storages stay empty).
    pub sparse: bool,
    /// Underlying `hep-root` RNTuple writer options (compression, page size, checksums, timestamp, UUID).
    pub write_options: RNTupleWriteOptions,
}

impl RntupleOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sparse(mut self, sparse: bool) -> Self {
        self.sparse = sparse;
        self
    }

    pub fn with_write_options(mut self, write_options: RNTupleWriteOptions) -> Self {
        self.write_options = write_options;
        self
    }

    pub fn with_compression(mut self, compression: write::Compression) -> Self {
        self.write_options.compression = compression;
        self
    }
}

/// Whether `ntuple` has the UHI-in-RNTuple header shape: 1 entry and a top-level `std::string` field `"uhi"`.
fn is_uhi_rntuple(ntuple: &RNTuple) -> bool {
    ntuple.entries == 1
        && ntuple.top_fields().iter().any(|f| {
            f.name == "uhi" && f.structure == Structure::Plain && f.type_name == "std::string"
        })
}

/// The one entry of the RNTuple field `path`, a flat vector of numbers.
fn vector(field: FieldData, path: &str, at: &str) -> Result<Array> {
    let bad = |what: &str| invalid(at, format!("RNTuple field {path:?} {what}"));
    let FieldData::Collection { offsets, items } = field else {
        return Err(bad("must be a 1D collection of numbers"));
    };
    let &[0, length] = &offsets[..] else {
        return Err(bad("has unexpected collection offsets"));
    };
    let FieldData::Values(values) = *items else {
        return Err(bad("must hold numeric values"));
    };
    let held = values.len();
    if held as u64 != length {
        return Err(bad(&format!("holds {held} values for offset {length}")));
    }
    if held > MAX_CELLS.saturating_mul(MAX_AXES) {
        return Err(bad(&format!("holds {held} values, exceeding limits")));
    }
    let kind = match values.kind {
        Kind::F64 => "f8",
        Kind::F32 => "f4",
        Kind::I64 => "i8",
        Kind::I32 => "i4",
        Kind::I16 => "i2",
        Kind::I8 => "i1",
        Kind::U64 => "u8",
        Kind::U32 => "u4",
        Kind::U16 => "u2",
        Kind::U8 => "u1",
        Kind::Bool => {
            return Err(Error::Unsupported(format!(
                "{at}: RNTuple field {path:?} holds booleans, not numbers"
            )))
        }
    };
    Ok(Array {
        shape: vec![held],
        numbers: npy::decode(&values.bytes, kind, false),
    })
}

/// The histogram of an RNTuple; `at` names it in errors, and `budget` is what the sparse storages of the file may
/// still fill in.
fn read_one<S: ByteSource>(
    file: &RootFile<S>,
    ntuple: &RNTuple,
    at: &str,
    budget: &mut usize,
) -> Result<Histogram> {
    if ntuple.entries != 1 {
        let reason = format!("a UHI RNTuple must have 1 entry, not {}", ntuple.entries);
        return Err(invalid(at, reason));
    }
    let has_field = |name: &str| ntuple.top_fields().iter().any(|f| f.name == name);
    if !has_field("uhi") {
        return Err(invalid(at, "the RNTuple has no \"uhi\" field"));
    }
    let bad = |what: &str| invalid(join(at, "uhi"), format!("the \"uhi\" {what}"));
    let FieldData::Strings { offsets, bytes } = file.read_field(ntuple, "uhi", 0, 1)? else {
        return Err(bad("field must be a string (std::string)"));
    };
    let &[start, end, ..] = &offsets[..] else {
        return Err(bad("field has no entry"));
    };
    let range = usize::try_from(start).ok().zip(usize::try_from(end).ok());
    let text = range
        .and_then(|(start, end)| bytes.get(start..end))
        .ok_or_else(|| bad("string offsets run past its bytes"))?;
    let text = std::str::from_utf8(text).map_err(|_| bad("field is not UTF-8 text"))?;
    let value = tree::parse(text).map_err(|e| invalid(at, format!("JSON syntax: {e}")))?;
    let mut loaded = HashSet::new();
    let load = &mut |path: &str, at: &str| {
        if !loaded.insert(path.to_string()) {
            let reason = format!("the RNTuple field {path:?} is referenced by an earlier key too");
            return Err(invalid(at, reason));
        }
        if !has_field(path) {
            return Err(invalid(at, format!("the RNTuple has no field {path:?}")));
        }
        vector(file.read_field(ntuple, path, 0, 1)?, path, at)
    };
    let within = match at {
        "" => String::new(),
        at => format!("{at}:"),
    };
    let flat = true;
    json::histogram(value, &within, &mut Source { load, flat, budget })
}

/// Reads one UHI histogram stored as a Format 1.0 `ROOT::RNTuple` at `path` (e.g. `"h"` or `"dir/h"`).
pub fn read_rntuple<S: ByteSource>(file: &RootFile<S>, path: &str) -> Result<Histogram> {
    let ntuple = file.rntuple_at(path)?;
    read_one(file, &ntuple, path, &mut { MAX_CELLS })
}

/// Reads one UHI histogram from an already-opened Format 1.0 `ROOT::RNTuple`.
pub fn read_rntuple_from<S: ByteSource>(file: &RootFile<S>, ntuple: &RNTuple) -> Result<Histogram> {
    read_one(file, ntuple, &ntuple.name, &mut { MAX_CELLS })
}

/// Discovers and reads every UHI `ROOT::RNTuple` in `file`, recursively through directories, keyed by path
/// (`"h"`, `"run1/h"`, ...). Non-UHI RNTuples (entries != 1, or lacking a top-level `std::string` field `"uhi"`)
/// and all other ROOT objects are skipped.
pub fn read_rntuples<S: ByteSource>(file: &RootFile<S>) -> Result<BTreeMap<String, Histogram>> {
    let mut out = BTreeMap::new();
    let mut budget = MAX_CELLS;
    let mut pending = vec![(String::new(), file.keys().to_vec())];
    let mut visited = HashSet::new();
    while let Some((directory, keys)) = pending.pop() {
        for key in hep_root::file::latest_cycles(&keys) {
            let path = match directory.as_str() {
                "" => key.name.clone(),
                directory => format!("{directory}/{}", key.name),
            };
            match classify(&key.class_name) {
                ObjectKind::Directory if visited.insert(key.seek_key) => {
                    let keys = file.directory_keys_at(&path)?;
                    pending.push((path, keys));
                }
                ObjectKind::RNTuple if key.class_name == "ROOT::RNTuple" => {
                    let ntuple = file.rntuple(key)?;
                    if is_uhi_rntuple(&ntuple) {
                        let h = read_one(file, &ntuple, &path, &mut budget)?;
                        out.insert(path, h);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(out)
}

/// Opens the local ROOT file at `path` and reads every UHI `ROOT::RNTuple` in it (see [`read_rntuples`]).
pub fn read_rntuple_file(path: impl AsRef<Path>) -> Result<BTreeMap<String, Histogram>> {
    let file = RootFile::open(LocalFile::open(path)?)?;
    read_rntuples(&file)
}

/// The fields that hold a histogram (its JSON, then each array), and their one entry.
fn fields(h: &Histogram, sparse: bool) -> (RNTupleSchema, Vec<FieldData>) {
    let mut schema = RNTupleSchema::new().field("uhi", FieldSpec::String);
    let mut arrays = Vec::new();
    let mut text = String::new();
    json::write_histogram(
        &mut text,
        h,
        sparse,
        &mut |out, axis, key, _shape, array| {
            let field = match axis {
                Some(i) => format!("axis_{i}_{key}"),
                None => key.to_string(),
            };
            json::push_string(out, &field);
            let (spec, kind) = match array {
                ArrayRef::Int(_) => (FieldSpec::I64, Kind::I64),
                ArrayRef::Float(_) => (FieldSpec::F64, Kind::F64),
            };
            schema.add_field(field, FieldSpec::vector(spec));
            let mut bytes = Vec::new();
            array.write_le_bytes(&mut bytes);
            let counts = None;
            arrays.push(FieldData::Collection {
                offsets: vec![0, array.len() as u64],
                items: Box::new(FieldData::Values(Values {
                    kind,
                    bytes,
                    counts,
                })),
            });
        },
    );
    let bytes = text.into_bytes();
    let offsets = vec![0, bytes.len() as u64];
    arrays.insert(0, FieldData::Strings { offsets, bytes });
    (schema, arrays)
}

/// Writes a file of one histogram with the RNTuple writer that `create` makes.
fn write_one<W: Write + Seek>(
    h: &Histogram,
    options: &RntupleOptions,
    create: impl FnOnce(RNTupleSchema, RNTupleWriteOptions) -> Result<RNTupleFileWriter<W>, WriteError>,
) -> Result<W> {
    h.validate()?;
    let (schema, columns) = fields(h, options.sparse);
    let mut ntuple = create(schema, options.write_options.clone())?;
    ntuple.fill_batch(&columns)?;
    Ok(ntuple.finish()?)
}

/// Writes one UHI histogram as a Format 1.0 `ROOT::RNTuple` named `name` into a standalone ROOT file on `writer`,
/// returning `writer`.
pub fn write_rntuple<W: Write + Seek>(
    writer: W,
    name: &str,
    histogram: &Histogram,
    options: &RntupleOptions,
) -> Result<W> {
    write_one(histogram, options, |schema, options| {
        RNTupleFileWriter::new(writer, "uhi.root", name, schema, options)
    })
}

/// Writes one UHI histogram as a Format 1.0 `ROOT::RNTuple` named `name` into a new ROOT file at `path`.
pub fn write_rntuple_file(
    path: impl AsRef<Path>,
    name: &str,
    histogram: &Histogram,
    options: &RntupleOptions,
) -> Result<()> {
    write_one(histogram, options, |schema, options| {
        RNTupleFileWriter::create(path, name, schema, options)
    })?
    .flush()?;
    Ok(())
}

/// Writes named UHI histograms as Format 1.0 `ROOT::RNTuple` objects into one ROOT file on `writer`, returning
/// `writer`. Names may contain `/` to place histograms inside ROOT subdirectories (e.g. `"run1/h"`).
pub fn write_rntuples<'a, W: Write + Seek, N: AsRef<str>>(
    writer: W,
    file_name: &str,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &RntupleOptions,
) -> Result<W> {
    let mut file_options = write::Options::default();
    file_options.compression = options.write_options.compression;
    file_options.time = options.write_options.time;
    file_options.uuid = options.write_options.uuid;
    let mut file = write::FileWriter::new(writer, file_name, &file_options)?;
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        if name.split('/').any(str::is_empty) {
            return Err(invalid("", format!("{name:?} is not a valid RNTuple path")));
        }
        if !names.insert(name.to_string()) {
            return Err(invalid("", format!("the name {name:?} is given twice")));
        }
        h.validate().map_err(|e| e.within(&format!("[{name:?}]")))?;
        let (directory, leaf) = name.rsplit_once('/').unwrap_or(("", name));
        let (schema, columns) = fields(h, options.sparse);
        let mut ntuple =
            file.create_rntuple(directory, leaf, schema, options.write_options.clone())?;
        ntuple.fill_batch(&columns)?;
        ntuple.finish()?;
    }
    Ok(file.finish()?)
}

/// Writes named UHI histograms as Format 1.0 `ROOT::RNTuple` objects into a new ROOT file at `path`.
pub fn write_rntuples_file<'a, N: AsRef<str>>(
    path: impl AsRef<Path>,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &RntupleOptions,
) -> Result<()> {
    let path = path.as_ref();
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let file = std::fs::File::create(path)?;
    write_rntuples(BufWriter::new(file), &file_name, histograms, options)?.flush()?;
    Ok(())
}
