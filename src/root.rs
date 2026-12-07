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
use hep_root::write::{self, HistogramClass};
use hep_root::{
    classify, AnyHistogram, ByteSource, FieldData, Histogram1D, Histogram2D, Histogram3D,
    LocalFile, NdHistogram, ObjectKind, Profile, Profile2D, Profile3D, ProfileBins, RNTuple,
    RootFile, SparseHistogram, Values,
};

use crate::array::{integer, Array, Numbers};
use crate::axis::{Axis, AxisKind};
use crate::error::{invalid, join, Error, Result};
use crate::histogram::{cell_count, too_many, Histogram, MAX_AXES, MAX_CELLS};
use crate::json::{self, ArraySink, Arrays, Budget};
use crate::storage::{ArrayRef, Storage, StorageType};

// ---------------------------------------------------------------------------------------------------------------
// From ROOT: TH1-TH3, TProfile-TProfile3D, THn, THnSparse

/// One axis, and whether ROOT's underflow cell along it is dropped (a labelled axis).
fn axis(a: &hep_root::Axis, at: &str) -> Result<(Axis, bool)> {
    let (kind, labelled) = if !a.labels.is_empty() {
        if a.labels.len() != a.bins {
            return Err(Error::Unsupported(format!(
                "{at}: axis {} has {} labels for {} bins; a category axis needs one label per bin",
                a.name,
                a.labels.len(),
                a.bins
            )));
        }
        let mut slots: Vec<Option<&str>> = vec![None; a.bins];
        for (bin, label) in &a.labels {
            if *bin == 0 || *bin > a.bins {
                return Err(Error::Unsupported(format!(
                    "{at}: axis {} labels bin {bin}, outside 1..={}; a category axis needs one label per bin",
                    a.name, a.bins
                )));
            }
            let slot = &mut slots[*bin - 1];
            if slot.is_some() {
                return Err(Error::Unsupported(format!(
                    "{at}: axis {} gives more than one label to bin {bin}; a category axis needs one label per bin",
                    a.name
                )));
            }
            *slot = Some(label.as_str());
        }
        let mut seen = HashSet::with_capacity(a.bins);
        let mut categories = Vec::with_capacity(a.bins);
        for (i, slot) in slots.into_iter().enumerate() {
            let Some(label) = slot else {
                return Err(Error::Unsupported(format!(
                    "{at}: axis {} has no label for bin {}; a category axis needs one label per bin",
                    a.name,
                    i + 1
                )));
            };
            if !seen.insert(label) {
                return Err(Error::Unsupported(format!(
                    "{at}: axis {} gives the label {label:?} to two bins",
                    a.name
                )));
            }
            categories.push(label.to_string());
        }
        (
            AxisKind::CategoryStr {
                categories,
                flow: true,
            },
            true,
        )
    } else if !a.edges.is_empty() {
        if a.bins.checked_add(1) != Some(a.edges.len()) {
            return Err(invalid(
                at,
                format!(
                    "axis {} has {} edges for {} bins",
                    a.name,
                    a.edges.len(),
                    a.bins
                ),
            ));
        }
        (
            AxisKind::Variable {
                edges: a.edges.clone(),
                underflow: true,
                overflow: true,
                circular: false,
            },
            false,
        )
    } else {
        (
            AxisKind::Regular {
                bins: a.bins,
                lower: a.min,
                upper: a.max,
                underflow: true,
                overflow: true,
                circular: false,
            },
            false,
        )
    };
    Ok((
        Axis::new(kind)
            .with_metadata("name", a.name.as_str())
            .with_metadata("label", a.title.as_str()),
        labelled,
    ))
}

/// The axes of a histogram, and helpers reordering ROOT's cells (x-fastest for TH1-TH3 / TProfile*, or row-major
/// for THn) into UHI's row-major order without the underflow of labelled axes.
struct Layout {
    axes: Vec<Axis>,
    root_extents: Vec<usize>,
    skips: Vec<usize>,
    cells: usize,
    at: String,
}

impl Layout {
    fn new(axes: &[&hep_root::Axis], name: &str) -> Result<Layout> {
        let at = name.to_string();
        if axes.len() > MAX_AXES {
            return Err(invalid(
                &at,
                format!("{} axes (at most {MAX_AXES})", axes.len()),
            ));
        }
        let mut out_axes = Vec::with_capacity(axes.len());
        let mut root_extents = Vec::with_capacity(axes.len());
        let mut skips = Vec::with_capacity(axes.len());
        for a in axes {
            let (axis, labelled) = axis(a, &at)?;
            let extent = a.bins.checked_add(2).ok_or_else(|| {
                invalid(
                    &at,
                    format!("axis {} has too many bins ({})", a.name, a.bins),
                )
            })?;
            out_axes.push(axis);
            root_extents.push(extent);
            skips.push(labelled as usize);
        }
        let cells = cell_count(&out_axes, true).ok_or_else(|| too_many(&at, &out_axes))?;
        Ok(Layout {
            axes: out_axes,
            root_extents,
            skips,
            cells,
            at,
        })
    }

    fn check_len(&self, len: usize, what: &str) -> Result<()> {
        let expected = self
            .root_extents
            .iter()
            .try_fold(1usize, |n, &e| n.checked_mul(e));
        if expected != Some(len) {
            let bins: Vec<usize> = self.root_extents.iter().map(|e| e - 2).collect();
            return Err(invalid(
                &self.at,
                format!("{len} {what} for axes of {bins:?} bins (with underflow and overflow)"),
            ));
        }
        Ok(())
    }

    /// Reorder ROOT global-bin cells (x fastest, all flow bins) into UHI row-major order (last axis fastest,
    /// without labelled-axis underflow).
    fn reorder(&self, cells: &[f64], what: &str) -> Result<Vec<f64>> {
        self.check_len(cells.len(), what)?;
        let extents: Vec<usize> = self.axes.iter().map(Axis::extent).collect();
        let mut out = Vec::with_capacity(self.cells);
        let mut index = vec![0usize; extents.len()];
        for _ in 0..self.cells {
            let position = (0..index.len()).rev().fold(0, |p, d| {
                p * self.root_extents[d] + index[d] + self.skips[d]
            });
            out.push(cells[position]);
            for d in (0..index.len()).rev() {
                index[d] += 1;
                if index[d] < extents[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok(out)
    }

    /// Extract UHI row-major cells from a `TNDArray` row-major buffer (last axis fastest, all flow bins),
    /// dropping underflow cells along labelled axes.
    fn reorder_row_major(&self, cells: &[f64], what: &str) -> Result<Vec<f64>> {
        self.check_len(cells.len(), what)?;
        if self.skips.iter().all(|&s| s == 0) {
            return Ok(cells.to_vec());
        }
        let extents: Vec<usize> = self.axes.iter().map(Axis::extent).collect();
        let mut out = Vec::with_capacity(self.cells);
        let mut index = vec![0usize; extents.len()];
        for _ in 0..self.cells {
            let position = (0..index.len()).fold(0, |p, d| {
                p * self.root_extents[d] + index[d] + self.skips[d]
            });
            out.push(cells[position]);
            for d in (0..index.len()).rev() {
                index[d] += 1;
                if index[d] < extents[d] {
                    break;
                }
                index[d] = 0;
            }
        }
        Ok(out)
    }

    fn histogram(self, storage: Storage, name: &str, title: &str) -> Result<Histogram> {
        Ok(Histogram::new(self.axes, storage)?
            .with_metadata("name", name)
            .with_metadata("label", title))
    }
}

/// Whether a `THn*` class name stores integer bin counts.
fn is_nd_int_class(class: &str) -> bool {
    let c = class.trim();
    if matches!(c, "THnC" | "THnS" | "THnI" | "THnL" | "THnL64") {
        return true;
    }
    if let Some(inner) = c.strip_prefix("THnT<").and_then(|s| s.strip_suffix('>')) {
        return matches!(
            inner.trim(),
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
        );
    }
    false
}

/// Whether a `THnSparse*` class name stores integer bin counts.
fn is_sparse_int_class(class: &str) -> bool {
    let c = class.trim();
    if matches!(
        c,
        "THnSparseC" | "THnSparseS" | "THnSparseI" | "THnSparseL" | "THnSparseL64"
    ) {
        return true;
    }
    if let Some(inner) = c
        .strip_prefix("THnSparseT<")
        .and_then(|s| s.strip_suffix('>'))
    {
        return matches!(
            inner.trim(),
            "TArrayC" | "TArrayS" | "TArrayI" | "TArrayL" | "TArrayL64"
        );
    }
    false
}

/// The storage of a TH1, TH2 or TH3.
fn storage(layout: &Layout, class: &str, contents: &[f64], sumw2: &[f64]) -> Result<Storage> {
    let values = layout.reorder(contents, "contents")?;
    if !sumw2.is_empty() {
        return Ok(Storage::Weighted {
            values,
            variances: layout.reorder(sumw2, "fSumw2 values")?,
        });
    }
    if class.starts_with("TH") && class.ends_with(['C', 'S', 'I', 'L']) {
        let values = values
            .iter()
            .map(|&v| {
                integer(v).ok_or_else(|| {
                    invalid(
                        &layout.at,
                        format!("the {class} content {v} is not a 64-bit integer"),
                    )
                })
            })
            .collect::<Result<_>>()?;
        return Ok(Storage::Int { values });
    }
    Ok(Storage::Double { values })
}

/// Weighted sample variance denominator `Σw - Σw² / Σw`, computed as `(w * w - w2) / w` so a single fill
/// (`w2 == w * w`) gives exact `0.0` instead of floating-point rounding noise on non-dyadic weights.
fn weighted_denominator(w: f64, w2: f64) -> f64 {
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

/// The storage of a TProfile, TProfile2D or TProfile3D.
fn profile_storage(layout: &Layout, bins: &ProfileBins) -> Result<Storage> {
    let cells = bins.bin_entries.len();
    layout.check_len(cells, "bin entries")?;
    if bins.sum_wy.len() != cells {
        return Err(invalid(
            &layout.at,
            format!("{} bin contents for {cells} cells", bins.sum_wy.len()),
        ));
    }
    if bins.sum_wy2.len() != cells {
        return Err(invalid(
            &layout.at,
            format!("{} fSumw2 values for {cells} cells", bins.sum_wy2.len()),
        ));
    }
    if !bins.bin_sumw2.is_empty() && bins.bin_sumw2.len() != cells {
        return Err(invalid(
            &layout.at,
            format!(
                "{} fBinSumw2 values for {cells} cells",
                bins.bin_sumw2.len()
            ),
        ));
    }
    let counts = &bins.bin_entries;
    let means: Vec<f64> = (0..cells).map(|c| bins.content(c)).collect();
    let deviations: Vec<f64> = (0..cells)
        .map(|c| {
            let (w, mean) = (counts[c], means[c]);
            (bins.sum_wy2[c] - w * (mean * mean)).max(0.0)
        })
        .collect();
    if bins.bin_sumw2.is_empty() {
        let variances: Vec<f64> = deviations
            .iter()
            .zip(counts)
            .map(|(&d, &n)| {
                if n == 0.0 {
                    -0.0
                } else if n - 1.0 <= 0.0 || !n.is_finite() {
                    f64::NAN
                } else {
                    d / (n - 1.0)
                }
            })
            .collect();
        return Ok(Storage::Mean {
            counts: layout.reorder(counts, "bin entries")?,
            values: layout.reorder(&means, "bin means")?,
            variances: layout.reorder(&variances, "variances")?,
        });
    }
    let variances: Vec<f64> = (0..cells)
        .map(|c| {
            let denom = weighted_denominator(counts[c], bins.bin_sumw2[c]);
            if denom <= 0.0 || !denom.is_finite() {
                f64::NAN
            } else {
                deviations[c] / denom
            }
        })
        .collect();
    Ok(Storage::WeightedMean {
        sum_of_weights: layout.reorder(counts, "bin entries")?,
        sum_of_weights_squared: layout.reorder(&bins.bin_sumw2, "fBinSumw2 values")?,
        values: layout.reorder(&means, "bin means")?,
        variances: layout.reorder(&variances, "variances")?,
    })
}

impl TryFrom<&Histogram1D> for Histogram {
    type Error = Error;

    /// See the [module](self) for what is kept and dropped.
    fn try_from(h: &Histogram1D) -> Result<Histogram> {
        let layout = Layout::new(&[&h.x_axis], &h.name)?;
        let storage = storage(&layout, &h.class_name, &h.contents, &h.sumw2)?;
        layout.histogram(storage, &h.name, &h.title)
    }
}

impl TryFrom<&Histogram2D> for Histogram {
    type Error = Error;

    /// See the [module](self) for what is kept and dropped.
    fn try_from(h: &Histogram2D) -> Result<Histogram> {
        let layout = Layout::new(&[&h.x_axis, &h.y_axis], &h.name)?;
        let storage = storage(&layout, &h.class_name, &h.contents, &h.sumw2)?;
        layout.histogram(storage, &h.name, &h.title)
    }
}

impl TryFrom<&Histogram3D> for Histogram {
    type Error = Error;

    /// See the [module](self) for what is kept and dropped.
    fn try_from(h: &Histogram3D) -> Result<Histogram> {
        let layout = Layout::new(&[&h.x_axis, &h.y_axis, &h.z_axis], &h.name)?;
        let storage = storage(&layout, &h.class_name, &h.contents, &h.sumw2)?;
        layout.histogram(storage, &h.name, &h.title)
    }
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

impl TryFrom<&Profile> for Histogram {
    type Error = Error;

    /// See the [module](self) for what is kept and dropped.
    fn try_from(p: &Profile) -> Result<Histogram> {
        let h = &p.histogram;
        let layout = Layout::new(&[&h.x_axis], &h.name)?;
        let storage = profile_storage(&layout, &p.bins)?;
        layout.histogram(storage, &h.name, &h.title)
    }
}

impl TryFrom<&Profile2D> for Histogram {
    type Error = Error;

    /// See the [module](self) for what is kept and dropped.
    fn try_from(p: &Profile2D) -> Result<Histogram> {
        let h = &p.histogram;
        let layout = Layout::new(&[&h.x_axis, &h.y_axis], &h.name)?;
        let storage = profile_storage(&layout, &p.bins)?;
        layout.histogram(storage, &h.name, &h.title)
    }
}

impl TryFrom<&Profile3D> for Histogram {
    type Error = Error;

    /// See the [module](self) for what is kept and dropped.
    fn try_from(p: &Profile3D) -> Result<Histogram> {
        let h = &p.histogram;
        let layout = Layout::new(&[&h.x_axis, &h.y_axis, &h.z_axis], &h.name)?;
        let storage = profile_storage(&layout, &p.bins)?;
        layout.histogram(storage, &h.name, &h.title)
    }
}

impl TryFrom<&NdHistogram> for Histogram {
    type Error = Error;

    /// Converts a dense ROOT `THn*` histogram (row-major `TNDArray` storage) into a UHI [`Histogram`].
    ///
    /// An unfilled `THn` (`contents` and `sumw2` both empty) becomes [`Storage::Empty`] of the class's type
    /// (`int` or `double`). See the [module](self) for what is kept and dropped.
    fn try_from(h: &NdHistogram) -> Result<Histogram> {
        let axis_refs: Vec<&hep_root::Axis> = h.axes.iter().collect();
        let layout = Layout::new(&axis_refs, &h.name)?;
        let is_int = is_nd_int_class(&h.class_name);
        let storage = if h.contents.is_empty() && h.sumw2.is_empty() {
            Storage::Empty(if is_int {
                StorageType::Int
            } else {
                StorageType::Double
            })
        } else {
            let values = layout.reorder_row_major(&h.contents, "contents")?;
            if !h.sumw2.is_empty() {
                let variances = layout.reorder_row_major(&h.sumw2, "fSumw2 values")?;
                Storage::Weighted { values, variances }
            } else if is_int {
                let values = values
                    .iter()
                    .map(|&v| {
                        integer(v).ok_or_else(|| {
                            invalid(
                                &layout.at,
                                format!("the {} content {v} is not a 64-bit integer", h.class_name),
                            )
                        })
                    })
                    .collect::<Result<_>>()?;
                Storage::Int { values }
            } else {
                Storage::Double { values }
            }
        };
        layout.histogram(storage, &h.name, &h.title)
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
        let axis_refs: Vec<&hep_root::Axis> = h.axes.iter().collect();
        let layout = Layout::new(&axis_refs, &h.name)?;
        let has_sumw2 = h.bins.iter().any(|b| b.sumw2.is_some());
        let is_int = !has_sumw2 && is_sparse_int_class(&h.class_name);
        if h.bins.is_empty() {
            let st = if is_int {
                StorageType::Int
            } else {
                StorageType::Double
            };
            return layout.histogram(Storage::Empty(st), &h.name, &h.title);
        }
        let extents: Vec<usize> = layout.axes.iter().map(Axis::extent).collect();
        let ndim = h.axes.len();
        // Validate every bin's coordinates before allocating dense storage arrays.
        let mut placements: Vec<(usize, usize)> = Vec::with_capacity(h.bins.len());
        let mut seen = HashSet::with_capacity(h.bins.len());
        for (k, bin) in h.bins.iter().enumerate() {
            if bin.coords.len() != ndim {
                return Err(invalid(
                    &layout.at,
                    format!(
                        "sparse bin {k} has {} coordinates for {ndim} axes",
                        bin.coords.len()
                    ),
                ));
            }
            let mut drop_underflow = false;
            let mut pos = 0usize;
            for (d, &coord) in bin.coords.iter().enumerate() {
                if coord < 0 || (coord as usize) >= layout.root_extents[d] {
                    return Err(invalid(
                        &layout.at,
                        format!(
                            "sparse bin {k} has coordinate {coord} on axis {d}, outside 0..={}",
                            layout.root_extents[d] - 1
                        ),
                    ));
                }
                let c = coord as usize;
                if c < layout.skips[d] {
                    drop_underflow = true;
                } else if !drop_underflow {
                    pos = pos * extents[d] + (c - layout.skips[d]);
                }
            }
            if !drop_underflow {
                if !seen.insert(pos) {
                    return Err(invalid(
                        &layout.at,
                        format!("sparse bin {k} repeats coordinates of an earlier bin"),
                    ));
                }
                placements.push((k, pos));
            }
        }
        let storage = if has_sumw2 {
            let mut values = vec![0.0; layout.cells];
            let mut variances = vec![0.0; layout.cells];
            for (k, pos) in placements {
                let bin = &h.bins[k];
                values[pos] = bin.content;
                variances[pos] = bin.sumw2.unwrap_or(0.0);
            }
            Storage::Weighted { values, variances }
        } else if is_int {
            let mut values = vec![0i64; layout.cells];
            for (k, pos) in placements {
                let v = h.bins[k].content;
                values[pos] = integer(v).ok_or_else(|| {
                    invalid(
                        &layout.at,
                        format!("the {} content {v} is not a 64-bit integer", h.class_name),
                    )
                })?;
            }
            Storage::Int { values }
        } else {
            let mut values = vec![0.0; layout.cells];
            for (k, pos) in placements {
                values[pos] = h.bins[k].content;
            }
            Storage::Double { values }
        };
        layout.histogram(storage, &h.name, &h.title)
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

/// The object's title: the `label` when there is one, even empty (as `try_from` sets it from an empty ROOT
/// title), or else the `name`, or else nothing.
fn title(metadata: &crate::Metadata) -> String {
    let text = |key: &str| metadata.get(key).and_then(|v| v.as_str()).map(String::from);
    text("label").or_else(|| text("name")).unwrap_or_default()
}

/// An axis title: the `label` when it is not empty, or else the `name` (what hist's `axis.label` gives), except
/// that ROOT's own axis names `xaxis`, `yaxis` and `zaxis`, which `try_from` gives every axis from ROOT, give no
/// title.
fn axis_title(metadata: &crate::Metadata) -> String {
    let text = |key: &str| {
        metadata
            .get(key)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
    };
    match (text("label"), text("name")) {
        (Some(label), _) => label.to_string(),
        (None, Some("xaxis" | "yaxis" | "zaxis")) | (None, None) => String::new(),
        (None, Some(name)) => name.to_string(),
    }
}

/// A ROOT axis of `h`: its binning, its labels, and how its UHI cells sit among ROOT's `bins + 2`.
struct RootAxis {
    binning: write::Axis,
    labels: Vec<(usize, String)>,
    title: String,
    bins: usize,
    underflow: bool,
    overflow: bool,
}

impl RootAxis {
    fn new(axis: &Axis, i: usize) -> Result<RootAxis> {
        let at = format!("axes[{i}]");
        let counting = |n: usize| write::Axis::Variable((0..=n).map(|k| k as f64).collect());
        let (binning, labels) = match &axis.kind {
            AxisKind::Regular {
                bins, lower, upper, ..
            } => {
                if *bins == 0 || lower >= upper {
                    return Err(Error::Unsupported(format!("{at}: a regular axis of {bins} bins from {lower} to {upper}; ROOT needs a bin and lower < upper")));
                }
                (
                    write::Axis::Fixed {
                        bins: *bins,
                        min: *lower,
                        max: *upper,
                    },
                    vec![],
                )
            }
            AxisKind::Variable { edges, .. } => (write::Axis::Variable(edges.clone()), vec![]),
            AxisKind::CategoryStr { categories, .. } if categories.is_empty() => {
                return Err(Error::Unsupported(format!(
                    "{at}: a category axis without categories; ROOT needs a bin"
                )));
            }
            AxisKind::CategoryStr { categories, .. } => (
                counting(categories.len()),
                categories
                    .iter()
                    .enumerate()
                    .map(|(k, c)| (k + 1, c.clone()))
                    .collect(),
            ),
            AxisKind::CategoryInt { categories, .. } if categories.is_empty() => {
                return Err(Error::Unsupported(format!(
                    "{at}: a category axis without categories; ROOT needs a bin"
                )));
            }
            AxisKind::CategoryInt { categories, .. } => (
                counting(categories.len()),
                categories
                    .iter()
                    .enumerate()
                    .map(|(k, c)| (k + 1, c.to_string()))
                    .collect(),
            ),
            AxisKind::Boolean => (counting(2), vec![]),
        };
        let title = axis_title(&axis.metadata);
        Ok(RootAxis {
            binning,
            labels,
            title,
            bins: axis.bins(),
            underflow: axis.underflow(),
            overflow: axis.overflow(),
        })
    }

    /// Whether both flow bins are there, as regular and variable axes may have them.
    fn both_flows(&self) -> bool {
        self.underflow && self.overflow
    }

    /// The UHI index along this axis of ROOT's bin `r` (0 underflow, `bins + 1` overflow), if it has one.
    fn uhi_index(&self, r: usize, flow: bool) -> Option<usize> {
        let under = self.underflow as usize;
        match r {
            0 => (flow && self.underflow).then_some(0),
            r if r <= self.bins => Some(r - 1 + under),
            _ => (flow && self.overflow).then_some(under + self.bins),
        }
    }
}

/// Fills `out` (already zeroed, in ROOT's global-bin order, x fastest, `bins + 2` per axis) from a UHI array
/// (row-major, the axes' own flow bins) via `value_at(uhi_position)`; cells without a UHI cell, or flow cells when
/// `flow` is false, stay 0.0.
fn fill_root_cells(
    out: &mut [f64],
    axes: &[RootAxis],
    extents: &[usize],
    flow: bool,
    value_at: impl Fn(usize) -> f64,
) {
    let mut r = vec![0usize; axes.len()];
    for cell in out.iter_mut() {
        let mut position = Some(0usize);
        for (d, axis) in axes.iter().enumerate() {
            position = position
                .zip(axis.uhi_index(r[d], flow))
                .map(|(p, i)| p * extents[d] + i);
        }
        if let Some(p) = position {
            *cell = value_at(p);
        }
        for (d, axis) in axes.iter().enumerate() {
            r[d] += 1;
            if r[d] < axis.bins + 2 {
                break;
            }
            r[d] = 0;
        }
    }
}

/// Allocates and fills ROOT's global-bin cells from `value_at(uhi_position)`.
fn root_cells_from(
    axes: &[RootAxis],
    extents: &[usize],
    cells: usize,
    flow: bool,
    value_at: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut out = vec![0.0; cells];
    fill_root_cells(&mut out, axes, extents, flow, value_at);
    out
}

/// The sum of squared deviations of a profile cell from its variance, as boost-histogram defines the variance:
/// over `counts - 1` (`mean`), or `(w * w - w2) / w` (`weighted_mean`). Where that denominator is not positive or
/// either value is not finite, the deviations are `0.0` (one fill deviates from its own mean by nothing, and
/// non-finite variances never poison `fSumw2` or `fTsumwy2`).
fn deviations(variance: f64, denominator: f64) -> f64 {
    if variance.is_finite() && denominator > 0.0 && denominator.is_finite() {
        variance * denominator
    } else {
        0.0
    }
}

fn apply_axis_meta(h: &mut write::Histogram, axes: &[RootAxis]) {
    for (d, a) in axes.iter().enumerate() {
        h.labels[d] = a.labels.clone();
    }
    [h.x_title, h.y_title, h.z_title] =
        [0, 1, 2].map(|d| axes.get(d).map(|a| a.title.clone()).unwrap_or_default());
}

/// `h` as an object for hep-root's writer, named `name`; see the [module](self) for the rules, and what is kept,
/// dropped and refused.
pub fn to_root(h: &Histogram, name: &str) -> Result<RootObject> {
    h.validate()?;
    let dimension = h.axes.len();
    if !(1..=3).contains(&dimension) {
        return Err(Error::Unsupported(format!(
            "a histogram of {dimension} axes; ROOT's histograms have 1 to 3"
        )));
    }
    let axes = h
        .axes
        .iter()
        .enumerate()
        .map(|(i, a)| RootAxis::new(a, i))
        .collect::<Result<Vec<_>>>()?;
    let extents: Vec<usize> = h.axes.iter().map(Axis::extent).collect();
    let cells = axes
        .iter()
        .try_fold(1usize, |n, a| n.checked_mul(a.bins + 2))
        .filter(|&n| n <= i32::MAX as usize);
    let Some(cells) = cells else {
        return Err(Error::Unsupported(
            "more cells, underflow and overflow included, than a ROOT histogram holds (2^31 - 1)"
                .into(),
        ));
    };
    // hep-root writes an object of at most `MAX_OBJECT_SIZE` bytes, and its arrays take 8 bytes a cell each: an
    // object beyond that is refused here, before any array of it is made (an empty storage of 2^28 cells comes from
    // a file of a few hundred bytes).
    let arrays = match h.storage.storage_type() {
        StorageType::Int | StorageType::Double => 1,
        StorageType::Weighted => 2,
        StorageType::Mean => 3,
        StorageType::WeightedMean => 4,
    };
    if cells
        .checked_mul(8 * arrays)
        .is_none_or(|bytes| bytes > write::MAX_OBJECT_SIZE)
    {
        return Err(Error::Unsupported(format!(
            "{cells} cells in {arrays} arrays of 8 bytes a cell: more than the {} bytes hep-root writes in one object",
            write::MAX_OBJECT_SIZE
        )));
    }
    let title = title(&h.metadata);
    let storage_type = h.storage.storage_type();
    use StorageType as T;
    if matches!(storage_type, T::Mean | T::WeightedMean) {
        let mut profile = match dimension {
            1 => write::Profile::new(name, title.as_str(), axes[0].binning.clone()),
            2 => write::Profile::new_2d(
                name,
                title.as_str(),
                axes[0].binning.clone(),
                axes[1].binning.clone(),
            ),
            3 => write::Profile::new_3d(
                name,
                title.as_str(),
                axes[0].binning.clone(),
                axes[1].binning.clone(),
                axes[2].binning.clone(),
            ),
            _ => unreachable!("1 to 3 axes, checked above"),
        };
        apply_axis_meta(&mut profile.histogram, &axes);
        match &h.storage {
            Storage::Empty(_) => {
                if storage_type == T::WeightedMean {
                    profile.bin_sumw2 = vec![0.0; cells];
                }
                profile.histogram.entries = Some(0.0);
            }
            Storage::Mean {
                counts: w,
                values: means,
                variances,
            } => {
                // Every UHI cell at its ROOT cell, flow bins included, as uproot writes a TProfile.
                fill_root_cells(
                    &mut profile.histogram.contents,
                    &axes,
                    &extents,
                    true,
                    |c| if w[c] == 0.0 { 0.0 } else { w[c] * means[c] },
                );
                fill_root_cells(&mut profile.histogram.sumw2, &axes, &extents, true, |c| {
                    if w[c] == 0.0 {
                        0.0
                    } else {
                        deviations(variances[c], w[c] - 1.0) + w[c] * (means[c] * means[c])
                    }
                });
                fill_root_cells(&mut profile.bin_entries, &axes, &extents, true, |c| w[c]);
                // fEntries as uproot sets it: the sum of weights of the bins, flow bins excluded.
                profile.histogram.entries = Some(h.select(w, false).iter().sum());
            }
            Storage::WeightedMean {
                sum_of_weights: w,
                sum_of_weights_squared: w2,
                values: means,
                variances,
            } => {
                fill_root_cells(
                    &mut profile.histogram.contents,
                    &axes,
                    &extents,
                    true,
                    |c| if w[c] == 0.0 { 0.0 } else { w[c] * means[c] },
                );
                fill_root_cells(&mut profile.histogram.sumw2, &axes, &extents, true, |c| {
                    if w[c] == 0.0 {
                        0.0
                    } else {
                        let denom = weighted_denominator(w[c], w2[c]);
                        deviations(variances[c], denom) + w[c] * (means[c] * means[c])
                    }
                });
                fill_root_cells(&mut profile.bin_entries, &axes, &extents, true, |c| w[c]);
                profile.bin_sumw2 = root_cells_from(&axes, &extents, cells, true, |c| w2[c]);
                profile.histogram.entries = Some(h.select(w, false).iter().sum());
            }
            _ => unreachable!("checked storage_type above"),
        }
        return Ok(RootObject::Profile(profile));
    }
    let base = |class: [HistogramClass; 3]| {
        let class = class[dimension - 1];
        let mut out = match dimension {
            1 => write::Histogram::new(class, name, title.as_str(), axes[0].binning.clone()),
            2 => write::Histogram::new_2d(
                class,
                name,
                title.as_str(),
                axes[0].binning.clone(),
                axes[1].binning.clone(),
            ),
            3 => write::Histogram::new_3d(
                class,
                name,
                title.as_str(),
                axes[0].binning.clone(),
                axes[1].binning.clone(),
                axes[2].binning.clone(),
            ),
            _ => unreachable!("1 to 3 axes, checked above"),
        };
        apply_axis_meta(&mut out, &axes);
        out
    };
    // uproot keeps the flow cells only when every axis has both; otherwise all are 0.
    let flow = axes.iter().all(RootAxis::both_flows);
    let classes_d = [
        HistogramClass::TH1D,
        HistogramClass::TH2D,
        HistogramClass::TH3D,
    ];
    let mut out = match &h.storage {
        Storage::Int { values } => {
            // i64::MAX rounds to 2^63, which is not an i64: the comparison in i128 sees it.
            if let Some(v) = values.iter().find(|&&v| (v as f64) as i128 != v as i128) {
                return Err(Error::Unsupported(format!("the int value {v}: hep-root's writer passes contents through f64, which does not hold it exactly")));
            }
            let mut out = base([
                HistogramClass::TH1L,
                HistogramClass::TH2L,
                HistogramClass::TH3L,
            ]);
            fill_root_cells(&mut out.contents, &axes, &extents, flow, |c| {
                values[c] as f64
            });
            out
        }
        Storage::Empty(T::Int) => base([
            HistogramClass::TH1L,
            HistogramClass::TH2L,
            HistogramClass::TH3L,
        ]),
        Storage::Double { values } => {
            let mut out = base(classes_d);
            fill_root_cells(&mut out.contents, &axes, &extents, flow, |c| values[c]);
            out
        }
        Storage::Weighted { values, variances } => {
            let mut out = base(classes_d);
            fill_root_cells(&mut out.contents, &axes, &extents, flow, |c| values[c]);
            out.sumw2 = root_cells_from(&axes, &extents, cells, flow, |c| variances[c]);
            out
        }
        Storage::Empty(T::Weighted) => {
            let mut out = base(classes_d);
            out.sumw2 = vec![0.0; cells];
            out
        }
        _ => base(classes_d),
    };
    // fEntries as uproot sets it: the sum of every cell written, flow cells included.
    out.entries = Some(out.contents.iter().sum());
    Ok(RootObject::Histogram(out))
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

struct RntupleArrays<'a, S: ByteSource> {
    file: &'a RootFile<S>,
    ntuple: &'a RNTuple,
    loaded: HashSet<String>,
}

impl<S: ByteSource> Arrays for RntupleArrays<'_, S> {
    fn flat_arrays(&self) -> bool {
        true
    }

    fn load(&mut self, path: &str, at: &str) -> Result<Array> {
        if !self.loaded.insert(path.to_string()) {
            return Err(invalid(
                at,
                format!("the RNTuple field {path:?} is referenced by an earlier key too"),
            ));
        }
        if !self.ntuple.top_fields().iter().any(|f| f.name == path) {
            return Err(invalid(at, format!("the RNTuple has no field {path:?}")));
        }
        let data = self.file.read_field(self.ntuple, path, 0, 1)?;
        let FieldData::Collection { offsets, items } = data else {
            return Err(invalid(
                at,
                format!("RNTuple field {path:?} must be a 1D collection of numbers"),
            ));
        };
        if offsets.len() != 2 || offsets[0] != 0 {
            return Err(invalid(
                at,
                format!("RNTuple field {path:?} has unexpected collection offsets"),
            ));
        }
        let expected_len = usize::try_from(offsets[1])
            .map_err(|_| invalid(at, format!("RNTuple field {path:?} length overflows")))?;
        let FieldData::Values(values) = *items else {
            return Err(invalid(
                at,
                format!("RNTuple field {path:?} must hold numeric values"),
            ));
        };
        if values.len() != expected_len {
            return Err(invalid(
                at,
                format!(
                    "RNTuple field {path:?} holds {} values for offset {expected_len}",
                    values.len()
                ),
            ));
        }
        if expected_len > MAX_CELLS.saturating_mul(MAX_AXES) {
            return Err(invalid(
                at,
                format!("RNTuple field {path:?} holds {expected_len} values, exceeding limits"),
            ));
        }
        let numbers = values_to_numbers(&values, path, at)?;
        Ok(Array {
            shape: vec![expected_len],
            numbers,
        })
    }
}

fn values_to_numbers(values: &Values, field: &str, at: &str) -> Result<Numbers> {
    Ok(match values.kind {
        Kind::F64 => Numbers::Float(values.to_f64_vec()?),
        Kind::F32 => Numbers::Float(values.to_f32_vec()?.into_iter().map(f64::from).collect()),
        Kind::I64 => Numbers::Int(values.to_i64_vec()?),
        Kind::I32 => Numbers::Int(values.to_i32_vec()?.into_iter().map(i64::from).collect()),
        Kind::I16 => Numbers::Int(values.to_i16_vec()?.into_iter().map(i64::from).collect()),
        Kind::I8 => Numbers::Int(values.to_i8_vec()?.into_iter().map(i64::from).collect()),
        Kind::U32 => Numbers::Int(values.to_u32_vec()?.into_iter().map(i64::from).collect()),
        Kind::U16 => Numbers::Int(values.to_u16_vec()?.into_iter().map(i64::from).collect()),
        Kind::U8 => Numbers::Int(values.to_u8_vec()?.into_iter().map(i64::from).collect()),
        Kind::U64 => {
            let words = values.to_u64_vec()?;
            if words.iter().all(|&w| w <= i64::MAX as u64) {
                Numbers::Int(words.into_iter().map(|w| w as i64).collect())
            } else {
                // Beyond i64: kept as nearest f64, which an int storage then refuses as out of range.
                Numbers::Float(words.into_iter().map(|w| w as f64).collect())
            }
        }
        Kind::Bool => {
            return Err(Error::Unsupported(format!(
                "{at}: RNTuple field {field:?} holds booleans, not numbers"
            )))
        }
    })
}

fn read_rntuple_from_at<S: ByteSource>(
    file: &RootFile<S>,
    ntuple: &RNTuple,
    at: &str,
    budget: &mut Budget,
) -> Result<Histogram> {
    if ntuple.entries != 1 {
        return Err(invalid(
            at,
            format!("a UHI RNTuple must have 1 entry, not {}", ntuple.entries),
        ));
    }
    if !ntuple.top_fields().iter().any(|f| f.name == "uhi") {
        return Err(invalid(at, "the RNTuple has no \"uhi\" field"));
    }
    let uhi_at = join(at, "uhi");
    let uhi_data = file.read_field(ntuple, "uhi", 0, 1)?;
    let FieldData::Strings { offsets, bytes } = uhi_data else {
        return Err(invalid(
            &uhi_at,
            "the \"uhi\" field must be a string (std::string)",
        ));
    };
    let (Some(&start), Some(&end)) = (offsets.first(), offsets.get(1)) else {
        return Err(invalid(&uhi_at, "the \"uhi\" field has no entry"));
    };
    let (start, end) = (
        usize::try_from(start)
            .map_err(|_| invalid(&uhi_at, "the \"uhi\" string start offset overflows"))?,
        usize::try_from(end)
            .map_err(|_| invalid(&uhi_at, "the \"uhi\" string end offset overflows"))?,
    );
    let slice = bytes
        .get(start..end)
        .ok_or_else(|| invalid(&uhi_at, "the \"uhi\" string offsets run past its bytes"))?;
    let text = std::str::from_utf8(slice)
        .map_err(|_| invalid(&uhi_at, "the \"uhi\" field is not UTF-8 text"))?;
    let mut value = json::parse(text).map_err(|e| match e {
        Error::Json(e) => invalid(at, format!("JSON syntax: {e}")),
        other => other,
    })?;
    let mut arrays = RntupleArrays {
        file,
        ntuple,
        loaded: HashSet::new(),
    };
    let prefix = if at.is_empty() {
        String::new()
    } else {
        format!("{at}:")
    };
    json::histogram(&mut value, &prefix, &mut arrays, budget)
}

/// Reads one UHI histogram stored as a Format 1.0 `ROOT::RNTuple` at `path` (e.g. `"h"` or `"dir/h"`).
pub fn read_rntuple<S: ByteSource>(file: &RootFile<S>, path: &str) -> Result<Histogram> {
    let ntuple = file.rntuple_at(path)?;
    read_rntuple_from_at(file, &ntuple, path, &mut Budget::new())
}

/// Reads one UHI histogram from an already-opened Format 1.0 `ROOT::RNTuple`.
pub fn read_rntuple_from<S: ByteSource>(file: &RootFile<S>, ntuple: &RNTuple) -> Result<Histogram> {
    read_rntuple_from_at(file, ntuple, &ntuple.name, &mut Budget::new())
}

/// Discovers and reads every UHI `ROOT::RNTuple` in `file`, recursively through directories, keyed by path
/// (`"h"`, `"run1/h"`, ...). Non-UHI RNTuples (entries != 1, or lacking a top-level `std::string` field `"uhi"`)
/// and all other ROOT objects are skipped.
pub fn read_rntuples<S: ByteSource>(file: &RootFile<S>) -> Result<BTreeMap<String, Histogram>> {
    let mut out = BTreeMap::new();
    let mut budget = Budget::new();
    let mut pending = vec![String::new()];
    let mut visited_dirs = HashSet::new();
    while let Some(path) = pending.pop() {
        let keys = if path.is_empty() {
            file.keys().to_vec()
        } else {
            file.directory_keys_at(&path)?
        };
        for key in hep_root::file::latest_cycles(&keys) {
            let full = if path.is_empty() {
                key.name.clone()
            } else {
                format!("{path}/{}", key.name)
            };
            match classify(&key.class_name) {
                ObjectKind::Directory => {
                    if visited_dirs.insert(key.seek_key) {
                        pending.push(full);
                    }
                }
                ObjectKind::RNTuple if key.class_name == "ROOT::RNTuple" => {
                    let ntuple = file.rntuple(key)?;
                    if !is_uhi_rntuple(&ntuple) {
                        continue;
                    }
                    let h = read_rntuple_from_at(file, &ntuple, &full, &mut budget)?;
                    out.insert(full, h);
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

struct RntupleSink {
    fields: Vec<(String, FieldSpec, FieldData)>,
}

impl RntupleSink {
    fn push_field(&mut self, name: String, array: ArrayRef<'_>) {
        let (spec, values) = match array {
            ArrayRef::Int(v) => {
                let mut bytes = Vec::with_capacity(v.len() * 8);
                for &x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                (
                    FieldSpec::vector(FieldSpec::I64),
                    Values {
                        kind: Kind::I64,
                        bytes,
                        counts: None,
                    },
                )
            }
            ArrayRef::Float(v) => {
                let mut bytes = Vec::with_capacity(v.len() * 8);
                for &x in v {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                (
                    FieldSpec::vector(FieldSpec::F64),
                    Values {
                        kind: Kind::F64,
                        bytes,
                        counts: None,
                    },
                )
            }
        };
        let len = array.len() as u64;
        let data = FieldData::Collection {
            offsets: vec![0, len],
            items: Box::new(FieldData::Values(values)),
        };
        self.fields.push((name, spec, data));
    }
}

impl ArraySink for RntupleSink {
    fn storage_array(
        &mut self,
        out: &mut String,
        key: &str,
        _shape: &[usize],
        array: ArrayRef<'_>,
    ) {
        json::push_string(out, key);
        self.push_field(key.to_string(), array);
    }

    fn axis_array(
        &mut self,
        out: &mut String,
        axis_index: usize,
        key: &str,
        _shape: &[usize],
        array: ArrayRef<'_>,
    ) {
        let field = format!("axis_{axis_index}_{key}");
        json::push_string(out, &field);
        self.push_field(field, array);
    }
}

fn prepare_rntuple(h: &Histogram, sparse: bool) -> (RNTupleSchema, Vec<FieldData>) {
    let mut uhi_json = String::new();
    let mut sink = RntupleSink { fields: Vec::new() };
    json::write_histogram_sink(&mut uhi_json, h, &mut sink, sparse);
    let mut schema = RNTupleSchema::new().field("uhi", FieldSpec::String);
    let uhi_bytes = uhi_json.into_bytes();
    let mut columns = Vec::with_capacity(1 + sink.fields.len());
    columns.push(FieldData::Strings {
        offsets: vec![0, uhi_bytes.len() as u64],
        bytes: uhi_bytes,
    });
    for (name, spec, data) in sink.fields {
        schema.add_field(name, spec);
        columns.push(data);
    }
    (schema, columns)
}

fn split_rntuple_path<'a>(
    name: &'a str,
    names: &mut HashSet<String>,
) -> Result<(&'a str, &'a str)> {
    if name.is_empty() || name.split('/').any(str::is_empty) {
        return Err(invalid("", format!("{name:?} is not a valid RNTuple path")));
    }
    if !names.insert(name.to_string()) {
        return Err(invalid("", format!("the name {name:?} is given twice")));
    }
    Ok(match name.rsplit_once('/') {
        Some((dir, leaf)) => (dir, leaf),
        None => ("", name),
    })
}

/// Writes one UHI histogram as a Format 1.0 `ROOT::RNTuple` named `name` into a standalone ROOT file on `writer`,
/// returning `writer`.
pub fn write_rntuple<W: Write + Seek>(
    writer: W,
    name: &str,
    histogram: &Histogram,
    options: &RntupleOptions,
) -> Result<W> {
    histogram.validate()?;
    let (schema, columns) = prepare_rntuple(histogram, options.sparse);
    let mut rnt = RNTupleFileWriter::new(
        writer,
        "uhi.root",
        name,
        schema,
        options.write_options.clone(),
    )?;
    rnt.fill_batch(&columns)?;
    Ok(rnt.finish()?)
}

/// Writes one UHI histogram as a Format 1.0 `ROOT::RNTuple` named `name` into a new ROOT file at `path`.
pub fn write_rntuple_file(
    path: impl AsRef<Path>,
    name: &str,
    histogram: &Histogram,
    options: &RntupleOptions,
) -> Result<()> {
    histogram.validate()?;
    let (schema, columns) = prepare_rntuple(histogram, options.sparse);
    let mut rnt = RNTupleFileWriter::create(path, name, schema, options.write_options.clone())?;
    rnt.fill_batch(&columns)?;
    rnt.finish()?.flush()?;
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
    let mut file_opts = write::Options::default();
    file_opts.compression = options.write_options.compression;
    file_opts.time = options.write_options.time;
    file_opts.uuid = options.write_options.uuid;
    let mut fw = write::FileWriter::new(writer, file_name, &file_opts)?;
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        let (dir, leaf) = split_rntuple_path(name, &mut names)?;
        h.validate()
            .map_err(|e| json::prefixed(e, &format!("[{name:?}]")))?;
        let (schema, columns) = prepare_rntuple(h, options.sparse);
        let mut stream = fw.create_rntuple(dir, leaf, schema, options.write_options.clone())?;
        stream.fill_batch(&columns)?;
        stream.finish()?;
    }
    Ok(fw.finish()?)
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
