//! Conversions between hep-root's histograms and UHI histograms (the `root` feature), all in this module.
//!
//! From ROOT (`TryFrom`): `Histogram1D`, `Histogram2D`, `Histogram3D` (every content kind), `AnyHistogram`,
//! `Profile` and `Profile2D` become a `Histogram` laid out as uproot 5.7's `to_hist()` lays out the same object,
//! so that hist reads the same axes, values and variances from either:
//!
//! - each axis is `variable` when ROOT stored its edges (`fXbins`), `regular` otherwise, with underflow and
//!   overflow, not circular; an axis with a label on every bin becomes `category_str` (the labels in bin order)
//!   with its flow bin, which holds ROOT's overflow cell, and ROOT's underflow cell along it is dropped (uproot
//!   drops it too). An axis with some bins labelled and others not is refused (`Error::Unsupported`), and so is one
//!   with a label given twice;
//! - the storage is `weighted` (values: the contents, variances: `fSumw2`) when the histogram keeps `fSumw2`,
//!   otherwise `int` for the integer kinds (`TH1C`, `TH1S`, `TH1I`, `TH1L` and their 2D and 3D forms) and
//!   `double` for `F` and `D`; every cell is kept, the flow cells too, reordered from ROOT's global-bin order (x
//!   fastest) to the row-major order of UHI (the last axis fastest);
//! - a profile's storage is `mean` (counts: `fBinEntries`; values: the bin means, `TProfile::GetBinContent`;
//!   variances: the sample variance of y, the sum of squared deviations `max(Σwy² − Σw · mean², 0)` over
//!   `counts − 1`) or, when it keeps `fBinSumw2` (filled with weights), `weighted_mean` (sum_of_weights:
//!   `fBinEntries`, sum_of_weights_squared: `fBinSumw2`, the means, and the same sum of squared deviations over
//!   `Σw − Σw² / Σw`), the variances boost-histogram's `Mean` and `WeightedMean` storages give;
//! - `metadata` holds `name` (the object's name) and `label` (its title), and each axis's `metadata` its `name`
//!   (`xaxis`, ...) and `label` (its title), as uproot sets them; `writer_info` names hep-hist and its version.
//!
//! Dropped: `fEntries` and the stored sums (`fTsumw`, `fTsumwx`, ...), the bin error option (Poisson errors), the
//! title of the axis that holds the values (the y axis of a TH1, the z axis of a TH2), the axes' drawing
//! attributes, a profile's error mode and y (or z) range and its `fTsumwy`, `fTsumwy2`; and the underflow cell
//! along a labelled axis.
//!
//! To ROOT: [`to_root`] makes a [`RootObject`] (a `hep_root::write::Histogram` or `Profile`) and [`add`] adds it
//! to a `hep_root::write::Directory`. Each choice is what uproot 5.7 writes for the same `hist` object (as hist 2.12
//! makes it from the UHI histogram), as PyROOT 6.38 reads it; where uproot cannot write the object, it is the form
//! that `Histogram::try_from` reads back as the same histogram, as far as ROOT can hold it.
//!
//! - Class: `int` becomes `TH1L`, `TH2L` or `TH3L` (uproot 5.7.8 cannot write an int storage: "no TH1* subclasses
//!   correspond to TArrayL"; this class reads back as `int`), each value one that an `f64` holds exactly (all up to
//!   2^53, and beyond that the multiples of powers of two), since hep-root's writer holds contents as `f64`
//!   (refused otherwise); `double` a `TH1D`, `TH2D` or `TH3D` without `fSumw2`, `weighted` one
//!   with `fSumw2`, the variances. An empty storage gives zero contents (and a zero `fSumw2` when `weighted`).
//! - `mean` and `weighted_mean` of one axis become a `TProfile`, as uproot writes them, of two a `TProfile2D`
//!   (uproot has no 2D profiles); of three they are refused (hep-root writes no `TProfile3D`). Per cell:
//!   `fBinEntries` the counts or sums of weights; the content (Σwy) the sum of weights times the mean; `fSumw2`
//!   (Σwy²) the squared deviations plus the sum of weights times the squared mean, the squared deviations being the
//!   variance times `counts - 1` (`mean`) or `Σw - Σw² / Σw` (`weighted_mean`), as boost-histogram defines the
//!   variance. Where that factor is not positive, the cell has fewer than two fills and its variance is undefined
//!   (boost-histogram writes NaN): its deviations are 0, what ROOT holds after one fill, where uproot writes the NaN
//!   into `fSumw2` and ROOT's errors and `fTsumwy2` become NaN. `fBinSumw2` is the sums of squared weights of a
//!   `weighted_mean` storage and absent for `mean` (uproot writes the counts there, which ROOT reads as the same
//!   effective entries; absent, the profile reads back as `mean`). The error mode is ROOT's default, the error of
//!   the mean. The mean of a cell without fills is not kept: ROOT stores sums, and it reads back as 0.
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
//!   `label`) is written back with it. hist writes a histogram's `name` and `label` only when they are set, so a
//!   histogram with a name only gets its name, as uproot writes it; one with a label gets the label, where
//!   uproot writes the name (a `hist` object has no title).
//! - An axis title is the axis's `label` when it is not empty, or else its `name`: what hist's `axis.label`
//!   returns, and what uproot writes. hist writes `{"name": "pt", "label": ""}` for an axis without a label (the
//!   title `pt`) and `{"name": "", "label": "Axis 0"}` for one without a name (the title `Axis 0`). The names
//!   `xaxis`, `yaxis` and `zaxis`, which `try_from` gives every axis read from ROOT, give no title, so that a ROOT
//!   axis without a title is written back without one.
//! - `fEntries` as uproot sets it: for a histogram the sum of the cells written, flow cells included; for a profile
//!   the sum of the entries of its bins, flow bins excluded. The other statistics (`fTsumw`, `fTsumw2`, `fTsumwx`,
//!   ...) are those ROOT's `TH1::ResetStats` computes from the bins (hep-root computes them as `GetStats` does).
//!   uproot's differ: its `fTsumw2` is the sum of the contents, not of `fSumw2` (or of the absolute contents
//!   without it); it puts the centres of a labelled axis at 0.5, 1.5, ..., where ROOT counts them as 0 on an
//!   alphanumeric axis; its x sums of a profile include the flow cells.
//!
//! Dropped: the `circular` flag (ROOT has none), the flow cells of a histogram as above, the means of empty profile
//! cells, the metadata other than `name` and `label`, and `writer_info`. Refused (`Error::Unsupported`): no axis
//! or more than three, three axes of a mean storage, the axes above, an int value an `f64` does not hold, and an
//! object whose arrays would take more than hep-root writes in one object (`write::MAX_OBJECT_SIZE`, 1 GiB; refused
//! before any array is made); hep-root's writer checks the rest when the object is added (`Error::RootWrite`).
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

use std::collections::HashSet;

use hep_root::write::{self, HistogramClass};
use hep_root::{AnyHistogram, Histogram1D, Histogram2D, Histogram3D, Profile, Profile2D, ProfileBins};

use crate::array::integer;
use crate::axis::{Axis, AxisKind};
use crate::error::{invalid, Error, Result};
use crate::histogram::Histogram;
use crate::storage::Storage;

/// One axis, and whether ROOT's underflow cell along it is dropped (a labelled axis).
fn axis(a: &hep_root::Axis, at: &str) -> Result<(Axis, bool)> {
    let (kind, labelled) = if !a.labels.is_empty() {
        let mut categories = Vec::with_capacity(a.bins);
        let mut seen = HashSet::new();
        for bin in 1..=a.bins {
            let mut labels = a.labels.iter().filter(|(b, _)| *b == bin);
            let (Some((_, label)), None) = (labels.next(), labels.next()) else {
                return Err(Error::Unsupported(format!(
                    "{at}: axis {} labels {} of its {} bins, but bin {bin} has {} labels; a category axis needs one label per bin",
                    a.name,
                    a.labels.len(),
                    a.bins,
                    a.labels.iter().filter(|(b, _)| *b == bin).count()
                )));
            };
            if !seen.insert(label.as_str()) {
                return Err(Error::Unsupported(format!("{at}: axis {} gives the label {label:?} to two bins", a.name)));
            }
            categories.push(label.clone());
        }
        if a.labels.len() != a.bins {
            return Err(Error::Unsupported(format!("{at}: axis {} has {} labels for {} bins", a.name, a.labels.len(), a.bins)));
        }
        (AxisKind::CategoryStr { categories, flow: true }, true)
    } else if !a.edges.is_empty() {
        if a.edges.len() != a.bins + 1 {
            return Err(invalid(at, format!("axis {} has {} edges for {} bins", a.name, a.edges.len(), a.bins)));
        }
        (AxisKind::Variable { edges: a.edges.clone(), underflow: true, overflow: true, circular: false }, false)
    } else {
        (AxisKind::Regular { bins: a.bins, lower: a.min, upper: a.max, underflow: true, overflow: true, circular: false }, false)
    };
    Ok((Axis::new(kind).with_metadata("name", a.name.as_str()).with_metadata("label", a.title.as_str()), labelled))
}

/// The axes of a histogram, and a function reordering ROOT's cells (global-bin order, x fastest, every flow cell)
/// into UHI's (row-major, without the underflow of labelled axes).
struct Layout {
    axes: Vec<Axis>,
    root_extents: Vec<usize>,
    skips: Vec<usize>,
    at: String,
}

impl Layout {
    fn new(axes: &[&hep_root::Axis], name: &str) -> Result<Layout> {
        let at = name.to_string();
        let mut layout = Layout { axes: vec![], root_extents: vec![], skips: vec![], at };
        for a in axes {
            let (axis, labelled) = axis(a, &layout.at)?;
            layout.axes.push(axis);
            layout.root_extents.push(a.bins + 2);
            layout.skips.push(labelled as usize);
        }
        Ok(layout)
    }

    fn reorder(&self, cells: &[f64], what: &str) -> Result<Vec<f64>> {
        // The bins come from the file: their product is checked, and then bounds every position below.
        let expected = self.root_extents.iter().try_fold(1usize, |n, &e| n.checked_mul(e));
        if expected != Some(cells.len()) {
            let bins: Vec<usize> = self.root_extents.iter().map(|e| e - 2).collect();
            return Err(invalid(&self.at, format!("{} {what} for axes of {bins:?} bins (with underflow and overflow)", cells.len())));
        }
        let extents: Vec<usize> = self.axes.iter().map(Axis::extent).collect();
        let n: usize = extents.iter().product();
        let mut out = Vec::with_capacity(n);
        let mut index = vec![0usize; extents.len()];
        for _ in 0..n {
            let position = (0..index.len()).rev().fold(0, |p, d| p * self.root_extents[d] + index[d] + self.skips[d]);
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
        Ok(Histogram::new(self.axes, storage)?.with_metadata("name", name).with_metadata("label", title))
    }
}

/// The storage of a TH1, TH2 or TH3.
fn storage(layout: &Layout, class: &str, contents: &[f64], sumw2: &[f64]) -> Result<Storage> {
    let values = layout.reorder(contents, "contents")?;
    if !sumw2.is_empty() {
        return Ok(Storage::Weighted { values, variances: layout.reorder(sumw2, "fSumw2 values")? });
    }
    if class.starts_with("TH") && class.ends_with(['C', 'S', 'I', 'L']) {
        let values = values
            .iter()
            .map(|&v| integer(v).ok_or_else(|| invalid(&layout.at, format!("the {class} content {v} is not a 64-bit integer"))))
            .collect::<Result<_>>()?;
        return Ok(Storage::Int { values });
    }
    Ok(Storage::Double { values })
}

/// The storage of a TProfile or TProfile2D.
fn profile_storage(layout: &Layout, bins: &ProfileBins) -> Result<Storage> {
    let cells = bins.bin_entries.len();
    let means: Vec<f64> = (0..cells).map(|c| bins.content(c)).collect();
    let deviations: Vec<f64> = (0..cells)
        .map(|c| {
            let (w, mean) = (bins.bin_entries[c], means[c]);
            (bins.sum_wy2.get(c).copied().unwrap_or(0.0) - w * (mean * mean)).max(0.0)
        })
        .collect();
    let counts = &bins.bin_entries;
    if bins.bin_sumw2.is_empty() {
        let variances: Vec<f64> = deviations.iter().zip(counts).map(|(d, n)| d / (n - 1.0)).collect();
        return Ok(Storage::Mean {
            counts: layout.reorder(counts, "bin entries")?,
            values: layout.reorder(&means, "bin means")?,
            variances: layout.reorder(&variances, "variances")?,
        });
    }
    if bins.bin_sumw2.len() != cells {
        return Err(invalid(&layout.at, format!("{} fBinSumw2 values for {cells} cells", bins.bin_sumw2.len())));
    }
    let variances: Vec<f64> = (0..cells).map(|c| deviations[c] / (counts[c] - bins.bin_sumw2[c] / counts[c])).collect();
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

/// What [`to_root`] makes: a histogram (`TH1L` ... `TH3D`) or a profile (`TProfile`, `TProfile2D`), as hep-root's
/// writer takes them.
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

    /// The class written: `TH1L`, `TH2D`, `TProfile`, ...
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
    let text = |key: &str| metadata.get(key).and_then(|v| v.as_str()).filter(|s| !s.is_empty());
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
            AxisKind::Regular { bins, lower, upper, .. } => {
                if *bins == 0 || lower >= upper {
                    return Err(Error::Unsupported(format!("{at}: a regular axis of {bins} bins from {lower} to {upper}; ROOT needs a bin and lower < upper")));
                }
                (write::Axis::Fixed { bins: *bins, min: *lower, max: *upper }, vec![])
            }
            AxisKind::Variable { edges, .. } => (write::Axis::Variable(edges.clone()), vec![]),
            AxisKind::CategoryStr { categories, .. } if categories.is_empty() => {
                return Err(Error::Unsupported(format!("{at}: a category axis without categories; ROOT needs a bin")));
            }
            AxisKind::CategoryStr { categories, .. } => (counting(categories.len()), categories.iter().enumerate().map(|(k, c)| (k + 1, c.clone())).collect()),
            AxisKind::CategoryInt { categories, .. } if categories.is_empty() => {
                return Err(Error::Unsupported(format!("{at}: a category axis without categories; ROOT needs a bin")));
            }
            AxisKind::CategoryInt { categories, .. } => (counting(categories.len()), categories.iter().enumerate().map(|(k, c)| (k + 1, c.to_string())).collect()),
            AxisKind::Boolean => (counting(2), vec![]),
        };
        let title = axis_title(&axis.metadata);
        Ok(RootAxis { binning, labels, title, bins: axis.bins(), underflow: axis.underflow(), overflow: axis.overflow() })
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

/// A UHI array (row-major, the axes' own flow bins) as ROOT's cells (global-bin order, x fastest, `bins + 2` per
/// axis): a cell without a UHI cell, or a flow cell when `flow` is false, is 0.
fn root_cells(axes: &[RootAxis], extents: &[usize], cells: usize, flow: bool, array: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cells];
    let mut r = vec![0usize; axes.len()];
    for cell in out.iter_mut() {
        let mut position = Some(0usize);
        for (d, axis) in axes.iter().enumerate() {
            position = position.zip(axis.uhi_index(r[d], flow)).map(|(p, i)| p * extents[d] + i);
        }
        if let Some(p) = position {
            *cell = array[p];
        }
        for (d, axis) in axes.iter().enumerate() {
            r[d] += 1;
            if r[d] < axis.bins + 2 {
                break;
            }
            r[d] = 0;
        }
    }
    out
}

/// The sum of squared deviations of a profile cell from its variance, as boost-histogram defines the variance:
/// over `counts - 1` (`mean`), or `Σw - Σw² / Σw` (`weighted_mean`). Where that is 0, or the cell is empty, the
/// variance is undefined, and the cell's deviations are 0 (one fill deviates from its own mean by nothing).
fn deviations(variance: f64, denominator: f64) -> f64 {
    if denominator > 0.0 && denominator.is_finite() {
        variance * denominator
    } else {
        0.0
    }
}

/// `h` as an object for hep-root's writer, named `name`; see the [module](self) for the rules, and what is kept,
/// dropped and refused.
pub fn to_root(h: &Histogram, name: &str) -> Result<RootObject> {
    h.validate()?;
    let dimension = h.axes.len();
    if !(1..=3).contains(&dimension) {
        return Err(Error::Unsupported(format!("a histogram of {dimension} axes; ROOT's histograms have 1 to 3")));
    }
    let axes = h.axes.iter().enumerate().map(|(i, a)| RootAxis::new(a, i)).collect::<Result<Vec<_>>>()?;
    let extents: Vec<usize> = h.axes.iter().map(Axis::extent).collect();
    let cells = axes.iter().try_fold(1usize, |n, a| n.checked_mul(a.bins + 2)).filter(|&n| n <= i32::MAX as usize);
    let Some(cells) = cells else {
        return Err(Error::Unsupported("more cells, underflow and overflow included, than a ROOT histogram holds (2^31 - 1)".into()));
    };
    // hep-root writes an object of at most `MAX_OBJECT_SIZE` bytes, and its arrays take 8 bytes a cell each: an
    // object beyond that is refused here, before any array of it is made (an empty storage of 2^28 cells comes from
    // a file of a few hundred bytes).
    let arrays = match h.storage.storage_type() {
        crate::StorageType::Int | crate::StorageType::Double => 1,
        crate::StorageType::Weighted => 2,
        crate::StorageType::Mean => 3,
        crate::StorageType::WeightedMean => 4,
    };
    if cells.checked_mul(8 * arrays).is_none_or(|bytes| bytes > write::MAX_OBJECT_SIZE) {
        return Err(Error::Unsupported(format!(
            "{cells} cells in {arrays} arrays of 8 bytes a cell: more than the {} bytes hep-root writes in one object",
            write::MAX_OBJECT_SIZE
        )));
    }
    let uhi_cells = h.cells(true);
    let title = title(&h.metadata);
    let binnings: Vec<write::Axis> = axes.iter().map(|a| a.binning.clone()).collect();
    let base = |class: [HistogramClass; 3]| {
        let class = class[dimension - 1];
        let mut out = match binnings.as_slice() {
            [x] => write::Histogram::new(class, name, title.as_str(), x.clone()),
            [x, y] => write::Histogram::new_2d(class, name, title.as_str(), x.clone(), y.clone()),
            [x, y, z] => write::Histogram::new_3d(class, name, title.as_str(), x.clone(), y.clone(), z.clone()),
            _ => unreachable!("1 to 3 axes, checked above"),
        };
        for (d, a) in axes.iter().enumerate() {
            out.labels[d] = a.labels.clone();
        }
        [out.x_title, out.y_title, out.z_title] = [0, 1, 2].map(|d| axes.get(d).map(|a| a.title.clone()).unwrap_or_default());
        out
    };
    let storage_type = h.storage.storage_type();
    let zeros = vec![0.0; uhi_cells];
    use crate::StorageType as T;
    if matches!(storage_type, T::Mean | T::WeightedMean) {
        if dimension == 3 {
            return Err(Error::Unsupported("a mean storage of three axes; ROOT's TProfile3D is not written".into()));
        }
        let mut profile = match dimension {
            1 => write::Profile::new(name, title.as_str(), axes[0].binning.clone()),
            _ => write::Profile::new_2d(name, title.as_str(), axes[0].binning.clone(), axes[1].binning.clone()),
        };
        let mut base = base([HistogramClass::TH1D, HistogramClass::TH2D, HistogramClass::TH3D]);
        let (w, w2, means, variances, weighted) = match &h.storage {
            Storage::Mean { counts, values, variances } => (counts, counts, values, variances, false),
            Storage::WeightedMean { sum_of_weights, sum_of_weights_squared, values, variances } => {
                (sum_of_weights, sum_of_weights_squared, values, variances, true)
            }
            _ => (&zeros, &zeros, &zeros, &zeros, storage_type == T::WeightedMean),
        };
        let sum_wy: Vec<f64> = (0..uhi_cells).map(|c| w[c] * means[c]).collect();
        let sum_wy2: Vec<f64> = (0..uhi_cells)
            .map(|c| {
                let denominator = if weighted { w[c] - w2[c] / w[c] } else { w[c] - 1.0 };
                deviations(variances[c], denominator) + w[c] * (means[c] * means[c])
            })
            .collect();
        // Every UHI cell at its ROOT cell, flow bins included, as uproot writes a TProfile.
        let root = |a: &[f64]| root_cells(&axes, &extents, cells, true, a);
        base.contents = root(&sum_wy);
        base.sumw2 = root(&sum_wy2);
        profile.bin_entries = root(w);
        profile.bin_sumw2 = if weighted { root(w2) } else { vec![] };
        // fEntries as uproot sets it: the sum of weights of the bins, flow bins excluded.
        let in_range = h.select(w, false);
        base.entries = Some(in_range.iter().sum());
        profile.histogram = base;
        return Ok(RootObject::Profile(profile));
    }
    // uproot keeps the flow cells only when every axis has both; otherwise all are 0.
    let flow = axes.iter().all(RootAxis::both_flows);
    let root = |a: &[f64]| root_cells(&axes, &extents, cells, flow, a);
    let classes_d = [HistogramClass::TH1D, HistogramClass::TH2D, HistogramClass::TH3D];
    let mut out = match &h.storage {
        Storage::Int { values } => {
            // i64::MAX rounds to 2^63, which is not an i64: the comparison in i128 sees it.
            if let Some(v) = values.iter().find(|&&v| (v as f64) as i128 != v as i128) {
                return Err(Error::Unsupported(format!("the int value {v}: hep-root's writer passes contents through f64, which does not hold it exactly")));
            }
            let mut out = base([HistogramClass::TH1L, HistogramClass::TH2L, HistogramClass::TH3L]);
            out.contents = root(&values.iter().map(|&v| v as f64).collect::<Vec<f64>>());
            out
        }
        Storage::Empty(T::Int) => base([HistogramClass::TH1L, HistogramClass::TH2L, HistogramClass::TH3L]),
        Storage::Double { values } => {
            let mut out = base(classes_d);
            out.contents = root(values);
            out
        }
        Storage::Weighted { values, variances } => {
            let mut out = base(classes_d);
            out.contents = root(values);
            out.sumw2 = root(variances);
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
