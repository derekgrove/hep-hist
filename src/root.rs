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
//! To ROOT: [`to_root`] makes a `hep_root::write::Histogram` (a `TH1D`) of a one-dimensional `int`, `double` or
//! `weighted` histogram with a regular or variable axis, the only histograms hep-root 0.3 writes. Its name is the
//! one given, its title the `label` metadata, the x axis title the axis's `label`; its cells are the values with
//! the flow bins (0 for a flow bin the axis does not have), and `fSumw2` the variances of a `weighted` storage
//! (none otherwise); `fEntries` and the stored sums are left for hep-root to compute from the bins as
//! `TH1::ResetStats` does. Dropped: a `circular` flag (ROOT has none), the other metadata and `writer_info`.
//! Refused (`Error::Unsupported`): several axes (until hep-root writes 2D and 3D histograms), category and boolean
//! axes (hep-root 0.3 writes no bin labels), `mean` and `weighted_mean` storages (it writes no profiles), and a
//! regular axis without bins or with `upper < lower`.
//!
//! ```no_run
//! use hep_root::{LocalFile, RootFile};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let file = RootFile::open(LocalFile::open("shapes.root")?)?;
//!     let h = hep_hist::Histogram::try_from(&file.histogram_at("bin1/ttbar")?)?;
//!     std::fs::write("ttbar.json", hep_hist::json::to_string(&h)?)?;
//!     // In Python: hist.Hist(json.load(open("ttbar.json"), object_hook=uhi.io.json.object_hook))
//!     let back = hep_hist::root::to_root(&h, "ttbar")?;
//!     let mut out = hep_root::write::Directory::new();
//!     out.add_histogram(back)?;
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
        let expected: usize = self.root_extents.iter().product();
        if cells.len() != expected {
            return Err(invalid(&self.at, format!("{} {what} for {expected} cells", cells.len())));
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

/// A `TH1D` for hep-root's writer, named `name`; see the [module](self) for what is kept, dropped and refused.
pub fn to_root(h: &Histogram, name: &str) -> Result<write::Histogram> {
    h.validate()?;
    let [axis] = h.axes.as_slice() else {
        return Err(Error::Unsupported(format!("a histogram of {} axes: hep-root 0.3 writes one-dimensional histograms", h.axes.len())));
    };
    let root_axis = match &axis.kind {
        AxisKind::Regular { bins, lower, upper, .. } => {
            if *bins == 0 || lower >= upper {
                return Err(Error::Unsupported(format!("a regular axis of {bins} bins from {lower} to {upper}: ROOT needs bins and lower < upper")));
            }
            write::Axis::Fixed { bins: *bins, min: *lower, max: *upper }
        }
        AxisKind::Variable { edges, .. } => write::Axis::Variable(edges.clone()),
        _ => return Err(Error::Unsupported(format!("a {} axis: hep-root 0.3 writes no bin labels", axis.type_name()))),
    };
    let bins = axis.bins();
    let (under, over) = (axis.underflow() as usize, axis.overflow());
    // ROOT's bins + 2 cells from the axis's own: 0 for a flow bin it does not have.
    let cells = |a: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; bins + 2];
        if under == 1 {
            out[0] = a[0];
        }
        out[1..=bins].copy_from_slice(&a[under..under + bins]);
        if over {
            out[bins + 1] = a[under + bins];
        }
        out
    };
    let (contents, sumw2) = match &h.storage {
        Storage::Empty(crate::StorageType::Int | crate::StorageType::Double) => (vec![0.0; bins + 2], vec![]),
        Storage::Empty(crate::StorageType::Weighted) => (vec![0.0; bins + 2], vec![0.0; bins + 2]),
        Storage::Int { values } => (cells(&values.iter().map(|&v| v as f64).collect::<Vec<f64>>()), vec![]),
        Storage::Double { values } => (cells(values), vec![]),
        Storage::Weighted { values, variances } => (cells(values), cells(variances)),
        other => {
            return Err(Error::Unsupported(format!("a {} storage: hep-root 0.3 writes no profiles", other.storage_type().name())));
        }
    };
    let label = |m: &crate::Metadata| m.get("label").and_then(|v| v.as_str()).unwrap_or_default().to_string();
    let mut out = write::Histogram::new(HistogramClass::TH1D, name, label(&h.metadata), root_axis);
    out.x_title = label(&axis.metadata);
    out.contents = contents;
    out.sumw2 = sumw2;
    Ok(out)
}
