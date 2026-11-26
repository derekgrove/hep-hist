//! hep-root's histograms and profiles of `root_histograms.root` (written by ROOT 6.38 with
//! `make_root_fixture.py`) converted, against the cells its fills give, worked out by hand; and the
//! one-dimensional ones written back with hep-root's writer and read again.
#![cfg(feature = "root")]

use hep_hist::root::to_root;
use hep_hist::{Axis, AxisKind, Error, Histogram, MetadataValue, Storage, StorageType};
use hep_root::source::MemorySource;
use hep_root::{LocalFile, RootFile};

fn open() -> RootFile<LocalFile> {
    RootFile::open(LocalFile::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/vectors/root_histograms.root")).unwrap()).unwrap()
}

fn h1(name: &str) -> Histogram {
    Histogram::try_from(&open().histogram_at(name).unwrap()).unwrap()
}

fn regular(bins: usize, lower: f64, upper: f64) -> AxisKind {
    AxisKind::Regular { bins, lower, upper, underflow: true, overflow: true, circular: false }
}

fn variable(edges: &[f64]) -> AxisKind {
    AxisKind::Variable { edges: edges.to_vec(), underflow: true, overflow: true, circular: false }
}

/// A row-major array of this shape, zero but at the given cells.
fn cells(shape: &[usize], set: &[(&[usize], f64)]) -> Vec<f64> {
    let mut out = vec![0.0; shape.iter().product()];
    for (index, v) in set {
        let position = index.iter().zip(shape).fold(0, |p, (i, n)| p * n + i);
        out[position] = *v;
    }
    out
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

#[test]
fn a_th1d_with_sumw2_is_weighted_with_its_flow_cells_names_and_titles() {
    let h = h1("th1d_sumw2");
    // Fills (-1, 2), (0.5, 1), (0.5, 0.5), (2.5, 3), (9, 1.5).
    assert_eq!(h.storage, Storage::Weighted { values: vec![2.0, 1.5, 0.0, 3.0, 0.0, 1.5], variances: vec![4.0, 1.25, 0.0, 9.0, 0.0, 2.25] });
    assert_eq!(h.axes[0].kind, regular(4, 0.0, 4.0));
    assert_eq!(h.metadata["name"], MetadataValue::from("th1d_sumw2"));
    assert_eq!(h.metadata["label"], MetadataValue::from("A TH1D with weights"));
    assert_eq!(h.axes[0].metadata["name"], MetadataValue::from("xaxis"));
    assert_eq!(h.axes[0].metadata["label"], MetadataValue::from("m [GeV]"));
    assert_eq!(h.writer_info["hep-hist"]["version"], MetadataValue::from(env!("CARGO_PKG_VERSION")));
}

#[test]
fn without_sumw2_a_th1d_is_double_and_a_th1i_int() {
    assert_eq!(h1("th1d_plain").storage, Storage::Double { values: vec![1.0, 1.0, 2.0, 0.0, 1.0] });
    // Fills 1, 1, 3, 9, 11 and -2 in five bins of width 2.
    let h = h1("th1i");
    assert_eq!(h.storage, Storage::Int { values: vec![1, 2, 1, 0, 0, 1, 1] });
    assert_eq!(h.axes[0].edges().unwrap(), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
}

#[test]
fn variable_bins() {
    let h = h1("th1f_var");
    assert_eq!(h.axes[0].kind, variable(&[0.0, 1.0, 2.5, 5.0, 10.0]));
    assert_eq!(h.storage, Storage::Weighted { values: vec![0.0, 0.25, 2.0, 0.5, 0.0, 1.0], variances: vec![0.0, 0.0625, 4.0, 0.25, 0.0, 1.0] });
}

#[test]
fn a_labelled_axis_is_a_string_category_and_loses_its_underflow() {
    // ROOT's cells: underflow 7, ee 2, mumu 0, emu 1, overflow 3.
    let h = h1("th1d_labels");
    assert_eq!(h.axes[0].kind, AxisKind::CategoryStr { categories: vec!["ee".into(), "mumu".into(), "emu".into()], flow: true });
    assert_eq!(h.storage, Storage::Double { values: vec![2.0, 0.0, 1.0, 3.0] });
}

#[test]
fn th2_cells_in_row_major_order() {
    let h = Histogram::try_from(&open().histogram2d_at("th2d").unwrap()).unwrap();
    assert_eq!((h.axes[0].kind.clone(), h.axes[1].kind.clone()), (regular(3, 0.0, 3.0), regular(2, 0.0, 2.0)));
    assert_eq!(h.shape(true), [5, 4]);
    // (x, y, w): (0.5, 0.5, 1) (1.5, 1.5, 2) (2.5, -1, 0.5) (5, 0.5, 1) (0.5, 3, 4) (-1, -1, 1.5), each at (ix, iy).
    let fills: [(&[usize], f64); 6] = [(&[1, 1], 1.0), (&[2, 2], 2.0), (&[3, 0], 0.5), (&[4, 1], 1.0), (&[1, 3], 4.0), (&[0, 0], 1.5)];
    let squares: Vec<(&[usize], f64)> = fills.iter().map(|(i, w)| (*i, w * w)).collect();
    assert_eq!(h.storage, Storage::Weighted { values: cells(&[5, 4], &fills), variances: cells(&[5, 4], &squares) });
    assert_eq!(h.axes[1].metadata["label"], MetadataValue::from("y"));

    let h = Histogram::try_from(&open().histogram2d_at("th2f_var").unwrap()).unwrap();
    assert_eq!((h.axes[0].kind.clone(), h.axes[1].kind.clone()), (variable(&[0.0, 1.0, 4.0]), regular(3, 0.0, 3.0)));
    let fills: [(&[usize], f64); 4] = [(&[1, 1], 1.0), (&[2, 1], 1.0), (&[2, 3], 2.0), (&[3, 2], 1.0)];
    assert_eq!(h.storage, Storage::Double { values: cells(&[4, 5], &fills) });
}

#[test]
fn th3_cells_in_row_major_order() {
    let h = Histogram::try_from(&open().histogram3d_at("th3d").unwrap()).unwrap();
    assert_eq!(h.shape(true), [4, 5, 4]);
    let values: [(&[usize], f64); 4] = [(&[1, 1, 1], 1.0), (&[2, 3, 2], 2.5), (&[0, 2, 1], 3.0), (&[1, 4, 0], 1.0)];
    let variances: [(&[usize], f64); 4] = [(&[1, 1, 1], 1.0), (&[2, 3, 2], 4.25), (&[0, 2, 1], 9.0), (&[1, 4, 0], 1.0)];
    assert_eq!(h.storage, Storage::Weighted { values: cells(&[4, 5, 4], &values), variances: cells(&[4, 5, 4], &variances) });

    let h = Histogram::try_from(&open().histogram3d_at("th3i_var").unwrap()).unwrap();
    let kinds: Vec<AxisKind> = h.axes.iter().map(|a| a.kind.clone()).collect();
    assert_eq!(kinds, [variable(&[0.0, 1.0, 3.0]), variable(&[0.0, 2.0]), variable(&[0.0, 0.5, 1.0, 4.0])]);
    let fills: [(&[usize], f64); 4] = [(&[1, 1, 1], 1.0), (&[2, 1, 3], 2.0), (&[3, 1, 2], 1.0), (&[1, 0, 1], 1.0)];
    let Storage::Int { values } = &h.storage else { panic!("{:?}", h.storage) };
    assert_eq!(values.iter().map(|&v| v as f64).collect::<Vec<_>>(), cells(&[4, 3, 5], &fills));
}

#[test]
fn a_tprofile_is_a_mean_storage() {
    let h = Histogram::try_from(&open().profile_at("tprofile").unwrap()).unwrap();
    // Cells: underflow {5}, bin 1 {1, 3}, bin 2 {2}, bin 3 {4, 4, 7}, bin 4 {}, overflow {6}.
    let Storage::Mean { counts, values, variances } = &h.storage else { panic!("{:?}", h.storage) };
    assert_eq!(counts, &[1.0, 2.0, 1.0, 3.0, 0.0, 1.0]);
    assert_eq!(values, &[5.0, 2.0, 2.0, 5.0, 0.0, 6.0]);
    // Sample variances: one fill 0 / 0, bin 1 2 / 1, bin 3 (1 + 1 + 4) / 2, the empty bin 0 / -1.
    assert!(same(variances, &[f64::NAN, 2.0, f64::NAN, 3.0, -0.0, f64::NAN]), "{variances:?}");
    assert_eq!(h.axes[0].metadata["label"], MetadataValue::from("x"));
}

#[test]
fn a_weighted_tprofile_is_a_weighted_mean_storage() {
    let h = Histogram::try_from(&open().profile_at("tprofile_w").unwrap()).unwrap();
    // (y, w): bin 1 (1, 1) (3, 3); bin 2 (2, 2); bin 3 (4, 0.5) (8, 1.5).
    let Storage::WeightedMean { sum_of_weights, sum_of_weights_squared, values, variances } = &h.storage else { panic!() };
    assert_eq!(sum_of_weights, &[0.0, 4.0, 2.0, 2.0, 0.0]);
    assert_eq!(sum_of_weights_squared, &[0.0, 10.0, 4.0, 2.5, 0.0]);
    assert_eq!(values, &[0.0, 2.5, 2.0, 7.0, 0.0]);
    // bin 1: (28 - 4 * 2.5^2) / (4 - 10 / 4) = 2; bin 2: 0 / 0; bin 3: (104 - 2 * 49) / (2 - 1.25) = 8.
    assert!(same(variances, &[f64::NAN, 2.0, f64::NAN, 8.0, f64::NAN]), "{variances:?}");
}

#[test]
fn a_tprofile2d_is_a_two_dimensional_mean_storage() {
    let h = Histogram::try_from(&open().profile2d_at("tprofile2d").unwrap()).unwrap();
    let Storage::Mean { counts, values, variances } = &h.storage else { panic!() };
    let shape = [4, 4];
    assert_eq!(counts, &cells(&shape, &[(&[1, 1], 2.0), (&[2, 1], 1.0), (&[2, 2], 2.0), (&[3, 1], 1.0)]));
    assert_eq!(values, &cells(&shape, &[(&[1, 1], 1.5), (&[2, 1], 3.0), (&[2, 2], 6.0), (&[3, 1], 5.0)]));
    let position = |i: usize, j: usize| h.position(&[i, j], true).unwrap();
    assert_eq!((variances[position(1, 1)], variances[position(2, 2)]), (0.5, 8.0));
    assert!(variances[position(2, 1)].is_nan() && variances[position(3, 1)].is_nan());
    assert_eq!(variances[position(0, 0)], -0.0);
}

/// Written with hep-root's writer and read back with its reader.
fn written_and_read(h: &Histogram) -> RootFile<MemorySource> {
    let mut dir = hep_root::write::Directory::new();
    hep_hist::root::add(&mut dir, "back", h).unwrap();
    let bytes = dir.to_bytes("back.root", &hep_root::write::Options::default()).unwrap();
    RootFile::open(MemorySource(bytes)).unwrap()
}

/// Every object of the fixture, converted, written by hep-root, read and converted again, is the histogram it
/// was, except where the root module says ROOT cannot hold it: the labelled TH1D loses its overflow (a category
/// axis has no underflow, so no flow cell is written, as uproot writes it).
#[test]
fn every_fixture_object_goes_back_to_root_and_reads_back_the_same() {
    let file = open();
    for (name, class) in [
        ("th1d_sumw2", "TH1D"),
        ("th1d_plain", "TH1D"),
        ("th1i", "TH1L"),
        ("th1f_var", "TH1D"),
        ("th1d_labels", "TH1D"),
        ("th2d", "TH2D"),
        ("th2f_var", "TH2D"),
        ("th3d", "TH3D"),
        ("th3i_var", "TH3L"),
        ("tprofile", "TProfile"),
        ("tprofile_w", "TProfile"),
        ("tprofile2d", "TProfile2D"),
    ] {
        let key = file.keys().iter().find(|k| k.name == name).unwrap().class_name.clone();
        let (original, back): (Histogram, Histogram) = match key.as_str() {
            "TProfile" => {
                let h = Histogram::try_from(&file.profile_at(name).unwrap()).unwrap();
                let back = Histogram::try_from(&written_and_read(&h).profile_at("back").unwrap()).unwrap();
                (h, back)
            }
            "TProfile2D" => {
                let h = Histogram::try_from(&file.profile2d_at(name).unwrap()).unwrap();
                let back = Histogram::try_from(&written_and_read(&h).profile2d_at("back").unwrap()).unwrap();
                (h, back)
            }
            _ => {
                let h = Histogram::try_from(&file.any_histogram_at(name).unwrap()).unwrap();
                let back = Histogram::try_from(&written_and_read(&h).any_histogram_at("back").unwrap()).unwrap();
                (h, back)
            }
        };
        let read = written_and_read(&original);
        assert_eq!(read.keys()[0].class_name, class, "{name}");
        assert_eq!(back.metadata["label"], original.metadata["label"], "{name}");
        if name == "th1d_labels" {
            // Three categories and their flow bin, ROOT's overflow, which is not written back.
            let Storage::Double { values } = &original.storage else { panic!() };
            assert_eq!(values.len(), 4);
            assert_ne!(values[3], 0.0);
            assert_eq!(back.storage, Storage::Double { values: vec![values[0], values[1], values[2], 0.0] });
            assert_eq!(back.axes[0].kind, original.axes[0].kind);
            continue;
        }
        assert_eq!(back.axes.iter().map(|a| &a.kind).collect::<Vec<_>>(), original.axes.iter().map(|a| &a.kind).collect::<Vec<_>>(), "{name}");
        match (&back.storage, &original.storage) {
            // A profile's mean and variance are recomputed from the sums ROOT stores, to the last bit or so.
            (Storage::Mean { counts: c, values: v, variances: s }, Storage::Mean { counts: c0, values: v0, variances: s0 }) => {
                assert_eq!(c, c0, "{name}");
                assert!(close(v, v0) && close(s, s0), "{name}: {v:?} {v0:?} {s:?} {s0:?}");
            }
            (
                Storage::WeightedMean { sum_of_weights: w, sum_of_weights_squared: w2, values: v, variances: s },
                Storage::WeightedMean { sum_of_weights: w0, sum_of_weights_squared: w20, values: v0, variances: s0 },
            ) => {
                assert_eq!((w, w2), (w0, w20), "{name}");
                assert!(close(v, v0) && close(s, s0), "{name}: {v:?} {v0:?} {s:?} {s0:?}");
            }
            (b, o) => assert_eq!(b, o, "{name}"),
        }
    }
}

/// Equal to 1e-12 relative, NaN equal to NaN.
fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-12 * y.abs())
}

#[test]
fn flow_cells_are_written_only_when_every_axis_has_both() {
    // Regular, 2 bins, no underflow: neither flow cell is written, as uproot writes it; int counts make a TH1L.
    let axis = Axis::new(AxisKind::Regular { bins: 2, lower: 0.0, upper: 1.0, underflow: false, overflow: true, circular: true });
    let h = Histogram::new(vec![axis.with_metadata("label", "phi")], Storage::Int { values: vec![4, 5, 6] }).unwrap().with_metadata("label", "t");
    let back = written_and_read(&h).histogram_at("back").unwrap();
    assert_eq!((back.class_name.as_str(), back.contents.as_slice(), back.sumw2.len()), ("TH1L", &[0.0, 4.0, 5.0, 0.0][..], 0));
    assert_eq!((back.title.as_str(), back.x_axis.title.as_str(), back.entries), ("t", "phi", 9.0));
    // A weighted 2D histogram of regular and variable axes with both flow bins keeps every cell, x fastest.
    let x = Axis::regular(1, 0.0, 1.0);
    let y = Axis::variable([0.0, 2.0]);
    let values: Vec<f64> = (0..9).map(f64::from).collect();
    let h = Histogram::new(vec![x, y], Storage::Weighted { values: values.clone(), variances: values.iter().map(|v| v * 2.0).collect() }).unwrap();
    let back = written_and_read(&h).histogram2d_at("back").unwrap();
    // UHI cell (ix, iy) is at 3 ix + iy; ROOT's (ix, iy) at ix + 3 iy.
    assert_eq!(back.contents, [0.0, 3.0, 6.0, 1.0, 4.0, 7.0, 2.0, 5.0, 8.0]);
    assert_eq!(back.sumw2, [0.0, 6.0, 12.0, 2.0, 8.0, 14.0, 4.0, 10.0, 16.0]);
    assert_eq!(back.entries, 36.0);
    // A string category with its flow bin and a boolean axis: labelled bins, two bins 0 to 2, no flow cell.
    let h = Histogram::new(vec![Axis::category_str(["e", "mu"]), Axis::boolean()], Storage::Double { values: (1..=6).map(f64::from).collect() }).unwrap();
    let back = written_and_read(&h).histogram2d_at("back").unwrap();
    assert_eq!((back.x_axis.labels.clone(), back.x_axis.edges.clone()), (vec![(1, "e".into()), (2, "mu".into())], vec![0.0, 1.0, 2.0]));
    assert_eq!((back.y_axis.labels.len(), back.y_axis.edges.clone()), (0, vec![0.0, 1.0, 2.0]));
    // Cells (category, bool) = 1 2 / 3 4 / 5 6 (the last row the flow bin, dropped); ROOT's grid is 4 x 4.
    let mut expected = vec![0.0; 16];
    for (ix, iy, v) in [(1, 1, 1.0), (1, 2, 2.0), (2, 1, 3.0), (2, 2, 4.0)] {
        expected[ix + 4 * iy] = v;
    }
    assert_eq!(back.contents, expected);
}

#[test]
fn means_become_profiles_with_their_sums() {
    // counts 0, 1, 2, 3 with underflow and overflow; means 9, 1, 2, 3; variances -0 and NaN (empty, one fill), 0.5, 2.
    let h = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0)],
        Storage::Mean { counts: vec![0.0, 1.0, 2.0, 3.0], values: vec![9.0, 1.0, 2.0, 3.0], variances: vec![-0.0, f64::NAN, 0.5, 2.0] },
    )
    .unwrap();
    let p = written_and_read(&h).profile_at("back").unwrap();
    assert_eq!(p.bins.bin_entries, [0.0, 1.0, 2.0, 3.0]);
    // Σwy = count x mean; Σwy² = variance x (count - 1) + count x mean², the deviations 0 below two fills.
    assert_eq!(p.histogram.contents, [0.0, 1.0, 4.0, 9.0]);
    assert_eq!(p.bins.sum_wy2, [0.0, 1.0, 0.5 + 8.0, 4.0 + 27.0]);
    assert!(p.bins.bin_sumw2.is_empty());
    // fEntries: the entries of the two bins.
    assert_eq!(p.histogram.entries, 3.0);
    // Weighted: fBinSumw2 is written; one fill of weight 2 (Σw² = 4) has no deviations.
    let h = Histogram::new(
        vec![Axis::category_str(["a"])],
        Storage::WeightedMean { sum_of_weights: vec![2.0, 3.0], sum_of_weights_squared: vec![4.0, 5.0], values: vec![1.5, 2.0], variances: vec![f64::NAN, 0.75] },
    )
    .unwrap();
    let p = written_and_read(&h).profile_at("back").unwrap();
    // The category axis: ROOT's underflow 0, bin 1 the category, the flow bin ROOT's overflow.
    assert_eq!((p.bins.bin_entries.clone(), p.bins.bin_sumw2.clone()), (vec![0.0, 2.0, 3.0], vec![0.0, 4.0, 5.0]));
    assert_eq!(p.histogram.contents, [0.0, 3.0, 6.0]);
    // 0.75 x (3 - 5/3) + 3 x 4 = 1 + 12.
    assert_eq!(p.bins.sum_wy2, [0.0, 4.5, 13.0]);
}

#[test]
fn what_root_cannot_hold_is_refused() {
    let unsupported = |h: &Histogram| match to_root(h, "h") {
        Err(Error::Unsupported(what)) => what,
        other => panic!("{other:?}"),
    };
    let zeros = |axes: Vec<Axis>, t| Histogram::zeros(axes, t).unwrap();
    assert_eq!(unsupported(&zeros(vec![], StorageType::Double)), "a histogram of 0 axes; ROOT's histograms have 1 to 3");
    assert_eq!(unsupported(&zeros(vec![Axis::boolean(); 4], StorageType::Double)), "a histogram of 4 axes; ROOT's histograms have 1 to 3");
    assert_eq!(unsupported(&zeros(vec![Axis::boolean(); 3], StorageType::Mean)), "a mean storage of three axes; ROOT's TProfile3D is not written");
    assert_eq!(
        unsupported(&zeros(vec![Axis::regular(2, 1.0, 0.0)], StorageType::Double)),
        "axes[0]: a regular axis of 2 bins from 1 to 0; ROOT needs a bin and lower < upper"
    );
    assert_eq!(
        unsupported(&zeros(vec![Axis::boolean(), Axis::category_int(Vec::<i64>::new())], StorageType::Int)),
        "axes[1]: a category axis without categories; ROOT needs a bin"
    );
    let big = Histogram::new(vec![Axis::boolean()], Storage::Int { values: vec![0, (1 << 53) + 1] }).unwrap();
    assert_eq!(unsupported(&big), "the int value 9007199254740993: hep-root's writer passes contents through f64, which does not hold it exactly");
    let max = Histogram::new(vec![Axis::boolean()], Storage::Int { values: vec![i64::MAX, 0] }).unwrap();
    assert!(unsupported(&max).starts_with("the int value 9223372036854775807"));
    // -2^62 and 2^60 are doubles: written exactly.
    let exact = Histogram::new(vec![Axis::boolean()], Storage::Int { values: vec![-(1 << 62), 1 << 60] }).unwrap();
    let back = Histogram::try_from(&written_and_read(&exact).histogram_at("back").unwrap()).unwrap();
    assert_eq!(back.values(false), [-(2f64.powi(62)), 2f64.powi(60)]);
    // hep-root's writer checks the rest: a name with '/'.
    let e = hep_hist::root::add(&mut hep_root::write::Directory::new(), "a/b", &zeros(vec![Axis::boolean()], StorageType::Double)).unwrap_err();
    assert!(matches!(e, Error::RootWrite(_)), "{e}");
}

/// Titles from hist's metadata: an axis title is the label when it is not empty, otherwise the name, but ROOT's own
/// axis names give none; the object's title is the label, even empty, otherwise the name.
#[test]
fn titles_as_hist_and_uproot_give_them() {
    let axis_title = |name: Option<&str>, label: Option<&str>| {
        let mut axis = Axis::regular(1, 0.0, 1.0);
        if let Some(n) = name {
            axis = axis.with_metadata("name", n);
        }
        if let Some(l) = label {
            axis = axis.with_metadata("label", l);
        }
        let h = Histogram::zeros(vec![axis], StorageType::Double).unwrap();
        written_and_read(&h).histogram_at("back").unwrap().x_axis.title
    };
    // hist: an axis with a name and no label, one with neither (hist names it "Axis 0"), one with both.
    assert_eq!(axis_title(Some("pt"), Some("")), "pt");
    assert_eq!(axis_title(Some(""), Some("Axis 0")), "Axis 0");
    assert_eq!(axis_title(Some("pt"), Some("p_T [GeV]")), "p_T [GeV]");
    assert_eq!(axis_title(Some("pt"), None), "pt");
    assert_eq!(axis_title(None, None), "");
    // From ROOT, through try_from: no title, and a title.
    assert_eq!(axis_title(Some("xaxis"), Some("")), "");
    assert_eq!(axis_title(Some("yaxis"), None), "");
    assert_eq!(axis_title(Some("xaxis"), Some("m [GeV]")), "m [GeV]");
    let title = |metadata: &[(&str, &str)]| {
        let mut h = Histogram::zeros(vec![Axis::boolean()], StorageType::Double).unwrap();
        for (k, v) in metadata {
            h = h.with_metadata(k, *v);
        }
        written_and_read(&h).histogram_at("back").unwrap().title
    };
    assert_eq!(title(&[]), "");
    assert_eq!(title(&[("name", "jets")]), "jets");
    assert_eq!(title(&[("name", "jets"), ("label", "Jet p_T")]), "Jet p_T");
    // An empty label is the title: a ROOT object without a title reads back without one.
    assert_eq!(title(&[("name", "h"), ("label", "")]), "");
}

/// An object beyond what hep-root writes (1 GiB) is refused before its arrays are made: empty storages of 2^27 and
/// 2^25 bins, which a file of a few hundred bytes can declare, as a histogram (one array) and as a profile (four).
/// The largest that fits is still converted.
#[test]
fn an_object_beyond_hep_roots_limit_is_refused_before_it_is_made() {
    let empty = |bins: usize, storage: StorageType| Histogram::new(vec![Axis::regular(bins, 0.0, 1.0)], Storage::Empty(storage)).unwrap();
    for (bins, storage) in [(1 << 27, StorageType::Double), (1 << 27, StorageType::Int), (1 << 26, StorageType::Weighted), (1 << 25, StorageType::WeightedMean), (1 << 26, StorageType::Mean)] {
        let started = std::time::Instant::now();
        match to_root(&empty(bins, storage), "big") {
            Err(Error::Unsupported(reason)) => assert!(reason.contains("more than the 1073741822 bytes hep-root writes in one object"), "{reason}"),
            other => panic!("{bins} bins of {storage:?}: {:?}", other.map(|o| o.class_name())),
        }
        assert!(started.elapsed().as_secs_f64() < 1.0, "{bins} bins of {storage:?} took {:?}", started.elapsed());
    }
    assert_eq!(to_root(&empty(1000, StorageType::WeightedMean), "small").unwrap().class_name(), "TProfile");
}
