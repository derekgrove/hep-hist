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
fn written_and_read(h: &Histogram) -> hep_root::Histogram1D {
    let mut dir = hep_root::write::Directory::new();
    dir.add_histogram(to_root(h, "back").unwrap()).unwrap();
    let bytes = dir.to_bytes("back.root", &hep_root::write::Options::default()).unwrap();
    RootFile::open(MemorySource(bytes)).unwrap().histogram_at("back").unwrap()
}

#[test]
fn one_dimensional_histograms_go_back_to_root_unchanged() {
    for name in ["th1d_sumw2", "th1d_plain", "th1i", "th1f_var"] {
        let original = open().histogram_at(name).unwrap();
        let back = written_and_read(&Histogram::try_from(&original).unwrap());
        assert_eq!(back.class_name, "TH1D");
        assert_eq!((&back.contents, &back.sumw2, &back.edges), (&original.contents, &original.sumw2, &original.edges), "{name}");
        assert_eq!((back.bins, back.x_min, back.x_max), (original.bins, original.x_min, original.x_max), "{name}");
        assert_eq!((back.title.as_str(), back.x_axis.title.as_str()), (original.title.as_str(), original.x_axis.title.as_str()));
    }
}

#[test]
fn missing_flow_bins_go_to_root_as_zero() {
    // Regular, 2 bins, no underflow: ROOT's underflow is 0; int counts become a TH1D's contents.
    let axis = Axis::new(AxisKind::Regular { bins: 2, lower: 0.0, upper: 1.0, underflow: false, overflow: true, circular: true });
    let h = Histogram::new(vec![axis.with_metadata("label", "phi")], Storage::Int { values: vec![4, 5, 6] }).unwrap().with_metadata("label", "t");
    let back = written_and_read(&h);
    assert_eq!((back.contents.as_slice(), back.sumw2.len()), (&[0.0, 4.0, 5.0, 6.0][..], 0));
    assert_eq!((back.title.as_str(), back.x_axis.title.as_str()), ("t", "phi"));
    // An empty weighted storage keeps fSumw2, all zero.
    let h = Histogram::new(vec![Axis::variable([0.0, 1.0, 2.0])], Storage::Empty(StorageType::Weighted)).unwrap();
    let back = written_and_read(&h);
    assert_eq!((back.contents, back.sumw2, back.edges), (vec![0.0; 4], vec![0.0; 4], vec![0.0, 1.0, 2.0]));
}

#[test]
fn what_hep_root_cannot_write_is_refused() {
    let unsupported = |h: &Histogram| match to_root(h, "h") {
        Err(Error::Unsupported(what)) => what,
        other => panic!("{other:?}"),
    };
    assert_eq!(unsupported(&h1("th1d_labels")), "a category_str axis: hep-root 0.3 writes no bin labels");
    let h2 = Histogram::try_from(&open().histogram2d_at("th2d").unwrap()).unwrap();
    assert_eq!(unsupported(&h2), "a histogram of 2 axes: hep-root 0.3 writes one-dimensional histograms");
    let p = Histogram::try_from(&open().profile_at("tprofile").unwrap()).unwrap();
    assert_eq!(unsupported(&p), "a mean storage: hep-root 0.3 writes no profiles");
    let reversed = Histogram::zeros(vec![Axis::regular(2, 1.0, 0.0)], StorageType::Double).unwrap();
    assert_eq!(unsupported(&reversed), "a regular axis of 2 bins from 1 to 0: ROOT needs bins and lower < upper");
}

#[test]
fn a_partly_labelled_axis_is_refused() {
    let mut h = open().histogram_at("th1d_labels").unwrap();
    h.x_axis.labels.retain(|(bin, _)| *bin != 2);
    let e = Histogram::try_from(&h).unwrap_err();
    assert_eq!(
        e.to_string(),
        "unsupported: th1d_labels: axis xaxis labels 2 of its 3 bins, but bin 2 has 0 labels; a category axis needs one label per bin"
    );
}
