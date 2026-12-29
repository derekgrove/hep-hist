//! hep-root's histograms and profiles of `root_histograms.root` (written by ROOT 6.38 with
//! `make_root_fixture.py`) converted, against the cells its fills give, worked out by hand; and the
//! one-dimensional ones written back with hep-root's writer and read again.
#![cfg(feature = "root")]

use std::collections::BTreeMap;
use std::io::Cursor;

use hep_hist::root::{
    read_rntuple, read_rntuple_file, read_rntuple_from, read_rntuples, to_root, write_rntuple,
    write_rntuple_file, write_rntuples, write_rntuples_file, RntupleOptions, RootObject,
};
use hep_hist::{
    Axis, AxisKind, Error, Histogram, MetadataValue, Storage, StorageType, MAX_AXES, MAX_CELLS,
};
use hep_root::rntuple::{
    EntryValue, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
};
use hep_root::source::MemorySource;
use hep_root::write::{Compression, FileWriter, Options};
use hep_root::{
    Axis as RootAxis, AxisAttributes, BinErrorOption, Histogram1D, LocalFile, NdHistogram, Profile,
    ProfileBins, ProfileErrorMode, RootFile, SparseBin, SparseHistogram,
};

fn open() -> RootFile<LocalFile> {
    RootFile::open(
        LocalFile::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/root_histograms.root"
        ))
        .unwrap(),
    )
    .unwrap()
}

fn h1(name: &str) -> Histogram {
    Histogram::try_from(&open().histogram_at(name).unwrap()).unwrap()
}

fn regular(bins: usize, lower: f64, upper: f64) -> AxisKind {
    AxisKind::Regular {
        bins,
        lower,
        upper,
        underflow: true,
        overflow: true,
        circular: false,
    }
}

fn variable(edges: &[f64]) -> AxisKind {
    AxisKind::Variable {
        edges: edges.to_vec(),
        underflow: true,
        overflow: true,
        circular: false,
    }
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
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

#[test]
fn a_th1d_with_sumw2_is_weighted_with_its_flow_cells_names_and_titles() {
    let h = h1("th1d_sumw2");
    // Fills (-1, 2), (0.5, 1), (0.5, 0.5), (2.5, 3), (9, 1.5).
    assert_eq!(
        h.storage,
        Storage::Weighted {
            values: vec![2.0, 1.5, 0.0, 3.0, 0.0, 1.5],
            variances: vec![4.0, 1.25, 0.0, 9.0, 0.0, 2.25]
        }
    );
    assert_eq!(h.axes[0].kind, regular(4, 0.0, 4.0));
    assert_eq!(h.metadata["name"], MetadataValue::from("th1d_sumw2"));
    assert_eq!(
        h.metadata["label"],
        MetadataValue::from("A TH1D with weights")
    );
    assert_eq!(h.axes[0].metadata["name"], MetadataValue::from("xaxis"));
    assert_eq!(h.axes[0].metadata["label"], MetadataValue::from("m [GeV]"));
    assert_eq!(
        h.writer_info["hep-hist"]["version"],
        MetadataValue::from(env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn without_sumw2_a_th1d_is_double_and_a_th1i_int() {
    assert_eq!(
        h1("th1d_plain").storage,
        Storage::Double {
            values: vec![1.0, 1.0, 2.0, 0.0, 1.0]
        }
    );
    // Fills 1, 1, 3, 9, 11 and -2 in five bins of width 2.
    let h = h1("th1i");
    assert_eq!(
        h.storage,
        Storage::Int {
            values: vec![1, 2, 1, 0, 0, 1, 1]
        }
    );
    assert_eq!(h.axes[0].edges().unwrap(), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
}

#[test]
fn variable_bins() {
    let h = h1("th1f_var");
    assert_eq!(h.axes[0].kind, variable(&[0.0, 1.0, 2.5, 5.0, 10.0]));
    assert_eq!(
        h.storage,
        Storage::Weighted {
            values: vec![0.0, 0.25, 2.0, 0.5, 0.0, 1.0],
            variances: vec![0.0, 0.0625, 4.0, 0.25, 0.0, 1.0]
        }
    );
}

#[test]
fn a_labelled_axis_is_a_string_category_and_loses_its_underflow() {
    // ROOT's cells: underflow 7, ee 2, mumu 0, emu 1, overflow 3.
    let h = h1("th1d_labels");
    assert_eq!(
        h.axes[0].kind,
        AxisKind::CategoryStr {
            categories: vec!["ee".into(), "mumu".into(), "emu".into()],
            flow: true
        }
    );
    assert_eq!(
        h.storage,
        Storage::Double {
            values: vec![2.0, 0.0, 1.0, 3.0]
        }
    );
}

#[test]
fn th2_cells_in_row_major_order() {
    let h = Histogram::try_from(&open().histogram2d_at("th2d").unwrap()).unwrap();
    assert_eq!(
        (h.axes[0].kind.clone(), h.axes[1].kind.clone()),
        (regular(3, 0.0, 3.0), regular(2, 0.0, 2.0))
    );
    assert_eq!(h.shape(true), [5, 4]);
    // (x, y, w): (0.5, 0.5, 1) (1.5, 1.5, 2) (2.5, -1, 0.5) (5, 0.5, 1) (0.5, 3, 4) (-1, -1, 1.5), each at (ix, iy).
    let fills: [(&[usize], f64); 6] = [
        (&[1, 1], 1.0),
        (&[2, 2], 2.0),
        (&[3, 0], 0.5),
        (&[4, 1], 1.0),
        (&[1, 3], 4.0),
        (&[0, 0], 1.5),
    ];
    let squares: Vec<(&[usize], f64)> = fills.iter().map(|(i, w)| (*i, w * w)).collect();
    assert_eq!(
        h.storage,
        Storage::Weighted {
            values: cells(&[5, 4], &fills),
            variances: cells(&[5, 4], &squares)
        }
    );
    assert_eq!(h.axes[1].metadata["label"], MetadataValue::from("y"));

    let h = Histogram::try_from(&open().histogram2d_at("th2f_var").unwrap()).unwrap();
    assert_eq!(
        (h.axes[0].kind.clone(), h.axes[1].kind.clone()),
        (variable(&[0.0, 1.0, 4.0]), regular(3, 0.0, 3.0))
    );
    let fills: [(&[usize], f64); 4] = [
        (&[1, 1], 1.0),
        (&[2, 1], 1.0),
        (&[2, 3], 2.0),
        (&[3, 2], 1.0),
    ];
    assert_eq!(
        h.storage,
        Storage::Double {
            values: cells(&[4, 5], &fills)
        }
    );
}

#[test]
fn th3_cells_in_row_major_order() {
    let h = Histogram::try_from(&open().histogram3d_at("th3d").unwrap()).unwrap();
    assert_eq!(h.shape(true), [4, 5, 4]);
    let values: [(&[usize], f64); 4] = [
        (&[1, 1, 1], 1.0),
        (&[2, 3, 2], 2.5),
        (&[0, 2, 1], 3.0),
        (&[1, 4, 0], 1.0),
    ];
    let variances: [(&[usize], f64); 4] = [
        (&[1, 1, 1], 1.0),
        (&[2, 3, 2], 4.25),
        (&[0, 2, 1], 9.0),
        (&[1, 4, 0], 1.0),
    ];
    assert_eq!(
        h.storage,
        Storage::Weighted {
            values: cells(&[4, 5, 4], &values),
            variances: cells(&[4, 5, 4], &variances)
        }
    );

    let h = Histogram::try_from(&open().histogram3d_at("th3i_var").unwrap()).unwrap();
    let kinds: Vec<AxisKind> = h.axes.iter().map(|a| a.kind.clone()).collect();
    assert_eq!(
        kinds,
        [
            variable(&[0.0, 1.0, 3.0]),
            variable(&[0.0, 2.0]),
            variable(&[0.0, 0.5, 1.0, 4.0])
        ]
    );
    let fills: [(&[usize], f64); 4] = [
        (&[1, 1, 1], 1.0),
        (&[2, 1, 3], 2.0),
        (&[3, 1, 2], 1.0),
        (&[1, 0, 1], 1.0),
    ];
    let Storage::Int { values } = &h.storage else {
        panic!("{:?}", h.storage)
    };
    assert_eq!(
        values.iter().map(|&v| v as f64).collect::<Vec<_>>(),
        cells(&[4, 3, 5], &fills)
    );
}

#[test]
fn a_tprofile_is_a_mean_storage() {
    let h = Histogram::try_from(&open().profile_at("tprofile").unwrap()).unwrap();
    // Cells: underflow {5}, bin 1 {1, 3}, bin 2 {2}, bin 3 {4, 4, 7}, bin 4 {}, overflow {6}.
    let Storage::Mean {
        counts,
        values,
        variances,
    } = &h.storage
    else {
        panic!("{:?}", h.storage)
    };
    assert_eq!(counts, &[1.0, 2.0, 1.0, 3.0, 0.0, 1.0]);
    assert_eq!(values, &[5.0, 2.0, 2.0, 5.0, 0.0, 6.0]);
    // Sample variances: one fill 0 / 0, bin 1 2 / 1, bin 3 (1 + 1 + 4) / 2, the empty bin 0 / -1.
    assert!(
        same(variances, &[f64::NAN, 2.0, f64::NAN, 3.0, -0.0, f64::NAN]),
        "{variances:?}"
    );
    assert_eq!(h.axes[0].metadata["label"], MetadataValue::from("x"));
}

#[test]
fn a_weighted_tprofile_is_a_weighted_mean_storage() {
    let h = Histogram::try_from(&open().profile_at("tprofile_w").unwrap()).unwrap();
    // (y, w): bin 1 (1, 1) (3, 3); bin 2 (2, 2); bin 3 (4, 0.5) (8, 1.5).
    let Storage::WeightedMean {
        sum_of_weights,
        sum_of_weights_squared,
        values,
        variances,
    } = &h.storage
    else {
        panic!()
    };
    assert_eq!(sum_of_weights, &[0.0, 4.0, 2.0, 2.0, 0.0]);
    assert_eq!(sum_of_weights_squared, &[0.0, 10.0, 4.0, 2.5, 0.0]);
    assert_eq!(values, &[0.0, 2.5, 2.0, 7.0, 0.0]);
    // bin 1: (28 - 4 * 2.5^2) / (4 - 10 / 4) = 2; bin 2: 0 / 0; bin 3: (104 - 2 * 49) / (2 - 1.25) = 8.
    assert!(
        same(variances, &[f64::NAN, 2.0, f64::NAN, 8.0, f64::NAN]),
        "{variances:?}"
    );
}

#[test]
fn a_tprofile2d_is_a_two_dimensional_mean_storage() {
    let h = Histogram::try_from(&open().profile2d_at("tprofile2d").unwrap()).unwrap();
    let Storage::Mean {
        counts,
        values,
        variances,
    } = &h.storage
    else {
        panic!()
    };
    let shape = [4, 4];
    assert_eq!(
        counts,
        &cells(
            &shape,
            &[
                (&[1, 1], 2.0),
                (&[2, 1], 1.0),
                (&[2, 2], 2.0),
                (&[3, 1], 1.0)
            ]
        )
    );
    assert_eq!(
        values,
        &cells(
            &shape,
            &[
                (&[1, 1], 1.5),
                (&[2, 1], 3.0),
                (&[2, 2], 6.0),
                (&[3, 1], 5.0)
            ]
        )
    );
    let position = |i: usize, j: usize| h.position(&[i, j], true).unwrap();
    assert_eq!(
        (variances[position(1, 1)], variances[position(2, 2)]),
        (0.5, 8.0)
    );
    assert!(variances[position(2, 1)].is_nan() && variances[position(3, 1)].is_nan());
    assert_eq!(variances[position(0, 0)], -0.0);
}

/// Written with hep-root's writer and read back with its reader.
fn written_and_read(h: &Histogram) -> RootFile<MemorySource> {
    let mut dir = hep_root::write::Directory::new();
    hep_hist::root::add(&mut dir, "back", h).unwrap();
    let bytes = dir
        .to_bytes("back.root", &hep_root::write::Options::default())
        .unwrap();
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
        let key = file
            .keys()
            .iter()
            .find(|k| k.name == name)
            .unwrap()
            .class_name
            .clone();
        let (original, back): (Histogram, Histogram) = match key.as_str() {
            "TProfile" => {
                let h = Histogram::try_from(&file.profile_at(name).unwrap()).unwrap();
                let back =
                    Histogram::try_from(&written_and_read(&h).profile_at("back").unwrap()).unwrap();
                (h, back)
            }
            "TProfile2D" => {
                let h = Histogram::try_from(&file.profile2d_at(name).unwrap()).unwrap();
                let back = Histogram::try_from(&written_and_read(&h).profile2d_at("back").unwrap())
                    .unwrap();
                (h, back)
            }
            _ => {
                let h = Histogram::try_from(&file.any_histogram_at(name).unwrap()).unwrap();
                let back =
                    Histogram::try_from(&written_and_read(&h).any_histogram_at("back").unwrap())
                        .unwrap();
                (h, back)
            }
        };
        let read = written_and_read(&original);
        assert_eq!(read.keys()[0].class_name, class, "{name}");
        assert_eq!(back.metadata["label"], original.metadata["label"], "{name}");
        if name == "th1d_labels" {
            // Three categories and their flow bin, ROOT's overflow, which is not written back.
            let Storage::Double { values } = &original.storage else {
                panic!()
            };
            assert_eq!(values.len(), 4);
            assert_ne!(values[3], 0.0);
            assert_eq!(
                back.storage,
                Storage::Double {
                    values: vec![values[0], values[1], values[2], 0.0]
                }
            );
            assert_eq!(back.axes[0].kind, original.axes[0].kind);
            continue;
        }
        assert_eq!(
            back.axes.iter().map(|a| &a.kind).collect::<Vec<_>>(),
            original.axes.iter().map(|a| &a.kind).collect::<Vec<_>>(),
            "{name}"
        );
        match (&back.storage, &original.storage) {
            // A profile's mean and variance are recomputed from the sums ROOT stores, to the last bit or so.
            (
                Storage::Mean {
                    counts: c,
                    values: v,
                    variances: s,
                },
                Storage::Mean {
                    counts: c0,
                    values: v0,
                    variances: s0,
                },
            ) => {
                assert_eq!(c, c0, "{name}");
                assert!(
                    close(v, v0) && close(s, s0),
                    "{name}: {v:?} {v0:?} {s:?} {s0:?}"
                );
            }
            (
                Storage::WeightedMean {
                    sum_of_weights: w,
                    sum_of_weights_squared: w2,
                    values: v,
                    variances: s,
                },
                Storage::WeightedMean {
                    sum_of_weights: w0,
                    sum_of_weights_squared: w20,
                    values: v0,
                    variances: s0,
                },
            ) => {
                assert_eq!((w, w2), (w0, w20), "{name}");
                assert!(
                    close(v, v0) && close(s, s0),
                    "{name}: {v:?} {v0:?} {s:?} {s0:?}"
                );
            }
            (b, o) => assert_eq!(b, o, "{name}"),
        }
    }
}

/// Equal to 1e-12 relative, NaN equal to NaN.
fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()) || (x - y).abs() <= 1e-12 * y.abs())
}

#[test]
fn flow_cells_are_written_only_when_every_axis_has_both() {
    // Regular, 2 bins, no underflow: neither flow cell is written, as uproot writes it; int counts make a TH1L.
    let axis = Axis::new(AxisKind::Regular {
        bins: 2,
        lower: 0.0,
        upper: 1.0,
        underflow: false,
        overflow: true,
        circular: true,
    });
    let h = Histogram::new(
        vec![axis.with_metadata("label", "phi")],
        Storage::Int {
            values: vec![4, 5, 6],
        },
    )
    .unwrap()
    .with_metadata("label", "t");
    let back = written_and_read(&h).histogram_at("back").unwrap();
    assert_eq!(
        (
            back.class_name.as_str(),
            back.contents.as_slice(),
            back.sumw2.len()
        ),
        ("TH1L", &[0.0, 4.0, 5.0, 0.0][..], 0)
    );
    assert_eq!(
        (
            back.title.as_str(),
            back.x_axis.title.as_str(),
            back.entries
        ),
        ("t", "phi", 9.0)
    );
    // A weighted 2D histogram of regular and variable axes with both flow bins keeps every cell, x fastest.
    let x = Axis::regular(1, 0.0, 1.0);
    let y = Axis::variable([0.0, 2.0]);
    let values: Vec<f64> = (0..9).map(f64::from).collect();
    let h = Histogram::new(
        vec![x, y],
        Storage::Weighted {
            values: values.clone(),
            variances: values.iter().map(|v| v * 2.0).collect(),
        },
    )
    .unwrap();
    let back = written_and_read(&h).histogram2d_at("back").unwrap();
    // UHI cell (ix, iy) is at 3 ix + iy; ROOT's (ix, iy) at ix + 3 iy.
    assert_eq!(back.contents, [0.0, 3.0, 6.0, 1.0, 4.0, 7.0, 2.0, 5.0, 8.0]);
    assert_eq!(
        back.sumw2,
        [0.0, 6.0, 12.0, 2.0, 8.0, 14.0, 4.0, 10.0, 16.0]
    );
    assert_eq!(back.entries, 36.0);
    // A string category with its flow bin and a boolean axis: labelled bins, two bins 0 to 2, no flow cell.
    let h = Histogram::new(
        vec![Axis::category_str(["e", "mu"]), Axis::boolean()],
        Storage::Double {
            values: (1..=6).map(f64::from).collect(),
        },
    )
    .unwrap();
    let back = written_and_read(&h).histogram2d_at("back").unwrap();
    assert_eq!(
        (back.x_axis.labels.clone(), back.x_axis.edges.clone()),
        (vec![(1, "e".into()), (2, "mu".into())], vec![0.0, 1.0, 2.0])
    );
    assert_eq!(
        (back.y_axis.labels.len(), back.y_axis.edges.clone()),
        (0, vec![0.0, 1.0, 2.0])
    );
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
        Storage::Mean {
            counts: vec![0.0, 1.0, 2.0, 3.0],
            values: vec![9.0, 1.0, 2.0, 3.0],
            variances: vec![-0.0, f64::NAN, 0.5, 2.0],
        },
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
        Storage::WeightedMean {
            sum_of_weights: vec![2.0, 3.0],
            sum_of_weights_squared: vec![4.0, 5.0],
            values: vec![1.5, 2.0],
            variances: vec![f64::NAN, 0.75],
        },
    )
    .unwrap();
    let p = written_and_read(&h).profile_at("back").unwrap();
    // The category axis: ROOT's underflow 0, bin 1 the category, the flow bin ROOT's overflow.
    assert_eq!(
        (p.bins.bin_entries.clone(), p.bins.bin_sumw2.clone()),
        (vec![0.0, 2.0, 3.0], vec![0.0, 4.0, 5.0])
    );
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
    assert_eq!(
        unsupported(&zeros(vec![], StorageType::Double)),
        "a histogram of 0 axes; ROOT's histograms have 1 to 3"
    );
    assert_eq!(
        unsupported(&zeros(vec![Axis::boolean(); 4], StorageType::Double)),
        "a histogram of 4 axes; ROOT's histograms have 1 to 3"
    );
    assert_eq!(
        unsupported(&zeros(
            vec![Axis::regular(2, 1.0, 0.0)],
            StorageType::Double
        )),
        "axes[0]: a regular axis of 2 bins from 1 to 0; ROOT needs a bin and lower < upper"
    );
    assert_eq!(
        unsupported(&zeros(
            vec![Axis::boolean(), Axis::category_int(Vec::<i64>::new())],
            StorageType::Int
        )),
        "axes[1]: a category axis without categories; ROOT needs a bin"
    );
    let big = Histogram::new(
        vec![Axis::boolean()],
        Storage::Int {
            values: vec![0, (1 << 53) + 1],
        },
    )
    .unwrap();
    assert_eq!(unsupported(&big), "the int value 9007199254740993: hep-root's writer passes contents through f64, which does not hold it exactly");
    let max = Histogram::new(
        vec![Axis::boolean()],
        Storage::Int {
            values: vec![i64::MAX, 0],
        },
    )
    .unwrap();
    assert!(unsupported(&max).starts_with("the int value 9223372036854775807"));
    // -2^62 and 2^60 are doubles: written exactly.
    let exact = Histogram::new(
        vec![Axis::boolean()],
        Storage::Int {
            values: vec![-(1 << 62), 1 << 60],
        },
    )
    .unwrap();
    let back =
        Histogram::try_from(&written_and_read(&exact).histogram_at("back").unwrap()).unwrap();
    assert_eq!(back.values(false), [-(2f64.powi(62)), 2f64.powi(60)]);
    // hep-root's writer checks the rest: a name with '/'.
    let e = hep_hist::root::add(
        &mut hep_root::write::Directory::new(),
        "a/b",
        &zeros(vec![Axis::boolean()], StorageType::Double),
    )
    .unwrap_err();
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
        written_and_read(&h)
            .histogram_at("back")
            .unwrap()
            .x_axis
            .title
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
    let empty = |bins: usize, storage: StorageType| {
        Histogram::new(vec![Axis::regular(bins, 0.0, 1.0)], Storage::Empty(storage)).unwrap()
    };
    for (bins, storage) in [
        (1 << 27, StorageType::Double),
        (1 << 27, StorageType::Int),
        (1 << 26, StorageType::Weighted),
        (1 << 25, StorageType::WeightedMean),
        (1 << 26, StorageType::Mean),
    ] {
        let started = std::time::Instant::now();
        match to_root(&empty(bins, storage), "big") {
            Err(Error::Unsupported(reason)) => assert!(
                reason.contains("more than the 1073741822 bytes hep-root writes in one object"),
                "{reason}"
            ),
            other => panic!(
                "{bins} bins of {storage:?}: {:?}",
                other.map(|o| o.class_name())
            ),
        }
        assert!(
            started.elapsed().as_secs_f64() < 1.0,
            "{bins} bins of {storage:?} took {:?}",
            started.elapsed()
        );
    }
    assert_eq!(
        to_root(&empty(1000, StorageType::WeightedMean), "small")
            .unwrap()
            .class_name(),
        "TProfile"
    );
}

// ---------------------------------------------------------------------------------------------------------------
// Helpers for synthetic ROOT objects & bit-exact UHI comparisons

fn root_axis(name: &str, title: &str, bins: usize, min: f64, max: f64) -> RootAxis {
    RootAxis {
        name: name.into(),
        title: title.into(),
        bins,
        min,
        max,
        edges: vec![],
        labels: vec![],
        attributes: AxisAttributes::default(),
    }
}

fn root_var_axis(name: &str, title: &str, edges: Vec<f64>) -> RootAxis {
    let bins = edges.len().saturating_sub(1);
    let min = edges.first().copied().unwrap_or(0.0);
    let max = edges.last().copied().unwrap_or(1.0);
    RootAxis {
        name: name.into(),
        title: title.into(),
        bins,
        min,
        max,
        edges,
        labels: vec![],
        attributes: AxisAttributes::default(),
    }
}

fn root_labelled_axis(name: &str, title: &str, labels: Vec<(usize, &str)>) -> RootAxis {
    let bins = labels.len();
    RootAxis {
        name: name.into(),
        title: title.into(),
        bins,
        min: 0.0,
        max: bins as f64,
        edges: vec![],
        labels: labels.into_iter().map(|(b, l)| (b, l.into())).collect(),
        attributes: AxisAttributes::default(),
    }
}

fn make_h1d(
    class_name: &str,
    name: &str,
    title: &str,
    x_axis: RootAxis,
    contents: Vec<f64>,
    sumw2: Vec<f64>,
) -> Histogram1D {
    Histogram1D {
        class_name: class_name.into(),
        name: name.into(),
        title: title.into(),
        bins: x_axis.bins,
        x_min: x_axis.min,
        x_max: x_axis.max,
        edges: x_axis.edges.clone(),
        entries: contents.iter().sum(),
        contents,
        sumw2,
        x_axis,
        y_axis: root_axis("yaxis", "", 1, 0.0, 1.0),
        z_axis: root_axis("zaxis", "", 1, 0.0, 1.0),
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: 0.0,
        tsumwx2: 0.0,
        bin_error_option: BinErrorOption::Normal,
    }
}

fn same_f64_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn same_meta(a: &hep_hist::Metadata, b: &hep_hist::Metadata) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((ka, va), (kb, vb))| {
            ka == kb
                && match (va, vb) {
                    (MetadataValue::Float(x), MetadataValue::Float(y)) => same_f64_bits(*x, *y),
                    _ => va == vb,
                }
        })
}

fn same_writer_info(a: &hep_hist::WriterInfo, b: &hep_hist::WriterInfo) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((ka, ma), (kb, mb))| ka == kb && same_meta(ma, mb))
}

fn same_hist_bits(a: &Histogram, b: &Histogram) -> bool {
    if a.axes.len() != b.axes.len()
        || !same_meta(&a.metadata, &b.metadata)
        || !same_writer_info(&a.writer_info, &b.writer_info)
    {
        return false;
    }
    for (ax, bx) in a.axes.iter().zip(&b.axes) {
        if ax.kind != bx.kind
            || !same_meta(&ax.metadata, &bx.metadata)
            || !same_writer_info(&ax.writer_info, &bx.writer_info)
        {
            return false;
        }
    }
    match (&a.storage, &b.storage) {
        (Storage::Empty(x), Storage::Empty(y)) => x == y,
        (Storage::Int { values: x }, Storage::Int { values: y }) => x == y,
        (Storage::Double { values: x }, Storage::Double { values: y }) => same(x, y),
        (
            Storage::Weighted {
                values: vx,
                variances: sx,
            },
            Storage::Weighted {
                values: vy,
                variances: sy,
            },
        ) => same(vx, vy) && same(sx, sy),
        (
            Storage::Mean {
                counts: cx,
                values: vx,
                variances: sx,
            },
            Storage::Mean {
                counts: cy,
                values: vy,
                variances: sy,
            },
        ) => same(cx, cy) && same(vx, vy) && same(sx, sy),
        (
            Storage::WeightedMean {
                sum_of_weights: wx,
                sum_of_weights_squared: w2x,
                values: vx,
                variances: sx,
            },
            Storage::WeightedMean {
                sum_of_weights: wy,
                sum_of_weights_squared: w2y,
                values: vy,
                variances: sy,
            },
        ) => same(wx, wy) && same(w2x, w2y) && same(vx, vy) && same(sx, sy),
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Profile numerical stability, non-dyadic weights, NaN poisoning, and label matching

#[test]
fn weighted_profile_non_dyadic_weights_and_empty_nan_cells_do_not_blow_up() {
    let weights = [
        0.1, 0.21, 0.3, 0.42, 0.73, 0.13, 0.91, 0.07, 0.19, 0.37, 0.61, 0.83, 1.1, 2.3, 3.7,
    ];
    // Direction 1: Profile -> Histogram for single-fill non-dyadic weights (plus tiny rounding noise in sum_wy2),
    // empty bin, negative/invalid denominator bin, and multi-fill non-dyadic bin.
    let bins = weights.len() + 3; // underflow + weights + multi-fill + invalid-denom + overflow
    let total = bins + 2;
    let mut sum_wy = vec![0.0; total];
    let mut sum_wy2 = vec![0.0; total];
    let mut bin_entries = vec![0.0; total];
    let mut bin_sumw2 = vec![0.0; total];

    // Cell 0 (underflow): empty
    // Cells 1..=weights.len(): single-fill with non-dyadic weight and slight +1e-15 rounding noise on sum_wy2
    for (i, &w) in weights.iter().enumerate() {
        let c = i + 1;
        let y = 3.7 + i as f64 * 1.13;
        bin_entries[c] = w;
        bin_sumw2[c] = w * w;
        sum_wy[c] = w * y;
        sum_wy2[c] = w * y * y + 1e-15;
    }
    // Multi-fill cell with non-dyadic weights: (1.2, 0.21) and (4.7, 0.73)
    let multi = weights.len() + 1;
    let (y1, w1, y2, w2) = (1.2, 0.21, 4.7, 0.73);
    bin_entries[multi] = w1 + w2;
    bin_sumw2[multi] = w1 * w1 + w2 * w2;
    sum_wy[multi] = w1 * y1 + w2 * y2;
    sum_wy2[multi] = w1 * y1 * y1 + w2 * y2 * y2;
    let expected_mean = sum_wy[multi] / bin_entries[multi];
    let expected_dev = w1 * (y1 - expected_mean).powi(2) + w2 * (y2 - expected_mean).powi(2);
    let expected_var = expected_dev
        / ((bin_entries[multi] * bin_entries[multi] - bin_sumw2[multi]) / bin_entries[multi]);

    // Degenerate cell where w2 > w*w (negative denominator must produce NaN, never negative variance!)
    let bad = weights.len() + 2;
    bin_entries[bad] = 0.5;
    bin_sumw2[bad] = 0.9;
    sum_wy[bad] = 1.0;
    sum_wy2[bad] = 5.0;

    // Non-finite weight cell
    let inf_cell = weights.len() + 3;
    bin_entries[inf_cell] = f64::INFINITY;
    bin_sumw2[inf_cell] = f64::INFINITY;

    let profile = Profile {
        histogram: make_h1d(
            "TProfile",
            "nd_prof",
            "non-dyadic",
            root_axis("xaxis", "x", bins, 0.0, bins as f64),
            sum_wy.clone(),
            sum_wy2.clone(),
        ),
        bins: ProfileBins {
            sum_wy,
            sum_wy2,
            bin_entries,
            bin_sumw2,
            error_mode: ProfileErrorMode::Mean,
        },
        y_min: 0.0,
        y_max: 0.0,
        tsumwy: 0.0,
        tsumwy2: 0.0,
    };

    let h = Histogram::try_from(&profile).unwrap();
    let Storage::WeightedMean {
        sum_of_weights,
        sum_of_weights_squared,
        values,
        variances,
    } = &h.storage
    else {
        panic!()
    };
    assert!(variances[0].is_nan());
    for (i, &w) in weights.iter().enumerate() {
        let c = i + 1;
        assert!(
            variances[c].is_nan(),
            "weight {w} produced non-NaN variance {}",
            variances[c]
        );
        let y = 3.7 + i as f64 * 1.13;
        assert!((values[c] - y).abs() <= 1e-12 * y.abs());
    }
    assert!((values[multi] - expected_mean).abs() <= 1e-12);
    assert!((variances[multi] - expected_var).abs() <= 1e-12 * expected_var.abs());
    assert!(
        variances[bad].is_nan(),
        "negative denominator produced {}",
        variances[bad]
    );
    assert!(
        variances[inf_cell].is_nan(),
        "infinite weight produced {}",
        variances[inf_cell]
    );

    // Direction 2: Histogram -> Profile -> Histogram with non-dyadic single-fill weights, empty cells having
    // NaN/Inf means and NaN variances, and multi-fill cells.
    let mut w_in = vec![0.0; weights.len() + 4];
    let mut w2_in = vec![0.0; weights.len() + 4];
    let mut mean_in = vec![0.0; weights.len() + 4];
    let mut var_in = vec![f64::NAN; weights.len() + 4];
    // Cell 0 (underflow): empty with NaN mean and NaN variance
    mean_in[0] = f64::NAN;
    // Cells 1..=weights.len(): single-fill non-dyadic weights with NaN variance
    for (i, &w) in weights.iter().enumerate() {
        w_in[i + 1] = w;
        w2_in[i + 1] = w * w;
        mean_in[i + 1] = 2.5 + i as f64 * 0.7;
        var_in[i + 1] = f64::NAN;
    }
    // Multi-fill cell
    let m = weights.len() + 1;
    w_in[m] = w1 + w2;
    w2_in[m] = w1 * w1 + w2 * w2;
    mean_in[m] = expected_mean;
    var_in[m] = expected_var;
    // Empty cell with +Inf mean (must NOT produce 0.0 * Inf = NaN!)
    let emp_inf = weights.len() + 2;
    mean_in[emp_inf] = f64::INFINITY;
    var_in[emp_inf] = f64::NAN;
    // Overflow cell: single fill with spurious finite variance (denom == 0 must zero deviations)
    let ovf = weights.len() + 3;
    w_in[ovf] = 0.21;
    w2_in[ovf] = 0.21 * 0.21;
    mean_in[ovf] = 4.0;
    var_in[ovf] = 123.45;

    let h_in = Histogram::new(
        vec![Axis::regular(
            weights.len() + 2,
            0.0,
            (weights.len() + 2) as f64,
        )],
        Storage::WeightedMean {
            sum_of_weights: w_in.clone(),
            sum_of_weights_squared: w2_in.clone(),
            values: mean_in.clone(),
            variances: var_in.clone(),
        },
    )
    .unwrap();

    let p_rt = written_and_read(&h_in).profile_at("back").unwrap();
    // No NaN poisoning anywhere in ROOT's sums or global statistics!
    assert!(
        p_rt.histogram.contents.iter().all(|x| x.is_finite()),
        "contents poisoned: {:?}",
        p_rt.histogram.contents
    );
    assert!(
        p_rt.bins.sum_wy2.iter().all(|x| x.is_finite()),
        "sum_wy2 poisoned: {:?}",
        p_rt.bins.sum_wy2
    );
    assert!(
        p_rt.tsumwy.is_finite() && p_rt.tsumwy2.is_finite(),
        "tsumwy/tsumwy2 poisoned: {} {}",
        p_rt.tsumwy,
        p_rt.tsumwy2
    );
    assert_eq!(
        (p_rt.histogram.contents[0], p_rt.bins.sum_wy2[0]),
        (0.0, 0.0)
    );
    assert_eq!(
        (p_rt.histogram.contents[emp_inf], p_rt.bins.sum_wy2[emp_inf]),
        (0.0, 0.0)
    );

    let h_rt = Histogram::try_from(&p_rt).unwrap();
    let Storage::WeightedMean {
        sum_of_weights: rw,
        sum_of_weights_squared: rw2,
        values: rv,
        variances: rs,
    } = &h_rt.storage
    else {
        panic!()
    };
    assert_eq!((rw, rw2), (&w_in, &w2_in));
    assert_eq!(rv[0], 0.0);
    assert!(rs[0].is_nan());
    assert_eq!(rv[emp_inf], 0.0);
    assert!(rs[emp_inf].is_nan());
    for (i, &w) in weights.iter().enumerate() {
        let c = i + 1;
        assert!((rv[c] - mean_in[c]).abs() <= 1e-12 * mean_in[c].abs());
        assert!(
            rs[c].is_nan(),
            "round-trip single-fill weight {w} gave variance {}",
            rs[c]
        );
    }
    assert!((rv[m] - expected_mean).abs() <= 1e-12);
    assert!((rs[m] - expected_var).abs() <= 1e-12 * expected_var.abs());
    assert!(rs[ovf].is_nan());
    let _ = (sum_of_weights, sum_of_weights_squared);
}

#[test]
fn unweighted_profile_edge_cases_and_malformed_lengths() {
    // n == 0 -> -0.0; n == 1 with tiny positive rounding error -> NaN (never +Inf); n == 0.5 -> NaN (never negative);
    // n == Inf -> NaN; n == 3 -> exact sample variance.
    let bins = 4;
    let profile = Profile {
        histogram: make_h1d(
            "TProfile",
            "edge",
            "",
            root_axis("xaxis", "", bins, 0.0, 4.0),
            vec![0.0, 3.0, 2.0, 9.0, 1.0, 0.0],
            vec![0.0, 9.0 + 1e-14, 10.0, 35.0, 1.0, 0.0],
        ),
        bins: ProfileBins {
            sum_wy: vec![0.0, 3.0, 2.0, 9.0, 1.0, 0.0],
            sum_wy2: vec![0.0, 9.0 + 1e-14, 10.0, 35.0, 1.0, 0.0],
            bin_entries: vec![0.0, 1.0, 0.5, 3.0, f64::INFINITY, 0.0],
            bin_sumw2: vec![],
            error_mode: ProfileErrorMode::Mean,
        },
        y_min: 0.0,
        y_max: 0.0,
        tsumwy: 0.0,
        tsumwy2: 0.0,
    };
    let h = Histogram::try_from(&profile).unwrap();
    let Storage::Mean { variances, .. } = &h.storage else {
        panic!()
    };
    assert_eq!(variances[0].to_bits(), (-0.0f64).to_bits());
    assert!(
        variances[1].is_nan(),
        "n=1 with rounding noise gave {}",
        variances[1]
    );
    assert!(variances[2].is_nan(), "n=0.5 gave {}", variances[2]);
    // cell 3: mean = 3, deviations = 35 - 3*9 = 8, var = 8 / 2 = 4.0
    assert_eq!(variances[3], 4.0);
    assert!(variances[4].is_nan(), "n=Inf gave {}", variances[4]);
    assert_eq!(variances[5].to_bits(), (-0.0f64).to_bits());

    // Empty cell with NaN mean on write must not poison fSumw2 / contents
    let h_nan = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0)],
        Storage::Mean {
            counts: vec![0.0, 1.0, 2.0, 0.0],
            values: vec![f64::NAN, 5.0, 3.0, f64::INFINITY],
            variances: vec![-0.0, f64::NAN, 1.5, f64::NAN],
        },
    )
    .unwrap();
    let p_back = written_and_read(&h_nan).profile_at("back").unwrap();
    assert!(p_back.histogram.contents.iter().all(|x| x.is_finite()));
    assert!(p_back.bins.sum_wy2.iter().all(|x| x.is_finite()));
    assert!(p_back.tsumwy.is_finite() && p_back.tsumwy2.is_finite());

    // Mismatched ProfileBins array lengths must return Err(Error::Invalid), never panic
    for (bad_wy, bad_wy2, bad_bsw2) in [
        (vec![0.0; 5], vec![0.0; 6], vec![]),
        (vec![0.0; 6], vec![0.0; 5], vec![]),
        (vec![0.0; 6], vec![0.0; 6], vec![0.0; 5]),
    ] {
        let mut p = profile.clone();
        p.bins.sum_wy = bad_wy;
        p.bins.sum_wy2 = bad_wy2;
        p.bins.bin_sumw2 = bad_bsw2;
        assert!(matches!(
            Histogram::try_from(&p),
            Err(Error::Invalid { .. })
        ));
    }
}

#[test]
fn labelled_axis_linear_matching_and_validation() {
    // Out-of-order labels (and large count) succeed in O(bins)
    let n = 4000usize;
    let labels: Vec<(usize, String)> = (1..=n).rev().map(|b| (b, format!("cat_{b}"))).collect();
    let h1 = make_h1d(
        "TH1D",
        "many_labels",
        "",
        RootAxis {
            name: "xaxis".into(),
            title: "".into(),
            bins: n,
            min: 0.0,
            max: n as f64,
            edges: vec![],
            labels,
            attributes: AxisAttributes::default(),
        },
        (0..n + 2).map(|i| i as f64).collect(),
        vec![],
    );
    let uhi = Histogram::try_from(&h1).unwrap();
    let AxisKind::CategoryStr { categories, flow } = &uhi.axes[0].kind else {
        panic!()
    };
    assert!(flow);
    assert_eq!(categories.len(), n);
    assert_eq!(categories[0], "cat_1");
    assert_eq!(categories[n - 1], format!("cat_{n}"));
    // Underflow (0.0) dropped; bin 1 -> 1.0, ..., overflow -> (n+1)
    assert_eq!(uhi.values(true)[0], 1.0);
    assert_eq!(uhi.values(true)[n], (n + 1) as f64);

    // Invalid label configurations: missing bin, extra label, out-of-range bin 0 / bins+1, duplicate bin, duplicate label
    let make_bad = |bins: usize, labels: Vec<(usize, &str)>| {
        make_h1d(
            "TH1D",
            "bad",
            "",
            RootAxis {
                name: "xaxis".into(),
                title: "".into(),
                bins,
                min: 0.0,
                max: bins as f64,
                edges: vec![],
                labels: labels.into_iter().map(|(b, l)| (b, l.into())).collect(),
                attributes: AxisAttributes::default(),
            },
            vec![0.0; bins + 2],
            vec![],
        )
    };
    for bad in [
        make_bad(3, vec![(1, "a"), (2, "b")]),
        make_bad(2, vec![(1, "a"), (2, "b"), (3, "c")]),
        make_bad(2, vec![(0, "a"), (1, "b")]),
        make_bad(2, vec![(1, "a"), (3, "b")]),
        make_bad(2, vec![(1, "a"), (1, "b")]),
        make_bad(2, vec![(1, "a"), (2, "a")]),
    ] {
        assert!(matches!(
            Histogram::try_from(&bad),
            Err(Error::Unsupported(_))
        ));
    }

    // Overflowing bins count (usize::MAX) must error via checked_add(2), never panic
    let overflow_h = make_h1d(
        "TH1D",
        "huge",
        "",
        root_axis("xaxis", "", usize::MAX, 0.0, 1.0),
        vec![],
        vec![],
    );
    assert!(matches!(
        Histogram::try_from(&overflow_h),
        Err(Error::Invalid { .. })
    ));
}

// ---------------------------------------------------------------------------------------------------------------
// 2. TProfile3D read & write round-trip

#[test]
fn tprofile3d_round_trips_mean_and_weighted_mean() {
    let axes = vec![
        Axis::regular(2, 0.0, 2.0).with_metadata("label", "x"),
        Axis::variable([0.0, 1.0, 3.0]).with_metadata("label", "y"),
        Axis::regular(2, -1.0, 1.0).with_metadata("label", "z"),
    ];
    let shape = [4usize, 4, 4];
    let total: usize = shape.iter().product();

    // Unweighted Mean 3D profile
    let mut counts = vec![0.0; total];
    let mut values = vec![0.0; total];
    let mut variances = vec![-0.0; total];
    let pos = |i: usize, j: usize, k: usize| (i * 4 + j) * 4 + k;
    // Empty cell with NaN mean at (0, 0, 0)
    values[pos(0, 0, 0)] = f64::NAN;
    // Single-fill cell
    counts[pos(1, 2, 1)] = 1.0;
    values[pos(1, 2, 1)] = 7.5;
    variances[pos(1, 2, 1)] = f64::NAN;
    // Multi-fill cells at asymmetric coordinates to verify 3D x-fastest <-> row-major reordering
    counts[pos(2, 1, 2)] = 3.0;
    values[pos(2, 1, 2)] = 5.0;
    variances[pos(2, 1, 2)] = 4.0;
    counts[pos(1, 1, 3)] = 2.0; // z overflow
    values[pos(1, 1, 3)] = -2.5;
    variances[pos(1, 1, 3)] = 0.5;

    let h_mean = Histogram::new(
        axes.clone(),
        Storage::Mean {
            counts: counts.clone(),
            values: values.clone(),
            variances: variances.clone(),
        },
    )
    .unwrap()
    .with_metadata("label", "3D mean profile");
    let obj = to_root(&h_mean, "p3").unwrap();
    assert_eq!(obj.class_name(), "TProfile3D");
    let rf = written_and_read(&h_mean);
    assert_eq!(rf.keys()[0].class_name, "TProfile3D");
    let p3 = rf.profile3d_at("back").unwrap();
    assert!(p3.bins.bin_sumw2.is_empty());
    assert!(p3.tsumwt.is_finite() && p3.tsumwt2.is_finite());
    let back = Histogram::try_from(&p3).unwrap();
    assert_eq!(
        back.metadata["label"],
        MetadataValue::from("3D mean profile")
    );
    assert_eq!(back.axes[1].metadata["label"], MetadataValue::from("y"));
    let Storage::Mean {
        counts: rc,
        values: rv,
        variances: rs,
    } = &back.storage
    else {
        panic!()
    };
    assert_eq!(rc, &counts);
    let mut expected_vals = values.clone();
    expected_vals[pos(0, 0, 0)] = 0.0; // empty cell mean reads back as 0
    assert!(close(rv, &expected_vals), "{rv:?} vs {expected_vals:?}");
    assert!(close(rs, &variances), "{rs:?} vs {variances:?}");

    // WeightedMean 3D profile with non-dyadic weights & category axis
    let w_axes = vec![
        Axis::regular(2, 0.0, 2.0),
        Axis::category_str(["a", "b"]),
        Axis::regular(2, 0.0, 2.0),
    ];
    let w_total = 4 * 3 * 4;
    let mut w = vec![0.0; w_total];
    let mut w2 = vec![0.0; w_total];
    let mut wm = vec![0.0; w_total];
    let mut wv = vec![f64::NAN; w_total];
    let wpos = |i: usize, j: usize, k: usize| (i * 3 + j) * 4 + k;
    // Single-fill non-dyadic weight
    w[wpos(1, 0, 2)] = 0.21;
    w2[wpos(1, 0, 2)] = 0.21 * 0.21;
    wm[wpos(1, 0, 2)] = 3.25;
    // Multi-fill non-dyadic weights
    w[wpos(2, 1, 1)] = 0.3 + 0.73;
    w2[wpos(2, 1, 1)] = 0.3 * 0.3 + 0.73 * 0.73;
    wm[wpos(2, 1, 1)] = 6.5;
    wv[wpos(2, 1, 1)] = 2.75;
    // Flow bin on category axis
    w[wpos(1, 2, 1)] = 0.42;
    w2[wpos(1, 2, 1)] = 0.42 * 0.42;
    wm[wpos(1, 2, 1)] = -1.5;

    let h_wmean = Histogram::new(
        w_axes,
        Storage::WeightedMean {
            sum_of_weights: w.clone(),
            sum_of_weights_squared: w2.clone(),
            values: wm.clone(),
            variances: wv.clone(),
        },
    )
    .unwrap();
    let p3w = written_and_read(&h_wmean).profile3d_at("back").unwrap();
    assert!(!p3w.bins.bin_sumw2.is_empty());
    let back_w = Histogram::try_from(&p3w).unwrap();
    let Storage::WeightedMean {
        sum_of_weights: rw,
        sum_of_weights_squared: rw2,
        values: rv,
        variances: rs,
    } = &back_w.storage
    else {
        panic!()
    };
    assert_eq!((rw, rw2), (&w, &w2));
    assert!(close(rv, &wm));
    assert!(close(rs, &wv));
    assert!(rs[wpos(1, 0, 2)].is_nan());
    assert!(rs[wpos(1, 2, 1)].is_nan());

    // Empty 3D profile storages
    for st in [StorageType::Mean, StorageType::WeightedMean] {
        let h_empty = Histogram::new(axes.clone(), Storage::Empty(st)).unwrap();
        let p = written_and_read(&h_empty).profile3d_at("back").unwrap();
        let back = Histogram::try_from(&p).unwrap();
        assert_eq!(back.storage.storage_type(), st);
        assert!(back.values(true).iter().all(|&v| v == 0.0));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. THn (NdHistogram) and THnSparse (SparseHistogram) -> Histogram

#[test]
fn thn_nd_histogram_row_major_types_labels_and_empty() {
    // 1D THnI -> Storage::Int
    let h1_nd = NdHistogram {
        class_name: "THnT<int>".into(),
        name: "nd1i".into(),
        title: "1D int".into(),
        axes: vec![root_axis("axis0", "a0", 3, 0.0, 3.0)],
        entries: 10.0,
        tsumw: 10.0,
        tsumw2: 10.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        contents: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        sumw2: vec![],
    };
    let h1 = Histogram::try_from(&h1_nd).unwrap();
    assert_eq!(
        h1.storage,
        Storage::Int {
            values: vec![1, 2, 3, 4, 5]
        }
    );
    assert_eq!(h1.metadata["name"], MetadataValue::from("nd1i"));
    assert_eq!(h1.metadata["label"], MetadataValue::from("1D int"));

    // 3D asymmetric THnF -> verify exact ROW-MAJOR axis ordering (last axis fastest)
    let axes3 = vec![
        root_axis("axis0", "x", 2, 0.0, 2.0), // extent 4
        root_var_axis("axis1", "y", vec![0.0, 1.0, 4.0, 9.0]), // extent 5
        root_axis("axis2", "z", 4, -2.0, 2.0), // extent 6
    ];
    let total3 = 4 * 5 * 6;
    let mut contents3 = vec![0.0; total3];
    let mut nd3 = NdHistogram {
        class_name: "THnF".into(),
        name: "nd3f".into(),
        title: "".into(),
        axes: axes3,
        entries: 0.0,
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        contents: vec![],
        sumw2: vec![],
    };
    for i in 0..4 {
        for j in 0..5 {
            for k in 0..6 {
                let idx = nd3.cell(&[i, j, k]).unwrap();
                contents3[idx] = (i * 100 + j * 10 + k) as f64;
            }
        }
    }
    nd3.contents = contents3;
    let h3 = Histogram::try_from(&nd3).unwrap();
    assert_eq!(h3.shape(true), [4, 5, 6]);
    let Storage::Double { values: v3 } = &h3.storage else {
        panic!()
    };
    for i in 0..4 {
        for j in 0..5 {
            for k in 0..6 {
                let pos = h3.position(&[i, j, k], true).unwrap();
                assert_eq!(
                    v3[pos],
                    (i * 100 + j * 10 + k) as f64,
                    "mismatch at ({i},{j},{k})"
                );
            }
        }
    }

    // 4D THnT<double> with sumw2 and a labelled axis (axis 1 drops underflow)
    let axes4 = vec![
        root_axis("ax0", "d0", 1, 0.0, 1.0), // root 3, uhi 3
        root_labelled_axis("ax1", "cat", vec![(1, "e"), (2, "mu")]), // root 4, uhi 3 (drop coord 0)
        root_axis("ax2", "d2", 2, 0.0, 2.0), // root 4, uhi 4
        root_axis("ax3", "d3", 1, 0.0, 1.0), // root 3, uhi 3
    ];
    let mut nd4 = NdHistogram {
        class_name: "THnT<double>".into(),
        name: "nd4d".into(),
        title: "4D weighted".into(),
        axes: axes4,
        entries: 0.0,
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        contents: vec![0.0; 3 * 4 * 4 * 3],
        sumw2: vec![0.0; 3 * 4 * 4 * 3],
    };
    // Fill labelled underflow (must be dropped)
    let drop_idx = nd4.cell(&[1, 0, 2, 1]).unwrap();
    nd4.contents[drop_idx] = 999.0;
    nd4.sumw2[drop_idx] = 999.0;
    // Fill normal category bin (coord 2 -> UHI index 1 = "mu") and overflow (coord 3 -> UHI index 2)
    let idx_a = nd4.cell(&[2, 2, 3, 0]).unwrap();
    nd4.contents[idx_a] = 3.5;
    nd4.sumw2[idx_a] = 12.25;
    let idx_b = nd4.cell(&[0, 3, 1, 2]).unwrap();
    nd4.contents[idx_b] = 1.25;
    nd4.sumw2[idx_b] = 1.5625;

    let h4 = Histogram::try_from(&nd4).unwrap();
    assert_eq!(h4.shape(true), [3, 3, 4, 3]);
    let Storage::Weighted {
        values: v4,
        variances: s4,
    } = &h4.storage
    else {
        panic!()
    };
    assert!(!v4.contains(&999.0));
    let pa = h4.position(&[2, 1, 3, 0], true).unwrap();
    let pb = h4.position(&[0, 2, 1, 2], true).unwrap();
    assert_eq!((v4[pa], s4[pa]), (3.5, 12.25));
    assert_eq!((v4[pb], s4[pb]), (1.25, 1.5625));

    // Unfilled empty THn -> Storage::Empty of class type
    for (cls, expected) in [
        ("THnD", StorageType::Double),
        ("THnT<Long64_t>", StorageType::Int),
    ] {
        let empty_nd = NdHistogram {
            class_name: cls.into(),
            name: "empty".into(),
            title: "".into(),
            axes: vec![
                root_axis("ax0", "", 5, 0.0, 5.0),
                root_axis("ax1", "", 4, 0.0, 4.0),
            ],
            entries: 0.0,
            tsumw: 0.0,
            tsumw2: 0.0,
            tsumwx: vec![],
            tsumwx2: vec![],
            contents: vec![],
            sumw2: vec![],
        };
        let h_empty = Histogram::try_from(&empty_nd).unwrap();
        assert_eq!(h_empty.storage, Storage::Empty(expected));
    }

    // Malformed THn: too many axes, too many cells, length mismatch, non-integer in THnI
    let too_many_axes = NdHistogram {
        class_name: "THnD".into(),
        name: "many".into(),
        title: "".into(),
        axes: (0..=MAX_AXES)
            .map(|i| root_axis(&format!("a{i}"), "", 1, 0.0, 1.0))
            .collect(),
        entries: 0.0,
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        contents: vec![],
        sumw2: vec![],
    };
    assert!(matches!(
        Histogram::try_from(&too_many_axes),
        Err(Error::Invalid { .. })
    ));

    let mut bad_int = h1_nd.clone();
    bad_int.contents[1] = 2.5;
    assert!(matches!(
        Histogram::try_from(&bad_int),
        Err(Error::Invalid { .. })
    ));

    let mut bad_len = h1_nd.clone();
    bad_len.contents.pop();
    assert!(matches!(
        Histogram::try_from(&bad_len),
        Err(Error::Invalid { .. })
    ));
}

#[test]
fn thn_sparse_histogram_types_labels_empty_and_validation() {
    // 2D THnSparseT<TArrayI> -> Storage::Int, with labelled axis dropping underflow
    let s2_int = SparseHistogram {
        class_name: "THnSparseT<TArrayI>".into(),
        name: "sp2i".into(),
        title: "2D sparse int".into(),
        axes: vec![
            root_axis("ax0", "x", 2, 0.0, 2.0), // root 0..=3, uhi 0..=3
            root_labelled_axis("ax1", "cat", vec![(1, "low"), (2, "high")]), // root 0 dropped, 1->0, 2->1, 3->2
        ],
        entries: 10.0,
        tsumw: 10.0,
        tsumw2: 10.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        bins: vec![
            SparseBin {
                coords: vec![1, 0],
                content: 99.0,
                sumw2: None,
            }, // dropped labelled underflow
            SparseBin {
                coords: vec![0, 1],
                content: 3.0,
                sumw2: None,
            }, // x underflow, "low"
            SparseBin {
                coords: vec![2, 2],
                content: 7.0,
                sumw2: None,
            }, // x bin 2, "high"
            SparseBin {
                coords: vec![3, 3],
                content: 5.0,
                sumw2: None,
            }, // x overflow, cat flow
        ],
    };
    let h2 = Histogram::try_from(&s2_int).unwrap();
    assert_eq!(h2.shape(true), [4, 3]);
    let Storage::Int { values } = &h2.storage else {
        panic!()
    };
    assert!(!values.contains(&99));
    assert_eq!(values[h2.position(&[0, 0], true).unwrap()], 3);
    assert_eq!(values[h2.position(&[2, 1], true).unwrap()], 7);
    assert_eq!(values[h2.position(&[3, 2], true).unwrap()], 5);

    // 4D THnSparseT<TArrayD> weighted (including mixed Some/None sumw2)
    let s4_w = SparseHistogram {
        class_name: "THnSparseT<TArrayD>".into(),
        name: "sp4d".into(),
        title: "4D sparse weighted".into(),
        axes: vec![
            root_axis("a0", "", 2, 0.0, 2.0),
            root_axis("a1", "", 1, 0.0, 1.0),
            root_var_axis("a2", "", vec![0.0, 1.0, 5.0]),
            root_axis("a3", "", 3, 0.0, 3.0),
        ],
        entries: 2.0,
        tsumw: 4.5,
        tsumw2: 10.25,
        tsumwx: vec![],
        tsumwx2: vec![],
        bins: vec![
            SparseBin {
                coords: vec![1, 2, 0, 4],
                content: 2.5,
                sumw2: Some(6.25),
            },
            SparseBin {
                coords: vec![3, 0, 3, 1],
                content: 2.0,
                sumw2: None,
            },
        ],
    };
    let h4 = Histogram::try_from(&s4_w).unwrap();
    assert_eq!(h4.shape(true), [4, 3, 4, 5]);
    let Storage::Weighted {
        values: v4,
        variances: s4,
    } = &h4.storage
    else {
        panic!()
    };
    let p1 = h4.position(&[1, 2, 0, 4], true).unwrap();
    let p2 = h4.position(&[3, 0, 3, 1], true).unwrap();
    assert_eq!((v4[p1], s4[p1]), (2.5, 6.25));
    assert_eq!((v4[p2], s4[p2]), (2.0, 0.0));

    // 2D THnSparseF -> Storage::Double
    let s2_f = SparseHistogram {
        class_name: "THnSparseF".into(),
        name: "sp2f".into(),
        title: "".into(),
        axes: vec![
            root_axis("a0", "", 2, 0.0, 2.0),
            root_axis("a1", "", 2, 0.0, 2.0),
        ],
        entries: 1.0,
        tsumw: 1.5,
        tsumw2: 2.25,
        tsumwx: vec![],
        tsumwx2: vec![],
        bins: vec![SparseBin {
            coords: vec![1, 2],
            content: 1.5,
            sumw2: None,
        }],
    };
    let h2f = Histogram::try_from(&s2_f).unwrap();
    let Storage::Double { values: v2f } = &h2f.storage else {
        panic!()
    };
    assert_eq!(v2f[h2f.position(&[1, 2], true).unwrap()], 1.5);

    // Empty THnSparse -> Storage::Empty of class type
    let s_empty = SparseHistogram {
        class_name: "THnSparseD".into(),
        name: "empty".into(),
        title: "".into(),
        axes: vec![root_axis("a0", "", 3, 0.0, 3.0)],
        entries: 0.0,
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        bins: vec![],
    };
    assert_eq!(
        Histogram::try_from(&s_empty).unwrap().storage,
        Storage::Empty(StorageType::Double)
    );

    // Reject out-of-range coordinates (negative, > bins+1, even when another axis is labelled underflow!),
    // wrong coord count, duplicate coords, and MAX_CELLS exceeded (without OOM!).
    for bad_bins in [
        vec![SparseBin {
            coords: vec![-1, 1],
            content: 1.0,
            sumw2: None,
        }],
        vec![SparseBin {
            coords: vec![4, 1],
            content: 1.0,
            sumw2: None,
        }],
        vec![SparseBin {
            coords: vec![4, 0],
            content: 1.0,
            sumw2: None,
        }], // out-of-range on axis 0 even with dropped underflow on axis 1!
        vec![SparseBin {
            coords: vec![1],
            content: 1.0,
            sumw2: None,
        }],
        vec![
            SparseBin {
                coords: vec![1, 1],
                content: 1.0,
                sumw2: None,
            },
            SparseBin {
                coords: vec![1, 1],
                content: 2.0,
                sumw2: None,
            },
        ],
    ] {
        let mut s = s2_int.clone();
        s.bins = bad_bins;
        assert!(matches!(
            Histogram::try_from(&s),
            Err(Error::Invalid { .. })
        ));
    }

    // Huge THnSparse exceeding MAX_CELLS must fail immediately before allocating dense arrays
    let started = std::time::Instant::now();
    let huge_sparse = SparseHistogram {
        class_name: "THnSparseD".into(),
        name: "huge".into(),
        title: "".into(),
        axes: (0..10)
            .map(|i| root_axis(&format!("a{i}"), "", 10, 0.0, 10.0))
            .collect(), // 12^10 >> 2^28
        entries: 1.0,
        tsumw: 1.0,
        tsumw2: 1.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        bins: vec![SparseBin {
            coords: vec![1; 10],
            content: 1.0,
            sumw2: None,
        }],
    };
    assert!(matches!(
        Histogram::try_from(&huge_sparse),
        Err(Error::Invalid { .. })
    ));
    assert!(started.elapsed().as_secs_f64() < 1.0);
}

// ---------------------------------------------------------------------------------------------------------------
// 4. UHI-in-RNTuple read & write

fn rntuple_roundtrip(h: &Histogram, options: &RntupleOptions) -> Histogram {
    let bytes = write_rntuple(Cursor::new(Vec::new()), "h", h, options)
        .unwrap()
        .into_inner();
    let rf = RootFile::open(MemorySource(bytes)).unwrap();
    let by_path = read_rntuple(&rf, "h").unwrap();
    let nt = rf.rntuple_at("h").unwrap();
    let by_nt = read_rntuple_from(&rf, &nt).unwrap();
    assert!(same_hist_bits(&by_path, &by_nt));
    by_path
}

#[test]
fn uhi_rntuple_round_trips_all_axes_storages_sparse_empty_scalar_and_special_floats() {
    let all_axes = vec![
        Axis::regular(3, -1.5, 1.5)
            .with_metadata("name", "reg")
            .with_metadata("label", "Regular"),
        Axis::integer(-2, 1).with_metadata("name", "int_ax"),
        Axis::variable([0.0, 0.5, 2.0, 10.0]).with_metadata("name", "var"),
        Axis::category_str(["ee", "mumu"]).with_metadata("name", "chan"),
        Axis::new(AxisKind::CategoryInt {
            categories: vec![11, -13],
            flow: false,
        })
        .with_metadata("name", "pdg"),
        Axis::boolean().with_metadata("name", "pass"),
    ];
    let cells = Histogram::zeros(all_axes.clone(), StorageType::Int)
        .unwrap()
        .cells(true);
    assert_eq!(cells, 5 * 5 * 5 * 3 * 2 * 2);

    // 1. All 6 axis types together with rich metadata & writer_info, dense and sparse
    let mut values = vec![0.0; cells];
    let mut variances = vec![0.0; cells];
    values[0] = 1.25;
    variances[0] = 0.5;
    values[cells - 1] = f64::NAN;
    variances[cells - 1] = f64::INFINITY;
    values[cells / 2] = f64::NEG_INFINITY;
    variances[cells / 2] = 4.0;
    let mut h_all = Histogram::new(all_axes, Storage::Weighted { values, variances })
        .unwrap()
        .with_metadata("name", "all_axes")
        .with_metadata("label", "All 6 axis types")
        .with_metadata("count", 42i64)
        .with_metadata("ok", true)
        .with_metadata("nan_meta", f64::NAN)
        .with_metadata("inf_meta", f64::INFINITY)
        .with_metadata("ninf_meta", f64::NEG_INFINITY);
    h_all.writer_info.insert(
        "custom".into(),
        [("tag".into(), MetadataValue::from("v1"))].into(),
    );

    for opts in [
        RntupleOptions::new(),
        RntupleOptions::new().with_sparse(true),
        RntupleOptions::new().with_compression(Compression::Zlib(4)),
        RntupleOptions::new()
            .with_sparse(true)
            .with_compression(Compression::Zstd(3)),
        RntupleOptions::new().with_compression(Compression::Lz4(1)),
    ] {
        let back = rntuple_roundtrip(&h_all, &opts);
        assert!(
            same_hist_bits(&back, &h_all),
            "roundtrip failed for {opts:?}"
        );
        assert_eq!(back.axes[1].integer_bounds(), Some((-2, 1)));
    }

    // 2. Every storage type (Int, Double, Weighted, Mean, WeightedMean) in dense AND sparse modes
    let ax2 = vec![Axis::regular(2, 0.0, 2.0), Axis::variable([0.0, 1.0, 3.0])]; // 4 x 4 = 16 cells
    let storages = vec![
        Storage::Int {
            values: vec![0, -5, 0, 0, 0, 1 << 55, 0, 0, 0, 0, 42, 0, 0, 0, 0, 0],
        },
        Storage::Double {
            values: vec![
                0.0,
                1.5,
                f64::NAN,
                0.0,
                f64::INFINITY,
                0.0,
                0.0,
                -3.25,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                f64::NEG_INFINITY,
            ],
        },
        Storage::Weighted {
            values: vec![
                0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            variances: vec![
                0.0, 4.0, 0.25, 0.0, 0.0, 0.0, 12.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        },
        Storage::Mean {
            counts: vec![
                0.0, 2.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            values: vec![
                0.0, 4.5, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            variances: vec![
                0.0,
                1.25,
                f64::NAN,
                0.0,
                0.0,
                0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        },
        Storage::WeightedMean {
            sum_of_weights: vec![
                0.0, 0.21, 0.94, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            sum_of_weights_squared: vec![
                0.0,
                0.21 * 0.21,
                0.577,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            values: vec![
                0.0, 5.0, 3.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            variances: vec![
                f64::NAN,
                f64::NAN,
                2.5,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        },
    ];
    for s in storages {
        let h = Histogram::new(ax2.clone(), s).unwrap();
        let dense = rntuple_roundtrip(&h, &RntupleOptions::new());
        assert!(same_hist_bits(&dense, &h));
        let sparse_bytes = write_rntuple(
            Cursor::new(Vec::new()),
            "h",
            &h,
            &RntupleOptions::new().with_sparse(true),
        )
        .unwrap()
        .into_inner();
        let rf = RootFile::open(MemorySource(sparse_bytes)).unwrap();
        let nt = rf.rntuple_at("h").unwrap();
        assert!(
            nt.field("index").is_some(),
            "sparse RNTuple should have an index field"
        );
        assert!(
            nt.field("axis_1_edges").is_some(),
            "variable axis should have axis_1_edges field"
        );
        let sparse = read_rntuple_from(&rf, &nt).unwrap();
        assert!(same_hist_bits(&sparse, &h));
    }

    // 3. All-zero sparse histograms (0 filled cells -> 0-length vectors) for 1D, 2D, 3D and all 5 storage types
    for st in [
        StorageType::Int,
        StorageType::Double,
        StorageType::Weighted,
        StorageType::Mean,
        StorageType::WeightedMean,
    ] {
        let h_zero = Histogram::zeros(
            vec![
                Axis::regular(2, 0.0, 1.0),
                Axis::boolean(),
                Axis::regular(1, 0.0, 1.0),
            ],
            st,
        )
        .unwrap();
        let back = rntuple_roundtrip(&h_zero, &RntupleOptions::new().with_sparse(true));
        assert!(
            same_hist_bits(&back, &h_zero),
            "all-zero sparse failed for {st:?}"
        );
    }

    // 4. Empty storages (metadata-only, no array fields except variable edges if any)
    for st in [
        StorageType::Int,
        StorageType::Double,
        StorageType::Weighted,
        StorageType::Mean,
        StorageType::WeightedMean,
    ] {
        let h_empty = Histogram::new(vec![Axis::regular(4, 0.0, 4.0)], Storage::Empty(st)).unwrap();
        for sparse in [false, true] {
            let back = rntuple_roundtrip(&h_empty, &RntupleOptions::new().with_sparse(sparse));
            assert!(same_hist_bits(&back, &h_empty));
        }
    }

    // 5. 0D scalar histograms (dense and sparse=true, which stays dense with 1-element vector)
    for s in [
        Storage::Int { values: vec![99] },
        Storage::Double {
            values: vec![3.125],
        },
        Storage::Weighted {
            values: vec![2.5],
            variances: vec![6.25],
        },
        Storage::Empty(StorageType::Double),
    ] {
        let h_scalar = Histogram::new(vec![], s).unwrap();
        for sparse in [false, true] {
            let back = rntuple_roundtrip(&h_scalar, &RntupleOptions::new().with_sparse(sparse));
            assert!(same_hist_bits(&back, &h_scalar));
        }
    }

    // 6. Zero-extent dense histogram (0-length vector)
    let h_zero_ext = Histogram::new(
        vec![
            Axis::new(AxisKind::CategoryStr {
                categories: vec![],
                flow: false,
            }),
            Axis::regular(2, 0.0, 2.0),
        ],
        Storage::Double { values: vec![] },
    )
    .unwrap();
    assert!(same_hist_bits(
        &rntuple_roundtrip(&h_zero_ext, &RntupleOptions::new()),
        &h_zero_ext
    ));
}

#[test]
fn uhi_rntuples_multi_histogram_subdirectories_and_files() {
    let h1 = Histogram::new(
        vec![Axis::regular(3, 0.0, 3.0)],
        Storage::Int {
            values: vec![1, 2, 3, 4, 5],
        },
    )
    .unwrap();
    let h2 = Histogram::new(
        vec![Axis::variable([0.0, 1.0, 4.0]), Axis::boolean()],
        Storage::Weighted {
            values: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            variances: vec![0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0],
        },
    )
    .unwrap();
    let h3 = Histogram::new(vec![], Storage::Double { values: vec![42.5] }).unwrap();

    let opts = RntupleOptions::new().with_write_options(
        RNTupleWriteOptions::default()
            .with_time(1_767_225_600)
            .with_uuid([9; 16])
            .with_compression(Compression::Zlib(3)),
    );
    let bytes = write_rntuples(
        Cursor::new(Vec::new()),
        "multi.root",
        [("top", &h1), ("run1/h2", &h2), ("run1/deep/scalar", &h3)],
        &opts,
    )
    .unwrap()
    .into_inner();
    let rf = RootFile::open(MemorySource(bytes)).unwrap();
    let read = read_rntuples(&rf).unwrap();
    assert_eq!(
        read.keys().cloned().collect::<Vec<_>>(),
        ["run1/deep/scalar", "run1/h2", "top"]
    );
    assert!(same_hist_bits(&read["top"], &h1));
    assert!(same_hist_bits(&read["run1/h2"], &h2));
    assert!(same_hist_bits(&read["run1/deep/scalar"], &h3));
    assert!(same_hist_bits(&read_rntuple(&rf, "run1/h2").unwrap(), &h2));

    // File convenience APIs
    let tmp = std::env::temp_dir();
    let single_path = tmp.join(format!("hep_hist_rnt_single_{}.root", std::process::id()));
    let multi_path = tmp.join(format!("hep_hist_rnt_multi_{}.root", std::process::id()));
    write_rntuple_file(
        &single_path,
        "only",
        &h2,
        &RntupleOptions::new().with_sparse(true),
    )
    .unwrap();
    let got_single = read_rntuple_file(&single_path).unwrap();
    assert_eq!(got_single.len(), 1);
    assert!(same_hist_bits(&got_single["only"], &h2));
    write_rntuples_file(&multi_path, [("a", &h1), ("dir/b", &h2)], &opts).unwrap();
    let got_multi = read_rntuple_file(&multi_path).unwrap();
    assert_eq!(got_multi.len(), 2);
    assert!(same_hist_bits(&got_multi["a"], &h1));
    assert!(same_hist_bits(&got_multi["dir/b"], &h2));
    let _ = std::fs::remove_file(&single_path);
    let _ = std::fs::remove_file(&multi_path);

    // Invalid paths and duplicate names in write_rntuples are refused
    for bad in [
        vec![("", &h1)],
        vec![("/a", &h1)],
        vec![("a/", &h1)],
        vec![("a//b", &h1)],
        vec![("x/y", &h1), ("x/y", &h2)],
    ] {
        assert!(matches!(
            write_rntuples(
                Cursor::new(Vec::new()),
                "bad.root",
                bad,
                &RntupleOptions::new()
            ),
            Err(Error::Invalid { .. })
        ));
    }
}

#[test]
fn uhi_rntuple_reads_external_rvec_and_various_numeric_types() {
    // Simulate uproot / ROOT writing RVec<float>, vector<int32>, vector<uint32>, vector<uint64>
    let uhi = r#"{"uhi_schema":1,"axes":[{"type":"variable","edges":"axis_0_edges","underflow":true,"overflow":true,"circular":false}],"storage":{"type":"weighted","values":"values","variances":"variances"}}"#;
    let schema = RNTupleSchema::new()
        .field("uhi", FieldSpec::String)
        .field("axis_0_edges", FieldSpec::rvec(FieldSpec::F32))
        .field("values", FieldSpec::rvec(FieldSpec::U32))
        .field("variances", FieldSpec::vector(FieldSpec::U64));
    let mut w = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "ext.root",
        "h",
        schema,
        RNTupleWriteOptions::default(),
    )
    .unwrap();
    w.fill(&[
        EntryValue::from(uhi),
        EntryValue::from(vec![0.0f32, 1.5f32, 4.0f32]),
        EntryValue::from(vec![0u32, 5u32, 7u32, 1u32]),
        EntryValue::from(vec![0u64, 25u64, 49u64, 1u64]),
    ])
    .unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let rf = RootFile::open(MemorySource(bytes)).unwrap();
    let h = read_rntuple(&rf, "h").unwrap();
    assert_eq!(h.axes[0].edges().unwrap(), [0.0, 1.5, 4.0]);
    assert_eq!(
        h.storage,
        Storage::Weighted {
            values: vec![0.0, 5.0, 7.0, 1.0],
            variances: vec![0.0, 25.0, 49.0, 1.0]
        }
    );
}

#[test]
fn uhi_rntuple_skips_non_uhi_and_rejects_malformed() {
    let valid_h = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0)],
        Storage::Double {
            values: vec![0.0, 1.0, 2.0, 0.0],
        },
    )
    .unwrap();
    let valid_uhi = r#"{"uhi_schema":1,"axes":[{"type":"regular","lower":0.0,"upper":2.0,"bins":2,"underflow":true,"overflow":true,"circular":false}],"storage":{"type":"double","values":"values"}}"#;

    // Build a mixed ROOT file: TH1D + physics RNTuple (3 entries) + 0-entry uhi + 2-entry uhi + non-string uhi + 2 valid UHI RNTuples
    let mut fw =
        FileWriter::new(Cursor::new(Vec::new()), "mixed.root", &Options::default()).unwrap();
    let RootObject::Histogram(th1) = to_root(&valid_h, "plain_th1").unwrap() else {
        panic!()
    };
    fw.add_histogram("", &th1).unwrap();

    // Non-UHI physics RNTuple (3 entries, no "uhi")
    let mut phys = fw
        .create_rntuple(
            "",
            "events",
            RNTupleSchema::new().field("pt", FieldSpec::F64),
            RNTupleWriteOptions::default(),
        )
        .unwrap();
    for pt in [10.0, 20.0, 30.0] {
        phys.fill(&[EntryValue::F64(pt)]).unwrap();
    }
    phys.finish().unwrap();

    // 0-entry RNTuple with "uhi"
    let zero_ent = fw
        .create_rntuple(
            "",
            "zero_entries",
            RNTupleSchema::new().field("uhi", FieldSpec::String),
            RNTupleWriteOptions::default(),
        )
        .unwrap();
    zero_ent.finish().unwrap();

    // 2-entry RNTuple with "uhi"
    let mut two_ent = fw
        .create_rntuple(
            "",
            "two_entries",
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("values", FieldSpec::vector(FieldSpec::F64)),
            RNTupleWriteOptions::default(),
        )
        .unwrap();
    for _ in 0..2 {
        two_ent
            .fill(&[
                EntryValue::from(valid_uhi),
                EntryValue::from(vec![0.0f64, 1.0, 2.0, 0.0]),
            ])
            .unwrap();
    }
    two_ent.finish().unwrap();

    // 1-entry RNTuple where "uhi" is a double, not a string
    let mut wrong_uhi_type = fw
        .create_rntuple(
            "",
            "uhi_double",
            RNTupleSchema::new().field("uhi", FieldSpec::F64),
            RNTupleWriteOptions::default(),
        )
        .unwrap();
    wrong_uhi_type.fill(&[EntryValue::F64(1.0)]).unwrap();
    wrong_uhi_type.finish().unwrap();

    // Valid top-level and subdirectory UHI RNTuples
    for (dir, name) in [("", "good_top"), ("sub", "good_sub")] {
        let mut s = fw
            .create_rntuple(
                dir,
                name,
                RNTupleSchema::new()
                    .field("uhi", FieldSpec::String)
                    .field("values", FieldSpec::vector(FieldSpec::F64)),
                RNTupleWriteOptions::default(),
            )
            .unwrap();
        s.fill(&[
            EntryValue::from(valid_uhi),
            EntryValue::from(vec![0.0f64, 1.0, 2.0, 0.0]),
        ])
        .unwrap();
        s.finish().unwrap();
    }

    let bytes = fw.finish().unwrap().into_inner();
    let rf = RootFile::open(MemorySource(bytes)).unwrap();

    // read_rntuples discovers ONLY the two valid UHI RNTuples and skips all non-UHI objects cleanly!
    let found: BTreeMap<String, Histogram> = read_rntuples(&rf).unwrap();
    assert_eq!(
        found.keys().cloned().collect::<Vec<_>>(),
        ["good_top", "sub/good_sub"]
    );
    assert_eq!(found["good_top"].storage, valid_h.storage);
    assert_eq!(found["sub/good_sub"].storage, valid_h.storage);

    // Explicit read_rntuple on each malformed RNTuple returns Err (never panics!)
    assert!(matches!(
        read_rntuple(&rf, "events"),
        Err(Error::Invalid { .. })
    ));
    assert!(matches!(
        read_rntuple(&rf, "zero_entries"),
        Err(Error::Invalid { .. })
    ));
    assert!(matches!(
        read_rntuple(&rf, "two_entries"),
        Err(Error::Invalid { .. })
    ));
    assert!(matches!(
        read_rntuple(&rf, "uhi_double"),
        Err(Error::Invalid { .. })
    ));

    // Helper to build a single malformed 1-entry RNTuple and assert read_rntuple fails
    let check_bad = |schema: RNTupleSchema, row: Vec<EntryValue>| -> Error {
        let mut w = RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "bad.root",
            "h",
            schema,
            RNTupleWriteOptions::default(),
        )
        .unwrap();
        w.fill(&row).unwrap();
        let bytes = w.finish().unwrap().into_inner();
        let rf = RootFile::open(MemorySource(bytes)).unwrap();
        read_rntuple(&rf, "h").unwrap_err()
    };

    // Invalid JSON syntax
    assert!(matches!(
        check_bad(
            RNTupleSchema::new().field("uhi", FieldSpec::String),
            vec![EntryValue::from("{not json")]
        ),
        Error::Invalid { .. }
    ));

    // Missing array field
    assert!(matches!(
        check_bad(
            RNTupleSchema::new().field("uhi", FieldSpec::String),
            vec![EntryValue::from(valid_uhi)]
        ),
        Error::Invalid { .. }
    ));

    // Duplicate field reference
    let dup_uhi = r#"{"uhi_schema":1,"axes":[{"type":"regular","lower":0.0,"upper":2.0,"bins":2,"underflow":true,"overflow":true,"circular":false}],"storage":{"type":"weighted","values":"values","variances":"values"}}"#;
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("values", FieldSpec::vector(FieldSpec::F64)),
            vec![EntryValue::from(dup_uhi), EntryValue::from(vec![0.0f64; 4])]
        ),
        Error::Invalid { .. }
    ));

    // Scalar field instead of collection
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("values", FieldSpec::F64),
            vec![EntryValue::from(valid_uhi), EntryValue::F64(1.0)]
        ),
        Error::Invalid { .. }
    ));

    // Collection of strings instead of numbers
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("values", FieldSpec::vector(FieldSpec::String)),
            vec![
                EntryValue::from(valid_uhi),
                EntryValue::from(vec!["a", "b", "c", "d"])
            ]
        ),
        Error::Invalid { .. }
    ));

    // Collection of booleans -> Unsupported
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("values", FieldSpec::vector(FieldSpec::Bool)),
            vec![
                EntryValue::from(valid_uhi),
                EntryValue::from(vec![true, false, true, false])
            ]
        ),
        Error::Unsupported(_)
    ));

    // Wrong dense length (3 instead of 4)
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("values", FieldSpec::vector(FieldSpec::F64)),
            vec![
                EntryValue::from(valid_uhi),
                EntryValue::from(vec![1.0f64, 2.0, 3.0])
            ]
        ),
        Error::Invalid { .. }
    ));

    // Sparse index length not divisible by ndim (2 axes, 3 index ints)
    let sparse_uhi = r#"{"uhi_schema":1,"axes":[{"type":"boolean"},{"type":"boolean"}],"storage":{"type":"double","index":"index","values":"values"}}"#;
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("index", FieldSpec::vector(FieldSpec::I64))
                .field("values", FieldSpec::vector(FieldSpec::F64)),
            vec![
                EntryValue::from(sparse_uhi),
                EntryValue::from(vec![0i64, 1, 0]),
                EntryValue::from(vec![1.0f64])
            ]
        ),
        Error::Invalid { .. }
    ));

    // Sparse values length mismatch with index
    assert!(matches!(
        check_bad(
            RNTupleSchema::new()
                .field("uhi", FieldSpec::String)
                .field("index", FieldSpec::vector(FieldSpec::I64))
                .field("values", FieldSpec::vector(FieldSpec::F64)),
            vec![
                EntryValue::from(sparse_uhi),
                EntryValue::from(vec![0i64, 1]),
                EntryValue::from(vec![1.0f64, 2.0])
            ]
        ),
        Error::Invalid { .. }
    ));
}

// ---------------------------------------------------------------------------------------------------------------
// 5. Hostile input

fn sparse(class_name: &str, axes: Vec<RootAxis>, bins: &[(&[i32], f64)]) -> SparseHistogram {
    SparseHistogram {
        class_name: class_name.into(),
        name: "s".into(),
        title: "".into(),
        axes,
        entries: 0.0,
        tsumw: 0.0,
        tsumw2: 0.0,
        tsumwx: vec![],
        tsumwx2: vec![],
        bins: bins
            .iter()
            .map(|(coords, content)| SparseBin {
                coords: coords.to_vec(),
                content: *content,
                sumw2: None,
            })
            .collect(),
    }
}

/// Verifies immediate, overflow-safe rejection of ROOT histograms with excessive or overflowing bin counts.
#[test]
fn overflowing_products_of_bin_counts_are_refused() {
    let started = std::time::Instant::now();
    for bins in [
        MAX_CELLS - 1,
        MAX_CELLS,
        usize::MAX / 2,
        usize::MAX - 2,
        usize::MAX - 1,
        usize::MAX,
    ] {
        for axes in 1..=4 {
            let axes = vec![root_axis("a", "", bins, 0.0, 1.0); axes];
            let coords = vec![1; axes.len()];
            let e = Histogram::try_from(&sparse("THnSparseD", axes, &[(&coords, 1.0)]));
            assert!(matches!(e, Err(Error::Invalid { .. })), "{bins}: {e:?}");
        }
    }
    // Wrapping product equals 0 modulo 2^64 (`(2^16)^4 = 2^64`), so unchecked multiplication would falsely succeed.
    let axes = vec![root_axis("a", "", (1 << 16) - 2, 0.0, 1.0); 4];
    let e = Histogram::try_from(&sparse("THnSparseD", axes, &[(&[1; 4], 1.0)])).unwrap_err();
    assert!(
        e.to_string().contains("make more than 268435456 cells"),
        "{e}"
    );
    // Axis count limit is enforced before inspecting individual axes.
    let axes = vec![root_axis("a", "", usize::MAX, 0.0, 1.0); MAX_AXES + 1];
    let e = Histogram::try_from(&sparse("THnSparseD", axes, &[])).unwrap_err();
    assert_eq!(e.to_string(), "s: 65 axes (at most 64)");
    assert!(started.elapsed().as_secs_f64() < 1.0);
}

/// Verifies boundary, duplicate, and rank-mismatch checks on `THnSparse` bin coordinates, plus non-integral values.
#[test]
fn coordinates_of_sparse_bins() {
    let axes = || {
        vec![
            root_axis("x", "", 2, 0.0, 2.0),
            root_labelled_axis("c", "", vec![(2, "b"), (1, "a")]),
        ]
    };
    for (bins, expected) in [
        (
            vec![(&[4, 1][..], 1.0)],
            "sparse bin 0 has coordinate 4 on axis 0, outside 0..=3",
        ),
        (
            vec![(&[1, 1], 1.0), (&[1, 4], 1.0)],
            "sparse bin 1 has coordinate 4 on axis 1, outside 0..=3",
        ),
        (
            vec![(&[-1, 1], 1.0)],
            "sparse bin 0 has coordinate -1 on axis 0, outside 0..=3",
        ),
        (
            vec![(&[1, i32::MIN], 1.0)],
            "sparse bin 0 has coordinate -2147483648 on axis 1, outside 0..=3",
        ),
        (
            vec![(&[i32::MAX, 0], 1.0)],
            "sparse bin 0 has coordinate 2147483647 on axis 0, outside 0..=3",
        ),
        (
            vec![(&[], 1.0)],
            "sparse bin 0 has 0 coordinates for 2 axes",
        ),
        (
            vec![(&[1, 1, 1], 1.0)],
            "sparse bin 0 has 3 coordinates for 2 axes",
        ),
        (
            vec![(&[1, 1], 1.0), (&[1, 2], 1.0), (&[1, 1], 0.0)],
            "sparse bin 2 repeats coordinates of an earlier bin",
        ),
    ] {
        let e = Histogram::try_from(&sparse("THnSparseD", axes(), &bins)).unwrap_err();
        assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
        assert_eq!(e.to_string(), format!("s: {expected}"));
    }
    // Valid corners in arbitrary order; bins in a labelled axis's underflow are dropped (even if repeated).
    let corners: [(&[i32], f64); 6] = [
        (&[3, 3], 4.0),
        (&[1, 0], 9.0),
        (&[0, 3], 2.0),
        (&[3, 1], 3.0),
        (&[1, 0], 9.0),
        (&[0, 1], 1.0),
    ];
    let h = Histogram::try_from(&sparse("THnSparseI", axes(), &corners)).unwrap();
    let mut expected = vec![0; 12];
    (expected[0], expected[2], expected[9], expected[11]) = (1, 2, 3, 4);
    assert_eq!(h.storage, Storage::Int { values: expected });
    // Non-integral or out-of-range contents are rejected for integer histogram classes.
    for x in [0.5, f64::NAN, f64::INFINITY, 9.3e18, -9.3e18] {
        let bins: [(&[i32], f64); 2] = [(&[1, 1], 1.0), (&[2, 2], x)];
        let e = Histogram::try_from(&sparse("THnSparseL", axes(), &bins)).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("s: the THnSparseL content {x} is not a 64-bit integer")
        );
        let h = Histogram::try_from(&sparse("THnSparseD", axes(), &bins)).unwrap();
        assert!(same(&h.values(true)[3..8], &[1.0, 0.0, 0.0, 0.0, x]));
    }
}

/// Verifies rejection of invalid ROOT axis edges (unsorted, non-finite, wrong count) and malformed bin labels.
#[test]
fn faults_of_root_axes() {
    let nan = f64::NAN;
    let error = |axis: RootAxis| {
        let cells = axis.bins + 2;
        let h = make_h1d("TH1D", "h", "", axis, vec![0.0; cells], vec![]);
        Histogram::try_from(&h).unwrap_err().to_string()
    };
    for (edges, expected) in [
        (
            vec![0.0, 2.0, 1.0],
            "the edges must increase, but edge 1 is 2 and edge 2 is 1",
        ),
        (
            vec![0.0, 1.0, 1.0],
            "the edges must increase, but edge 1 is 1 and edge 2 is 1",
        ),
        (vec![0.0, nan, 1.0], "edge 1 is NaN, not finite"),
        (vec![0.0, f64::INFINITY], "edge 1 is inf, not finite"),
        (vec![0.0], "a variable axis needs at least two edges, not 1"),
    ] {
        assert_eq!(
            error(root_var_axis("x", "", edges)),
            format!("axes[0].edges: {expected}")
        );
    }
    for (edges, bins) in [(3, 1), (3, 3), (2, 0), (1, 2)] {
        let mut axis = root_var_axis("x", "", (0..edges).map(f64::from).collect());
        axis.bins = bins;
        assert_eq!(
            error(axis),
            format!("h: axis x has {edges} edges for {bins} bins")
        );
    }
    let one_each = "a category axis needs one label per bin";
    for (bins, labels, expected) in [
        (
            3,
            vec![(1, "a"), (2, "b")],
            format!("has 2 labels for 3 bins; {one_each}"),
        ),
        (
            2,
            vec![(0, "a"), (1, "b")],
            format!("labels bin 0, outside 1..=2; {one_each}"),
        ),
        (
            2,
            vec![(1, "a"), (usize::MAX, "b")],
            format!("labels bin {}, outside 1..=2; {one_each}", usize::MAX),
        ),
        (
            2,
            vec![(1, "a"), (1, "b")],
            format!("gives more than one label to bin 1; {one_each}"),
        ),
        (
            2,
            vec![(1, "a"), (2, "a")],
            "gives the label \"a\" to two bins".to_string(),
        ),
    ] {
        let mut axis = root_labelled_axis("x", "", labels);
        axis.bins = bins;
        assert_eq!(error(axis), format!("unsupported: h: axis x {expected}"));
    }
    for (min, max) in [(0.0, nan), (f64::NEG_INFINITY, 0.0), (1.0, 1.0)] {
        let e = error(root_axis("x", "", 2, min, max));
        assert!(e.starts_with("axes[0]"), "{e}");
    }
}

/// Verifies that mismatched array lengths in ROOT histograms and profiles report the offending array by name.
#[test]
fn root_arrays_of_other_lengths() {
    let h = |contents: usize, sumw2: usize| {
        make_h1d(
            "TProfile",
            "p",
            "",
            root_axis("x", "", 2, 0.0, 2.0),
            vec![1.0; contents],
            vec![1.0; sumw2],
        )
    };
    let of = |found: usize, what: &str| {
        format!("p: {found} {what} for axes of [2] bins (with underflow and overflow)")
    };
    for bad in [1, 2, 3, 5, 8] {
        let e = Histogram::try_from(&h(bad, 0)).unwrap_err();
        assert_eq!(e.to_string(), of(bad, "contents"));
        let e = Histogram::try_from(&h(4, bad)).unwrap_err();
        assert_eq!(e.to_string(), of(bad, "fSumw2 values"));
        for (k, what) in [
            "bin entries",
            "bin contents",
            "fSumw2 values",
            "fBinSumw2 values",
        ]
        .into_iter()
        .enumerate()
        {
            let array = |j: usize| vec![1.0; if j == k { bad } else { 4 }];
            let profile = Profile {
                histogram: h(4, 4),
                bins: ProfileBins {
                    bin_entries: array(0),
                    sum_wy: array(1),
                    sum_wy2: array(2),
                    bin_sumw2: array(3),
                    error_mode: ProfileErrorMode::Mean,
                },
                y_min: 0.0,
                y_max: 0.0,
                tsumwy: 0.0,
                tsumwy2: 0.0,
            };
            let e = Histogram::try_from(&profile).unwrap_err();
            assert_eq!(e.to_string(), of(bad, what));
        }
    }
}

/// Verifies hostile-input validation on UHI-in-RNTuple payloads (deep nesting, bad sparse indices, non-integral int
/// values, invalid edges, and overflowing shape products).
#[test]
fn hostile_rntuples() {
    let error = |uhi: &str, arrays: &[(&str, FieldSpec, EntryValue)]| {
        let mut schema = RNTupleSchema::new().field("uhi", FieldSpec::String);
        let mut row = vec![EntryValue::from(uhi)];
        for (name, spec, value) in arrays {
            schema = schema.field(*name, spec.clone());
            row.push(value.clone());
        }
        let options = RNTupleWriteOptions::default();
        let mut w = RNTupleFileWriter::new(Cursor::new(Vec::new()), "f.root", "h", schema, options)
            .unwrap();
        w.fill(&row).unwrap();
        let bytes = w.finish().unwrap().into_inner();
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let e = read_rntuple(&file, "h").unwrap_err();
        assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
        e.to_string()
    };
    let floats = |v: Vec<f64>| (FieldSpec::vector(FieldSpec::F64), EntryValue::from(v));
    let integers = |v: Vec<i64>| (FieldSpec::vector(FieldSpec::I64), EntryValue::from(v));
    let text = |axes: &str, storage: &str| {
        format!(r#"{{"uhi_schema":1,"axes":[{axes}],"storage":{storage}}}"#)
    };

    for open in ["[", r#"{"a":"#] {
        let e = error(&open.repeat(100_000), &[]);
        assert!(e.contains("recursion limit exceeded"), "{e}");
    }
    let two = r#"{"type":"boolean"},{"type":"boolean"}"#;
    let int = r#"{"type":"int","index":"index","values":"values"}"#;
    for (index, expected) in [
        (
            vec![0, 1, 0, 2],
            "filled cell 1 has index 2 on axis 1, which has 2 cells",
        ),
        (
            vec![0, -1, 0, 1],
            "filled cell 1 has index -1 on axis 0, which has 2 cells",
        ),
        (vec![0, 0, 1, 1], "filled cell 1 repeats an earlier one"),
        (
            vec![0, i64::MAX, 0, i64::MIN],
            "filled cell 1 has index 9223372036854775807 on axis 0",
        ),
    ] {
        let ((i, index), (v, values)) = (integers(index), integers(vec![5, 6]));
        let e = error(
            &text(two, int),
            &[("index", i, index), ("values", v, values)],
        );
        assert!(e.contains(&format!("storage.index: {expected}")), "{e}");
    }
    for x in [0.5, f64::NAN, 9.3e18] {
        let (v, values) = floats(vec![0.0, x]);
        let storage = r#"{"type":"int","values":"values"}"#;
        let e = error(
            &text(r#"{"type":"boolean"}"#, storage),
            &[("values", v, values)],
        );
        assert!(e.contains("storage.values: number 1 is"), "{e}");
    }
    let variable =
        r#"{"type":"variable","edges":"edges","underflow":true,"overflow":true,"circular":false}"#;
    for (edges, expected) in [
        (vec![0.0, 2.0, 1.0], "the edges must increase"),
        (vec![0.0, f64::NAN], "edge 1 is NaN"),
        (vec![], "a variable axis needs at least two edges, not 0"),
    ] {
        let (e, edges) = floats(edges);
        let e = error(&text(variable, r#"{"type":"int"}"#), &[("edges", e, edges)]);
        assert!(e.contains(&format!("axes[0].edges: {expected}")), "{e}");
    }
    let huge = r#"{"type":"regular","lower":0,"upper":1,"bins":268435456,"underflow":false,"overflow":false,"circular":false}"#;
    let e = error(&text(&[huge; 3].join(","), r#"{"type":"int"}"#), &[]);
    assert!(e.contains("make more than 268435456 cells"), "{e}");
    let none = r#"{"type":"category_int","categories":[],"flow":false}"#;
    let (v, values) = floats(vec![1.0]);
    let storage = r#"{"type":"double","values":"values"}"#;
    let e = error(
        &text(&[huge, huge, huge, none].join(","), storage),
        &[("values", v, values)],
    );
    assert!(e.contains("storage.values: an array of shape [1]"), "{e}");
}
