//! The histogram API: shapes with and without flow, positions, views, construction and checks.

use hep_hist::{Axis, AxisKind, Histogram, MetadataValue, Storage, StorageType, MAX_AXES};

/// Regular(2) with underflow only x category ["a", "b"] with flow: shape (3, 3) with flow, (2, 2) without.
fn two_d() -> Histogram {
    let x = Axis::new(AxisKind::Regular { bins: 2, lower: 0.0, upper: 1.0, underflow: true, overflow: false, circular: false });
    let c = Axis::category_str(["a", "b"]);
    let values: Vec<f64> = (0..9).map(f64::from).collect();
    let variances: Vec<f64> = (0..9).map(|k| f64::from(k) * 10.0).collect();
    Histogram::new(vec![x, c], Storage::Weighted { values, variances }).unwrap()
}

#[test]
fn shapes_positions_and_views() {
    let h = two_d();
    assert_eq!((h.shape(true), h.shape(false), h.cells(true), h.cells(false)), (vec![3, 3], vec![2, 2], 9, 4));
    // With flow, (0, 0) is the underflow of x and category a; without, (0, 0) is x bin 0 (cell 1) and a.
    assert_eq!(h.position(&[0, 0], true), Some(0));
    assert_eq!(h.position(&[0, 0], false), Some(3));
    assert_eq!(h.position(&[1, 1], false), Some(7));
    assert_eq!(h.position(&[2, 2], true), Some(8));
    assert_eq!((h.position(&[3, 0], true), h.position(&[0, 2], false), h.position(&[0], true)), (None, None, None));
    // Without flow: rows 1 and 2, columns 0 and 1.
    assert_eq!(h.values(false), [3.0, 4.0, 6.0, 7.0]);
    assert_eq!(h.variances(false).unwrap(), [30.0, 40.0, 60.0, 70.0]);
    assert_eq!(h.values(true).len(), 9);
    assert_eq!(h.select(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9], false), [4, 5, 7, 8]);
}

#[test]
fn axis_lengths_and_edges() {
    let r = Axis::regular(4, -2.0, 2.0);
    assert_eq!((r.bins(), r.extent(), r.underflow(), r.overflow()), (4, 6, true, true));
    assert_eq!(r.edges().unwrap(), [-2.0, -1.0, 0.0, 1.0, 2.0]);
    assert_eq!(Axis::regular(3, 3.0, 0.0).edges().unwrap(), [3.0, 2.0, 1.0, 0.0]);
    let c = Axis::new(AxisKind::CategoryInt { categories: vec![3, 1], flow: false });
    assert_eq!((c.bins(), c.extent(), c.edges()), (2, 2, None));
    assert_eq!((Axis::boolean().extent(), Axis::category_int([7]).extent()), (2, 2));
    assert_eq!(Axis::variable([0.0, 1.0, 5.0]).type_name(), "variable");
}

#[test]
fn int_and_empty_storages_as_values() {
    let h = Histogram::new(vec![Axis::regular(2, 0.0, 1.0)], Storage::Int { values: vec![1, 2, 3, 4] }).unwrap();
    assert_eq!((h.values(false), h.variances(false)), (vec![2.0, 3.0], None));
    let h = Histogram::new(vec![Axis::regular(2, 0.0, 1.0)], Storage::Empty(StorageType::WeightedMean)).unwrap();
    assert_eq!(h.values(true), [0.0; 4]);
    assert!(h.variances(true).unwrap().iter().all(|v| v.is_nan()));
    let z = Histogram::zeros(vec![Axis::boolean()], StorageType::WeightedMean).unwrap();
    let Storage::WeightedMean { sum_of_weights, variances, .. } = &z.storage else { panic!() };
    assert_eq!(sum_of_weights, &[0.0, 0.0]);
    assert!(variances.iter().all(|v| v.is_nan()));
}

#[test]
fn new_names_this_crate_and_metadata_is_set() {
    let h = two_d().with_metadata("label", "p_T").with_metadata("scale", 0.5);
    assert_eq!(h.writer_info["hep-hist"]["version"], MetadataValue::from(env!("CARGO_PKG_VERSION")));
    assert_eq!((&h.metadata["label"], &h.metadata["scale"]), (&"p_T".into(), &MetadataValue::Float(0.5)));
}

#[test]
fn validation_errors() {
    let e = |h: Histogram| h.validate().unwrap_err().to_string();
    let mut h = two_d();
    h.axes.push(Axis::new(AxisKind::CategoryStr { categories: vec!["x".into(), "y".into(), "x".into()], flow: false }));
    assert_eq!(e(h), r#"axes[2].categories: the category "x" is given twice"#);
    let mut h = two_d();
    h.metadata.insert(String::new(), true.into());
    assert_eq!(e(h), "metadata: a metadata key is empty");
    let mut h = two_d();
    h.writer_info.entry("lib".into()).or_default().insert(String::new(), 1i64.into());
    assert_eq!(e(h), "writer_info.lib: a metadata key is empty");
    let axes = vec![Axis::new(AxisKind::CategoryInt { categories: vec![1], flow: false }); MAX_AXES + 1];
    assert_eq!(Histogram::new(axes, Storage::Int { values: vec![0] }).unwrap_err().to_string(), "axes: 65 axes (at most 64)");
    let axes = vec![Axis::regular(1 << 15, 0.0, 1.0), Axis::regular(1 << 15, 0.0, 1.0)];
    assert_eq!(
        Histogram::zeros(axes, StorageType::Int).unwrap_err().to_string(),
        "axes: axes of lengths [32770, 32770] (flow bins included) make more than 268435456 cells"
    );
}
