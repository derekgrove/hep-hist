//! The histogram API: shapes with and without flow, positions, views, construction and checks.

use hep_hist::{
    Axis, AxisKind, Error, Histogram, MetadataValue, Storage, StorageType, MAX_AXES, MAX_CELLS,
};

/// Regular(2) with underflow only x category ["a", "b"] with flow: shape (3, 3) with flow, (2, 2) without.
fn two_d() -> Histogram {
    let x = Axis::new(AxisKind::Regular {
        bins: 2,
        lower: 0.0,
        upper: 1.0,
        underflow: true,
        overflow: false,
        circular: false,
    });
    let c = Axis::category_str(["a", "b"]);
    let values: Vec<f64> = (0..9).map(f64::from).collect();
    let variances: Vec<f64> = (0..9).map(|k| f64::from(k) * 10.0).collect();
    Histogram::new(vec![x, c], Storage::Weighted { values, variances }).unwrap()
}

#[test]
fn shapes_positions_and_views() {
    let h = two_d();
    assert_eq!(
        (h.shape(true), h.shape(false), h.cells(true), h.cells(false)),
        (vec![3, 3], vec![2, 2], 9, 4)
    );
    // With flow, (0, 0) is the underflow of x and category a; without, (0, 0) is x bin 0 (cell 1) and a.
    assert_eq!(h.position(&[0, 0], true), Some(0));
    assert_eq!(h.position(&[0, 0], false), Some(3));
    assert_eq!(h.position(&[1, 1], false), Some(7));
    assert_eq!(h.position(&[2, 2], true), Some(8));
    assert_eq!(
        (
            h.position(&[3, 0], true),
            h.position(&[0, 2], false),
            h.position(&[0], true)
        ),
        (None, None, None)
    );
    // Without flow: rows 1 and 2, columns 0 and 1.
    assert_eq!(h.values(false), [3.0, 4.0, 6.0, 7.0]);
    assert_eq!(h.variances(false).unwrap(), [30.0, 40.0, 60.0, 70.0]);
    assert_eq!(h.values(true).len(), 9);
    assert_eq!(
        h.select(&[1u8, 2, 3, 4, 5, 6, 7, 8, 9], false),
        [4, 5, 7, 8]
    );
}

#[test]
fn axis_lengths_and_edges() {
    let r = Axis::regular(4, -2.0, 2.0);
    assert_eq!(
        (r.bins(), r.extent(), r.underflow(), r.overflow()),
        (4, 6, true, true)
    );
    assert_eq!(r.edges().unwrap(), [-2.0, -1.0, 0.0, 1.0, 2.0]);
    assert_eq!(
        Axis::regular(3, 3.0, 0.0).edges().unwrap(),
        [3.0, 2.0, 1.0, 0.0]
    );
    let c = Axis::new(AxisKind::CategoryInt {
        categories: vec![3, 1],
        flow: false,
    });
    assert_eq!((c.bins(), c.extent(), c.edges()), (2, 2, None));
    assert_eq!(
        (Axis::boolean().extent(), Axis::category_int([7]).extent()),
        (2, 2)
    );
    assert_eq!(Axis::variable([0.0, 1.0, 5.0]).type_name(), "variable");
}

#[test]
fn int_and_empty_storages_as_values() {
    let h = Histogram::new(
        vec![Axis::regular(2, 0.0, 1.0)],
        Storage::Int {
            values: vec![1, 2, 3, 4],
        },
    )
    .unwrap();
    assert_eq!(
        (h.values(false), h.variances(false)),
        (vec![2.0, 3.0], None)
    );
    let h = Histogram::new(
        vec![Axis::regular(2, 0.0, 1.0)],
        Storage::Empty(StorageType::WeightedMean),
    )
    .unwrap();
    assert_eq!(h.values(true), [0.0; 4]);
    assert!(h.variances(true).unwrap().iter().all(|v| v.is_nan()));
    let z = Histogram::zeros(vec![Axis::boolean()], StorageType::WeightedMean).unwrap();
    let Storage::WeightedMean {
        sum_of_weights,
        variances,
        ..
    } = &z.storage
    else {
        panic!()
    };
    assert_eq!(sum_of_weights, &[0.0, 0.0]);
    assert!(variances.iter().all(|v| v.is_nan()));
}

#[test]
fn new_names_this_crate_and_metadata_is_set() {
    let h = two_d()
        .with_metadata("label", "p_T")
        .with_metadata("scale", 0.5);
    assert_eq!(
        h.writer_info["hep-hist"]["version"],
        MetadataValue::from(env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(
        (&h.metadata["label"], &h.metadata["scale"]),
        (&"p_T".into(), &MetadataValue::Float(0.5))
    );
}

#[test]
fn validation_errors() {
    let e = |h: Histogram| h.validate().unwrap_err().to_string();
    let mut h = two_d();
    h.axes.push(Axis::new(AxisKind::CategoryStr {
        categories: vec!["x".into(), "y".into(), "x".into()],
        flow: false,
    }));
    assert_eq!(
        e(h),
        r#"axes[2].categories: the category "x" is given twice"#
    );
    let mut h = two_d();
    h.metadata.insert(String::new(), true.into());
    assert_eq!(e(h), "metadata: a metadata key is empty");
    let mut h = two_d();
    h.writer_info
        .entry("lib".into())
        .or_default()
        .insert(String::new(), 1i64.into());
    assert_eq!(e(h), "writer_info.lib: a metadata key is empty");
    let axes = vec![
        Axis::new(AxisKind::CategoryInt {
            categories: vec![1],
            flow: false
        });
        MAX_AXES + 1
    ];
    assert_eq!(
        Histogram::new(axes, Storage::Int { values: vec![0] })
            .unwrap_err()
            .to_string(),
        "axes: 65 axes (at most 64)"
    );
    let axes = vec![
        Axis::regular(1 << 15, 0.0, 1.0),
        Axis::regular(1 << 15, 0.0, 1.0),
    ];
    assert_eq!(
        Histogram::zeros(axes, StorageType::Int)
            .unwrap_err()
            .to_string(),
        "axes: axes of lengths [32770, 32770] (flow bins included) make more than 268435456 cells"
    );
}

#[test]
fn position_overflow_and_edge_cases() {
    let h = two_d();
    // Previously `i + underflow as usize` overflowed before the bounds check on `usize::MAX`.
    assert_eq!(h.position(&[usize::MAX, 0], false), None);
    assert_eq!(h.position(&[usize::MAX, 0], true), None);
    assert_eq!(h.position(&[0, usize::MAX], false), None);
    assert_eq!(h.position(&[usize::MAX - 1, 0], false), None);

    // 0D histogram: one cell at index [].
    let scalar = Histogram::zeros(vec![], StorageType::Double).unwrap();
    assert_eq!(scalar.position(&[], true), Some(0));
    assert_eq!(scalar.position(&[], false), Some(0));
    assert_eq!(scalar.position(&[0], true), None);

    // Zero-extent axis: no valid position.
    let empty_cat = Axis::category_str::<&str>([]).without_flow();
    let h0 = Histogram::zeros(vec![empty_cat], StorageType::Int).unwrap();
    assert_eq!(h0.position(&[0], true), None);
    assert_eq!(h0.position(&[0], false), None);
}

#[test]
fn integer_and_zero_bin_regular_validation() {
    // Valid zero-bin Integer axis (lower == upper, marked Integer).
    let i33 = Axis::integer(3, 3);
    assert_eq!(i33.bins(), 0);
    assert_eq!(i33.extent(), 2);
    assert_eq!(i33.integer_bounds(), Some((3, 3)));
    assert_eq!(i33.edges().unwrap(), [3.0]);
    assert_eq!(i33.centers().unwrap(), Vec::<f64>::new());
    assert_eq!(i33.widths().unwrap(), Vec::<f64>::new());
    i33.validate("axes[0]").unwrap();

    let h = Histogram::zeros(vec![i33.clone()], StorageType::Int).unwrap();
    assert_eq!((h.cells(true), h.cells(false)), (2, 0));
    assert_eq!(h.values(true), [0.0, 0.0]);
    assert_eq!(h.values(false), Vec::<f64>::new());

    // Growing zero-bin Integer(0, 0).
    let growing = Axis::integer(0, 0).with_writer_info("boost-histogram", "growth", true);
    growing.validate("axes[0]").unwrap();

    // Invalid Integer(5, 3): upper < lower -> bins == 0 with lower != upper.
    let bad_int = Axis::integer(5, 3);
    assert_eq!(bad_int.integer_bounds(), None);
    assert!(bad_int.validate("axes[0]").is_err());
    assert!(Histogram::zeros(vec![bad_int], StorageType::Int).is_err());

    // Invalid plain Regular with bins == 0, even when lower == upper.
    assert!(Axis::regular(0, 0.0, 1.0).validate("axes[0]").is_err());
    assert!(Axis::regular(0, 1.0, 1.0).validate("axes[0]").is_err());

    // Marked Integer with bins == 0 but non-whole or out-of-2^53 bounds is invalid.
    let bad_frac =
        Axis::regular(0, 1.5, 1.5).with_writer_info("boost-histogram", "orig_type", "Integer");
    assert_eq!(bad_frac.integer_bounds(), None);
    assert!(bad_frac.validate("axes[0]").is_err());

    let bad_big =
        Axis::regular(0, 1e20, 1e20).with_writer_info("boost-histogram", "orig_type", "Integer");
    assert_eq!(bad_big.integer_bounds(), None);
    assert!(bad_big.validate("axes[0]").is_err());

    // Regular with bins > 0 and lower == upper is invalid; reversed lower > upper is valid.
    assert!(Axis::regular(2, 1.0, 1.0).validate("axes[0]").is_err());
    Axis::regular(3, 3.0, 0.0).validate("axes[0]").unwrap();

    // Marked Integer with usize::MAX bins must not wrap negative and match upper < lower.
    let wrap = Axis::regular(usize::MAX, 5.0, 4.0).with_writer_info(
        "boost-histogram",
        "orig_type",
        "Integer",
    );
    assert_eq!(wrap.integer_bounds(), None);
    assert!(wrap.validate("axes[0]").is_err());

    // Mutating Integer(0, 2) to float bounds with bins > 0 still validates as a regular axis.
    let mut mutated = Axis::integer(0, 2);
    mutated.kind = AxisKind::Regular {
        bins: 2,
        lower: 0.5,
        upper: 2.5,
        underflow: true,
        overflow: true,
        circular: false,
    };
    assert_eq!(mutated.integer_bounds(), None);
    mutated.validate("axes[0]").unwrap();
}

#[test]
fn axis_bounds_and_zero_extent_commutativity() {
    // Single axis extent limit at MAX_CELLS.
    Axis::regular(MAX_CELLS - 2, 0.0, 1.0)
        .validate("axes[0]")
        .unwrap();
    Axis::regular(MAX_CELLS, 0.0, 1.0)
        .without_flow()
        .validate("axes[0]")
        .unwrap();
    assert!(Axis::regular(MAX_CELLS - 1, 0.0, 1.0)
        .validate("axes[0]")
        .is_err());
    assert!(Axis::regular(usize::MAX, 0.0, 1.0)
        .validate("axes[0]")
        .is_err());
    assert!(Histogram::zeros(vec![Axis::regular(usize::MAX, 0.0, 1.0)], StorageType::Int).is_err());

    // [10^12, 10^12, 0] and [0, 10^12, 10^12] must BOTH be rejected identically.
    let huge = Axis::regular(1_000_000_000_000, 0.0, 1.0).without_flow();
    let zero = Axis::category_str::<&str>([]).without_flow();
    let order_a = vec![huge.clone(), huge.clone(), zero.clone()];
    let order_b = vec![zero.clone(), huge.clone(), huge.clone()];
    assert!(Histogram::zeros(order_a.clone(), StorageType::Int).is_err());
    assert!(Histogram::zeros(order_b.clone(), StorageType::Int).is_err());
    assert!(Histogram::new(order_a.clone(), Storage::Empty(StorageType::Int)).is_err());
    assert!(Histogram::new(order_b.clone(), Storage::Empty(StorageType::Int)).is_err());

    // Unvalidated Histogram::cells(flow) is also commutative with 0.
    let unval_a = Histogram {
        axes: order_a,
        storage: Storage::Empty(StorageType::Int),
        metadata: Default::default(),
        writer_info: Default::default(),
    };
    let unval_b = Histogram {
        axes: order_b,
        storage: Storage::Empty(StorageType::Int),
        metadata: Default::default(),
        writer_info: Default::default(),
    };
    assert_eq!((unval_a.cells(true), unval_a.cells(false)), (0, 0));
    assert_eq!((unval_b.cells(true), unval_b.cells(false)), (0, 0));

    // Overflowing single axis alongside a 0-extent axis in either order is rejected.
    let over = Axis::regular(usize::MAX, 0.0, 1.0);
    assert!(Histogram::zeros(vec![over.clone(), zero.clone()], StorageType::Int).is_err());
    assert!(Histogram::zeros(vec![zero.clone(), over], StorageType::Int).is_err());

    // Valid zero-extent combinations [5, 0] and [0, 5] both have 0 cells.
    let five = Axis::regular(5, 0.0, 1.0).without_flow();
    for axes in [vec![five.clone(), zero.clone()], vec![zero.clone(), five]] {
        let h = Histogram::zeros(axes, StorageType::Double).unwrap();
        assert_eq!((h.cells(true), h.cells(false)), (0, 0));
        assert_eq!(h.values(true), Vec::<f64>::new());
        assert_eq!(h.values(false), Vec::<f64>::new());
    }

    // Valid axes each <= MAX_CELLS whose non-zero product exceeds MAX_CELLS alongside a 0-extent axis: both orders ok with 0 cells.
    let med = Axis::regular(100_000, 0.0, 1.0).without_flow();
    for axes in [
        vec![med.clone(), med.clone(), zero.clone()],
        vec![zero, med.clone(), med],
    ] {
        let h = Histogram::zeros(axes, StorageType::Int).unwrap();
        assert_eq!((h.cells(true), h.cells(false)), (0, 0));
    }
}

/// Brute-force reference for `select(array, false)` using `position`.
fn reference_select_no_flow(h: &Histogram, array: &[usize]) -> Vec<usize> {
    let shape = h.shape(false);
    if shape.contains(&0) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut idx = vec![0usize; shape.len()];
    fn rec(
        h: &Histogram,
        array: &[usize],
        shape: &[usize],
        d: usize,
        idx: &mut [usize],
        out: &mut Vec<usize>,
    ) {
        if d == shape.len() {
            out.push(array[h.position(idx, false).unwrap()]);
            return;
        }
        for i in 0..shape[d] {
            idx[d] = i;
            rec(h, array, shape, d + 1, idx, out);
        }
    }
    rec(h, array, &shape, 0, &mut idx, &mut out);
    out
}

#[test]
fn select_across_dimensions_and_flow_patterns() {
    let uo = || Axis::regular(2, 0.0, 2.0);
    let u_only = || Axis::regular(3, 0.0, 3.0).with_overflow(false);
    let o_only = || Axis::regular(2, 0.0, 2.0).with_underflow(false);
    let noflow = || Axis::regular(3, 0.0, 3.0).without_flow();
    let cat_flow = || Axis::category_str(["a", "b"]);
    let cat_noflow = || Axis::category_str(["a", "b"]).without_flow();
    let cat_empty = || Axis::category_str::<&str>([]).without_flow();
    let int_zero = || Axis::integer(3, 3);
    let boolean = Axis::boolean;

    let configs: Vec<Vec<Axis>> = vec![
        // 0D
        vec![],
        // 1D
        vec![uo()],
        vec![u_only()],
        vec![o_only()],
        vec![noflow()],
        vec![int_zero()],
        vec![cat_empty()],
        // 2D: every trailing flowless / flow combination
        vec![uo(), uo()],
        vec![uo(), noflow()],
        vec![noflow(), uo()],
        vec![noflow(), boolean()],
        vec![u_only(), cat_flow()],
        vec![cat_flow(), cat_noflow()],
        vec![uo(), int_zero()],
        vec![int_zero(), uo()],
        vec![uo(), cat_empty()],
        // 3D: trailing 0, 1, 2, 3 flowless axes
        vec![uo(), u_only(), o_only()],
        vec![uo(), u_only(), boolean()],
        vec![uo(), boolean(), cat_noflow()],
        vec![noflow(), boolean(), cat_noflow()],
        // 4D: mixed
        vec![uo(), boolean(), u_only(), cat_noflow()],
        vec![o_only(), cat_flow(), u_only(), uo()],
        vec![cat_flow(), noflow(), boolean(), noflow()],
    ];

    for axes in configs {
        let h = Histogram::zeros(axes, StorageType::Int).unwrap();
        let data: Vec<usize> = (0..h.cells(true)).collect();
        assert_eq!(h.select(&data, true), data);
        assert_eq!(h.select(&data, false), reference_select_no_flow(&h, &data));
    }
}

#[test]
#[should_panic(expected = "one number per cell")]
fn select_panics_on_wrong_length_even_when_zero_bins() {
    let h = Histogram::zeros(vec![Axis::integer(3, 3)], StorageType::Int).unwrap();
    let _ = h.select(&[1i64], false);
}

#[test]
fn merge_and_add_int_double_weighted_and_empty() {
    let ax = || Axis::regular(2, 0.0, 2.0).without_flow();

    // Empty iterator -> Err.
    let err = Histogram::merge(std::iter::empty()).unwrap_err();
    assert!(matches!(err, Error::Invalid { .. }));

    // Single histogram.
    let h1 = Histogram::new(
        vec![ax().with_metadata("label", "first_x")],
        Storage::Int {
            values: vec![10, -3],
        },
    )
    .unwrap()
    .with_metadata("name", "h1")
    .with_writer_info("custom", "tag", "a");
    assert!(Histogram::merge([&h1]).unwrap().eq_bits(&h1));

    // Int addition; axis metadata/writer_info ignored in comparison, first preserved.
    let h2 = Histogram::new(
        vec![ax().with_metadata("label", "second_x")],
        Storage::Int { values: vec![5, 7] },
    )
    .unwrap()
    .with_metadata("name", "h2");
    let sum = h1.add(&h2).unwrap();
    assert_eq!(sum.int_values(true).unwrap(), [15, 4]);
    assert_eq!(sum.name(), Some("h1"));
    assert_eq!(sum.axes[0].label(), Some("first_x"));
    assert_eq!(sum.writer_info["custom"]["tag"].as_str(), Some("a"));

    // Int overflow -> Error::Invalid.
    let max_h = Histogram::new(
        vec![ax()],
        Storage::Int {
            values: vec![i64::MAX, 0],
        },
    )
    .unwrap();
    let one_h = Histogram::new(vec![ax()], Storage::Int { values: vec![1, 0] }).unwrap();
    assert!(matches!(max_h.add(&one_h), Err(Error::Invalid { .. })));
    let min_h = Histogram::new(
        vec![ax()],
        Storage::Int {
            values: vec![i64::MIN, 0],
        },
    )
    .unwrap();
    let neg_h = Histogram::new(
        vec![ax()],
        Storage::Int {
            values: vec![-1, 0],
        },
    )
    .unwrap();
    assert!(matches!(min_h.add(&neg_h), Err(Error::Invalid { .. })));

    // Double.
    let d1 = Histogram::new(
        vec![ax()],
        Storage::Double {
            values: vec![1.5, -2.25],
        },
    )
    .unwrap();
    let d2 = Histogram::new(
        vec![ax()],
        Storage::Double {
            values: vec![2.5, 0.25],
        },
    )
    .unwrap();
    assert_eq!(d1.add(&d2).unwrap().values(true), [4.0, -2.0]);

    // Weighted.
    let w1 = Histogram::new(
        vec![ax()],
        Storage::Weighted {
            values: vec![1.0, 2.0],
            variances: vec![0.5, 1.5],
        },
    )
    .unwrap();
    let w2 = Histogram::new(
        vec![ax()],
        Storage::Weighted {
            values: vec![3.0, 4.0],
            variances: vec![0.25, 2.5],
        },
    )
    .unwrap();
    let ws = w1.add(&w2).unwrap();
    assert_eq!(ws.values(true), [4.0, 6.0]);
    assert_eq!(ws.variances(true).unwrap(), [0.75, 4.0]);

    // Empty storages act as zero; all-empty stays Empty.
    let e1 = Histogram::new(vec![ax()], Storage::Empty(StorageType::Weighted))
        .unwrap()
        .with_metadata("name", "empty_first");
    let e2 = Histogram::new(vec![ax()], Storage::Empty(StorageType::Weighted))
        .unwrap()
        .with_metadata("name", "empty_second");
    let ee = e1.add(&e2).unwrap();
    assert!(ee.storage.is_empty());
    assert_eq!(ee.storage.storage_type(), StorageType::Weighted);
    assert_eq!(ee.name(), Some("empty_first"));

    let ew = e1.add(&w1).unwrap();
    assert_eq!(ew.name(), Some("empty_first"));
    assert_eq!(ew.values(true), [1.0, 2.0]);
    assert_eq!(ew.variances(true).unwrap(), [0.5, 1.5]);

    let we = w1.add(&e1).unwrap();
    assert_eq!(we.values(true), [1.0, 2.0]);
    assert_eq!(we.variances(true).unwrap(), [0.5, 1.5]);

    let m = Histogram::merge([&e1, &w1, &e2, &w2]).unwrap();
    assert_eq!(m.name(), Some("empty_first"));
    assert_eq!(m.values(true), [4.0, 6.0]);
    assert_eq!(m.variances(true).unwrap(), [0.75, 4.0]);

    // 0D merge.
    let s1 = Histogram::new(vec![], Storage::Double { values: vec![2.5] }).unwrap();
    let s2 = Histogram::new(vec![], Storage::Double { values: vec![3.5] }).unwrap();
    assert_eq!(s1.add(&s2).unwrap().values(true), [6.0]);
}

/// Exact unweighted sample mean and sample variance from raw samples.
fn sample_mean_var(xs: &[f64]) -> (f64, f64, f64) {
    let n = xs.len() as f64;
    if xs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let m = xs.iter().sum::<f64>() / n;
    let v = if xs.len() == 1 {
        f64::NAN
    } else {
        xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)
    };
    (n, m, v)
}

/// Exact weighted mean and sample variance from raw `(value, weight)` samples.
fn weighted_mean_var(xs: &[(f64, f64)]) -> (f64, f64, f64, f64) {
    let w: f64 = xs.iter().map(|&(_, wi)| wi).sum();
    let w2: f64 = xs.iter().map(|&(_, wi)| wi * wi).sum();
    if w == 0.0 {
        return (0.0, 0.0, 0.0, f64::NAN);
    }
    let m = xs.iter().map(|&(xi, wi)| wi * xi).sum::<f64>() / w;
    let m2: f64 = xs.iter().map(|&(xi, wi)| wi * (xi - m).powi(2)).sum();
    let d = (w * w - w2) / w;
    let v = if d > 0.0 { m2 / d } else { f64::NAN };
    (w, w2, m, v)
}

#[test]
fn merge_mean_parallel_variance() {
    // 6 bins covering: empty+empty, empty+1, 1+empty, 1+1, 3+1, 4+3 (+ 3-way merge)
    let ax = Axis::regular(6, 0.0, 6.0).without_flow();
    let g1: [&[f64]; 6] = [
        &[],
        &[],
        &[10.0],
        &[2.0],
        &[1.0, 3.0, 5.0],
        &[10.0, 12.0, 14.0, 16.0],
    ];
    let g2: [&[f64]; 6] = [&[], &[7.0], &[], &[4.0], &[9.0], &[20.0, 25.0, 30.0]];
    let g3: [&[f64]; 6] = [&[], &[], &[14.0], &[6.0], &[2.0, 8.0], &[100.0]];

    let make = |groups: &[&[f64]; 6]| {
        let (mut c, mut m, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for xs in groups {
            let (ni, mi, vi) = sample_mean_var(xs);
            c.push(ni);
            m.push(mi);
            v.push(vi);
        }
        Histogram::new(
            vec![ax.clone()],
            Storage::Mean {
                counts: c,
                values: m,
                variances: v,
            },
        )
        .unwrap()
    };

    let h1 = make(&g1);
    let h2 = make(&g2);
    let h3 = make(&g3);

    // 2-way merge
    let m12 = h1.add(&h2).unwrap();
    let c = m12.counts(true).unwrap();
    let m = m12.values(true);
    let v = m12.variances(true).unwrap();
    for i in 0..6 {
        let all: Vec<f64> = g1[i].iter().chain(g2[i]).copied().collect();
        let (ec, em, ev) = sample_mean_var(&all);
        assert_eq!(c[i], ec, "bin {i} count");
        assert!((m[i] - em).abs() < 1e-12, "bin {i} mean: {} vs {em}", m[i]);
        if ev.is_nan() {
            assert!(v[i].is_nan(), "bin {i} expected NaN, got {}", v[i]);
        } else {
            assert!((v[i] - ev).abs() < 1e-12, "bin {i} var: {} vs {ev}", v[i]);
        }
    }

    // 3-way merge
    let m123 = Histogram::merge([&h1, &h2, &h3]).unwrap();
    let c = m123.counts(true).unwrap();
    let m = m123.values(true);
    let v = m123.variances(true).unwrap();
    for i in 0..6 {
        let all: Vec<f64> = g1[i].iter().chain(g2[i]).chain(g3[i]).copied().collect();
        let (ec, em, ev) = sample_mean_var(&all);
        assert_eq!(c[i], ec, "3-way bin {i} count");
        assert!(
            (m[i] - em).abs() < 1e-11,
            "3-way bin {i} mean: {} vs {em}",
            m[i]
        );
        if ev.is_nan() {
            assert!(v[i].is_nan(), "3-way bin {i} expected NaN, got {}", v[i]);
        } else {
            assert!(
                (v[i] - ev).abs() < 1e-11,
                "3-way bin {i} var: {} vs {ev}",
                v[i]
            );
        }
    }

    // Zero-count cell with NaN / Inf stale mean must not poison merge via 0 * NaN.
    let stale_a = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0).without_flow()],
        Storage::Mean {
            counts: vec![0.0, 2.0],
            values: vec![f64::NAN, 5.0],
            variances: vec![f64::NAN, 1.0],
        },
    )
    .unwrap();
    let stale_b = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0).without_flow()],
        Storage::Mean {
            counts: vec![3.0, 0.0],
            values: vec![4.0, f64::INFINITY],
            variances: vec![2.0, f64::INFINITY],
        },
    )
    .unwrap();
    let merged = stale_a.add(&stale_b).unwrap();
    assert_eq!(merged.counts(true).unwrap(), [3.0, 2.0]);
    assert_eq!(merged.values(true), [4.0, 5.0]);
    assert_eq!(merged.variances(true).unwrap(), [2.0, 1.0]);
}

#[test]
fn merge_weighted_mean_parallel_variance_and_non_dyadic_weights() {
    let ax = Axis::regular(5, 0.0, 5.0).without_flow();
    // Non-dyadic weights (0.1, 0.3, 0.7) including 1-fill + 1-fill where w^2 - w2 == 0 must be exact.
    let g1: [&[(f64, f64)]; 5] = [
        &[],
        &[],
        &[(10.0, 0.3)],
        &[(10.0, 0.3), (12.0, 0.7)],
        &[(1.0, 0.1), (4.0, 0.3), (9.0, 0.7)],
    ];
    let g2: [&[(f64, f64)]; 5] = [
        &[],
        &[(5.0, 0.7)],
        &[(20.0, 0.3)],
        &[(18.0, 0.1)],
        &[(2.0, 0.3), (15.0, 1.1)],
    ];
    let g3: [&[(f64, f64)]; 5] = [
        &[],
        &[(9.0, 0.1)],
        &[(30.0, 0.7)],
        &[(6.0, 0.3), (14.0, 0.7)],
        &[(25.0, 0.1)],
    ];

    let make = |groups: &[&[(f64, f64)]; 5]| {
        let (mut w, mut w2, mut m, mut v) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for xs in groups {
            let (wi, w2i, mi, vi) = weighted_mean_var(xs);
            w.push(wi);
            w2.push(w2i);
            m.push(mi);
            v.push(vi);
        }
        Histogram::new(
            vec![ax.clone()],
            Storage::WeightedMean {
                sum_of_weights: w,
                sum_of_weights_squared: w2,
                values: m,
                variances: v,
            },
        )
        .unwrap()
    };

    let h1 = make(&g1);
    let h2 = make(&g2);
    let h3 = make(&g3);

    // 2-way merge
    let m12 = h1.add(&h2).unwrap();
    let w = m12.sum_of_weights(true).unwrap();
    let w2 = m12.sum_of_weights_squared(true).unwrap();
    let m = m12.values(true);
    let v = m12.variances(true).unwrap();
    for i in 0..5 {
        let all: Vec<(f64, f64)> = g1[i].iter().chain(g2[i]).copied().collect();
        let (ew, ew2, em, ev) = weighted_mean_var(&all);
        assert!((w[i] - ew).abs() < 1e-12, "bin {i} w");
        assert!((w2[i] - ew2).abs() < 1e-12, "bin {i} w2");
        assert!((m[i] - em).abs() < 1e-12, "bin {i} mean: {} vs {em}", m[i]);
        if ev.is_nan() {
            assert!(v[i].is_nan(), "bin {i} expected NaN, got {}", v[i]);
        } else {
            assert!((v[i] - ev).abs() < 1e-12, "bin {i} var: {} vs {ev}", v[i]);
        }
    }

    // 3-way merge
    let m123 = Histogram::merge([&h1, &h2, &h3]).unwrap();
    let w = m123.sum_of_weights(true).unwrap();
    let w2 = m123.sum_of_weights_squared(true).unwrap();
    let m = m123.values(true);
    let v = m123.variances(true).unwrap();
    for i in 0..5 {
        let all: Vec<(f64, f64)> = g1[i].iter().chain(g2[i]).chain(g3[i]).copied().collect();
        let (ew, ew2, em, ev) = weighted_mean_var(&all);
        assert!((w[i] - ew).abs() < 1e-12, "3-way bin {i} w");
        assert!((w2[i] - ew2).abs() < 1e-12, "3-way bin {i} w2");
        assert!((m[i] - em).abs() < 1e-11, "3-way bin {i} mean");
        if ev.is_nan() {
            assert!(v[i].is_nan(), "3-way bin {i} expected NaN, got {}", v[i]);
        } else {
            assert!(
                (v[i] - ev).abs() < 1e-11,
                "3-way bin {i} var: {} vs {ev}",
                v[i]
            );
        }
    }

    // Zero-weight cell with NaN / Inf stale mean must not poison merge.
    let stale_a = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0).without_flow()],
        Storage::WeightedMean {
            sum_of_weights: vec![0.0, 1.0],
            sum_of_weights_squared: vec![0.0, 0.5],
            values: vec![f64::NAN, 8.0],
            variances: vec![f64::NAN, 3.0],
        },
    )
    .unwrap();
    let stale_b = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0).without_flow()],
        Storage::WeightedMean {
            sum_of_weights: vec![2.0, 0.0],
            sum_of_weights_squared: vec![1.0, 0.0],
            values: vec![6.0, f64::INFINITY],
            variances: vec![4.0, f64::INFINITY],
        },
    )
    .unwrap();
    let merged = stale_a.add(&stale_b).unwrap();
    assert_eq!(merged.sum_of_weights(true).unwrap(), [2.0, 1.0]);
    assert_eq!(merged.values(true), [6.0, 8.0]);
    assert_eq!(merged.variances(true).unwrap(), [4.0, 3.0]);
}

#[test]
fn merge_rejects_mismatched_and_invalid_inputs() {
    let a = Histogram::zeros(vec![Axis::regular(2, 0.0, 1.0)], StorageType::Int).unwrap();
    let b_storage =
        Histogram::zeros(vec![Axis::regular(2, 0.0, 1.0)], StorageType::Double).unwrap();
    let b_axes_len = Histogram::zeros(
        vec![Axis::regular(2, 0.0, 1.0), Axis::boolean()],
        StorageType::Int,
    )
    .unwrap();
    let b_bounds = Histogram::zeros(vec![Axis::regular(2, 0.0, 2.0)], StorageType::Int).unwrap();
    let b_flow = Histogram::zeros(
        vec![Axis::regular(2, 0.0, 1.0).without_flow()],
        StorageType::Int,
    )
    .unwrap();
    let b_circ = Histogram::zeros(
        vec![Axis::regular(2, 0.0, 1.0).with_circular(true)],
        StorageType::Int,
    )
    .unwrap();
    let e_int = Histogram::new(
        vec![Axis::regular(2, 0.0, 1.0)],
        Storage::Empty(StorageType::Int),
    )
    .unwrap();
    let e_dbl = Histogram::new(
        vec![Axis::regular(2, 0.0, 1.0)],
        Storage::Empty(StorageType::Double),
    )
    .unwrap();
    let mut bad = a.clone();
    bad.storage = Storage::Int { values: vec![0] };

    assert!(a.add(&b_storage).is_err());
    assert!(a.add(&b_axes_len).is_err());
    assert!(a.add(&b_bounds).is_err());
    assert!(a.add(&b_flow).is_err());
    assert!(a.add(&b_circ).is_err());
    assert!(e_int.add(&e_dbl).is_err());
    assert!(a.add(&bad).is_err());
    assert!(bad.add(&a).is_err());
}

#[test]
fn axis_builders_and_accessors() {
    // Regular builders & accessors.
    let r = Axis::regular(4, 0.0, 8.0)
        .with_underflow(false)
        .with_overflow(true)
        .with_circular(true)
        .with_metadata("name", "phi")
        .with_metadata("label", "angle")
        .with_writer_info("my-lib", "ver", 2);
    assert_eq!(
        (r.underflow(), r.overflow(), r.circular(), r.extent()),
        (false, true, true, 5)
    );
    assert_eq!((r.name(), r.label()), (Some("phi"), Some("angle")));
    assert_eq!(r.writer_info["my-lib"]["ver"], MetadataValue::Integer(2));
    assert_eq!(r.centers().unwrap(), [1.0, 3.0, 5.0, 7.0]);
    assert_eq!(r.widths().unwrap(), [2.0, 2.0, 2.0, 2.0]);
    assert_eq!((r.categories_str(), r.categories_int()), (None, None));

    // Reversed regular axis has negative widths matching boost-histogram.
    let rev = Axis::regular(3, 3.0, 0.0).without_flow();
    assert_eq!(
        (rev.underflow(), rev.overflow(), rev.extent()),
        (false, false, 3)
    );
    let rev_centers = rev.centers().unwrap();
    for (got, want) in rev_centers.iter().zip([2.5, 1.5, 0.5]) {
        assert!((got - want).abs() < 1e-12, "center {got} vs {want}");
    }
    assert_eq!(rev.widths().unwrap(), [-1.0, -1.0, -1.0]);
    assert_eq!(
        Axis::regular(4, 4.0, 0.0).centers().unwrap(),
        [3.5, 2.5, 1.5, 0.5]
    );

    // Variable builders & accessors.
    let v = Axis::variable([0.0, 1.0, 4.0, 10.0])
        .with_flow(false)
        .with_circular(true);
    assert_eq!(
        (v.underflow(), v.overflow(), v.circular(), v.extent()),
        (false, false, true, 3)
    );
    assert_eq!(v.centers().unwrap(), [0.5, 2.5, 7.0]);
    assert_eq!(v.widths().unwrap(), [1.0, 3.0, 6.0]);

    // CategoryStr builders (underflow/circular are no-ops; overflow/flow set `flow`).
    let cs = Axis::category_str(["a", "b"])
        .with_underflow(true)
        .with_circular(true)
        .with_overflow(false);
    assert_eq!(
        (cs.underflow(), cs.overflow(), cs.circular(), cs.extent()),
        (false, false, false, 2)
    );
    assert_eq!(cs.categories_str().unwrap(), ["a", "b"]);
    assert_eq!(
        (cs.centers(), cs.widths(), cs.categories_int()),
        (None, None, None)
    );
    assert!(cs.with_flow(true).overflow());

    // CategoryInt builders.
    let ci = Axis::category_int([10, -5])
        .without_flow()
        .with_underflow(true)
        .with_circular(true);
    assert_eq!(
        (ci.underflow(), ci.overflow(), ci.circular(), ci.extent()),
        (false, false, false, 2)
    );
    assert_eq!(ci.categories_int().unwrap(), [10, -5]);
    assert!(ci.with_overflow(true).overflow());

    // Boolean builders are all no-ops for flow/circular.
    let b = Axis::boolean()
        .with_flow(true)
        .with_underflow(true)
        .with_overflow(true)
        .with_circular(true);
    assert_eq!(
        (b.underflow(), b.overflow(), b.circular(), b.extent()),
        (false, false, false, 2)
    );
    assert_eq!(
        (
            b.centers(),
            b.widths(),
            b.categories_str(),
            b.categories_int()
        ),
        (None, None, None, None)
    );

    // Non-string name/label returns None.
    let bad_meta = Axis::boolean()
        .with_metadata("name", 123)
        .with_metadata("label", true);
    assert_eq!((bad_meta.name(), bad_meta.label()), (None, None));
}

#[test]
fn axis_bin_lookups() {
    // 1. Normal Regular (with underflow & overflow).
    let r = Axis::regular(3, 0.0, 3.0);
    assert_eq!(r.index_f64(-0.5, true), Some(0));
    assert_eq!(r.index_f64(-0.5, false), None);
    assert_eq!(r.index_f64(0.0, true), Some(1));
    assert_eq!(r.index_f64(0.0, false), Some(0));
    assert_eq!(r.index_f64(-0.0, false), Some(0));
    assert_eq!(r.index_f64(1.0, false), Some(1));
    assert_eq!(r.index_f64(2.9999999999999996, false), Some(2));
    assert_eq!(r.index_f64(3.0, true), Some(4));
    assert_eq!(r.index_f64(3.0, false), None);
    assert_eq!(r.index_f64(f64::NAN, true), Some(4));
    assert_eq!(r.index_f64(f64::NAN, false), None);
    assert_eq!(r.index_f64(f64::NEG_INFINITY, true), Some(0));
    assert_eq!(r.index_f64(f64::INFINITY, true), Some(4));

    // Without flow bins.
    let r_nf = r.clone().without_flow();
    assert_eq!(r_nf.index_f64(-1.0, true), None);
    assert_eq!(r_nf.index_f64(3.0, true), None);
    assert_eq!(r_nf.index_f64(f64::NAN, true), None);
    assert_eq!(r_nf.index_f64(1.5, true), Some(1));

    // Overflow only (no underflow).
    let r_o = r.clone().with_underflow(false);
    assert_eq!(r_o.index_f64(-1.0, true), None);
    assert_eq!(r_o.index_f64(0.5, true), Some(0));
    assert_eq!(r_o.index_f64(3.0, true), Some(3));
    assert_eq!(r_o.index_f64(f64::NAN, true), Some(3));

    // 2. Reversed Regular(3, 3.0, 0.0) matching boost-histogram.
    let rev = Axis::regular(3, 3.0, 0.0);
    assert_eq!(rev.index_f64(4.5, true), Some(0));
    assert_eq!(rev.index_f64(4.5, false), None);
    assert_eq!(rev.index_f64(3.0, false), Some(0));
    assert_eq!(rev.index_f64(2.5, false), Some(0));
    assert_eq!(rev.index_f64(2.0, false), Some(1));
    assert_eq!(rev.index_f64(1.0, false), Some(2));
    assert_eq!(rev.index_f64(0.5, false), Some(2));
    assert_eq!(rev.index_f64(0.0, true), Some(4));
    assert_eq!(rev.index_f64(0.0, false), None);
    assert_eq!(rev.index_f64(-1.0, true), Some(4));
    assert_eq!(rev.index_f64(f64::INFINITY, true), Some(0));
    assert_eq!(rev.index_f64(f64::NEG_INFINITY, true), Some(4));
    assert_eq!(rev.index_f64(f64::NAN, true), Some(4));

    // 3. Circular Regular (normal and reversed).
    let rc = Axis::regular(4, 0.0, 360.0)
        .with_underflow(false)
        .with_circular(true);
    assert_eq!(rc.index_f64(-90.0, false), Some(3));
    assert_eq!(rc.index_f64(0.0, false), Some(0));
    assert_eq!(rc.index_f64(90.0, false), Some(1));
    assert_eq!(rc.index_f64(359.9, false), Some(3));
    assert_eq!(rc.index_f64(360.0, false), Some(0));
    assert_eq!(rc.index_f64(450.0, false), Some(1));
    assert_eq!(rc.index_f64(f64::NAN, true), Some(4));
    assert_eq!(rc.index_f64(f64::INFINITY, true), Some(4));
    assert_eq!(rc.index_f64(f64::NEG_INFINITY, true), Some(4));
    assert_eq!(rc.index_f64(f64::INFINITY, false), None);

    let rc_rev = Axis::regular(4, 360.0, 0.0)
        .with_underflow(false)
        .with_circular(true);
    assert_eq!(rc_rev.index_f64(450.0, false), Some(3));
    assert_eq!(rc_rev.index_f64(360.0, false), Some(0));
    assert_eq!(rc_rev.index_f64(270.0, false), Some(1));
    assert_eq!(rc_rev.index_f64(90.0, false), Some(3));
    assert_eq!(rc_rev.index_f64(0.0, false), Some(0));
    assert_eq!(rc_rev.index_f64(-90.0, false), Some(1));

    // 4. Zero-bin Integer(3, 3).
    let i0 = Axis::integer(3, 3);
    assert_eq!(i0.index_f64(2.0, true), Some(0));
    assert_eq!(i0.index_f64(3.0, true), Some(1));
    assert_eq!(i0.index_f64(4.0, true), Some(1));
    assert_eq!(i0.index_f64(f64::NAN, true), Some(1));
    assert_eq!(i0.index_f64(3.0, false), None);
    assert_eq!(i0.index_int(2, true), Some(0));
    assert_eq!(i0.index_int(3, true), Some(1));
    assert_eq!(i0.index_int(3, false), None);

    // 5. Variable (normal and circular).
    let v = Axis::variable([0.0, 1.0, 3.0, 6.0]);
    assert_eq!(v.index_f64(-0.1, true), Some(0));
    assert_eq!(v.index_f64(-0.1, false), None);
    assert_eq!(v.index_f64(0.0, false), Some(0));
    assert_eq!(v.index_f64(0.99, false), Some(0));
    assert_eq!(v.index_f64(1.0, false), Some(1));
    assert_eq!(v.index_f64(3.0, false), Some(2));
    assert_eq!(v.index_f64(6.0, true), Some(4));
    assert_eq!(v.index_f64(f64::NAN, true), Some(4));

    let vc = v.clone().with_underflow(false).with_circular(true);
    assert_eq!(vc.index_f64(-6.0, false), Some(0));
    assert_eq!(vc.index_f64(-3.0, false), Some(2));
    assert_eq!(vc.index_f64(-1e-16, false), Some(0)); // rounding to upper wraps to bin 0
    assert_eq!(vc.index_f64(6.0, false), Some(0));
    assert_eq!(vc.index_f64(7.0, false), Some(1));
    assert_eq!(vc.index_f64(f64::NAN, true), Some(3));
    assert_eq!(vc.index_f64(f64::INFINITY, true), Some(3));

    // 6. Integer axis exact `index_int` (normal and circular).
    let ia = Axis::integer(2, 6);
    assert_eq!(ia.index_int(1, true), Some(0));
    assert_eq!(ia.index_int(1, false), None);
    assert_eq!(ia.index_int(2, true), Some(1));
    assert_eq!(ia.index_int(2, false), Some(0));
    assert_eq!(ia.index_int(5, false), Some(3));
    assert_eq!(ia.index_int(6, true), Some(5));
    assert_eq!(ia.index_int(i64::MIN, true), Some(0));
    assert_eq!(ia.index_int(i64::MAX, true), Some(5));

    let ic = ia.clone().with_underflow(false).with_circular(true);
    assert_eq!(ic.index_int(-3, false), Some(3));
    assert_eq!(ic.index_int(1, false), Some(3));
    assert_eq!(ic.index_int(2, false), Some(0));
    assert_eq!(ic.index_int(5, false), Some(3));
    assert_eq!(ic.index_int(6, false), Some(0));
    assert_eq!(ic.index_int(7, false), Some(1));

    // 7. CategoryStr, CategoryInt, Boolean, and cross-kind None.
    let cs = Axis::category_str(["x", "y"]);
    assert_eq!(cs.index_str("x", false), Some(0));
    assert_eq!(cs.index_str("y", true), Some(1));
    assert_eq!(cs.index_str("z", true), Some(2));
    assert_eq!(cs.index_str("z", false), None);
    assert_eq!(cs.clone().without_flow().index_str("z", true), None);

    let ci = Axis::category_int([10, -20]);
    assert_eq!(ci.index_int(10, false), Some(0));
    assert_eq!(ci.index_int(-20, true), Some(1));
    assert_eq!(ci.index_int(99, true), Some(2));
    assert_eq!(ci.index_int(99, false), None);
    assert_eq!(ci.clone().without_flow().index_int(99, true), None);

    let b = Axis::boolean();
    assert_eq!(b.index_bool(false, false), Some(0));
    assert_eq!(b.index_bool(true, true), Some(1));

    // Wrong-type lookups return None.
    assert_eq!(r.index_str("0", true), None);
    assert_eq!(r.index_int(0, true), None);
    assert_eq!(r.index_bool(false, true), None);
    assert_eq!(cs.index_f64(0.0, true), None);
    assert_eq!(cs.index_int(0, true), None);
    assert_eq!(cs.index_bool(false, true), None);
    assert_eq!(ci.index_f64(0.0, true), None);
    assert_eq!(ci.index_str("10", true), None);
    assert_eq!(b.index_f64(0.0, true), None);
    assert_eq!(b.index_int(0, true), None);

    // Round-trip into Histogram::position.
    let h = Histogram::zeros(vec![r, cs, b], StorageType::Int).unwrap();
    let idx = [
        h.axes[0].index_f64(1.5, true).unwrap(),
        h.axes[1].index_str("missing", true).unwrap(),
        h.axes[2].index_bool(true, true).unwrap(),
    ];
    assert!(h.position(&idx, true).is_some());
}

#[test]
fn storage_and_histogram_accessors_and_into_dense() {
    let ax = Axis::regular(2, 0.0, 2.0); // extent 4, bins 2

    // Int
    let h_int = Histogram::new(
        vec![ax.clone()],
        Storage::Int {
            values: vec![1, 2, 3, 4],
        },
    )
    .unwrap()
    .with_metadata("name", "n")
    .with_metadata("label", "l")
    .with_writer_info("tool", "k", "v");
    assert_eq!((h_int.name(), h_int.label()), (Some("n"), Some("l")));
    assert_eq!(h_int.writer_info["tool"]["k"].as_str(), Some("v"));
    assert_eq!(h_int.int_values(true), Some(vec![1, 2, 3, 4]));
    assert_eq!(h_int.int_values(false), Some(vec![2, 3]));
    assert_eq!(
        (
            h_int.counts(true),
            h_int.sum_of_weights(true),
            h_int.sum_of_weights_squared(true)
        ),
        (None, None, None)
    );

    // Empty Int
    let h_eint = Histogram::new(vec![ax.clone()], Storage::Empty(StorageType::Int)).unwrap();
    assert!(h_eint.storage.is_empty());
    assert_eq!(h_eint.int_values(true), Some(vec![0, 0, 0, 0]));
    assert_eq!(h_eint.int_values(false), Some(vec![0, 0]));

    // Mean
    let h_mean = Histogram::new(
        vec![ax.clone()],
        Storage::Mean {
            counts: vec![1.0, 2.0, 3.0, 4.0],
            values: vec![10.0, 20.0, 30.0, 40.0],
            variances: vec![0.1, 0.2, 0.3, 0.4],
        },
    )
    .unwrap();
    assert_eq!(h_mean.counts(true), Some(vec![1.0, 2.0, 3.0, 4.0]));
    assert_eq!(h_mean.counts(false), Some(vec![2.0, 3.0]));
    assert_eq!(
        (
            h_mean.int_values(true),
            h_mean.sum_of_weights(true),
            h_mean.sum_of_weights_squared(true)
        ),
        (None, None, None)
    );

    let h_emean = Histogram::new(vec![ax.clone()], Storage::Empty(StorageType::Mean)).unwrap();
    assert_eq!(h_emean.counts(false), Some(vec![0.0, 0.0]));

    // WeightedMean
    let h_wm = Histogram::new(
        vec![ax.clone()],
        Storage::WeightedMean {
            sum_of_weights: vec![1.0, 2.0, 3.0, 4.0],
            sum_of_weights_squared: vec![1.0, 4.0, 9.0, 16.0],
            values: vec![0.0; 4],
            variances: vec![f64::NAN; 4],
        },
    )
    .unwrap();
    assert_eq!(h_wm.sum_of_weights(true), Some(vec![1.0, 2.0, 3.0, 4.0]));
    assert_eq!(h_wm.sum_of_weights(false), Some(vec![2.0, 3.0]));
    assert_eq!(
        h_wm.sum_of_weights_squared(true),
        Some(vec![1.0, 4.0, 9.0, 16.0])
    );
    assert_eq!(h_wm.sum_of_weights_squared(false), Some(vec![4.0, 9.0]));
    assert_eq!((h_wm.int_values(true), h_wm.counts(true)), (None, None));

    let h_ewm = Histogram::new(vec![ax], Storage::Empty(StorageType::WeightedMean)).unwrap();
    assert_eq!(h_ewm.sum_of_weights(false), Some(vec![0.0, 0.0]));
    assert_eq!(h_ewm.sum_of_weights_squared(false), Some(vec![0.0, 0.0]));

    // Storage::is_empty and into_dense for all 5 types + dense passthrough.
    for t in [
        StorageType::Int,
        StorageType::Double,
        StorageType::Weighted,
        StorageType::Mean,
        StorageType::WeightedMean,
    ] {
        let e = Storage::Empty(t);
        assert!(e.is_empty());
        let d = e.into_dense(3);
        assert!(!d.is_empty());
        assert!(d.eq_bits(&Storage::zeros(t, 3)));
    }
    let dense = Storage::Int { values: vec![7, 8] };
    assert!(!dense.is_empty());
    assert_eq!(dense.clone().into_dense(99), dense);
}

#[test]
fn metadata_value_ergonomics_and_eq_bits() {
    let s = MetadataValue::from("hi");
    let i = MetadataValue::from(42i32);
    let u = MetadataValue::from(u32::MAX);
    let f32v = MetadataValue::from(0.5f32);
    let f64v = MetadataValue::from(2.5f64);
    let b = MetadataValue::from(true);

    assert_eq!(
        (s.as_str(), s.as_i64(), s.as_f64(), s.as_bool()),
        (Some("hi"), None, None, None)
    );
    assert_eq!(
        (i.as_str(), i.as_i64(), i.as_f64(), i.as_bool()),
        (None, Some(42), Some(42.0), None)
    );
    assert_eq!(u.as_i64(), Some(i64::from(u32::MAX)));
    assert_eq!((f32v.as_f64(), f32v.as_i64()), (Some(0.5), None));
    assert_eq!(f64v.as_f64(), Some(2.5));
    assert_eq!(
        (b.as_bool(), b.as_str(), b.as_i64(), b.as_f64()),
        (Some(true), None, None, None)
    );

    assert_eq!(s.to_string(), "hi");
    assert_eq!(i.to_string(), "42");
    assert_eq!(f64v.to_string(), "2.5");
    assert_eq!(b.to_string(), "true");

    // NaN-aware bit equality on MetadataValue, Axis, Storage, Histogram.
    let nan1 = MetadataValue::Float(f64::NAN);
    let nan2 = MetadataValue::Float(-f64::NAN);
    assert!(nan1.eq_bits(&nan2));
    assert!(!MetadataValue::Float(0.0).eq_bits(&MetadataValue::Float(-0.0)));
    assert!(!MetadataValue::Integer(1).eq_bits(&MetadataValue::Float(1.0)));

    let a1 = Axis::regular(2, 0.0, 1.0).with_metadata("nan", f64::NAN);
    let a2 = Axis::regular(2, 0.0, 1.0).with_metadata("nan", -f64::NAN);
    let a_neg0 = Axis::regular(2, -0.0, 1.0).with_metadata("nan", f64::NAN);
    assert!(a1.eq_bits(&a2));
    assert!(!a1.eq_bits(&a_neg0));

    let s1 = Storage::zeros(StorageType::WeightedMean, 2);
    let s2 = Storage::zeros(StorageType::WeightedMean, 2);
    assert_ne!(s1, s2); // NaN != NaN under PartialEq
    assert!(s1.eq_bits(&s2));
    assert!(!Storage::Empty(StorageType::Int).eq_bits(&Storage::Int { values: vec![0] }));
    assert!(!Storage::Double { values: vec![0.0] }.eq_bits(&Storage::Double { values: vec![-0.0] }));

    let h1 = Histogram::zeros(vec![Axis::boolean()], StorageType::WeightedMean)
        .unwrap()
        .with_metadata("nan", f64::NAN);
    let h2 = Histogram::zeros(vec![Axis::boolean()], StorageType::WeightedMean)
        .unwrap()
        .with_metadata("nan", -f64::NAN);
    assert_ne!(h1, h2);
    assert!(h1.eq_bits(&h2));
    let mut h3 = h1.clone();
    h3.writer_info
        .entry("x".into())
        .or_default()
        .insert("k".into(), 1.into());
    assert!(!h1.eq_bits(&h3));
}
