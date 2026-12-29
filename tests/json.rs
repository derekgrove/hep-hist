//! The JSON form, against hand-written text: what is written, what is read, and the error each kind of malformed
//! input gives.

use hep_hist::{json, Axis, AxisKind, Error, Histogram, MetadataValue, Storage, StorageType};

fn error(text: &str) -> String {
    json::from_str(text).unwrap_err().to_string()
}

/// A histogram with one axis given as JSON text and this storage.
fn with_axis(axis: &str, storage: &str) -> String {
    format!(r#"{{"uhi_schema": 1, "axes": [{axis}], "storage": {storage}}}"#)
}

const REGULAR: &str = r#"{"type": "regular", "lower": 0, "upper": 2, "bins": 2, "underflow": true, "overflow": true, "circular": false}"#;

#[test]
fn the_text_written_for_a_small_histogram() {
    let x = Axis::regular(2, 0.0, 1.0).with_metadata("name", "x");
    let c = Axis::new(AxisKind::CategoryStr {
        categories: vec!["a\"b".into()],
        flow: false,
    });
    let h = Histogram::new(
        vec![x, c],
        Storage::Weighted {
            values: vec![0.5, 1.0, -0.0, 1e20],
            variances: vec![0.25, f64::INFINITY, 1e-7, f64::NAN],
        },
    )
    .unwrap()
    .with_metadata("n", 3i64)
    .with_metadata("ok", true);
    let text = json::to_string(&h).unwrap();
    let version = env!("CARGO_PKG_VERSION");
    assert_eq!(
        text,
        format!(
            concat!(
                r#"{{"uhi_schema":1,"writer_info":{{"hep-hist":{{"version":"{}"}}}},"metadata":{{"n":3,"ok":true}},"axes":["#,
                r#"{{"type":"regular","lower":0.0,"upper":1.0,"bins":2,"underflow":true,"overflow":true,"circular":false,"metadata":{{"name":"x"}}}},"#,
                r#"{{"type":"category_str","categories":["a\"b"],"flow":false}}],"#,
                r#""storage":{{"type":"weighted","values":[[0.5],[1.0],[-0.0],[1e20]],"variances":[[0.25],[Infinity],[1e-7],[NaN]]}}}}"#
            ),
            version
        )
    );
    // Read back: the same histogram (NaN aside, which is not equal to itself).
    let back = json::from_str(&text).unwrap();
    assert_eq!(
        (&back.axes, &back.metadata, &back.writer_info),
        (&h.axes, &h.metadata, &h.writer_info)
    );
    let Storage::Weighted { values, variances } = &back.storage else {
        panic!()
    };
    assert_eq!(
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0.5f64, 1.0, -0.0, 1e20].map(f64::to_bits)
    );
    assert_eq!((variances[1], variances[2]), (f64::INFINITY, 1e-7));
    assert!(variances[3].is_nan());
}

#[test]
fn every_axis_type_and_metadata_value_read() {
    let text = r#"{"uhi_schema": 1, "metadata": {"s": "x", "i": -4, "f": 2.5, "b": false, "big": 18446744073709551615},
        "axes": [
            {"type": "variable", "edges": [0, 1, 1.5], "underflow": false, "overflow": true, "circular": true},
            {"type": "category_int", "categories": [5, -2], "flow": true, "writer_info": {"lib": {"k": 1}}},
            {"type": "boolean", "metadata": {"label": "pass"}}
        ],
        "storage": {"type": "int"}}"#;
    let h = json::from_str(text).unwrap();
    assert_eq!(
        h.axes[0].kind,
        AxisKind::Variable {
            edges: vec![0.0, 1.0, 1.5],
            underflow: false,
            overflow: true,
            circular: true
        }
    );
    assert_eq!(
        h.axes[1].kind,
        AxisKind::CategoryInt {
            categories: vec![5, -2],
            flow: true
        }
    );
    assert_eq!(h.axes[1].writer_info["lib"]["k"], MetadataValue::Integer(1));
    assert_eq!(
        (h.axes[2].kind.clone(), h.axes[2].bins(), h.axes[2].extent()),
        (AxisKind::Boolean, 2, 2)
    );
    assert_eq!(h.storage, Storage::Empty(StorageType::Int));
    assert_eq!(h.shape(true), [3, 3, 2]);
    assert_eq!(h.shape(false), [2, 2, 2]);
    let m = &h.metadata;
    assert_eq!(
        (&m["s"], &m["i"], &m["f"], &m["b"]),
        (
            &"x".into(),
            &MetadataValue::Integer(-4),
            &MetadataValue::Float(2.5),
            &MetadataValue::Bool(false)
        )
    );
    // An integer beyond i64 is kept as the nearest f64.
    assert_eq!(m["big"], MetadataValue::Float(18446744073709551615.0));
}

#[test]
fn named_and_single_files_are_told_apart() {
    let one = with_axis(REGULAR, r#"{"type": "double"}"#);
    let named = format!(r#"{{"a": {one}, "b/c": {one}}}"#);
    let read = json::from_str_named(&named).unwrap();
    assert_eq!(read.keys().collect::<Vec<_>>(), ["a", "b/c"]);
    assert_eq!(
        error(&named),
        "this file holds named histograms (no uhi_schema at the top): read it with from_str_named"
    );
    assert_eq!(
        json::from_str_named(&one).unwrap_err().to_string(),
        "this file holds one histogram (uhi_schema at the top): read it with from_str"
    );
    // An error inside a named histogram names it.
    let bad = format!(
        r#"{{"a": {}}}"#,
        with_axis(REGULAR, r#"{"type": "double", "values": [1, 2]}"#)
    );
    assert_eq!(
        json::from_str_named(&bad).unwrap_err().to_string(),
        r#"["a"].storage.values: an array of shape [2] for axes of lengths [4] (flow bins included)"#
    );
    // Writing: names are unique, not empty and not uhi_schema.
    let h = json::from_str(&one).unwrap();
    assert_eq!(
        json::to_string_named([("x", &h), ("x", &h)])
            .unwrap_err()
            .to_string(),
        r#"the name "x" is given twice"#
    );
    assert_eq!(
        json::to_string_named([("uhi_schema", &h)])
            .unwrap_err()
            .to_string(),
        r#""uhi_schema" cannot name a histogram"#
    );
}

#[test]
fn schema_errors_say_where_and_why() {
    let storage = r#"{"type": "double"}"#;
    let cases = [
        (r#"{"uhi_schema": 2, "axes": [], "storage": {"type": "int"}}"#.to_string(), "unsupported: uhi_schema: uhi_schema 2 (this crate reads uhi_schema 1)"),
        (r#"{"uhi_schema": "1", "axes": [], "storage": {"type": "int"}}"#.to_string(), r#"uhi_schema: uhi_schema is 1, not "1""#),
        (r#"{"uhi_schema": 1, "axes": []}"#.to_string(), r#"a histogram needs the key "storage""#),
        (
            r#"{"uhi_schema": 1, "axes": [], "storage": {"type": "int"}, "extra": 1}"#.to_string(),
            r#"unknown key "extra" in a histogram (its keys are uhi_schema, writer_info, metadata, axes, storage)"#,
        ),
        (with_axis(r#"{"type": "integer"}"#, storage), r#"axes[0].type: unknown axis type "integer" (the types are regular, variable, category_str, category_int, boolean)"#),
        (
            with_axis(r#"{"type": "regular", "lower": 0, "upper": 1, "bins": 2, "underfow": true, "overflow": true, "circular": false}"#, storage),
            r#"axes[0]: unknown key "underfow" in a regular axis (its keys are type, metadata, writer_info, lower, upper, bins, underflow, overflow, circular)"#,
        ),
        (with_axis(r#"{"type": "regular", "lower": 0, "upper": 1, "bins": 2, "underflow": true, "overflow": true}"#, storage), r#"axes[0]: a regular axis needs the key "circular""#),
        (with_axis(r#"{"type": "regular", "lower": 0, "upper": 1, "bins": -1, "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0].bins: a non-negative integer expected, not -1"),
        (with_axis(r#"{"type": "regular", "lower": 0, "upper": 1, "bins": 2, "underflow": 1, "overflow": true, "circular": false}"#, storage), "axes[0].underflow: a boolean expected, not a number"),
        (with_axis(r#"{"type": "regular", "lower": 1, "upper": 1, "bins": 2, "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0]: a regular axis from 1 to 1 has zero width"),
        (with_axis(r#"{"type": "regular", "lower": 0, "upper": Infinity, "bins": 2, "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0]: a regular axis from 0 to inf is not finite"),
        (
            with_axis(r#"{"type": "regular", "lower": 0, "upper": 1, "bins": 1099511627776, "underflow": true, "overflow": true, "circular": false}"#, storage),
            "axes[0]: axis length 1099511627778 (flow bins included) is more than 268435456",
        ),
        (
            r#"{"uhi_schema": 1, "axes": [{"type": "regular", "lower": 0, "upper": 1, "bins": 100000, "underflow": true, "overflow": true, "circular": false}, {"type": "regular", "lower": 0, "upper": 1, "bins": 100000, "underflow": true, "overflow": true, "circular": false}], "storage": {"type": "double"}}"#.to_string(),
            "axes: axes of lengths [100002, 100002] (flow bins included) make more than 268435456 cells",
        ),
        (with_axis(r#"{"type": "variable", "edges": [0, 2, 1.5], "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0].edges: the edges must increase, but edge 1 is 2 and edge 2 is 1.5"),
        (with_axis(r#"{"type": "variable", "edges": [0, NaN], "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0].edges: edge 1 is NaN, not finite"),
        (with_axis(r#"{"type": "variable", "edges": [0], "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0].edges: a variable axis needs at least two edges, not 1"),
        (with_axis(r#"{"type": "variable", "edges": [[0, 1]], "underflow": true, "overflow": true, "circular": false}"#, storage), "axes[0].edges: a list of edges expected, not an array of shape [1, 2]"),
        (
            with_axis(r#"{"type": "variable", "edges": "h_axis_0_edges.npy", "underflow": true, "overflow": true, "circular": false}"#, storage),
            r#"axes[0].edges: the array is the path "h_axis_0_edges.npy", as in a zip file; a JSON file holds its arrays inline"#,
        ),
        (with_axis(r#"{"type": "category_str", "categories": ["a", "a"], "flow": true}"#, storage), r#"axes[0].categories: the category "a" is given twice"#),
        (with_axis(r#"{"type": "category_int", "categories": [1, 2.5], "flow": true}"#, storage), "axes[0].categories[1]: an integer expected, not a number"),
        (with_axis(r#"{"type": "boolean", "metadata": {"x": null}}"#, storage), "axes[0].metadata.x: a metadata value is a string, a number or a boolean, not null"),
        (with_axis(r#"{"type": "boolean", "metadata": {"": 1}}"#, storage), "axes[0].metadata: a metadata key is empty"),
        (with_axis(REGULAR, r#"{"type": "count"}"#), r#"storage.type: unknown storage type "count" (the types are int, double, weighted, mean, weighted_mean)"#),
        (with_axis(REGULAR, r#"{"type": "int", "variances": [1]}"#), r#"storage: unknown key "variances" in an int storage (its keys are type, index, values)"#),
        (
            with_axis(REGULAR, r#"{"type": "weighted", "values": [0, 1, 2, 3]}"#),
            r#"storage: a dense weighted storage needs values, variances ("variances" is missing); with only "type" it is empty"#,
        ),
        (with_axis(REGULAR, r#"{"type": "double", "values": [0, 1, 2]}"#), "storage.values: an array of shape [3] for axes of lengths [4] (flow bins included)"),
        (with_axis(REGULAR, r#"{"type": "int", "values": [0, 1.5, 2, 3]}"#), "storage.values: number 1 is 1.5, not an integer of an int storage (64-bit)"),
        (with_axis(REGULAR, r#"{"type": "double", "values": [0, 1, "2", 3]}"#), "storage.values: a string in a list of numbers of shape [4]"),
        (with_axis(REGULAR, r#"{"type": "double", "values": {"a": 1}}"#), "storage.values: an array of numbers expected (nested lists, a number, or a path in a zip file), not an object"),
        (
            format!(r#"{{"uhi_schema": 1, "axes": [{REGULAR}, {{"type": "boolean"}}], "storage": {{"type": "double", "values": [[1, 2], [3], [4, 5], [6, 7]]}}}}"#),
            "storage.values: the nested lists are not rectangular: their first elements give the shape [4, 2], but one at depth 1 is a list of 1",
        ),
        (with_axis(REGULAR, r#"{"type": "double", "index": [[0, 4]], "values": [1, 2]}"#), "storage.index: filled cell 1 has index 4 on axis 0, which has 4 cells (flow included)"),
        (with_axis(REGULAR, r#"{"type": "double", "index": [[1, 1]], "values": [1, 2]}"#), "storage.index: filled cell 1 repeats an earlier one"),
        (with_axis(REGULAR, r#"{"type": "double", "index": [1, 1], "values": [1, 2]}"#), "storage.index: an index of shape [2], not (axes = 1, filled cells)"),
        (with_axis(REGULAR, r#"{"type": "double", "index": [[1, 2]], "values": [1]}"#), "storage.values: an array of shape [1] for the 2 filled cells of the index"),
        (r#"{"uhi_schema": 1, "axes": [], "storage": {"type": "double", "index": [], "values": []}}"#.to_string(), "storage.index: a histogram without axes is always dense (no index)"),
        (r#"{"uhi_schema": 1, "axes": [], "storage": {"type": "double", "values": [1, 2]}}"#.to_string(), "storage.values: an array of shape [2] for axes of lengths [] (flow bins included)"),
    ];
    for (text, expected) in cases {
        assert_eq!(error(&text), expected, "{text}");
    }
}

#[test]
fn json_syntax_errors_come_from_serde_json() {
    let e = json::from_str("{\"uhi_schema\": 1,\n  \"axes\": [}").unwrap_err();
    assert!(matches!(e, Error::Json(_)), "{e}");
    assert_eq!(
        e.to_string(),
        "JSON syntax: expected value at line 2 column 12"
    );
    // NaN inside a string stays a string.
    let h = json::from_str(&with_axis(
        r#"{"type": "category_str", "categories": ["NaN", "-Infinity\""], "flow": false}"#,
        r#"{"type": "int"}"#,
    ))
    .unwrap();
    assert_eq!(
        h.axes[0].kind,
        AxisKind::CategoryStr {
            categories: vec!["NaN".into(), "-Infinity\"".into()],
            flow: false
        }
    );
}

#[test]
fn sparse_int_and_scalar_forms() {
    // Sparse int storage: cells 0 and 3 of 4.
    let h = json::from_str(&with_axis(
        REGULAR,
        r#"{"type": "int", "index": [[3, 0]], "values": [7, 2]}"#,
    ))
    .unwrap();
    assert_eq!(
        h.storage,
        Storage::Int {
            values: vec![2, 0, 0, 7]
        }
    );
    // Integral floats are integers, as JSON Schema counts them (uhi_schema, bins, an int storage's values);
    // integers are numbers of a double storage.
    let h = json::from_str(r#"{"uhi_schema": 1.0, "axes": [{"type": "regular", "lower": 0, "upper": 2, "bins": 2.0,
        "underflow": true, "overflow": true, "circular": false}], "storage": {"type": "double", "values": [0, 1, 2, 3]}}"#).unwrap();
    assert_eq!(
        (h.axes[0].bins(), h.storage),
        (
            2,
            Storage::Double {
                values: vec![0.0, 1.0, 2.0, 3.0]
            }
        )
    );
    let h = json::from_str(&with_axis(
        REGULAR,
        r#"{"type": "int", "values": [0.0, 1.0, 2e0, 3]}"#,
    ))
    .unwrap();
    assert_eq!(
        h.storage,
        Storage::Int {
            values: vec![0, 1, 2, 3]
        }
    );
    // A histogram without axes: a number, or a list of one.
    for values in ["4", "[4]"] {
        let h = json::from_str(&format!(r#"{{"uhi_schema": 1, "axes": [], "storage": {{"type": "double", "values": {values}}}}}"#)).unwrap();
        assert_eq!(
            (h.values(false), h.cells(true), h.storage),
            (vec![4.0], 1, Storage::Double { values: vec![4.0] })
        );
    }
}

#[test]
fn writing_checks_the_histogram_first() {
    let mut h = Histogram::zeros(vec![Axis::regular(2, 0.0, 1.0)], StorageType::Double).unwrap();
    h.storage = Storage::Double { values: vec![1.0] };
    assert_eq!(
        json::to_string(&h).unwrap_err().to_string(),
        "storage.values: 1 numbers for the 4 cells of shape [4] (flow bins included)"
    );
    h.axes[0] = Axis::variable([1.0, 0.0]);
    assert_eq!(
        json::to_string(&h).unwrap_err().to_string(),
        "axes[0].edges: the edges must increase, but edge 0 is 1 and edge 1 is 0"
    );
}

#[test]
fn non_finite_words_and_empty_objects_are_told_apart() {
    // Empty objects of the file (with and without spaces) stay objects; the words are numbers; strings are untouched.
    let text = r#"{"uhi_schema": 1, "metadata": {"a": "x\"NaN{}", "b": "Infinity", "c": "\\"}, "writer_info": { },
        "axes": [{"type": "boolean", "metadata": {}}], "storage": {"type": "double", "values": [NaN, -Infinity]}}"#;
    let h = json::from_str(text).unwrap();
    assert_eq!(
        (&h.metadata["a"], &h.metadata["b"], &h.metadata["c"]),
        (&"x\"NaN{}".into(), &"Infinity".into(), &"\\".into())
    );
    assert!(h.writer_info.is_empty() && h.axes[0].metadata.is_empty());
    let Storage::Double { values } = &h.storage else {
        panic!()
    };
    assert!(values[0].is_nan() && values[1] == f64::NEG_INFINITY);
    let h = json::from_str(&text.replace("[NaN, -Infinity]", "[Infinity, 2]")).unwrap();
    assert_eq!(
        h.storage,
        Storage::Double {
            values: vec![f64::INFINITY, 2.0]
        }
    );
    // An empty object where a number belongs is an object, not NaN.
    let e = json::from_str(&text.replace("[NaN, -Infinity]", "[{}, NaN]"))
        .unwrap_err()
        .to_string();
    assert_eq!(
        e,
        "storage.values: an object in a list of numbers of shape [2]"
    );
    let e = json::from_str(&text.replace("[NaN, -Infinity]", "[NaN, { }]"))
        .unwrap_err()
        .to_string();
    assert_eq!(
        e,
        "storage.values: an object in a list of numbers of shape [2]"
    );
    // The replacement keeps the length of the text, so a syntax error's column is the column in the file.
    let e = json::from_str("[NaN, Infinity -Infinity]")
        .unwrap_err()
        .to_string();
    assert_eq!(e, "JSON syntax: expected `,` or `]` at line 1 column 16");
}

#[test]
fn sparse_storages_fill_in_at_most_max_cells_numbers_per_file() {
    // 2^28 cells x 4 arrays: refused before anything is filled in.
    let text = r#"{"uhi_schema": 1, "axes": [{"type": "regular", "lower": 0, "upper": 1, "bins": 268435454, "underflow": true,
        "overflow": true, "circular": false}], "storage": {"type": "weighted_mean", "index": [[0]], "sum_of_weights": [1],
        "sum_of_weights_squared": [1], "values": [1], "variances": [1]}}"#;
    assert_eq!(error(text), "storage: the sparse storages of this file fill in more than 268435456 numbers (268435456 cells x 4 arrays here)");
}

/// Numbers that serde_json without `float_roundtrip` reads 1 ulp off (seen in a file hist wrote), with the bits
/// Python's `float()` gives them.
#[test]
fn numbers_are_read_correctly_rounded() {
    for (text, bits) in [
        ("1230.5934961817113", 0x4093_3a5f_bd76_8b01_u64),
        ("954.3116007441363", 0x408d_d27e_2887_ebcc),
        ("954.3116007441364", 0x408d_d27e_2887_ebcd),
        ("1230.593496181711", 0x4093_3a5f_bd76_8b00),
        // The halfway case between 1 and the next double rounds to even, and one digit more rounds up.
        (
            "1.00000000000000011102230246251565404236316680908203125",
            0x3ff0_0000_0000_0000,
        ),
        (
            "1.00000000000000011102230246251565404236316680908203126",
            0x3ff0_0000_0000_0001,
        ),
        ("2.2250738585072011e-308", 0x000f_ffff_ffff_ffff),
        ("4.9e-324", 1),
        ("1.7976931348623157e308", 0x7fef_ffff_ffff_ffff),
    ] {
        let h = json::from_str(&with_axis(
            REGULAR,
            &format!(r#"{{"type": "double", "values": [{text}, 0, 0, 0]}}"#),
        ))
        .unwrap();
        let Storage::Double { values } = &h.storage else {
            panic!()
        };
        assert_eq!(values[0].to_bits(), bits, "{text}");
        let h = json::from_str(&format!(
            r#"{{"uhi_schema": 1, "metadata": {{"x": {text}}}, "axes": [{{"type": "variable", "edges": [-1e308, {text}],
                "underflow": false, "overflow": false, "circular": false}}], "storage": {{"type": "int"}}}}"#
        ))
        .unwrap();
        assert_eq!(
            h.metadata["x"],
            MetadataValue::Float(f64::from_bits(bits)),
            "{text}"
        );
        assert_eq!(h.axes[0].edges().unwrap()[1].to_bits(), bits, "{text}");
    }
}

/// Every finite f64 written by `to_string` is read back by `from_str` as the same bits: pseudo-random bit patterns
/// (every exponent, subnormals), and the extremes, in a storage, the bounds of a regular axis, edges and metadata.
#[test]
fn written_numbers_read_back_bit_for_bit() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut numbers = vec![
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::MAX,
        f64::MIN,
        f64::EPSILON,
        0.1,
        1.0 / 3.0,
        123_456_789_012_345_680.0,
    ];
    while numbers.len() < 200_000 {
        let x = f64::from_bits(next());
        if x.is_finite() {
            numbers.push(x);
        }
        // Subnormals, which random bits rarely give.
        numbers.push(f64::from_bits((next() >> 12) | (next() & (1 << 63))));
    }
    let n = numbers.len();
    let h = Histogram::new(
        vec![Axis::new(AxisKind::Regular {
            bins: n - 2,
            lower: -1.0,
            upper: 1.0,
            underflow: true,
            overflow: true,
            circular: false,
        })],
        Storage::Double {
            values: numbers.clone(),
        },
    )
    .unwrap();
    let back = json::from_str(&json::to_string(&h).unwrap()).unwrap();
    let Storage::Double { values } = &back.storage else {
        panic!()
    };
    let differ = values
        .iter()
        .zip(&numbers)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differ, 0, "{differ} of {n} numbers read back differently");
    // Bounds, edges and metadata go through the same writer and reader.
    for pair in numbers.chunks(2).take(5000) {
        let (a, b) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
        if a == b {
            continue;
        }
        let h = Histogram::new(
            vec![
                Axis::new(AxisKind::Regular {
                    bins: 1,
                    lower: a,
                    upper: b,
                    underflow: false,
                    overflow: false,
                    circular: false,
                }),
                Axis::variable([a, b]),
            ],
            Storage::Empty(StorageType::Double),
        )
        .unwrap()
        .with_metadata("x", a);
        let back = json::from_str(&json::to_string(&h).unwrap()).unwrap();
        assert_eq!(back.axes[0].kind, h.axes[0].kind);
        assert_eq!(
            back.axes[1]
                .edges()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            [a.to_bits(), b.to_bits()]
        );
        assert_eq!(back.metadata["x"], MetadataValue::Float(a));
    }
}

/// boost-histogram's Integer axis: its bounds are written as JSON integers, which `axis.Integer` needs; any other
/// regular axis's as floats.
#[test]
fn integer_axes_have_integer_bounds() {
    let axes = |h: &Histogram| {
        let text = json::to_string(h).unwrap();
        let start = text.find("\"axes\":").unwrap();
        text[start..text.find(",\"storage\"").unwrap()].to_string()
    };
    let h = Histogram::zeros(vec![Axis::integer(-2, 3)], StorageType::Int).unwrap();
    assert_eq!(
        axes(&h),
        r#""axes":[{"type":"regular","lower":-2,"upper":3,"bins":5,"underflow":true,"overflow":true,"circular":false,"writer_info":{"boost-histogram":{"orig_type":"Integer"}}}]"#
    );
    assert_eq!(h.axes[0].integer_bounds(), Some((-2, 3)));
    assert_eq!(h.axes[0].edges().unwrap(), [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]);
    // Read back: the same axis, the bounds as f64.
    assert_eq!(
        json::from_str(&json::to_string(&h).unwrap()).unwrap().axes,
        h.axes
    );
    // The extremes of i32.
    let h = Histogram::zeros(
        vec![
            Axis::integer(i32::MAX - 1, i32::MAX),
            Axis::integer(i32::MIN, i32::MIN + 2),
        ],
        StorageType::Int,
    )
    .unwrap();
    assert!(axes(&h).contains(r#""lower":2147483646,"upper":2147483647,"bins":1"#));
    assert!(axes(&h).contains(r#""lower":-2147483648,"upper":-2147483646,"bins":2"#));
    // Without the mark, or with bounds that are not whole, the bounds are floats.
    let h = Histogram::zeros(vec![Axis::regular(5, -2.0, 3.0)], StorageType::Int).unwrap();
    assert!(axes(&h).contains(r#""lower":-2.0,"upper":3.0"#));
    let mut axis = Axis::integer(0, 2);
    axis.kind = AxisKind::Regular {
        bins: 2,
        lower: 0.5,
        upper: 2.5,
        underflow: true,
        overflow: true,
        circular: false,
    };
    let h = Histogram::zeros(vec![axis], StorageType::Int).unwrap();
    assert!(axes(&h).contains(r#""lower":0.5,"upper":2.5"#));
    // Marked, but bins is not upper - lower: floats (boost-histogram refuses it either way).
    let mut axis = Axis::integer(0, 2);
    axis.kind = AxisKind::Regular {
        bins: 4,
        lower: 0.0,
        upper: 2.0,
        underflow: true,
        overflow: true,
        circular: false,
    };
    assert_eq!(axis.integer_bounds(), None);
    // An empty Integer axis (upper == lower, matching boost-histogram's unfilled growing Integer) is valid and
    // serializes integer bounds; reversed Integer (upper < lower) and non-Integer 0-bin regular axes are refused.
    let h = Histogram::zeros(vec![Axis::integer(3, 3)], StorageType::Int).unwrap();
    assert!(axes(&h).contains(r#""lower":3,"upper":3,"bins":0"#));
    assert_eq!(json::from_str(&json::to_string(&h).unwrap()).unwrap(), h);
    assert!(Histogram::zeros(vec![Axis::integer(5, 3)], StorageType::Int).is_err());
    assert!(Histogram::zeros(vec![Axis::regular(0, 0.0, 1.0)], StorageType::Int).is_err());
}

fn same_storage_bits(a: &Storage, b: &Storage) -> bool {
    let (x, y) = (a.arrays(), b.arrays());
    a.storage_type() == b.storage_type()
        && x.len() == y.len()
        && x.iter().zip(&y).all(|((k1, a1), (k2, a2))| {
            k1 == k2
                && match (a1, a2) {
                    (hep_hist::ArrayRef::Int(p), hep_hist::ArrayRef::Int(q)) => p == q,
                    (hep_hist::ArrayRef::Float(p), hep_hist::ArrayRef::Float(q)) => {
                        p.len() == q.len()
                            && p.iter().zip(q.iter()).all(|(u, v)| {
                                u.to_bits() == v.to_bits() || (u.is_nan() && v.is_nan())
                            })
                    }
                    _ => false,
                }
        })
}

fn assert_same_histogram(a: &Histogram, b: &Histogram) {
    assert_eq!(
        (&a.axes, &a.metadata, &a.writer_info),
        (&b.axes, &b.metadata, &b.writer_info)
    );
    assert!(
        same_storage_bits(&a.storage, &b.storage),
        "left={:?}\nright={:?}",
        a.storage,
        b.storage
    );
}

#[test]
fn multidimensional_zero_extent_round_trip() {
    let empty_str = || {
        Axis::new(AxisKind::CategoryStr {
            categories: vec![],
            flow: false,
        })
    };
    let empty_int = || {
        Axis::new(AxisKind::CategoryInt {
            categories: vec![],
            flow: false,
        })
    };
    let len5 = || Axis::regular(3, 0.0, 3.0);
    let len2 = || Axis::boolean();
    let len3 = || Axis::regular(1, 0.0, 1.0);
    let len4 = || Axis::regular(2, 0.0, 2.0);

    let cases: [(&str, Vec<Axis>, &str, &str); 5] = [
        ("[0, 5]", vec![empty_str(), len5()], "[]", "[[],[]]"),
        (
            "[2, 0, 5]",
            vec![len2(), empty_int(), len5()],
            "[[],[]]",
            "[[],[],[]]",
        ),
        ("[0, 0]", vec![empty_str(), empty_int()], "[]", "[[],[]]"),
        (
            "[5, 0]",
            vec![len5(), empty_str()],
            "[[],[],[],[],[]]",
            "[[],[]]",
        ),
        (
            "[2, 3, 0, 4]",
            vec![len2(), len3(), empty_str(), len4()],
            "[[[],[],[]],[[],[],[]]]",
            "[[],[],[],[]]",
        ),
    ];
    for (label, axes, expected_dense, expected_sparse_index) in cases {
        for storage_type in [
            StorageType::Int,
            StorageType::Double,
            StorageType::Weighted,
            StorageType::Mean,
            StorageType::WeightedMean,
        ] {
            let h = Histogram::zeros(axes.clone(), storage_type).unwrap();
            let text = json::to_string(&h).unwrap();
            assert!(
                text.contains(&format!("\"values\":{expected_dense}")),
                "{label} {storage_type:?}: {text}"
            );
            assert_eq!(
                json::from_str(&text).unwrap(),
                h,
                "dense {label} {storage_type:?}"
            );

            let sparse = json::to_string_sparse(&h).unwrap();
            assert!(
                sparse.contains(&format!("\"index\":{expected_sparse_index}")),
                "sparse {label}: {sparse}"
            );
            assert_eq!(
                json::from_str(&sparse).unwrap(),
                h,
                "sparse {label} {storage_type:?}"
            );
        }
        let empty = Histogram::new(axes, Storage::Empty(StorageType::Double)).unwrap();
        assert_eq!(
            json::from_str(&json::to_string(&empty).unwrap()).unwrap(),
            empty
        );
    }

    // Wrong inline shapes for zero-extent axes are still refused.
    let bad_0_5 = r#"{"uhi_schema": 1, "axes": [{"type": "category_str", "categories": [], "flow": false}, {"type": "regular", "lower": 0, "upper": 3, "bins": 3, "underflow": true, "overflow": true, "circular": false}], "storage": {"type": "double", "values": VAL}}"#;
    for bad in ["[[], []]", "[[]]", "[1, 2]"] {
        assert!(
            json::from_str(&bad_0_5.replace("VAL", bad)).is_err(),
            "[0, 5] accepted {bad}"
        );
    }
    let bad_2_0_5 = r#"{"uhi_schema": 1, "axes": [{"type": "boolean"}, {"type": "category_int", "categories": [], "flow": false}, {"type": "regular", "lower": 0, "upper": 3, "bins": 3, "underflow": true, "overflow": true, "circular": false}], "storage": {"type": "double", "values": VAL}}"#;
    for bad in ["[]", "[[], [], []]", "[[1], [2]]", "[[[]], [[]]]"] {
        assert!(
            json::from_str(&bad_2_0_5.replace("VAL", bad)).is_err(),
            "[2, 0, 5] accepted {bad}"
        );
    }
}

#[test]
fn non_object_json_says_object_expected() {
    for (text, kind) in [
        ("[1, 2]", "a list"),
        ("null", "null"),
        ("42", "a number"),
        ("\"hi\"", "a string"),
        ("true", "a boolean"),
    ] {
        let expected = format!("an object expected, not {kind}");
        assert_eq!(
            json::from_str(text).unwrap_err().to_string(),
            expected,
            "from_str({text})"
        );
        assert_eq!(
            json::from_str_named(text).unwrap_err().to_string(),
            expected,
            "from_str_named({text})"
        );
        assert_eq!(
            json::read_str(text).unwrap_err().to_string(),
            expected,
            "read_str({text})"
        );
    }
    assert_eq!(
        json::from_str("{}").unwrap_err().to_string(),
        "this file holds named histograms (no uhi_schema at the top): read it with from_str_named"
    );
    assert_eq!(
        json::read_str("{}").unwrap(),
        json::JsonFile::Named(std::collections::BTreeMap::new())
    );
}

#[test]
fn sparse_int_reports_sparse_index_and_accepts_integral_floats() {
    // Integral floats in a sparse int storage convert cleanly.
    let h = json::from_str(&with_axis(
        REGULAR,
        r#"{"type": "int", "index": [[3, 0]], "values": [7.0, 2.0]}"#,
    ))
    .unwrap();
    assert_eq!(
        h.storage,
        Storage::Int {
            values: vec![2, 0, 0, 7]
        }
    );
    // Invalid float reports its sparse entry index k, NOT its dense cell position.
    assert_eq!(
        error(&with_axis(
            REGULAR,
            r#"{"type": "int", "index": [[3, 0]], "values": [7.5, 2]}"#
        )),
        "storage.values: number 0 is 7.5, not an integer of an int storage (64-bit)"
    );
    assert_eq!(
        error(&with_axis(
            REGULAR,
            r#"{"type": "int", "index": [[3, 0]], "values": [7, 2.5]}"#
        )),
        "storage.values: number 1 is 2.5, not an integer of an int storage (64-bit)"
    );
}

#[test]
fn mixed_large_integers_and_floats_keep_precision_and_neg_zero() {
    const BIG: i64 = 9_007_199_254_740_993; // 2^53 + 1
    for (vals, expected) in [
        ("[9007199254740993, 0.0, 0, 0]", vec![BIG, 0, 0, 0]),
        ("[0.0, 9007199254740993, 0, 0]", vec![0, BIG, 0, 0]),
        ("[9007199254740993, -0.0, 0, 0]", vec![BIG, 0, 0, 0]),
        ("[-0.0, 9007199254740993, 0, 0]", vec![0, BIG, 0, 0]),
        (
            "[9223372036854775807, 0.0, 0.0, -9223372036854775808]",
            vec![i64::MAX, 0, 0, i64::MIN],
        ),
        (
            "[0.0, 9223372036854775807, -9223372036854775808, 0.0]",
            vec![0, i64::MAX, i64::MIN, 0],
        ),
    ] {
        let h = json::from_str(&with_axis(
            REGULAR,
            &format!(r#"{{"type": "int", "values": {vals}}}"#),
        ))
        .unwrap();
        assert_eq!(h.storage, Storage::Int { values: expected }, "{vals}");
    }
    // 2D nested arrays preserve >2^53 integers across rows too.
    for (vals, expected) in [
        (
            "[[9007199254740993, 0.0], [0.0, -9007199254740993]]",
            vec![BIG, 0, 0, -BIG],
        ),
        ("[[0.0, 1.0], [9007199254740993, 2.0]]", vec![0, 1, BIG, 2]),
    ] {
        let text = format!(
            r#"{{"uhi_schema": 1, "axes": [{{"type": "boolean"}}, {{"type": "boolean"}}], "storage": {{"type": "int", "values": {vals}}}}}"#
        );
        let h = json::from_str(&text).unwrap();
        assert_eq!(h.storage, Storage::Int { values: expected }, "{vals}");
    }
    // category_int preserves >2^53 integers mixed with 0.0 and -0.0.
    for (cats, expected) in [
        ("[9007199254740993, 0.0]", vec![BIG, 0]),
        ("[0.0, 9007199254740993]", vec![0, BIG]),
        ("[9007199254740993, -0.0]", vec![BIG, 0]),
    ] {
        let h = json::from_str(&with_axis(
            &format!(r#"{{"type": "category_int", "categories": {cats}, "flow": false}}"#),
            r#"{"type": "int"}"#,
        ))
        .unwrap();
        assert_eq!(
            h.axes[0].kind,
            AxisKind::CategoryInt {
                categories: expected,
                flow: false
            },
            "{cats}"
        );
    }
    // Normal float arrays still preserve -0.0 bit-exact when mixed with integers.
    for (vals, neg_pos) in [("[1, -0.0, 2, 3]", 1usize), ("[-0.0, 1, 2, 3]", 0usize)] {
        let h = json::from_str(&with_axis(
            REGULAR,
            &format!(r#"{{"type": "double", "values": {vals}}}"#),
        ))
        .unwrap();
        let Storage::Double { values } = &h.storage else {
            panic!()
        };
        assert_eq!(values[neg_pos].to_bits(), (-0.0_f64).to_bits(), "{vals}");
    }
    let h = json::from_str(
        r#"{"uhi_schema": 1, "axes": [{"type": "boolean"}, {"type": "boolean"}], "storage": {"type": "double", "values": [[1, 2], [3, -0.0]]}}"#,
    )
    .unwrap();
    let Storage::Double { values } = &h.storage else {
        panic!()
    };
    assert_eq!(values[3].to_bits(), (-0.0_f64).to_bits());
    // Non-integral float mixed with >2^53 int in an int storage is still rejected.
    assert_eq!(
        error(&with_axis(
            REGULAR,
            r#"{"type": "int", "values": [1, 0.5, 9007199254740993, 0]}"#
        )),
        "storage.values: number 1 is 0.5, not an integer of an int storage (64-bit)"
    );
}

#[test]
fn auto_detecting_json_file_reader() {
    let h1 = Histogram::new(
        vec![Axis::regular(2, 0.0, 1.0)],
        Storage::Int {
            values: vec![0, 3, 4, 0],
        },
    )
    .unwrap();
    let h2 = Histogram::new(
        vec![Axis::boolean()],
        Storage::Double {
            values: vec![1.5, 2.5],
        },
    )
    .unwrap();
    let single_text = json::to_string(&h1).unwrap();
    let named_text = json::to_string_named([("a", &h1), ("b", &h2)]).unwrap();
    let expected_named = std::collections::BTreeMap::from([
        ("a".to_string(), h1.clone()),
        ("b".to_string(), h2.clone()),
    ]);

    // read_str / JsonFile::from_str / str::parse
    assert_eq!(
        json::read_str(&single_text).unwrap(),
        json::JsonFile::Single(h1.clone())
    );
    assert_eq!(
        json::JsonFile::from_str(&single_text).unwrap(),
        json::JsonFile::Single(h1.clone())
    );
    assert_eq!(
        single_text.parse::<json::JsonFile>().unwrap(),
        json::JsonFile::Single(h1.clone())
    );
    assert_eq!(
        json::read_str(&named_text).unwrap(),
        json::JsonFile::Named(expected_named.clone())
    );
    assert_eq!(
        json::JsonFile::from_str(&named_text).unwrap(),
        json::JsonFile::Named(expected_named.clone())
    );
    assert_eq!(
        named_text.parse::<json::JsonFile>().unwrap(),
        json::JsonFile::Named(expected_named.clone())
    );

    // read_reader / JsonFile::from_reader
    assert_eq!(
        json::read_reader(single_text.as_bytes()).unwrap(),
        json::JsonFile::Single(h1.clone())
    );
    assert_eq!(
        json::JsonFile::from_reader(named_text.as_bytes()).unwrap(),
        json::JsonFile::Named(expected_named.clone())
    );

    // read_any_file / JsonFile::read_file
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let p_single = tmp.join("hep-hist-json-any-single.json");
    let p_named = tmp.join("hep-hist-json-any-named.json");
    json::write_file(&p_single, &h1).unwrap();
    json::write_file_named(&p_named, [("a", &h1), ("b", &h2)]).unwrap();
    assert_eq!(
        json::read_any_file(&p_single).unwrap(),
        json::JsonFile::Single(h1)
    );
    assert_eq!(
        json::JsonFile::read_file(&p_named).unwrap(),
        json::JsonFile::Named(expected_named)
    );
}

#[test]
fn pretty_writer_reader_and_file_helpers() {
    let h = Histogram::new(
        vec![
            Axis::integer(-2, 1).with_metadata("label", "a:b,c{d}[e]\"\\"),
            Axis::new(AxisKind::CategoryStr {
                categories: vec!["x".into()],
                flow: false,
            }),
        ],
        Storage::Weighted {
            values: vec![0.0, -0.0, 1.5, 0.0, 2.0],
            variances: vec![0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.25],
        },
    )
    .unwrap()
    .with_metadata("note", "line1\nline2");

    // Pretty single
    let pretty = json::to_string_pretty(&h).unwrap();
    assert!(pretty.starts_with("{\n  \"uhi_schema\": 1,\n"), "{pretty}");
    assert!(
        pretty.contains("      \"lower\": -2,\n      \"upper\": 1,\n"),
        "{pretty}"
    );
    assert!(
        pretty.contains("\"label\": \"a:b,c{d}[e]\\\"\\\\\""),
        "{pretty}"
    );
    assert!(
        pretty.contains("NaN")
            && pretty.contains("Infinity")
            && pretty.contains("-Infinity")
            && pretty.contains("-0.0"),
        "{pretty}"
    );
    assert_same_histogram(&json::from_str(&pretty).unwrap(), &h);

    // Pretty named (including empty named map)
    assert_eq!(json::to_string_named_pretty::<&str>([]).unwrap(), "{}");
    let pretty_named = json::to_string_named_pretty([("first", &h)]).unwrap();
    assert!(
        pretty_named.starts_with("{\n  \"first\": {\n    \"uhi_schema\": 1,\n"),
        "{pretty_named}"
    );
    let back_named = json::from_str_named(&pretty_named).unwrap();
    assert_eq!(back_named.len(), 1);
    assert_same_histogram(&back_named["first"], &h);

    // Combined sparse + pretty via WriteOptions
    let opts = json::WriteOptions::new()
        .with_sparse(true)
        .with_pretty(true);
    let sp_pretty = json::to_string_with(&h, &opts).unwrap();
    assert!(sp_pretty.contains("\"index\": [\n"), "{sp_pretty}");
    let back_sp = json::from_str(&sp_pretty).unwrap();
    // Note: cell 1 has (-0.0, NaN), where variances is NaN != 0 so kept with -0.0; cell 0 is (0, 0) omitted -> restored as (0, 0).
    assert_same_histogram(&back_sp, &h);

    // to_writer / to_writer_with / to_writer_named / to_writer_named_with & from_reader / from_reader_named
    let mut buf = Vec::new();
    json::to_writer(&mut buf, &h).unwrap();
    assert_same_histogram(&json::from_reader(buf.as_slice()).unwrap(), &h);

    buf.clear();
    json::to_writer_with(&mut buf, &h, &opts).unwrap();
    assert_eq!(String::from_utf8(buf.clone()).unwrap(), sp_pretty);

    buf.clear();
    json::to_writer_named(&mut buf, [("h", &h)]).unwrap();
    assert_same_histogram(&json::from_reader_named(buf.as_slice()).unwrap()["h"], &h);

    buf.clear();
    json::to_writer_named_with(&mut buf, [("h", &h)], &opts).unwrap();
    assert_same_histogram(&json::from_reader_named(buf.as_slice()).unwrap()["h"], &h);

    // write_file / write_file_with / write_file_named / write_file_named_with & read_file / read_file_named
    let tmp = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let p1 = tmp.join("hep-hist-json-single.json");
    let p2 = tmp.join("hep-hist-json-single-opts.json");
    let p3 = tmp.join("hep-hist-json-named.json");
    let p4 = tmp.join("hep-hist-json-named-opts.json");
    json::write_file(&p1, &h).unwrap();
    assert_same_histogram(&json::read_file(&p1).unwrap(), &h);
    json::write_file_with(&p2, &h, &opts).unwrap();
    assert_same_histogram(&json::read_file(&p2).unwrap(), &h);
    json::write_file_named(&p3, [("h", &h)]).unwrap();
    assert_same_histogram(&json::read_file_named(&p3).unwrap()["h"], &h);
    json::write_file_named_with(&p4, [("h", &h)], &opts).unwrap();
    assert_same_histogram(&json::read_file_named(&p4).unwrap()["h"], &h);

    // Invalid histogram fails write_file without creating the file.
    let mut invalid_h = h.clone();
    invalid_h.storage = Storage::Int { values: vec![1] };
    let p_bad = tmp.join("hep-hist-json-should-not-exist.json");
    let _ = std::fs::remove_file(&p_bad);
    assert!(json::write_file(&p_bad, &invalid_h).is_err());
    assert!(!p_bad.exists());
}

#[test]
fn sparse_writing_all_storages_and_dimensions() {
    // 1. All 5 storage types in 1D, 2D, and 3D (sparse data + all-zero histograms).
    let dims: [(Vec<Axis>, &str); 3] = [
        (vec![Axis::regular(4, 0.0, 4.0)], "[[]]"),
        (
            vec![
                Axis::regular(2, 0.0, 2.0),
                Axis::new(AxisKind::CategoryStr {
                    categories: vec!["a".into(), "b".into()],
                    flow: true,
                }),
            ],
            "[[],[]]",
        ),
        (
            vec![
                Axis::boolean(),
                Axis::regular(1, 0.0, 1.0),
                Axis::variable([0.0, 1.0, 2.0]),
            ],
            "[[],[],[]]",
        ),
    ];
    for (axes, empty_index) in &dims {
        let cells: usize = axes.iter().map(Axis::extent).product();
        // All-zero histograms for all 5 storage types (WeightedMean has all-NaN variances).
        for st in [
            StorageType::Int,
            StorageType::Double,
            StorageType::Weighted,
            StorageType::Mean,
            StorageType::WeightedMean,
        ] {
            let z = Histogram::zeros(axes.clone(), st).unwrap();
            let text = json::to_string_sparse(&z).unwrap();
            assert!(
                text.contains(&format!("\"index\":{empty_index}")),
                "{st:?} dim={}: {text}",
                axes.len()
            );
            assert!(text.contains("\"values\":[]"), "{st:?}: {text}");
            assert_same_histogram(&json::from_str(&text).unwrap(), &z);
        }

        // Sparse populated cases for all 5 storage types.
        let mut int_vals = vec![0i64; cells];
        int_vals[0] = i64::MAX;
        int_vals[cells / 2] = -7;
        int_vals[cells - 1] = i64::MIN;

        let mut dbl_vals = vec![0.0; cells];
        dbl_vals[1] = f64::NAN;
        dbl_vals[2] = f64::INFINITY;
        dbl_vals[cells - 1] = f64::NEG_INFINITY;

        // Weighted: one cell has only variance nonzero, another only value nonzero.
        let mut w_vals = vec![0.0; cells];
        let mut w_vars = vec![0.0; cells];
        w_vals[1] = 3.5;
        w_vars[cells - 2] = 0.25;

        // Mean: separate cells with only counts, only values, or only variances nonzero.
        let mut m_counts = vec![0.0; cells];
        let mut m_vals = vec![0.0; cells];
        let mut m_vars = vec![0.0; cells];
        m_counts[0] = 1.0;
        m_vals[2] = 4.0;
        m_vars[cells - 1] = 0.5;

        // WeightedMean: empty (0,0,0,NaN) omitted; 1-fill (2,4,5,NaN) kept; multi-fill (2,2,2,2) kept; (0,0,0,0.0) kept!
        let mut wm_w = vec![0.0; cells];
        let mut wm_w2 = vec![0.0; cells];
        let mut wm_vals = vec![0.0; cells];
        let mut wm_vars = vec![f64::NAN; cells];
        wm_w[0] = 2.0;
        wm_w2[0] = 4.0;
        wm_vals[0] = 5.0;
        wm_w[2] = 2.0;
        wm_w2[2] = 2.0;
        wm_vals[2] = 2.0;
        wm_vars[2] = 2.0;
        wm_vars[cells - 1] = 0.0;

        for storage in [
            Storage::Int { values: int_vals },
            Storage::Double { values: dbl_vals },
            Storage::Weighted {
                values: w_vals,
                variances: w_vars,
            },
            Storage::Mean {
                counts: m_counts,
                values: m_vals,
                variances: m_vars,
            },
            Storage::WeightedMean {
                sum_of_weights: wm_w,
                sum_of_weights_squared: wm_w2,
                values: wm_vals,
                variances: wm_vars,
            },
        ] {
            let h = Histogram::new(axes.clone(), storage).unwrap();
            let text = json::to_string_sparse(&h).unwrap();
            assert!(text.contains("\"index\":"), "{text}");
            let back = json::from_str(&text).unwrap();
            assert_same_histogram(&back, &h);
        }
    }

    // 2. Scalar histogram stays dense (no "index").
    let scalar = Histogram::new(vec![], Storage::Double { values: vec![4.5] }).unwrap();
    let scalar_text = json::to_string_sparse(&scalar).unwrap();
    assert!(!scalar_text.contains("\"index\""), "{scalar_text}");
    assert!(
        scalar_text.ends_with(r#""storage":{"type":"double","values":4.5}}"#),
        "{scalar_text}"
    );
    assert_eq!(json::from_str(&scalar_text).unwrap(), scalar);

    // 3. Empty storage stays empty (only "type", no "index").
    let empty = Histogram::new(
        vec![Axis::regular(3, 0.0, 1.0)],
        Storage::Empty(StorageType::WeightedMean),
    )
    .unwrap();
    let empty_text = json::to_string_sparse(&empty).unwrap();
    assert!(!empty_text.contains("\"index\""), "{empty_text}");
    assert!(
        empty_text.ends_with(r#""storage":{"type":"weighted_mean"}}"#),
        "{empty_text}"
    );
    assert_eq!(json::from_str(&empty_text).unwrap(), empty);

    // 4. Double storage omits -0.0 just like NumPy (-0.0 != 0 is False), while keeping NaN.
    let neg_zero = Histogram::new(
        vec![Axis::regular(2, 0.0, 2.0)],
        Storage::Double {
            values: vec![0.0, -0.0, f64::NAN, 0.0],
        },
    )
    .unwrap();
    let nz_text = json::to_string_sparse(&neg_zero).unwrap();
    assert!(
        nz_text.contains(r#""index":[[2]],"values":[NaN]"#),
        "{nz_text}"
    );

    // 5. Matches Python uhi.io.to_sparse fixture (tests/vectors/python/sparse.json).
    let py_sparse = std::fs::read_to_string(format!(
        "{}/tests/vectors/python/sparse.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let hists = json::from_str_named(&py_sparse).unwrap();
    let rewritten =
        json::to_string_named_sparse(hists.iter().map(|(k, v)| (k.as_str(), v))).unwrap();
    assert!(
        rewritten.contains(r#""index":[[1,2,3],[0,1,2]],"values":[2.0,3.0,4.0]"#),
        "{rewritten}"
    );
    assert!(
        rewritten.contains(r#""index":[[0,1]],"sum_of_weights":[2.0,2.0],"sum_of_weights_squared":[2.0,4.0],"values":[2.0,5.0],"variances":[2.0,NaN]"#),
        "{rewritten}"
    );
    let back = json::from_str_named(&rewritten).unwrap();
    assert_eq!(
        back.keys().collect::<Vec<_>>(),
        hists.keys().collect::<Vec<_>>()
    );
    for (k, h) in &hists {
        assert_same_histogram(&back[k], h);
    }
}

/// Python's words `NaN` and `Infinity` need a pass over the text before it is parsed, which a text without them does
/// not get: one that has them only inside strings, or in one more metadata value, reads the same.
#[test]
fn texts_with_and_without_non_finite_words_read_the_same() {
    let text = |more: &str| {
        format!(
            r#"{{"uhi_schema":1,"metadata":{{"title":"a \"b\" \\ \u00e9\ud83d\ude00 \n","n":-0.0,"i":9007199254740993{more}}},
            "axes":[{{"type":"category_str","categories":["x","\u0078y",""],"flow":true}}],
            "storage":{{"type":"double","values":[0.1,1e-320,1.7976931348623157e308,123456789012345678901234567890]}}}}"#
        )
    };
    let plain = json::from_str(&text("")).unwrap();
    for (more, key, value) in [
        (r#","z":"NaN""#, "z", "NaN".into()),
        (r#","z":"-Infinity\\""#, "z", "-Infinity\\".into()),
        (r#","NaN":"\"NaN""#, "NaN", "\"NaN".into()),
        (r#","z":Infinity"#, "z", MetadataValue::from(f64::INFINITY)),
        (r#","z":-Infinity"#, "z", f64::NEG_INFINITY.into()),
    ] {
        let mut h = json::from_str(&text(more)).unwrap();
        assert_eq!(h.metadata.remove(key), Some(value), "{more}");
        assert_same_histogram(&h, &plain);
        assert_eq!(h.metadata, plain.metadata);
    }
    // What is wrong is wrong in both, and close to a word is not one.
    for bad in [
        "nan",
        "NaNs",
        "+Infinity",
        "- Infinity",
        "Infinit",
        "-NaN",
        "1NaN",
        "NaN1",
        "NaN NaN",
    ] {
        let e = json::from_str(&text(&format!(r#","z":{bad}"#))).unwrap_err();
        assert!(matches!(e, Error::Json(_)), "{bad}: {e:?}");
    }
    for more in ["", r#","z":NaN"#] {
        let whole = text(more);
        for cut in [1, 10, whole.len() / 2, whole.len() - 1] {
            let e = json::from_str(&whole[..cut]).unwrap_err();
            assert!(matches!(e, Error::Json(_)), "{e:?}");
        }
        let e = json::from_str(&format!("{whole} x")).unwrap_err();
        assert!(e.to_string().contains("trailing characters"), "{e}");
    }
}

/// Indented text differs from the compact one only in white space between its parts: strings that look like JSON,
/// with quotes, backslashes and line ends, are not touched.
#[test]
fn indented_text_keeps_strings_that_look_like_json() {
    let hostile = [
        r#"{"a": [1, 2], "b": {}}"#,
        "[]{},:\"",
        "\\",
        "\\\"",
        "ends in a backslash\\",
        "line\nend\ttab\u{0}\u{1f}\u{7f}",
        "\u{e9}\u{2028}\u{1f600}",
        "",
    ];
    let mut h = Histogram::new(
        vec![Axis::new(AxisKind::CategoryStr {
            categories: hostile.iter().map(|s| s.to_string()).collect(),
            flow: false,
        })],
        Storage::Int {
            values: vec![1; hostile.len()],
        },
    )
    .unwrap();
    for text in hostile.iter().filter(|s| !s.is_empty()) {
        h = h.with_metadata(text, *text);
        h.axes[0] = h.axes[0].clone().with_metadata(text, *text);
    }
    let compact = json::to_string(&h).unwrap();
    let options = json::WriteOptions::new().with_pretty(true);
    let pretty = json::to_string_with(&h, &options).unwrap();
    assert_ne!(pretty, compact);
    assert_eq!(json::from_str(&compact).unwrap(), h);
    assert_eq!(json::from_str(&pretty).unwrap(), h);
    assert_eq!(without_space(&pretty), without_space(&compact));
}

/// JSON text without the white space outside its strings.
fn without_space(text: &str) -> String {
    let (mut in_string, mut escaped) = (false, false);
    let keep = |c: &char| {
        if in_string {
            in_string = escaped || *c != '"';
            escaped = !escaped && *c == '\\';
            return true;
        }
        in_string = *c == '"';
        !c.is_ascii_whitespace()
    };
    text.chars().filter(keep).collect()
}
