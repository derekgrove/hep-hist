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
    let c = Axis::new(AxisKind::CategoryStr { categories: vec!["a\"b".into()], flow: false });
    let h = Histogram::new(vec![x, c], Storage::Weighted { values: vec![0.5, 1.0, -0.0, 1e20], variances: vec![0.25, f64::INFINITY, 1e-7, f64::NAN] })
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
    assert_eq!((&back.axes, &back.metadata, &back.writer_info), (&h.axes, &h.metadata, &h.writer_info));
    let Storage::Weighted { values, variances } = &back.storage else { panic!() };
    assert_eq!(values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), [0.5f64, 1.0, -0.0, 1e20].map(f64::to_bits));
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
    assert_eq!(h.axes[0].kind, AxisKind::Variable { edges: vec![0.0, 1.0, 1.5], underflow: false, overflow: true, circular: true });
    assert_eq!(h.axes[1].kind, AxisKind::CategoryInt { categories: vec![5, -2], flow: true });
    assert_eq!(h.axes[1].writer_info["lib"]["k"], MetadataValue::Integer(1));
    assert_eq!((h.axes[2].kind.clone(), h.axes[2].bins(), h.axes[2].extent()), (AxisKind::Boolean, 2, 2));
    assert_eq!(h.storage, Storage::Empty(StorageType::Int));
    assert_eq!(h.shape(true), [3, 3, 2]);
    assert_eq!(h.shape(false), [2, 2, 2]);
    let m = &h.metadata;
    assert_eq!((&m["s"], &m["i"], &m["f"], &m["b"]), (&"x".into(), &MetadataValue::Integer(-4), &MetadataValue::Float(2.5), &MetadataValue::Bool(false)));
    // An integer beyond i64 is kept as the nearest f64.
    assert_eq!(m["big"], MetadataValue::Float(18446744073709551615.0));
}

#[test]
fn named_and_single_files_are_told_apart() {
    let one = with_axis(REGULAR, r#"{"type": "double"}"#);
    let named = format!(r#"{{"a": {one}, "b/c": {one}}}"#);
    let read = json::from_str_named(&named).unwrap();
    assert_eq!(read.keys().collect::<Vec<_>>(), ["a", "b/c"]);
    assert_eq!(error(&named), "this file holds named histograms (no uhi_schema at the top): read it with from_str_named");
    assert_eq!(json::from_str_named(&one).unwrap_err().to_string(), "this file holds one histogram (uhi_schema at the top): read it with from_str");
    // An error inside a named histogram names it.
    let bad = format!(r#"{{"a": {}}}"#, with_axis(REGULAR, r#"{"type": "double", "values": [1, 2]}"#));
    assert_eq!(
        json::from_str_named(&bad).unwrap_err().to_string(),
        r#"["a"].storage.values: an array of shape [2] for axes of lengths [4] (flow bins included)"#
    );
    // Writing: names are unique, not empty and not uhi_schema.
    let h = json::from_str(&one).unwrap();
    assert_eq!(json::to_string_named([("x", &h), ("x", &h)]).unwrap_err().to_string(), r#"the name "x" is given twice"#);
    assert_eq!(json::to_string_named([("uhi_schema", &h)]).unwrap_err().to_string(), r#""uhi_schema" cannot name a histogram"#);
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
            "axes: axes of lengths [1099511627778] (flow bins included) make more than 268435456 cells",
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
    assert_eq!(e.to_string(), "JSON syntax: expected value at line 2 column 12");
    // NaN inside a string stays a string.
    let h = json::from_str(&with_axis(r#"{"type": "category_str", "categories": ["NaN", "-Infinity\""], "flow": false}"#, r#"{"type": "int"}"#)).unwrap();
    assert_eq!(h.axes[0].kind, AxisKind::CategoryStr { categories: vec!["NaN".into(), "-Infinity\"".into()], flow: false });
}

#[test]
fn sparse_int_and_scalar_forms() {
    // Sparse int storage: cells 0 and 3 of 4.
    let h = json::from_str(&with_axis(REGULAR, r#"{"type": "int", "index": [[3, 0]], "values": [7, 2]}"#)).unwrap();
    assert_eq!(h.storage, Storage::Int { values: vec![2, 0, 0, 7] });
    // Integral floats are integers, as JSON Schema counts them (uhi_schema, bins, an int storage's values);
    // integers are numbers of a double storage.
    let h = json::from_str(r#"{"uhi_schema": 1.0, "axes": [{"type": "regular", "lower": 0, "upper": 2, "bins": 2.0,
        "underflow": true, "overflow": true, "circular": false}], "storage": {"type": "double", "values": [0, 1, 2, 3]}}"#).unwrap();
    assert_eq!((h.axes[0].bins(), h.storage), (2, Storage::Double { values: vec![0.0, 1.0, 2.0, 3.0] }));
    let h = json::from_str(&with_axis(REGULAR, r#"{"type": "int", "values": [0.0, 1.0, 2e0, 3]}"#)).unwrap();
    assert_eq!(h.storage, Storage::Int { values: vec![0, 1, 2, 3] });
    // A histogram without axes: a number, or a list of one.
    for values in ["4", "[4]"] {
        let h = json::from_str(&format!(r#"{{"uhi_schema": 1, "axes": [], "storage": {{"type": "double", "values": {values}}}}}"#)).unwrap();
        assert_eq!((h.values(false), h.cells(true), h.storage), (vec![4.0], 1, Storage::Double { values: vec![4.0] }));
    }
}

#[test]
fn writing_checks_the_histogram_first() {
    let mut h = Histogram::zeros(vec![Axis::regular(2, 0.0, 1.0)], StorageType::Double).unwrap();
    h.storage = Storage::Double { values: vec![1.0] };
    assert_eq!(json::to_string(&h).unwrap_err().to_string(), "storage.values: 1 numbers for the 4 cells of shape [4] (flow bins included)");
    h.axes[0] = Axis::variable([1.0, 0.0]);
    assert_eq!(json::to_string(&h).unwrap_err().to_string(), "axes[0].edges: the edges must increase, but edge 0 is 1 and edge 1 is 0");
}

#[test]
fn non_finite_words_and_empty_objects_are_told_apart() {
    // Empty objects of the file (with and without spaces) stay objects; the words are numbers; strings are untouched.
    let text = r#"{"uhi_schema": 1, "metadata": {"a": "x\"NaN{}", "b": "Infinity", "c": "\\"}, "writer_info": { },
        "axes": [{"type": "boolean", "metadata": {}}], "storage": {"type": "double", "values": [NaN, -Infinity]}}"#;
    let h = json::from_str(text).unwrap();
    assert_eq!((&h.metadata["a"], &h.metadata["b"], &h.metadata["c"]), (&"x\"NaN{}".into(), &"Infinity".into(), &"\\".into()));
    assert!(h.writer_info.is_empty() && h.axes[0].metadata.is_empty());
    let Storage::Double { values } = &h.storage else { panic!() };
    assert!(values[0].is_nan() && values[1] == f64::NEG_INFINITY);
    let h = json::from_str(&text.replace("[NaN, -Infinity]", "[Infinity, 2]")).unwrap();
    assert_eq!(h.storage, Storage::Double { values: vec![f64::INFINITY, 2.0] });
    // An empty object where a number belongs is an object, not NaN.
    let e = json::from_str(&text.replace("[NaN, -Infinity]", "[{}, NaN]")).unwrap_err().to_string();
    assert_eq!(e, "storage.values: an object in a list of numbers of shape [2]");
    let e = json::from_str(&text.replace("[NaN, -Infinity]", "[NaN, { }]")).unwrap_err().to_string();
    assert_eq!(e, "storage.values: an object in a list of numbers of shape [2]");
    // The replacement keeps the length of the text, so a syntax error's column is the column in the file.
    let e = json::from_str("[NaN, Infinity -Infinity]").unwrap_err().to_string();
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
        ("1.00000000000000011102230246251565404236316680908203125", 0x3ff0_0000_0000_0000),
        ("1.00000000000000011102230246251565404236316680908203126", 0x3ff0_0000_0000_0001),
        ("2.2250738585072011e-308", 0x000f_ffff_ffff_ffff),
        ("4.9e-324", 1),
        ("1.7976931348623157e308", 0x7fef_ffff_ffff_ffff),
    ] {
        let h = json::from_str(&with_axis(REGULAR, &format!(r#"{{"type": "double", "values": [{text}, 0, 0, 0]}}"#))).unwrap();
        let Storage::Double { values } = &h.storage else { panic!() };
        assert_eq!(values[0].to_bits(), bits, "{text}");
        let h = json::from_str(&format!(
            r#"{{"uhi_schema": 1, "metadata": {{"x": {text}}}, "axes": [{{"type": "variable", "edges": [-1e308, {text}],
                "underflow": false, "overflow": false, "circular": false}}], "storage": {{"type": "int"}}}}"#
        ))
        .unwrap();
        assert_eq!(h.metadata["x"], MetadataValue::Float(f64::from_bits(bits)), "{text}");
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
    let h = Histogram::new(vec![Axis::new(AxisKind::Regular { bins: n - 2, lower: -1.0, upper: 1.0, underflow: true, overflow: true, circular: false })], Storage::Double { values: numbers.clone() })
        .unwrap();
    let back = json::from_str(&json::to_string(&h).unwrap()).unwrap();
    let Storage::Double { values } = &back.storage else { panic!() };
    let differ = values.iter().zip(&numbers).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(differ, 0, "{differ} of {n} numbers read back differently");
    // Bounds, edges and metadata go through the same writer and reader.
    for pair in numbers.chunks(2).take(5000) {
        let (a, b) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
        if a == b {
            continue;
        }
        let h = Histogram::new(vec![Axis::new(AxisKind::Regular { bins: 1, lower: a, upper: b, underflow: false, overflow: false, circular: false }), Axis::variable([a, b])], Storage::Empty(StorageType::Double))
            .unwrap()
            .with_metadata("x", a);
        let back = json::from_str(&json::to_string(&h).unwrap()).unwrap();
        assert_eq!(back.axes[0].kind, h.axes[0].kind);
        assert_eq!(back.axes[1].edges().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [a.to_bits(), b.to_bits()]);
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
    assert_eq!(json::from_str(&json::to_string(&h).unwrap()).unwrap().axes, h.axes);
    // The extremes of i32.
    let h = Histogram::zeros(vec![Axis::integer(i32::MAX - 1, i32::MAX), Axis::integer(i32::MIN, i32::MIN + 2)], StorageType::Int).unwrap();
    assert!(axes(&h).contains(r#""lower":2147483646,"upper":2147483647,"bins":1"#));
    assert!(axes(&h).contains(r#""lower":-2147483648,"upper":-2147483646,"bins":2"#));
    // Without the mark, or with bounds that are not whole, the bounds are floats.
    let h = Histogram::zeros(vec![Axis::regular(5, -2.0, 3.0)], StorageType::Int).unwrap();
    assert!(axes(&h).contains(r#""lower":-2.0,"upper":3.0"#));
    let mut axis = Axis::integer(0, 2);
    axis.kind = AxisKind::Regular { bins: 2, lower: 0.5, upper: 2.5, underflow: true, overflow: true, circular: false };
    let h = Histogram::zeros(vec![axis], StorageType::Int).unwrap();
    assert!(axes(&h).contains(r#""lower":0.5,"upper":2.5"#));
    // Marked, but bins is not upper - lower: floats (boost-histogram refuses it either way).
    let mut axis = Axis::integer(0, 2);
    axis.kind = AxisKind::Regular { bins: 4, lower: 0.0, upper: 2.0, underflow: true, overflow: true, circular: false };
    assert_eq!(axis.integer_bounds(), None);
    // An Integer axis without bins is refused, as any regular axis without bins.
    assert!(Histogram::zeros(vec![Axis::integer(3, 3)], StorageType::Int).is_err());
}
