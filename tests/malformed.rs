//! Malformed and hostile input tests: truncation and byte-mutation fuzzing of fixtures (including corrupted `.npy`
//! entries behind valid zip checksums) verifying panic-free errors, plus targeted hostile inputs (deep nesting,
//! overflowing shape products, lying `.npy` headers, invalid sparse indices, mismatched array lengths, invalid edges
//! and categories) asserting exact error diagnostics.

use std::io::{Cursor, Read, Write};

use hep_hist::zip::{Compression, WriteOptions, ZipReader};
use hep_hist::{
    json, zip, Axis, AxisKind, Error, Histogram, Storage, StorageType, MAX_AXES, MAX_CELLS,
};

fn vector(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/tests/vectors/python/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap()
}

/// A deterministic sequence of numbers (an LCG) to choose positions and bytes.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % below
    }
}

#[test]
fn json_text_truncated_and_changed() {
    let mut rng = Lcg(1);
    let mut errors = 0;
    for name in ["nan.json", "sparse.json", "other.json", "hist.json"] {
        let text = vector(name);
        for cut in 0..text.len() {
            errors +=
                json::from_str_named(&String::from_utf8_lossy(&text[..cut])).is_err() as usize;
        }
        for _ in 0..3000 {
            let mut t = text.clone();
            for _ in 0..1 + rng.next(3) {
                let at = rng.next(t.len());
                let table = b"0123456789-.eE[]{},:\"aNIn tf";
                t[at] = table[rng.next(table.len())];
            }
            let t = String::from_utf8_lossy(&t);
            let _ = json::from_str_named(&t);
            let _ = json::from_str(&t);
        }
    }
    assert!(errors > 0);
}

#[test]
fn zip_archives_truncated_and_changed() {
    let mut rng = Lcg(2);
    for name in ["sparse.zip", "dtypes.zip"] {
        let bytes = vector(name);
        for cut in (0..bytes.len()).step_by(7) {
            assert!(zip::read(Cursor::new(&bytes[..cut])).is_err());
        }
        for _ in 0..2000 {
            let mut b = bytes.clone();
            let at = rng.next(b.len());
            b[at] = rng.next(256) as u8;
            let _ = zip::read(Cursor::new(b));
        }
    }
}

#[test]
fn npy_entries_corrupted_behind_valid_checksums() {
    let bytes = vector("dtypes.zip");
    let mut archive = ::zip::ZipArchive::new(Cursor::new(&bytes)).unwrap();
    let entries: Vec<(String, Vec<u8>)> = (0..archive.len())
        .map(|i| {
            let mut e = archive.by_index(i).unwrap();
            let mut data = Vec::new();
            e.read_to_end(&mut data).unwrap();
            (e.name().to_string(), data)
        })
        .collect();
    let mut rng = Lcg(3);
    let mut errors = 0;
    for round in 0..3000 {
        let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (k, (name, data)) in entries.iter().enumerate() {
            let mut data = data.clone();
            if name.ends_with(".npy") && k % 3 == round % 3 {
                match rng.next(3) {
                    0 => data.truncate(rng.next(data.len())),
                    _ => {
                        // Mostly in the header, where the parsing is.
                        let at = rng.next(data.len().min(140));
                        let table = b"0123456789(),:' <>|ifuTFb{}";
                        data[at] = table[rng.next(table.len())];
                    }
                }
            }
            z.start_file(
                name.as_str(),
                ::zip::write::SimpleFileOptions::default()
                    .compression_method(::zip::CompressionMethod::Stored),
            )
            .unwrap();
            z.write_all(&data).unwrap();
        }
        let archive = z.finish().unwrap().into_inner();
        errors += zip::read(Cursor::new(archive)).is_err() as usize;
    }
    assert!(errors > 1000, "{errors}");
}

/// Shapes whose dimensions are 0, small, or near and beyond `usize::MAX`, in both orders, with 0 to 3 numbers of
/// data: the arithmetic on dimensions taken from the file never overflows (this runs in a debug build).
#[test]
fn npy_shapes_with_extreme_dimensions() {
    let json = br#"{"uhi_schema": 1, "axes": [{"type": "boolean"}], "storage": {"type": "double", "values": "h_storage_values.npy"}}"#;
    let dims = [
        "0",
        "1",
        "2",
        "3",
        "4294967296",
        "9223372036854775808",
        "18446744073709551615",
        "18446744073709551616",
    ];
    let mut shapes: Vec<Vec<&str>> = vec![vec![]];
    for len in 1..=4 {
        let mut next = vec![];
        for s in shapes.iter().filter(|s| s.len() == len - 1) {
            next.extend(dims.iter().map(|d| [s.as_slice(), &[*d]].concat()));
        }
        shapes.extend(next);
    }
    let mut cases = 0;
    for shape in &shapes {
        for fortran in ["True", "False"] {
            for numbers in 0..4usize {
                let header = format!(
                    "{{'descr': '<f8', 'fortran_order': {fortran}, 'shape': ({},), }}",
                    shape.join(", ")
                );
                let mut npy = b"\x93NUMPY\x01\x00".to_vec();
                npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
                npy.extend_from_slice(header.as_bytes());
                npy.extend(std::iter::repeat_n(0u8, 8 * numbers));
                let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
                let options = ::zip::write::SimpleFileOptions::default()
                    .compression_method(::zip::CompressionMethod::Stored);
                z.start_file("h_storage_values.npy", options).unwrap();
                z.write_all(&npy).unwrap();
                z.start_file("h.json", options).unwrap();
                z.write_all(json).unwrap();
                let read = zip::read(Cursor::new(z.finish().unwrap().into_inner()));
                // Only the shape (2,) with two numbers fits the boolean axis.
                assert_eq!(
                    read.is_ok(),
                    shape == &["2"] && numbers == 2,
                    "{header} with {numbers} numbers"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(cases, shapes.len() * 8);
}

#[test]
fn deflated_zip_archives_truncated_and_changed() {
    let h1 = Histogram::new(
        vec![Axis::variable([0.0, 1.0, 3.0])],
        Storage::Weighted {
            values: vec![0.0, 2.0, 1.5, 0.0],
            variances: vec![0.0, 4.0, 1.25, 0.0],
        },
    )
    .unwrap();
    let h2 = Histogram::new(
        vec![Axis::regular(4, -2.0, 2.0), Axis::category_str(["a", "b"])],
        Storage::Int {
            values: (0..18).map(|k| if k % 5 == 0 { k } else { 0 }).collect(),
        },
    )
    .unwrap();
    let multi_dense = zip::write_with(
        Cursor::new(Vec::new()),
        [("w", &h1), ("run/i", &h2)],
        &WriteOptions::new().with_compression(Compression::Deflated),
    )
    .unwrap()
    .into_inner();
    let multi_sparse = zip::write_with(
        Cursor::new(Vec::new()),
        [("w", &h1), ("run/i", &h2)],
        &WriteOptions::new()
            .with_compression(Compression::Deflated)
            .with_sparse(true),
    )
    .unwrap()
    .into_inner();

    let mut rng = Lcg(4);
    for (bytes, step) in [
        (vector("deflated.zip"), 3usize),
        (multi_dense, 7usize),
        (multi_sparse, 7usize),
    ] {
        for cut in (0..bytes.len()).step_by(step) {
            assert!(zip::read(Cursor::new(&bytes[..cut])).is_err());
        }
        for _ in 0..2000 {
            let mut b = bytes.clone();
            for _ in 0..1 + rng.next(2) {
                let at = rng.next(b.len());
                b[at] = rng.next(256) as u8;
            }
            let _ = zip::read(Cursor::new(&b));
            if let Ok(r) = ZipReader::new(Cursor::new(&b)) {
                let _ = r.with_max_decompressed_bytes(64 * 1024).read_all();
            }
        }
    }
}

#[test]
fn deflated_zip_bomb_and_corrupt_streams_never_panic() {
    // 512 KiB of zeros compressed to ~1 KiB; mutate compressed stream and header size fields randomly.
    let payload = vec![0u8; 512 * 1024];
    let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = ::zip::write::SimpleFileOptions::default()
        .compression_method(::zip::CompressionMethod::Deflated);
    z.start_file("h.json", opts).unwrap();
    z.write_all(&payload).unwrap();
    let bomb = z.finish().unwrap().into_inner();

    let mut rng = Lcg(5);
    for _ in 0..500 {
        let mut b = bomb.clone();
        for _ in 0..1 + rng.next(3) {
            let at = rng.next(b.len());
            b[at] = rng.next(256) as u8;
        }
        if let Ok(r) = ZipReader::new(Cursor::new(&b)) {
            let _ = r.with_max_decompressed_bytes(64 * 1024).read_all();
        }
    }
}

#[cfg(feature = "root")]
#[test]
fn uhi_rntuple_truncated_mutated_and_corrupt_uhi_json_never_panic() {
    use hep_hist::root::{self, RntupleOptions};
    use hep_root::rntuple::{
        EntryValue, FieldSpec, RNTupleFileWriter, RNTupleSchema, RNTupleWriteOptions,
    };
    use hep_root::source::MemorySource;
    use hep_root::RootFile;

    let h_dense = Histogram::new(
        vec![
            Axis::variable([0.0, 1.0, 3.0]),
            Axis::category_str(["a", "b"]),
        ],
        Storage::WeightedMean {
            sum_of_weights: vec![0.0, 1.0, 2.0, 0.5, 0.0, 0.3, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            sum_of_weights_squared: vec![
                0.0, 1.0, 2.5, 0.25, 0.0, 0.09, 1.25, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            values: vec![0.0, 10.0, 20.0, 5.0, 0.0, 3.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            variances: vec![
                f64::NAN,
                f64::NAN,
                4.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                1.5,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        },
    )
    .unwrap();
    let h_int = Histogram::new(
        vec![Axis::regular(3, 0.0, 3.0)],
        Storage::Int {
            values: vec![0, 5, 0, 2, 0],
        },
    )
    .unwrap();

    let dense_bytes = root::write_rntuple(
        Cursor::new(Vec::new()),
        "h",
        &h_dense,
        &RntupleOptions::new(),
    )
    .unwrap()
    .into_inner();
    let sparse_bytes = root::write_rntuple(
        Cursor::new(Vec::new()),
        "h",
        &h_int,
        &RntupleOptions::new().with_sparse(true),
    )
    .unwrap()
    .into_inner();
    let multi_bytes = root::write_rntuples(
        Cursor::new(Vec::new()),
        "multi.root",
        [("dense", &h_dense), ("sub/sparse", &h_int)],
        &RntupleOptions::new().with_sparse(true),
    )
    .unwrap()
    .into_inner();

    let mut rng = Lcg(6);
    for bytes in [&dense_bytes, &sparse_bytes, &multi_bytes] {
        for cut in (0..bytes.len()).step_by(31) {
            if let Ok(file) = RootFile::open(MemorySource(bytes[..cut].to_vec())) {
                let _ = root::read_rntuples(&file);
                let _ = root::read_rntuple(&file, "h");
            }
        }
        for _ in 0..800 {
            let mut b = bytes.clone();
            for _ in 0..1 + rng.next(3) {
                let at = rng.next(b.len());
                b[at] = rng.next(256) as u8;
            }
            if let Ok(file) = RootFile::open(MemorySource(b)) {
                let _ = root::read_rntuples(&file);
                let _ = root::read_rntuple(&file, "h");
                let _ = root::read_rntuple(&file, "dense");
                let _ = root::read_rntuple(&file, "sub/sparse");
            }
        }
    }

    // Valid RNTuple envelope carrying systematically corrupted `"uhi"` JSON payloads.
    let seed_json = br#"{"uhi_schema":1,"axes":[{"type":"variable","edges":"axis_0_edges","underflow":true,"overflow":true,"circular":false}],"storage":{"type":"int","index":"index","values":"values"}}"#;
    for round in 0..300 {
        let mut s = seed_json.to_vec();
        if round % 5 == 0 {
            s.truncate(rng.next(s.len()));
        } else {
            for _ in 0..1 + rng.next(4) {
                let at = rng.next(s.len());
                let table = b"0123456789-.eE[]{},:\"aNIn tf_";
                s[at] = table[rng.next(table.len())];
            }
        }
        let uhi_str = String::from_utf8_lossy(&s).into_owned();
        let schema = RNTupleSchema::new()
            .field("uhi", FieldSpec::String)
            .field("axis_0_edges", FieldSpec::vector(FieldSpec::F64))
            .field("index", FieldSpec::vector(FieldSpec::I64))
            .field("values", FieldSpec::vector(FieldSpec::I64));
        let mut w = RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "bad.root",
            "h",
            schema,
            RNTupleWriteOptions::default(),
        )
        .unwrap();
        w.fill(&[
            EntryValue::String(uhi_str),
            EntryValue::List(vec![EntryValue::F64(0.0), EntryValue::F64(1.0)]),
            EntryValue::List(vec![EntryValue::I64(1)]),
            EntryValue::List(vec![EntryValue::I64(7)]),
        ])
        .unwrap();
        let bytes = w.finish().unwrap().into_inner();
        let file = RootFile::open(MemorySource(bytes)).unwrap();
        let _ = root::read_rntuple(&file, "h");
        let _ = root::read_rntuples(&file);
    }
}

/// Parses a JSON histogram with `axes` and `storage` and returns the formatted `Error::Invalid` message.
fn json_error(axes: &str, storage: &str) -> String {
    let text = format!(r#"{{"uhi_schema":1,"axes":[{axes}],"storage":{storage}}}"#);
    let e = json::from_str(&text).expect_err(&text);
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    e.to_string()
}

/// Builds an uncompressed (stored) zip archive from `(name, bytes)` pairs.
fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = ::zip::write::SimpleFileOptions::default()
        .compression_method(::zip::CompressionMethod::Stored);
    for (name, data) in entries {
        z.start_file(*name, options).unwrap();
        z.write_all(data).unwrap();
    }
    z.finish().unwrap().into_inner()
}

/// Reads a zip archive whose boolean-axis histogram references `npy` as its values and returns the error message.
fn npy_error(npy: &[u8]) -> String {
    let json = br#"{"uhi_schema":1,"axes":[{"type":"boolean"}],"storage":{"type":"double","values":"v.npy"}}"#;
    let bytes = archive(&[("v.npy", npy), ("h.json", json)]);
    zip::read(Cursor::new(bytes)).unwrap_err().to_string()
}

fn npy(version: u8, header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = b"\x93NUMPY".to_vec();
    out.extend([version, 0]);
    match version {
        1 => out.extend((header.len() as u16).to_le_bytes()),
        _ => out.extend((header.len() as u32).to_le_bytes()),
    }
    [&out, header, data].concat()
}

fn category(bins: usize) -> String {
    format!(
        r#"{{"type":"regular","lower":0,"upper":1,"bins":{bins},"underflow":false,"overflow":false,"circular":false}}"#
    )
}

const NO_BINS: &str = r#"{"type":"category_int","categories":[],"flow":false}"#;

/// Deeply nested JSON (up to 200,000 levels, open or closed, with or without `NaN`) is rejected by `serde_json`'s
/// recursion limit without overflowing the stack.
#[test]
fn hostile_nesting_depth() {
    for depth in [130, 1_000, 200_000] {
        let lists = "[".repeat(depth);
        let objects = r#"{"a":"#.repeat(depth);
        let closed = format!("{lists}1{}", "]".repeat(depth));
        for nested in [&lists, &objects, &closed] {
            for text in [
                nested.to_string(),
                format!(r#"{{"nan":NaN,"h":{nested}"#),
                format!(r#"{{"uhi_schema":1,"axes":{nested}"#),
                format!(r#"{{"uhi_schema":1,"metadata":{{"x":{nested}"#),
                format!(
                    r#"{{"uhi_schema":1,"axes":[],"storage":{{"type":"double","values":{nested}"#
                ),
            ] {
                let e = json::read_str(&text).unwrap_err();
                assert!(matches!(e, Error::Json(_)), "{e:?}");
                assert!(e.to_string().contains("recursion limit exceeded"), "{e}");
                let e =
                    zip::read(Cursor::new(archive(&[("h.json", text.as_bytes())]))).unwrap_err();
                assert!(e.to_string().starts_with("h.json: JSON syntax:"), "{e}");
            }
        }
    }
    // Below serde_json's recursion limit, but exceeding MAX_AXES.
    let depth = MAX_AXES + 10;
    let values = format!("{}1{}", "[".repeat(depth), "]".repeat(depth));
    let storage = format!(r#"{{"type":"double","values":{values}}}"#);
    let e = json_error("", &storage);
    assert!(
        e.starts_with("storage.values: an array of shape [1, 1,"),
        "{e}"
    );
    let axes = [category(1).as_str(); MAX_AXES + 1].join(",");
    assert_eq!(
        json_error(&axes, r#"{"type":"int"}"#),
        "axes: 65 axes (at most 64)"
    );
    let axes = [category(1).as_str(); MAX_AXES].join(",");
    let deepest = format!("{}7{}", "[".repeat(MAX_AXES), "]".repeat(MAX_AXES));
    let text = format!(
        r#"{{"uhi_schema":1,"axes":[{axes}],"storage":{{"type":"int","values":{deepest}}}}}"#
    );
    let h = json::from_str(&text).unwrap();
    assert_eq!(h.storage, Storage::Int { values: vec![7] });
    assert_eq!(json::from_str(&json::to_string(&h).unwrap()).unwrap(), h);
}

/// Individually valid axis lengths whose product overflows `usize` before (or after) a zero-extent axis must neither
/// panic nor fail; without a zero-extent axis, they must be rejected cleanly.
#[test]
fn products_of_axis_lengths_that_overflow() {
    let big = category(MAX_CELLS);
    let three = [big.as_str(); 3];
    for at in 0..=3 {
        let mut axes = three.to_vec();
        axes.insert(at, NO_BINS);
        let shape = {
            let mut shape = vec![MAX_CELLS; 3];
            shape.insert(at, 0);
            shape
        };
        let axes = axes.join(",");
        let read = |storage: &str| {
            json::from_str(&format!(
                r#"{{"uhi_schema":1,"axes":[{axes}],"storage":{storage}}}"#
            ))
        };
        for t in ["int", "double"] {
            let h = read(&format!(
                r#"{{"type":"{t}","index":[[],[],[],[]],"values":[]}}"#
            ))
            .unwrap();
            assert_eq!((h.shape(true), h.cells(true)), (shape.clone(), 0));
            assert_eq!(h.values(true), [0.0; 0]);
            // Round-trip via sparse JSON (dense JSON would emit 2^28 nested empty lists) and via both zip modes.
            assert_eq!(
                json::from_str(&json::to_string_sparse(&h).unwrap()).unwrap(),
                h
            );
            for sparse in [false, true] {
                let options = WriteOptions::new().with_sparse(sparse);
                let bytes =
                    zip::write_with(Cursor::new(Vec::new()), [("h", &h)], &options).unwrap();
                assert_eq!(zip::read(bytes).unwrap()["h"], h);
            }
            assert_eq!(Histogram::merge([&h, &h]).unwrap(), h);
        }
        // Any non-empty sparse index must fail on the zero-extent axis.
        let e = read(r#"{"type":"int","index":[[0],[0],[0],[0]],"values":[1]}"#).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("storage.index: filled cell 0 has index 0 on axis {at}, which has 0 cells (flow included)")
        );
        assert!(read(r#"{"type":"double","values":[1]}"#).is_err());
        assert!(read(r#"{"type":"int"}"#).unwrap().storage.is_empty());
    }
    // Without a zero-extent axis, the overflowing product is rejected regardless of storage encoding.
    for storage in [
        r#"{"type":"int"}"#,
        r#"{"type":"int","values":[]}"#,
        r#"{"type":"int","index":[[],[],[]],"values":[]}"#,
    ] {
        let e = json_error(&three.join(","), storage);
        assert!(e.contains("make more than 268435456 cells"), "{e}");
    }
    // Bin counts exceeding MAX_CELLS, overflowing usize, or non-integral.
    for (bins, expected) in [
        ("268435457", "is more than 268435456"),
        ("9223372036854775807", "is more than 268435456"),
        ("18446744073709551615", "a non-negative integer expected"),
        ("1e300", "a non-negative integer expected"),
        ("-1", "a non-negative integer expected"),
        ("0.5", "a non-negative integer expected"),
        ("NaN", "a non-negative integer expected"),
    ] {
        let axis = category(1).replace(r#""bins":1"#, &format!(r#""bins":{bins}"#));
        let e = json_error(&axis, r#"{"type":"int"}"#);
        assert!(e.contains(expected), "{bins}: {e}");
    }
    // Overflowing axis counts constructed directly via public struct fields.
    for bins in [usize::MAX, usize::MAX - 1, usize::MAX / 2, MAX_CELLS] {
        let axis = Axis::regular(bins, 0.0, 1.0);
        let h = Histogram {
            axes: vec![axis; 3],
            storage: Storage::Empty(StorageType::Double),
            metadata: Default::default(),
            writer_info: Default::default(),
        };
        assert!(matches!(h.validate(), Err(Error::Invalid { .. })));
        assert_eq!(h.cells(true), usize::MAX);
        assert_eq!(h.position(&[1, 1, usize::MAX], true), None);
        assert!(json::to_string(&h).is_err());
        assert!(zip::write(Cursor::new(Vec::new()), [("h", &h)]).is_err());
        assert!(h.add(&h).is_err());
    }
}

/// Verifies rejection of hostile `.npy` headers (oversized, truncated, malformed syntax, overflowing shapes, and
/// unsupported dtypes).
#[test]
fn hostile_npy_headers() {
    let two = [1.0f64.to_le_bytes(), 2.0f64.to_le_bytes()].concat();
    let good = "{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }";
    // Boundary test: maximum allowed header size (65,536 bytes) succeeds, 65,537 bytes fails.
    let json = br#"{"uhi_schema":1,"axes":[{"type":"boolean"}],"storage":{"type":"double","values":"v.npy"}}"#;
    let padded = |length: usize| format!("{good}{}", " ".repeat(length - good.len()));
    let longest = padded(65_536);
    let bytes = archive(&[
        ("v.npy", &npy(2, longest.as_bytes(), &two)),
        ("h.json", json),
    ]);
    assert_eq!(
        zip::read(Cursor::new(bytes)).unwrap()["h"].values(true),
        [1.0, 2.0]
    );
    let too_long = padded(65_537);
    let at = "h.json:storage.values (v.npy): ";
    let mut claims_4_gib = npy(3, good.as_bytes(), &two);
    claims_4_gib[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut cut_short = npy(1, good.as_bytes(), &[]);
    cut_short.truncate(40);
    for (bytes, expected) in [
        (
            npy(3, too_long.as_bytes(), &two),
            "a .npy header of 65537 bytes (at most 65536 are read)",
        ),
        (
            claims_4_gib,
            "a .npy header of 4294967295 bytes (at most 65536 are read)",
        ),
        (
            cut_short,
            "the .npy header of 57 bytes is cut short at 40 bytes",
        ),
        (
            b"\x93NUMPY\x03\x00\x01\x00\x00".to_vec(),
            "a .npy file of 11 bytes, cut short in its header",
        ),
        (npy(1, b"\xff\xfe", &two), "the .npy header is not text"),
        (
            npy(1, b"", &two),
            "'{' expected at byte 0 in the .npy header \"\"",
        ),
    ] {
        assert_eq!(npy_error(&bytes), format!("{at}{expected}"));
    }
    for (header, expected) in [
        (
            "{'descr': '<f8', 'fortran_order': TrueFalse, 'shape': (2,)}",
            "'}' expected at byte 38",
        ),
        ("{'\"descr': '<f8'}", "the key \"\\\"descr\""),
        ("{'descr': '<f8", "a structured dtype"),
        ("{'descr", "an unterminated string"),
        ("{'de\\'scr': 1}", "an escape in a string"),
        (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (2,)} x",
            "text after the dict",
        ),
        (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (2, -1)}",
            "a dimension expected at byte 54",
        ),
        (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (18446744073709551616,)}",
            "a dimension expected at byte 51",
        ),
        (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296)}",
            "the shape [4294967296, 4294967296] overflows",
        ),
        (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (2305843009213693952,)}",
            "16 bytes of data for shape [2305843009213693952]",
        ),
        (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (3,)}",
            "16 bytes of data for shape [3] of <f8 (3 numbers of 8 bytes)",
        ),
        (
            "{'descr': '|u1', 'fortran_order': False, 'shape': (2,)}",
            "16 bytes of data for shape [2] of |u1 (2 numbers of 1 bytes)",
        ),
        ("[2]", "'{' expected at byte 0"),
    ] {
        let e = npy_error(&npy(1, header.as_bytes(), &two));
        assert!(e.starts_with(&format!("{at}{expected}")), "{header}: {e}");
    }
    // Pickled objects are never read.
    for descr in ["|O", "|S8", "<U2", "|V8", "<M8", "<f16", "", "é8"] {
        let header = good.replace("<f8", descr);
        let e = npy_error(&npy(3, header.as_bytes(), &two));
        assert_eq!(
            e,
            format!("unsupported: {at}.npy dtype {descr:?}")
                .replace(": .npy", " .npy")
                .replace(") .npy", "): .npy")
        );
    }
}

/// Verifies rejection of out-of-bounds, negative, non-integral, duplicated, and wrong-shape sparse indices across
/// all five storage types.
#[test]
fn sparse_indices_out_of_bounds_and_repeated() {
    // Cells: 4 (with flow bins) x 2.
    let axes = r#"{"type":"regular","lower":0,"upper":2,"bins":2,"underflow":true,"overflow":true,"circular":false},{"type":"boolean"}"#;
    let all = [
        ("int", vec!["values"]),
        ("double", vec!["values"]),
        ("weighted", vec!["values", "variances"]),
        ("mean", vec!["counts", "values", "variances"]),
        (
            "weighted_mean",
            vec![
                "sum_of_weights",
                "sum_of_weights_squared",
                "values",
                "variances",
            ],
        ),
    ];
    for (t, keys) in &all {
        let storage = |index: &str, values: &str| {
            let arrays: Vec<String> = keys.iter().map(|k| format!(r#""{k}":{values}"#)).collect();
            format!(r#"{{"type":"{t}","index":{index},{}}}"#, arrays.join(","))
        };
        for (index, expected) in [
            ("[[0,4],[0,0]]", "storage.index: filled cell 1 has index 4 on axis 0, which has 4 cells (flow included)"),
            ("[[0,3],[0,2]]", "storage.index: filled cell 1 has index 2 on axis 1, which has 2 cells (flow included)"),
            ("[[-1,0],[0,0]]", "storage.index: filled cell 0 has index -1 on axis 0, which has 4 cells (flow included)"),
            ("[[0,-9223372036854775808],[0,0]]", "storage.index: filled cell 1 has index -9223372036854775808 on axis 0, which has 4 cells (flow included)"),
            ("[[0,9223372036854775807],[0,0]]", "storage.index: filled cell 1 has index 9223372036854775807 on axis 0, which has 4 cells (flow included)"),
            ("[[1,1],[1,1]]", "storage.index: filled cell 1 repeats an earlier one"),
            ("[[1,1],[1,1.0]]", "storage.index: filled cell 1 repeats an earlier one"),
            ("[[0,9223372036854775808],[0,0]]", "storage.index: number 1 is 9223372036854776000, not an integer of an int storage (64-bit)"),
            ("[[0,0.5],[0,0]]", "storage.index: number 1 is 0.5, not an integer of an int storage (64-bit)"),
            ("[[0,NaN],[0,0]]", "storage.index: number 1 is NaN, not an integer of an int storage (64-bit)"),
            ("[[0,1]]", "storage.index: an index of shape [1, 2], not (axes = 2, filled cells)"),
            ("[[0,1],[0,1],[0,1]]", "storage.index: an index of shape [3, 2], not (axes = 2, filled cells)"),
            ("[0,1]", "storage.index: an index of shape [2], not (axes = 2, filled cells)"),
            ("0", "storage.index: an index of shape [], not (axes = 2, filled cells)"),
            ("[]", "storage.index: an index of shape [0], not (axes = 2, filled cells)"),
            ("[[0,1],[0]]", "storage.index: the nested lists are not rectangular: their first elements give the shape [2, 2], but one at depth 1 is a list of 1"),
            ("null", "storage.index: an array of numbers expected (nested lists, a number, or a path in a zip file), not null"),
        ] {
            assert_eq!(json_error(axes, &storage(index, "[1,2]")), expected, "{t}");
        }
        for (values, found) in [
            ("[1]", "[1]"),
            ("[1,2,3]", "[3]"),
            ("[[1,2]]", "[1, 2]"),
            ("1", "[]"),
            ("[]", "[0]"),
        ] {
            assert_eq!(
                json_error(axes, &storage("[[0,1],[0,1]]", values)),
                format!(
                    "storage.{}: an array of shape {found} for the 2 filled cells of the index",
                    keys[0]
                ),
                "{t}"
            );
        }
        assert_eq!(
            json_error("", &storage("[[0],[0]]", "[1]")),
            "storage.index: a histogram without axes is always dense (no index)"
        );
        // Valid unsorted indices populate only the specified cells.
        let text = format!(
            r#"{{"uhi_schema":1,"axes":[{axes}],"storage":{}}}"#,
            storage("[[3,0],[1,0]]", "[5,6]")
        );
        let values = json::from_str(&text).unwrap().values(true);
        assert_eq!(values, [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0], "{t}");
    }
}

/// Verifies rejection of mismatched storage array lengths across all five storage types, in JSON, zip writing,
/// validation, and merging.
#[test]
fn storage_arrays_of_different_lengths() {
    for t in [
        StorageType::Int,
        StorageType::Double,
        StorageType::Weighted,
        StorageType::Mean,
        StorageType::WeightedMean,
    ] {
        let good = Histogram::zeros(vec![Axis::regular(1, 0.0, 1.0)], t).unwrap();
        for (k, key) in t.keys().iter().enumerate() {
            for length in [0usize, 1, 2, 4, 300] {
                let lists: Vec<String> = t
                    .keys()
                    .iter()
                    .enumerate()
                    .map(|(j, key)| {
                        let n = if j == k { length } else { 3 };
                        format!(r#""{key}":[{}]"#, vec!["1"; n].join(","))
                    })
                    .collect();
                let axis = r#"{"type":"regular","lower":0,"upper":1,"bins":1,"underflow":true,"overflow":true,"circular":false}"#;
                let storage = format!(r#"{{"type":"{}",{}}}"#, t.name(), lists.join(","));
                assert_eq!(
                    json_error(axis, &storage),
                    format!("storage.{key}: an array of shape [{length}] for axes of lengths [3] (flow bins included)")
                );
                let mut bad = good.clone();
                match (&mut bad.storage, *key) {
                    (Storage::Int { values }, _) => values.resize(length, 0),
                    (Storage::Double { values }, _)
                    | (Storage::Weighted { values, .. }, "values")
                    | (Storage::Mean { values, .. }, "values")
                    | (Storage::WeightedMean { values, .. }, "values") => {
                        values.resize(length, 0.0)
                    }
                    (Storage::Weighted { variances, .. }, _)
                    | (Storage::Mean { variances, .. }, "variances")
                    | (Storage::WeightedMean { variances, .. }, "variances") => {
                        variances.resize(length, 0.0)
                    }
                    (Storage::Mean { counts, .. }, _) => counts.resize(length, 0.0),
                    (Storage::WeightedMean { sum_of_weights, .. }, "sum_of_weights") => {
                        sum_of_weights.resize(length, 0.0)
                    }
                    (
                        Storage::WeightedMean {
                            sum_of_weights_squared,
                            ..
                        },
                        _,
                    ) => sum_of_weights_squared.resize(length, 0.0),
                    (storage, key) => unreachable!("{key} of {storage:?}"),
                }
                let reason = format!(
                    "storage.{key}: {length} numbers for the 3 cells of shape [3] (flow bins included)"
                );
                assert_eq!(bad.validate().unwrap_err().to_string(), reason);
                assert_eq!(good.add(&bad).unwrap_err().to_string(), reason);
                assert_eq!(bad.add(&good).unwrap_err().to_string(), reason);
                assert_eq!(
                    json::to_string_sparse(&bad).unwrap_err().to_string(),
                    reason
                );
                let e = zip::write(Cursor::new(Vec::new()), [("h", &bad)]).unwrap_err();
                assert_eq!(e.to_string(), format!("h.json:{reason}"));
            }
        }
    }
}

/// Verifies rejection of non-increasing/non-finite variable-axis edges and duplicate categories across JSON, `.npy`
/// zip entries, and public constructors.
#[test]
fn edges_out_of_order_and_categories_given_twice() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    for (edges, expected) in [
        (
            vec![0.0, 2.0, 1.0],
            "the edges must increase, but edge 1 is 2 and edge 2 is 1",
        ),
        (
            vec![0.0, 1.0, 1.0],
            "the edges must increase, but edge 1 is 1 and edge 2 is 1",
        ),
        (
            vec![-0.0, 0.0],
            "the edges must increase, but edge 0 is -0 and edge 1 is 0",
        ),
        (
            vec![3.0, 2.0, 1.0],
            "the edges must increase, but edge 0 is 3 and edge 1 is 2",
        ),
        (vec![inf, inf], "edge 0 is inf, not finite"),
        (vec![0.0, -inf], "edge 1 is -inf, not finite"),
        (vec![nan, 1.0], "edge 0 is NaN"),
        (vec![0.0, nan, 1.0], "edge 1 is NaN"),
        (vec![0.0, 1.0, nan], "edge 2 is NaN"),
        (vec![1.0], "a variable axis needs at least two edges, not 1"),
        (vec![], "a variable axis needs at least two edges, not 0"),
    ] {
        let axis = Axis::variable(edges.clone());
        let e = axis.validate("axes[0]").unwrap_err().to_string();
        assert!(e.starts_with("axes[0].edges: "), "{e}");
        let words: Vec<String> = edges
            .iter()
            .map(|x| match format!("{x:?}").as_str() {
                "inf" => "Infinity".to_string(),
                "-inf" => "-Infinity".to_string(),
                x => x.to_string(),
            })
            .collect();
        let variable = |edges: &str| {
            format!(
                r#"{{"type":"variable","edges":{edges},"underflow":true,"overflow":true,"circular":false}}"#
            )
        };
        let from_json = json_error(
            &variable(&format!("[{}]", words.join(","))),
            r#"{"type":"int"}"#,
        );
        assert_eq!(from_json, e);
        assert!(e.contains(expected), "{edges:?}: {e}, not {expected}");
        let text = format!(
            r#"{{"uhi_schema":1,"axes":[{}],"storage":{{"type":"int"}}}}"#,
            variable(r#""e.npy""#)
        );
        let data: Vec<u8> = edges.iter().flat_map(|x| x.to_le_bytes()).collect();
        let header = format!(
            "{{'descr': '<f8', 'fortran_order': False, 'shape': ({},), }}",
            edges.len()
        );
        let entries = archive(&[
            ("e.npy", &npy(1, header.as_bytes(), &data)),
            ("h.json", text.as_bytes()),
        ]);
        let from_zip = zip::read(Cursor::new(entries)).unwrap_err().to_string();
        assert_eq!(from_zip, format!("h.json:{e}"));
    }
    for (kind, categories, expected) in [
        (
            "category_str",
            r#"["a","b","a"]"#,
            r#"the category "a" is given twice"#,
        ),
        (
            "category_str",
            r#"["","x",""]"#,
            r#"the category "" is given twice"#,
        ),
        (
            "category_str",
            r#"["\u00e9","é"]"#,
            r#"the category "é" is given twice"#,
        ),
        ("category_int", "[1,2,1]", "the category 1 is given twice"),
        ("category_int", "[1,2,1.0]", "the category 1 is given twice"),
        ("category_int", "[0,-0]", "the category 0 is given twice"),
        ("category_int", "[0,-0.0]", "the category 0 is given twice"),
        ("category_int", "[0,1e-3]", "an integer expected"),
        (
            "category_int",
            "[9223372036854775808]",
            "an integer expected",
        ),
        ("category_str", "[1]", "a string expected"),
    ] {
        let axis = format!(r#"{{"type":"{kind}","categories":{categories},"flow":true}}"#);
        let e = json_error(&axis, r#"{"type":"int"}"#);
        assert!(e.starts_with("axes[0].categories"), "{e}");
        assert!(e.contains(expected), "{categories}: {e}");
    }
    let twice = Axis::new(AxisKind::CategoryInt {
        categories: vec![5, 5],
        flow: false,
    });
    assert!(Histogram::zeros(vec![twice], StorageType::Int).is_err());
}

/// Verifies consistent error location formatting across single JSON, named JSON, and zip archive readers.
#[test]
fn messages_say_where_in_each_form() {
    for (rest, at, reason) in [
        (
            r#""axes":{},"storage":{"type":"int"}"#,
            "axes",
            "a list of axes expected, not an object",
        ),
        (
            r#""axes":[4],"storage":{"type":"int"}"#,
            "axes[0]",
            "an object expected, not a number",
        ),
        (
            r#""axes":[],"storage":{"type":"int","values":[1,2]}"#,
            "storage.values",
            "an array of shape [2] for axes of lengths [] (flow bins included)",
        ),
        (
            r#""axes":[],"storage":{"type":"int"},"metadata":[]"#,
            "metadata",
            "an object expected, not a list",
        ),
        (
            r#""axes":[],"storage":{"type":"int"},"metadata":{"":1}"#,
            "metadata",
            "a metadata key is empty",
        ),
        (
            r#""axes":[{"type":"boolean","metadata":{"a":[]}}],"storage":{"type":"int"}"#,
            "axes[0].metadata.a",
            "a metadata value is a string, a number or a boolean, not a list",
        ),
    ] {
        let histogram = format!(r#"{{"uhi_schema":1,{rest}}}"#);
        assert_eq!(
            three_errors(&histogram),
            [
                format!("{at}: {reason}"),
                format!(r#"["a"].{at}: {reason}"#),
                format!("a.json:{at}: {reason}"),
            ]
        );
    }
    // Top-level histogram error (not a JSON object).
    let reason = "an object expected, not a list";
    assert_eq!(
        three_errors("[3]"),
        [
            reason.to_string(),
            format!(r#"["a"]: {reason}"#),
            format!("a.json: {reason}"),
        ]
    );
    for name in ["", "uhi_schema"] {
        let entry = format!("{name}.json");
        let e = zip::read(Cursor::new(archive(&[(&entry, b"{}")]))).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!("{entry}: {name:?} cannot name a histogram")
        );
    }
}

/// Returns the error strings produced when parsing `histogram` as standalone JSON, as entry `"a"` in a named JSON
/// map, and as `"a.json"` in a zip archive.
fn three_errors(histogram: &str) -> [String; 3] {
    let several = format!(r#"{{"a":{histogram}}}"#);
    let zipped = archive(&[("a.json", histogram.as_bytes())]);
    [
        json::from_str(histogram).unwrap_err().to_string(),
        json::from_str_named(&several).unwrap_err().to_string(),
        zip::read(Cursor::new(zipped)).unwrap_err().to_string(),
    ]
}
