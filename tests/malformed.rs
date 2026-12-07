//! Malformed input is an error, never a panic: the fixtures truncated and with bytes changed, and archives whose
//! `.npy` entries are corrupted behind valid zip checksums. Only that nothing panics is checked.

use std::io::{Cursor, Read, Write};

use hep_hist::zip::{Compression, WriteOptions, ZipReader};
use hep_hist::{json, zip, Axis, Histogram, Storage};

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
