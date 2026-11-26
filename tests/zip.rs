//! The zip form: the entries written, and the errors of archives assembled by hand.

use std::io::{Cursor, Read, Write};

use hep_hist::{zip, Axis, Error, Histogram, Storage};

fn weighted() -> Histogram {
    Histogram::new(vec![Axis::variable([0.0, 1.0, 3.0])], Storage::Weighted { values: vec![0.0, 2.0, 1.5, 0.0], variances: vec![0.0, 4.0, 1.25, 0.0] }).unwrap()
}

/// (name, bytes) of each entry, in order.
fn entries(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut archive = ::zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    (0..archive.len())
        .map(|i| {
            let mut entry = archive.by_index(i).unwrap();
            let mut data = Vec::new();
            entry.read_to_end(&mut data).unwrap();
            (entry.name().to_string(), data)
        })
        .collect()
}

/// A stored archive of these entries.
fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in entries {
        z.start_file(*name, ::zip::write::SimpleFileOptions::default().compression_method(::zip::CompressionMethod::Stored)).unwrap();
        z.write_all(data).unwrap();
    }
    z.finish().unwrap().into_inner()
}

fn npy(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

fn read_error(entries: &[(&str, &[u8])]) -> String {
    zip::read(Cursor::new(archive(entries))).unwrap_err().to_string()
}

const JSON: &str = r#"{"uhi_schema": 1, "axes": [{"type": "regular", "lower": 0, "upper": 1, "bins": 1, "underflow": false, "overflow": false, "circular": false}],
    "storage": {"type": "double", "values": "h_storage_values.npy"}}"#;

#[test]
fn the_entries_are_laid_out_as_uhi_lays_them_out() {
    let h = weighted();
    let bytes = zip::write(Cursor::new(Vec::new()), [("run1/h", &h)]).unwrap().into_inner();
    let entries = entries(&bytes);
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["run1/h_axis_0_edges.npy", "run1/h_storage_values.npy", "run1/h_storage_variances.npy", "run1/h.json"]);
    let json = String::from_utf8(entries[3].1.clone()).unwrap();
    assert!(
        json.ends_with(
            r#""axes":[{"type":"variable","edges":"run1/h_axis_0_edges.npy","underflow":true,"overflow":true,"circular":false}],"storage":{"type":"weighted","values":"run1/h_storage_values.npy","variances":"run1/h_storage_variances.npy"}}"#
        ),
        "{json}"
    );
    // numpy.save's header for a float64 array of 3 numbers, padded to 128 bytes, then the numbers.
    let header = b"\x93NUMPY\x01\x00\x76\x00{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }";
    assert_eq!(&entries[0].1[..header.len()], header);
    assert_eq!(entries[0].1.len(), 128 + 3 * 8);
    assert_eq!(entries[0].1[127], b'\n');
    assert_eq!(&entries[0].1[136..144], &1.0f64.to_le_bytes()[..]);
    // The same histograms give the same bytes (entries dated 1980-01-01).
    assert_eq!(zip::write(Cursor::new(Vec::new()), [("run1/h", &h)]).unwrap().into_inner(), bytes);
    assert_eq!(zip::read(Cursor::new(bytes)).unwrap()["run1/h"], h);
}

#[test]
fn arrays_may_also_be_inline_and_entries_other_than_json_are_ignored() {
    let text = r#"{"uhi_schema": 1, "axes": [], "storage": {"type": "int", "values": 5}}"#;
    let read = zip::read(Cursor::new(archive(&[("a.json", text.as_bytes()), ("notes.txt", b"x"), ("dir/", b"")]))).unwrap();
    assert_eq!(read.len(), 1);
    assert_eq!(read["a"].storage, Storage::Int { values: vec![5] });
}

#[test]
fn file_round_trip() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("hep-hist-zip-file-round-trip.zip");
    zip::write_file(&path, [("a", &weighted()), ("b", &weighted())]).unwrap();
    let read = zip::read_file(&path).unwrap();
    assert_eq!((read.len(), &read["b"]), (2, &weighted()));
}

#[test]
fn errors_name_the_entry_and_the_array() {
    let one = 7.5f64.to_le_bytes();
    let good = npy("{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }", &one);
    assert_eq!(read_error(&[("h.json", JSON.as_bytes())]), r#"h.json:storage.values: the zip file has no entry "h_storage_values.npy""#);
    let twice = JSON.replace(r#""type": "double""#, r#""type": "weighted", "variances": "h_storage_values.npy""#);
    assert_eq!(
        read_error(&[("h_storage_values.npy", &good), ("h.json", twice.as_bytes())]),
        r#"h.json:storage.variances: the zip entry "h_storage_values.npy" is the array of an earlier key too"#
    );
    // A Fortran-ordered shape with a 0 among dimensions whose product overflows: no numbers, so no reordering.
    let huge = "{'descr': '<f8', 'fortran_order': True, 'shape': (0, 4294967296, 4294967296, 4294967296), }";
    let many = format!("{{'descr': '<f8', 'fortran_order': True, 'shape': ({}), }}", ["1"; 65].join(", "));
    let cases: [(Vec<u8>, &str); 10] = [
        (npy(huge, &[]), "an array of shape [0, 4294967296, 4294967296, 4294967296] for axes of lengths [1] (flow bins included)"),
        (npy(&many, &one), "an array of 65 dimensions (at most 64)"),
        (b"not an array".to_vec(), "not a .npy array (no \\x93NUMPY magic string)"),
        (npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", &one), "8 bytes of data for shape [2] of <f8 (2 numbers of 8 bytes)"),
        (npy("{'descr': '<f8', 'fortran_order': False, }", &one), "descr, fortran_order or shape missing in the .npy header \"{'descr': '<f8', 'fortran_order': False, }\""),
        (npy("{'descr': [('a', '<f8')], 'fortran_order': False, 'shape': (1,), }", &one), "a structured dtype (not one number per element) in the .npy header \"{'descr': [('a', '<f8')], 'fortran_order': False, 'shape': (1,), }\""),
        (npy("{'descr': '<f8', 'fortran_order': Maybe, 'shape': (1,), }", &one), "True or False expected at byte 34 in the .npy header \"{'descr': '<f8', 'fortran_order': Maybe, 'shape': (1,), }\""),
        (npy("{'descr': '<f8', 'shape': (1,), 'fortran_order': False, 'x': 1}", &one), "the key \"x\" in the .npy header \"{'descr': '<f8', 'shape': (1,), 'fortran_order': False, 'x': 1}\""),
        (npy("{'descr': '<f8', 'fortran_order': False, 'shape': (1, 1), }", &one), "an array of shape [1, 1] for axes of lengths [1] (flow bins included)"),
        (b"\x93NUMPY\x02\x00\x10".to_vec(), "a .npy file of 9 bytes, cut short in its header"),
    ];
    for (bytes, reason) in cases {
        let e = read_error(&[("h_storage_values.npy", &bytes), ("h.json", JSON.as_bytes())]);
        let prefix = if reason.starts_with("an array of shape") { "h.json:storage.values" } else { "h.json:storage.values (h_storage_values.npy)" };
        assert_eq!(e, format!("{prefix}: {reason}"));
    }
    for (descr, what) in [("<f2", "<f2"), ("<c16", "<c16"), ("=f8", "=f8"), ("|f8", "|f8")] {
        let bytes = npy(&format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}"), &one);
        let e = zip::read(Cursor::new(archive(&[("h_storage_values.npy", &bytes), ("h.json", JSON.as_bytes())]))).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)));
        assert_eq!(e.to_string(), format!("unsupported: h.json:storage.values (h_storage_values.npy): .npy dtype {what:?}"));
    }
    assert_eq!(read_error(&[("h.json", b"{\"uhi_schema\": 1,")]), "h.json: JSON syntax: EOF while parsing a value at line 1 column 17");
    assert_eq!(read_error(&[("h.json", b"\xff")]), "h.json: the JSON entry is not UTF-8 text");
    // Not a zip archive at all.
    assert!(matches!(zip::read(Cursor::new(b"PK nothing".to_vec())), Err(Error::Zip(_))));
}

#[test]
fn writing_refuses_bad_names_and_histograms() {
    let h = weighted();
    let e = zip::write(Cursor::new(Vec::new()), [("", &h)]).unwrap_err();
    assert_eq!(e.to_string(), r#""" cannot name a histogram"#);
    let mut bad = weighted();
    bad.storage = Storage::Weighted { values: vec![0.0; 4], variances: vec![0.0; 3] };
    let e = zip::write(Cursor::new(Vec::new()), [("ok", &h), ("bad", &bad)]).unwrap_err();
    assert_eq!(e.to_string(), "bad.json:storage.variances: 3 numbers for the 4 cells of shape [4] (flow bins included)");
}
