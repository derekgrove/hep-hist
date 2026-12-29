//! The zip form: entries written, CRC32 verification, Deflate compression, zip-bomb bounds, sparse storage,
//! selective reading, and errors of archives assembled by hand.

use std::io::{Cursor, Read, Write};

use hep_hist::zip::{Compression, WriteOptions, ZipReader};
use hep_hist::{zip, Axis, AxisKind, Error, Histogram, Storage, StorageType, MAX_CELLS};

fn weighted() -> Histogram {
    Histogram::new(
        vec![Axis::variable([0.0, 1.0, 3.0])],
        Storage::Weighted {
            values: vec![0.0, 2.0, 1.5, 0.0],
            variances: vec![0.0, 4.0, 1.25, 0.0],
        },
    )
    .unwrap()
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
    archive_with(entries, ::zip::CompressionMethod::Stored)
}

/// An archive of these entries with a chosen compression method.
fn archive_with(entries: &[(&str, &[u8])], method: ::zip::CompressionMethod) -> Vec<u8> {
    let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in entries {
        z.start_file(
            *name,
            ::zip::write::SimpleFileOptions::default().compression_method(method),
        )
        .unwrap();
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
    zip::read(Cursor::new(archive(entries)))
        .unwrap_err()
        .to_string()
}

/// Finds the byte offsets of an entry's local file header and central directory header.
fn header_offsets(bytes: &[u8], entry_name: &str) -> (usize, usize) {
    let mut archive = ::zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    let idx = archive.index_for_name(entry_name).unwrap();
    let raw = archive.by_index_raw(idx).unwrap();
    (
        raw.header_start() as usize,
        raw.central_header_start() as usize,
    )
}

/// Patches the 2-byte compression method in both local and central directory headers.
fn patch_compression_method(bytes: &mut [u8], entry_name: &str, method: u16) {
    let (lh, cd) = header_offsets(bytes, entry_name);
    assert_eq!(&bytes[lh..lh + 4], b"PK\x03\x04");
    assert_eq!(&bytes[cd..cd + 4], b"PK\x01\x02");
    bytes[lh + 8..lh + 10].copy_from_slice(&method.to_le_bytes());
    bytes[cd + 10..cd + 12].copy_from_slice(&method.to_le_bytes());
}

/// Patches the 4-byte uncompressed size in both local and central directory headers.
fn patch_uncompressed_size(bytes: &mut [u8], entry_name: &str, size: u32) {
    let (lh, cd) = header_offsets(bytes, entry_name);
    assert_eq!(&bytes[lh..lh + 4], b"PK\x03\x04");
    assert_eq!(&bytes[cd..cd + 4], b"PK\x01\x02");
    bytes[lh + 22..lh + 26].copy_from_slice(&size.to_le_bytes());
    bytes[cd + 24..cd + 28].copy_from_slice(&size.to_le_bytes());
}

/// Patches the raw payload byte at `offset_in_entry` inside `entry_name` without updating CRC32.
fn flip_payload_byte(bytes: &mut [u8], entry_name: &str, offset_in_entry: usize, xor_mask: u8) {
    let data_start = {
        let mut archive = ::zip::ZipArchive::new(Cursor::new(&*bytes)).unwrap();
        let idx = archive.index_for_name(entry_name).unwrap();
        let raw = archive.by_index_raw(idx).unwrap();
        raw.data_start().unwrap() as usize
    };
    bytes[data_start + offset_in_entry] ^= xor_mask;
}

/// Replaces `from` with `to` (same byte length) in both local and central directory headers of `from`.
fn rename_entry_in_place(bytes: &mut [u8], from: &str, to: &str) {
    assert_eq!(from.len(), to.len());
    let (lh, cd) = header_offsets(bytes, from);
    assert_eq!(&bytes[lh + 30..lh + 30 + from.len()], from.as_bytes());
    assert_eq!(&bytes[cd + 46..cd + 46 + from.len()], from.as_bytes());
    bytes[lh + 30..lh + 30 + from.len()].copy_from_slice(to.as_bytes());
    bytes[cd + 46..cd + 46 + from.len()].copy_from_slice(to.as_bytes());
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

const JSON: &str = r#"{"uhi_schema": 1, "axes": [{"type": "regular", "lower": 0, "upper": 1, "bins": 1, "underflow": false, "overflow": false, "circular": false}],
    "storage": {"type": "double", "values": "h_storage_values.npy"}}"#;

const SCALAR_JSON_1: &str = r#"{"uhi_schema":1,"axes":[],"storage":{"type":"int","values":5}}"#;
const SCALAR_JSON_2: &str = r#"{"uhi_schema":1,"axes":[],"storage":{"type":"int","values":9}}"#;

#[test]
fn the_entries_are_laid_out_as_uhi_lays_them_out() {
    let h = weighted();
    let bytes = zip::write(Cursor::new(Vec::new()), [("run1/h", &h)])
        .unwrap()
        .into_inner();
    let entries = entries(&bytes);
    let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "run1/h_axis_0_edges.npy",
            "run1/h_storage_values.npy",
            "run1/h_storage_variances.npy",
            "run1/h.json"
        ]
    );
    let json = String::from_utf8(entries[3].1.clone()).unwrap();
    assert!(
        json.ends_with(
            r#""axes":[{"type":"variable","edges":"run1/h_axis_0_edges.npy","underflow":true,"overflow":true,"circular":false}],"storage":{"type":"weighted","values":"run1/h_storage_values.npy","variances":"run1/h_storage_variances.npy"}}"#
        ),
        "{json}"
    );
    // numpy.save's header for a float64 array of 3 numbers, padded to 128 bytes, then the numbers.
    let header =
        b"\x93NUMPY\x01\x00\x76\x00{'descr': '<f8', 'fortran_order': False, 'shape': (3,), }";
    assert_eq!(&entries[0].1[..header.len()], header);
    assert_eq!(entries[0].1.len(), 128 + 3 * 8);
    assert_eq!(entries[0].1[127], b'\n');
    assert_eq!(&entries[0].1[136..144], &1.0f64.to_le_bytes()[..]);
    // The same histograms give the same bytes (entries dated 1980-01-01).
    assert_eq!(
        zip::write(Cursor::new(Vec::new()), [("run1/h", &h)])
            .unwrap()
            .into_inner(),
        bytes
    );
    assert_eq!(zip::read(Cursor::new(bytes)).unwrap()["run1/h"], h);
}

#[test]
fn arrays_may_also_be_inline_and_entries_other_than_json_are_ignored() {
    let text = r#"{"uhi_schema": 1, "axes": [], "storage": {"type": "int", "values": 5}}"#;
    let read = zip::read(Cursor::new(archive(&[
        ("a.json", text.as_bytes()),
        ("notes.txt", b"x"),
        ("dir/", b""),
    ])))
    .unwrap();
    assert_eq!(read.len(), 1);
    assert_eq!(read["a"].storage, Storage::Int { values: vec![5] });
}

#[test]
fn file_round_trip() {
    let path =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("hep-hist-zip-file-round-trip.zip");
    zip::write_file(&path, [("a", &weighted()), ("b", &weighted())]).unwrap();
    let read = zip::read_file(&path).unwrap();
    assert_eq!((read.len(), &read["b"]), (2, &weighted()));
}

#[test]
fn errors_name_the_entry_and_the_array() {
    let one = 7.5f64.to_le_bytes();
    let good = npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }",
        &one,
    );
    assert_eq!(
        read_error(&[("h.json", JSON.as_bytes())]),
        r#"h.json:storage.values: the zip file has no entry "h_storage_values.npy""#
    );
    let twice = JSON.replace(
        r#""type": "double""#,
        r#""type": "weighted", "variances": "h_storage_values.npy""#,
    );
    assert_eq!(
        read_error(&[
            ("h_storage_values.npy", &good),
            ("h.json", twice.as_bytes())
        ]),
        r#"h.json:storage.variances: the zip entry "h_storage_values.npy" is the array of an earlier key too"#
    );
    // A Fortran-ordered shape with a 0 among dimensions whose product overflows: no numbers, so no reordering.
    let huge = "{'descr': '<f8', 'fortran_order': True, 'shape': (0, 4294967296, 4294967296, 4294967296), }";
    let many = format!(
        "{{'descr': '<f8', 'fortran_order': True, 'shape': ({}), }}",
        ["1"; 65].join(", ")
    );
    let cases: [(Vec<u8>, &str); 10] = [
        (
            npy(huge, &[]),
            "an array of shape [0, 4294967296, 4294967296, 4294967296] for axes of lengths [1] (flow bins included)",
        ),
        (npy(&many, &one), "an array of 65 dimensions (at most 64)"),
        (
            b"not an array".to_vec(),
            "not a .npy array (no \\x93NUMPY magic string)",
        ),
        (
            npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", &one),
            "8 bytes of data for shape [2] of <f8 (2 numbers of 8 bytes)",
        ),
        (
            npy("{'descr': '<f8', 'fortran_order': False, }", &one),
            "descr, fortran_order or shape missing in the .npy header \"{'descr': '<f8', 'fortran_order': False, }\"",
        ),
        (
            npy("{'descr': [('a', '<f8')], 'fortran_order': False, 'shape': (1,), }", &one),
            "a structured dtype (not one number per element) in the .npy header \"{'descr': [('a', '<f8')], 'fortran_order': False, 'shape': (1,), }\"",
        ),
        (
            npy("{'descr': '<f8', 'fortran_order': Maybe, 'shape': (1,), }", &one),
            "True or False expected at byte 34 in the .npy header \"{'descr': '<f8', 'fortran_order': Maybe, 'shape': (1,), }\"",
        ),
        (
            npy("{'descr': '<f8', 'shape': (1,), 'fortran_order': False, 'x': 1}", &one),
            "the key \"x\" in the .npy header \"{'descr': '<f8', 'shape': (1,), 'fortran_order': False, 'x': 1}\"",
        ),
        (
            npy("{'descr': '<f8', 'fortran_order': False, 'shape': (1, 1), }", &one),
            "an array of shape [1, 1] for axes of lengths [1] (flow bins included)",
        ),
        (
            b"\x93NUMPY\x02\x00\x10".to_vec(),
            "a .npy file of 9 bytes, cut short in its header",
        ),
    ];
    for (bytes, reason) in cases {
        let e = read_error(&[
            ("h_storage_values.npy", &bytes),
            ("h.json", JSON.as_bytes()),
        ]);
        let prefix = if reason.starts_with("an array of shape") {
            "h.json:storage.values"
        } else {
            "h.json:storage.values (h_storage_values.npy)"
        };
        assert_eq!(e, format!("{prefix}: {reason}"));
    }
    for (descr, what) in [
        ("<f2", "<f2"),
        ("<c16", "<c16"),
        ("=f8", "=f8"),
        ("|f8", "|f8"),
    ] {
        let bytes = npy(
            &format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}"),
            &one,
        );
        let e = zip::read(Cursor::new(archive(&[
            ("h_storage_values.npy", &bytes),
            ("h.json", JSON.as_bytes()),
        ])))
        .unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)));
        assert_eq!(
            e.to_string(),
            format!(
                "unsupported: h.json:storage.values (h_storage_values.npy): .npy dtype {what:?}"
            )
        );
    }
    assert_eq!(
        read_error(&[("h.json", b"{\"uhi_schema\": 1,")]),
        "h.json: JSON syntax: EOF while parsing a value at line 1 column 17"
    );
    assert_eq!(
        read_error(&[("h.json", b"\xff")]),
        "h.json: the JSON entry is not UTF-8 text"
    );
    // Not a zip archive at all.
    assert!(matches!(
        zip::read(Cursor::new(b"PK nothing".to_vec())),
        Err(Error::Zip(_))
    ));
}

#[test]
fn writing_refuses_bad_names_and_histograms() {
    let h = weighted();
    let e = zip::write(Cursor::new(Vec::new()), [("", &h)]).unwrap_err();
    assert_eq!(e.to_string(), r#""" cannot name a histogram"#);
    let mut bad = weighted();
    bad.storage = Storage::Weighted {
        values: vec![0.0; 4],
        variances: vec![0.0; 3],
    };
    let e = zip::write(Cursor::new(Vec::new()), [("ok", &h), ("bad", &bad)]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "bad.json:storage.variances: 3 numbers for the 4 cells of shape [4] (flow bins included)"
    );
}

#[test]
fn crc32_mismatch_is_rejected_on_stored_and_deflated_entries() {
    // 1. Flip a byte inside a stored .npy payload (leaving valid .npy syntax, changing one float bit).
    let mut stored = zip::write(Cursor::new(Vec::new()), [("h", &weighted())])
        .unwrap()
        .into_inner();
    flip_payload_byte(&mut stored, "h_storage_values.npy", 130, 0x01);
    let e = zip::read(Cursor::new(&stored)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("Invalid checksum"), "{e}");

    // 2. Flip a digit inside a stored .json payload (still valid JSON & schema: '5' -> '4').
    let mut stored_json = archive(&[("h.json", SCALAR_JSON_1.as_bytes())]);
    let five_pos = SCALAR_JSON_1.find('5').unwrap();
    flip_payload_byte(&mut stored_json, "h.json", five_pos, b'5' ^ b'4');
    let e = zip::read(Cursor::new(&stored_json)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("Invalid checksum"), "{e}");

    // 3. Flip a byte in a deflated .npy payload and in a deflated .json payload.
    let opts = WriteOptions::new().with_compression(Compression::Deflated);
    let deflated = zip::write_with(Cursor::new(Vec::new()), [("h", &weighted())], &opts)
        .unwrap()
        .into_inner();
    let mut bad_deflated_npy = deflated.clone();
    flip_payload_byte(&mut bad_deflated_npy, "h_storage_values.npy", 5, 0x01);
    let e = zip::read(Cursor::new(&bad_deflated_npy)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");

    let mut bad_deflated_json = deflated.clone();
    flip_payload_byte(&mut bad_deflated_json, "h.json", 5, 0x01);
    let e = zip::read(Cursor::new(&bad_deflated_json)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");

    // 4. Corrupt only the CRC32 header field on valid deflated entries so inflation succeeds and CRC32 rejects it.
    for entry in ["h_storage_values.npy", "h.json"] {
        let mut bad_crc = deflated.clone();
        let (lh, cd) = header_offsets(&bad_crc, entry);
        bad_crc[lh + 14] ^= 0x01;
        bad_crc[cd + 16] ^= 0x01;
        let e = zip::read(Cursor::new(&bad_crc)).unwrap_err();
        assert!(matches!(e, Error::Invalid { .. }), "{entry}: {e:?}");
        assert!(e.to_string().contains("Invalid checksum"), "{entry}: {e}");
    }
}

#[test]
fn invalid_and_duplicate_json_entry_names_are_rejected() {
    // Empty name (".json")
    let empty_name = archive(&[(".json", SCALAR_JSON_1.as_bytes())]);
    let e = zip::read(Cursor::new(&empty_name)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(
        e.to_string().contains(r#""" cannot name a histogram"#),
        "{e}"
    );
    assert!(matches!(
        zip::names(Cursor::new(&empty_name)),
        Err(Error::Invalid { .. })
    ));

    // Reserved name ("uhi_schema.json")
    let schema_name = archive(&[("uhi_schema.json", SCALAR_JSON_1.as_bytes())]);
    let e = zip::read(Cursor::new(&schema_name)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(
        e.to_string()
            .contains(r#""uhi_schema" cannot name a histogram"#),
        "{e}"
    );
    assert!(matches!(
        zip::names(Cursor::new(&schema_name)),
        Err(Error::Invalid { .. })
    ));

    // Duplicate "h.json" in the central directory (valid zip with two "h.json" entries).
    let mut dup = archive(&[
        ("h.json", SCALAR_JSON_1.as_bytes()),
        ("x.json", SCALAR_JSON_2.as_bytes()),
    ]);
    rename_entry_in_place(&mut dup, "x.json", "h.json");
    let e = zip::read(Cursor::new(&dup)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("h.json"), "{e}");
    assert!(matches!(
        zip::names(Cursor::new(&dup)),
        Err(Error::Invalid { .. })
    ));
    assert!(matches!(
        zip::read_one(Cursor::new(&dup), "h"),
        Err(Error::Invalid { .. })
    ));

    // Duplicate non-.json entry does NOT cause a false positive.
    let mut dup_txt = archive(&[
        ("a.txt", b"first"),
        ("b.txt", b"second"),
        ("h.json", SCALAR_JSON_1.as_bytes()),
    ]);
    rename_entry_in_place(&mut dup_txt, "b.txt", "a.txt");
    let read = zip::read(Cursor::new(&dup_txt)).unwrap();
    assert_eq!(read.len(), 1);
    assert_eq!(read["h"].storage, Storage::Int { values: vec![5] });

    // Archive with a zip comment exercises the fallback central directory scan cleanly.
    let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
    z.set_comment("archive comment");
    let opts = ::zip::write::SimpleFileOptions::default()
        .compression_method(::zip::CompressionMethod::Stored);
    z.start_file("h.json", opts).unwrap();
    z.write_all(SCALAR_JSON_1.as_bytes()).unwrap();
    let commented = z.finish().unwrap().into_inner();
    assert_eq!(
        zip::read(Cursor::new(&commented)).unwrap()["h"].storage,
        Storage::Int { values: vec![5] }
    );
}

#[test]
fn deflated_write_and_read_round_trip() {
    let big = Histogram::new(
        vec![Axis::regular(200, 0.0, 200.0)],
        Storage::Weighted {
            values: (0..202)
                .map(|k| if k % 17 == 0 { k as f64 } else { 0.0 })
                .collect(),
            variances: (0..202)
                .map(|k| if k % 17 == 0 { k as f64 * 0.5 } else { 0.0 })
                .collect(),
        },
    )
    .unwrap();
    let stored = zip::write(Cursor::new(Vec::new()), [("big", &big)])
        .unwrap()
        .into_inner();
    let opts = WriteOptions::new().with_compression(Compression::Deflated);
    let deflated = zip::write_with(Cursor::new(Vec::new()), [("big", &big)], &opts)
        .unwrap()
        .into_inner();
    // Deterministic bytes and visibly smaller than stored.
    assert_eq!(
        zip::write_with(Cursor::new(Vec::new()), [("big", &big)], &opts)
            .unwrap()
            .into_inner(),
        deflated
    );
    assert!(
        deflated.len() < stored.len(),
        "deflated {} should be smaller than stored {}",
        deflated.len(),
        stored.len()
    );
    // Every entry uses Deflated compression.
    let mut raw_archive = ::zip::ZipArchive::new(Cursor::new(&deflated)).unwrap();
    for i in 0..raw_archive.len() {
        assert_eq!(
            raw_archive.by_index_raw(i).unwrap().compression(),
            ::zip::CompressionMethod::Deflated
        );
    }
    assert_eq!(zip::read(Cursor::new(&deflated)).unwrap()["big"], big);

    // File helper round-trip with Deflated.
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("hep-hist-zip-deflated-round-trip.zip");
    zip::write_file_with(&path, [("big", &big)], &opts).unwrap();
    assert_eq!(zip::read_file(&path).unwrap()["big"], big);
}

#[test]
fn unsupported_compression_methods_are_refused_by_name() {
    for (method, expected_label) in [
        (9u16, "Deflate64, method 9"),
        (12u16, "bzip2, method 12"),
        (14u16, "LZMA, method 14"),
        (93u16, "Zstandard, method 93"),
        (95u16, "XZ, method 95"),
    ] {
        let mut bytes = archive(&[("h.json", SCALAR_JSON_1.as_bytes())]);
        patch_compression_method(&mut bytes, "h.json", method);
        let e = zip::read(Cursor::new(&bytes)).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{method}: {e:?}");
        assert!(
            e.to_string().contains("h.json") && e.to_string().contains(expected_label),
            "{method}: {e}"
        );
    }
}

#[test]
fn zip_bomb_defenses_block_all_four_vectors() {
    // Vector (a): declared uncompressed_size > DEFAULT_MAX_DECOMPRESSED_BYTES (rejected upfront, 0 allocation).
    let mut huge_declared = archive_with(
        &[("h.json", SCALAR_JSON_1.as_bytes())],
        ::zip::CompressionMethod::Deflated,
    );
    patch_uncompressed_size(&mut huge_declared, "h.json", 3_000_000_000);
    let e = zip::read(Cursor::new(&huge_declared)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("exceeding"), "{e}");

    // Vector (b): declared size <= 2 GiB on a tiny truncated deflated stream (never pre-allocates 500 MB!).
    let mut fake_large_truncated = archive_with(
        &[("h.json", SCALAR_JSON_1.as_bytes())],
        ::zip::CompressionMethod::Deflated,
    );
    patch_uncompressed_size(&mut fake_large_truncated, "h.json", 500_000_000);
    let e = zip::read(Cursor::new(&fake_large_truncated)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("holds"), "{e}");

    // Vector (c): tiny declared size (100 bytes) on a 2 MiB deflated stream of zeros (~2 KB compressed).
    let zeros = vec![0u8; 2 * 1024 * 1024];
    let mut lying_small = archive_with(&[("h.json", &zeros)], ::zip::CompressionMethod::Deflated);
    assert!(lying_small.len() < 16 * 1024);
    patch_uncompressed_size(&mut lying_small, "h.json", 100);
    let e = zip::read(Cursor::new(&lying_small)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(
        e.to_string()
            .contains("yields more than its declared 100 bytes"),
        "{e}"
    );

    // Vector (d): honest deflated stream exceeding cumulative ZipReader::with_max_decompressed_bytes limit.
    let honest_bomb = archive_with(&[("h.json", &zeros)], ::zip::CompressionMethod::Deflated);
    let e = ZipReader::new(Cursor::new(&honest_bomb))
        .unwrap()
        .with_max_decompressed_bytes(1024 * 1024)
        .read_all()
        .unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("exceeding"), "{e}");

    // Cumulative limit across multiple valid histograms: first histogram fits, second pushes past the cap.
    let h = Histogram::new(
        vec![Axis::regular(200, 0.0, 1.0)],
        Storage::Double {
            values: vec![1.0; 202],
        },
    )
    .unwrap();
    let multi = zip::write_with(
        Cursor::new(Vec::new()),
        [("a", &h), ("b", &h)],
        &WriteOptions::new().with_compression(Compression::Deflated),
    )
    .unwrap()
    .into_inner();
    let mut reader = ZipReader::new(Cursor::new(&multi))
        .unwrap()
        .with_max_decompressed_bytes(2500);
    assert_eq!(reader.read("a").unwrap(), h);
    let e = reader.read("b").unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("exceeding"), "{e}");

    // Stored entry claiming more bytes than the archive's length is refused upfront.
    let mut stored_lie = archive(&[("h.json", SCALAR_JSON_1.as_bytes())]);
    patch_uncompressed_size(&mut stored_lie, "h.json", 999_999);
    let e = zip::read(Cursor::new(&stored_lie)).unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("in an archive of"), "{e}");
}

#[test]
fn sparse_zip_writing_round_trips_all_storage_types() {
    let axis_2d = || {
        vec![
            Axis::regular(20, 0.0, 20.0),
            Axis::variable([0.0, 1.0, 5.0, 10.0]),
        ]
    };
    let cells = 22 * 5;

    let mut int_vals = vec![0i64; cells];
    int_vals[0] = 7;
    int_vals[53] = -4;
    let h_int = Histogram::new(axis_2d(), Storage::Int { values: int_vals }).unwrap();

    let mut dbl_vals = vec![0.0; cells];
    dbl_vals[12] = 3.25;
    dbl_vals[99] = f64::NAN;
    let h_dbl = Histogram::new(axis_2d(), Storage::Double { values: dbl_vals }).unwrap();

    let mut w_vals = vec![0.0; cells];
    let mut w_vars = vec![0.0; cells];
    w_vals[3] = 2.5;
    w_vars[3] = 1.25;
    w_vars[40] = 0.5; // zero value but non-zero variance must be kept!
    let h_weighted = Histogram::new(
        axis_2d(),
        Storage::Weighted {
            values: w_vals,
            variances: w_vars,
        },
    )
    .unwrap();

    let mut m_counts = vec![0.0; cells];
    let mut m_vals = vec![0.0; cells];
    let mut m_vars = vec![0.0; cells];
    m_counts[8] = 2.0;
    m_vals[8] = 4.0;
    m_vars[8] = 1.0;
    let h_mean = Histogram::new(
        axis_2d(),
        Storage::Mean {
            counts: m_counts,
            values: m_vals,
            variances: m_vars,
        },
    )
    .unwrap();

    let mut wm_w = vec![0.0; cells];
    let mut wm_w2 = vec![0.0; cells];
    let mut wm_vals = vec![0.0; cells];
    let mut wm_vars = vec![f64::NAN; cells];
    wm_w[1] = 2.0;
    wm_w2[1] = 2.0;
    wm_vals[1] = 3.0;
    wm_vars[1] = 0.5;
    wm_w[10] = 1.0;
    wm_w2[10] = 1.0;
    wm_vals[10] = 5.0; // single fill: variance is NaN, kept because sum_of_weights != 0
    let h_wmean = Histogram::new(
        axis_2d(),
        Storage::WeightedMean {
            sum_of_weights: wm_w,
            sum_of_weights_squared: wm_w2,
            values: wm_vals,
            variances: wm_vars,
        },
    )
    .unwrap();

    let h_all_zero = Histogram::zeros(axis_2d(), StorageType::Int).unwrap();
    let h_all_zero_wmean = Histogram::zeros(axis_2d(), StorageType::WeightedMean).unwrap();
    let h_empty = Histogram::new(axis_2d(), Storage::Empty(StorageType::Weighted)).unwrap();
    let h_scalar = Histogram::new(vec![], Storage::Double { values: vec![42.0] }).unwrap();

    let all: Vec<(&str, &Histogram)> = vec![
        ("int", &h_int),
        ("double", &h_dbl),
        ("weighted", &h_weighted),
        ("mean", &h_mean),
        ("weighted_mean", &h_wmean),
        ("all_zero", &h_all_zero),
        ("all_zero_wmean", &h_all_zero_wmean),
        ("empty", &h_empty),
        ("scalar", &h_scalar),
    ];

    for compression in [Compression::Stored, Compression::Deflated] {
        let opts = WriteOptions::new()
            .with_compression(compression)
            .with_sparse(true);
        let bytes = zip::write_with(Cursor::new(Vec::new()), all.iter().copied(), &opts)
            .unwrap()
            .into_inner();
        let entry_names: Vec<String> = entries(&bytes).into_iter().map(|(n, _)| n).collect();
        // Sparse storages emit *_storage_index.npy; empty and scalar stay dense/empty without index.
        for name in [
            "int",
            "double",
            "weighted",
            "mean",
            "weighted_mean",
            "all_zero",
            "all_zero_wmean",
        ] {
            assert!(
                entry_names
                    .iter()
                    .any(|n| n == &format!("{name}_storage_index.npy")),
                "missing index entry for {name}"
            );
        }
        assert!(!entry_names.iter().any(|n| n == "empty_storage_index.npy"));
        assert!(!entry_names.iter().any(|n| n == "scalar_storage_index.npy"));

        let read = zip::read(Cursor::new(&bytes)).unwrap();
        assert_eq!(read.len(), all.len());
        for (name, expected) in &all {
            let got = &read[*name];
            assert_eq!(got.axes, expected.axes, "{name}");
            assert!(
                same_storage_bits(&got.storage, &expected.storage),
                "{name}: got {:?}, expected {:?}",
                got.storage,
                expected.storage
            );
        }
    }

    // Sparse stored archive is much smaller than dense stored archive for a sparse 100x100 histogram.
    let mut sparse_grid = vec![0.0; 102 * 102];
    sparse_grid[10] = 1.0;
    sparse_grid[5000] = 2.0;
    let h_grid = Histogram::new(
        vec![Axis::regular(100, 0.0, 1.0), Axis::regular(100, 0.0, 1.0)],
        Storage::Double {
            values: sparse_grid,
        },
    )
    .unwrap();
    let dense_bytes = zip::write(Cursor::new(Vec::new()), [("g", &h_grid)])
        .unwrap()
        .into_inner();
    let sparse_bytes = zip::write_with(
        Cursor::new(Vec::new()),
        [("g", &h_grid)],
        &WriteOptions::new().with_sparse(true),
    )
    .unwrap()
    .into_inner();
    assert!(
        sparse_bytes.len() * 10 < dense_bytes.len(),
        "sparse {} vs dense {}",
        sparse_bytes.len(),
        dense_bytes.len()
    );
}

#[test]
fn selective_reading_with_zip_reader_and_corrupt_siblings() {
    let h1 = weighted();
    let h2 = Histogram::new(
        vec![Axis::regular(3, 0.0, 3.0)],
        Storage::Int {
            values: vec![1, 2, 3, 4, 5],
        },
    )
    .unwrap();
    let h3 = Histogram::new(vec![], Storage::Double { values: vec![9.5] }).unwrap();

    let bytes = zip::write(
        Cursor::new(Vec::new()),
        [("c", &h3), ("a", &h1), ("sub/b", &h2)],
    )
    .unwrap()
    .into_inner();

    // Archive order is preserved by names().
    assert_eq!(
        zip::names(Cursor::new(&bytes)).unwrap(),
        ["c", "a", "sub/b"]
    );
    assert_eq!(zip::read_one(Cursor::new(&bytes), "sub/b").unwrap(), h2);

    let mut reader = ZipReader::new(Cursor::new(&bytes)).unwrap();
    assert_eq!(reader.names(), ["c", "a", "sub/b"]);
    assert!(reader.contains("a"));
    assert!(reader.contains("sub/b"));
    assert!(!reader.contains("missing"));
    assert!(!reader.contains("a.json"));
    // Can read selectively in any order, even reading the same histogram twice.
    assert_eq!(reader.read("a").unwrap(), h1);
    assert_eq!(reader.read("a").unwrap(), h1);
    assert_eq!(reader.read("c").unwrap(), h3);
    let e = reader.read("missing").unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("missing"), "{e}");

    // File helpers.
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("hep-hist-zip-selective.zip");
    zip::write_file(&path, [("c", &h3), ("a", &h1), ("sub/b", &h2)]).unwrap();
    assert_eq!(zip::read_file_one(&path, "a").unwrap(), h1);
    let mut file_reader = ZipReader::open(&path).unwrap();
    assert_eq!(file_reader.names(), ["c", "a", "sub/b"]);
    assert_eq!(file_reader.read_all().unwrap().len(), 3);

    // Sibling isolation: corrupt JSON, corrupt CRC32, unsupported compression, and missing .npy siblings
    // must NOT prevent reading a valid sibling via read_one / ZipReader::read!
    let mut mixed = archive(&[
        ("good.json", SCALAR_JSON_1.as_bytes()),
        ("bad_json.json", b"{not json"),
        ("bad_crc.json", SCALAR_JSON_2.as_bytes()),
        ("bad_method.json", SCALAR_JSON_2.as_bytes()),
        ("bad_npy.json", JSON.as_bytes()),
    ]);
    flip_payload_byte(&mut mixed, "bad_crc.json", 0, 0x01);
    patch_compression_method(&mut mixed, "bad_method.json", 93);

    assert_eq!(
        zip::names(Cursor::new(&mixed)).unwrap(),
        ["good", "bad_json", "bad_crc", "bad_method", "bad_npy"]
    );
    let good = zip::read_one(Cursor::new(&mixed), "good").unwrap();
    assert_eq!(good.storage, Storage::Int { values: vec![5] });

    let mut r = ZipReader::new(Cursor::new(&mixed)).unwrap();
    assert_eq!(
        r.read("good").unwrap().storage,
        Storage::Int { values: vec![5] }
    );
    assert!(r.read("bad_json").is_err());
    assert!(r.read("bad_crc").is_err());
    assert!(matches!(r.read("bad_method"), Err(Error::Unsupported(_))));
    assert!(r.read("bad_npy").is_err());
    assert!(zip::read(Cursor::new(&mixed)).is_err());

    // Cross-histogram shared .npy: individual selective reads succeed, while read_all refuses the reuse.
    let one = 7.5f64.to_le_bytes();
    let shared_npy = npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }",
        &one,
    );
    let shared = archive(&[
        ("h_storage_values.npy", &shared_npy),
        ("h1.json", JSON.as_bytes()),
        ("h2.json", JSON.as_bytes()),
    ]);
    let mut r = ZipReader::new(Cursor::new(&shared)).unwrap();
    assert_eq!(
        r.read("h1").unwrap().storage,
        Storage::Double { values: vec![7.5] }
    );
    assert_eq!(
        r.read("h2").unwrap().storage,
        Storage::Double { values: vec![7.5] }
    );
    let e = r.read_all().unwrap_err();
    assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
    assert!(e.to_string().contains("earlier key too"), "{e}");
}

/// Replaces the ASCII entry name `from` with equal-length raw bytes `to` in both local and central headers.
fn rename_to_bytes(mut bytes: Vec<u8>, from: &str, to: &[u8]) -> Vec<u8> {
    assert_eq!(from.len(), to.len());
    let (local, central) = header_offsets(&bytes, from);
    bytes[local + 30..][..to.len()].copy_from_slice(to);
    bytes[central + 46..][..to.len()].copy_from_slice(to);
    bytes
}

fn assert_repeated(bytes: &[u8], name: &str) {
    let expected = format!("{name}: the zip entry {name:?} appears more than once");
    for e in [
        zip::read(Cursor::new(bytes)).unwrap_err(),
        zip::names(Cursor::new(bytes)).unwrap_err(),
        zip::read_one(Cursor::new(bytes), "h").unwrap_err(),
    ] {
        assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
        assert_eq!(e.to_string(), expected);
    }
}

/// Verifies duplicate `.json` detection across filename encodings (UTF-8 vs CP437), trailing archive comments
/// (including fake EOCD comments), prepended bytes (SFX archives), and ZIP64.
#[test]
fn repeated_json_names_are_found_in_any_archive() {
    let (one, two) = (SCALAR_JSON_1.as_bytes(), SCALAR_JSON_2.as_bytes());
    // "\u{e9}.json": UTF-8 in one entry, CP437 (0x82) in the other.
    let encodings = |ascii: &str| {
        let bytes = archive(&[("\u{e9}.json", one), (ascii, two)]);
        rename_to_bytes(bytes, ascii, &[&[0x82], &ascii.as_bytes()[1..]].concat())
    };
    assert_repeated(&encodings("e.json"), "\u{e9}.json");
    let distinct = encodings("ex.json");
    assert_eq!(
        zip::names(Cursor::new(&distinct)).unwrap(),
        ["\u{e9}", "\u{e9}x"]
    );
    assert_eq!(
        zip::read(Cursor::new(&distinct)).unwrap()["\u{e9}x"].storage,
        Storage::Int { values: vec![9] }
    );

    let plain = archive(&[("h.json", one), ("x.json", two)]);
    let repeated = rename_to_bytes(plain.clone(), "x.json", b"h.json");
    assert_repeated(&repeated, "h.json");
    let commented = |bytes: &[u8], comment: &[u8]| {
        let length = (comment.len() as u16).to_le_bytes();
        [&bytes[..bytes.len() - 2], &length, comment].concat()
    };
    let comment = b"made by hand";
    assert_eq!(
        zip::names(Cursor::new(commented(&plain, comment))).unwrap(),
        ["h", "x"]
    );
    assert_repeated(&commented(&repeated, comment), "h.json");
    // A trailing comment shaped like a valid EOCD record supersedes the earlier EOCD (here indexing only entry 0).
    let mut end = plain[plain.len() - 22..].to_vec();
    end[8..12].copy_from_slice(&[1, 0, 1, 0]);
    let first = zip::read(Cursor::new(commented(&plain, &end))).unwrap();
    assert_eq!(first.keys().collect::<Vec<_>>(), ["h"]);
    // Prepended prefix bytes (as in a self-extracting archive).
    let after = |bytes: &[u8]| [b"#!/bin/sh\nexit\n", bytes].concat();
    assert_eq!(zip::names(Cursor::new(after(&plain))).unwrap(), ["h", "x"]);
    assert!(zip::names(Cursor::new(after(&repeated))).is_err());
}

/// Verifies ZIP64 archives with >65,535 entries, both valid and with duplicate `.json` names.
#[test]
fn archives_of_more_than_65535_entries() {
    let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = ::zip::write::SimpleFileOptions::default()
        .compression_method(::zip::CompressionMethod::Stored);
    z.start_file("h.json", options).unwrap();
    z.write_all(SCALAR_JSON_1.as_bytes()).unwrap();
    for i in 0..65_536 {
        z.start_file(format!("{i}"), options).unwrap();
    }
    z.start_file("x.json", options).unwrap();
    z.write_all(SCALAR_JSON_2.as_bytes()).unwrap();
    let bytes = z.finish().unwrap().into_inner();
    let read = zip::read(Cursor::new(&bytes)).unwrap();
    assert_eq!(read.keys().collect::<Vec<_>>(), ["h", "x"]);
    assert_eq!(read["x"].storage, Storage::Int { values: vec![9] });
    assert_repeated(&rename_to_bytes(bytes, "x.json", b"h.json"), "h.json");
}

/// Verifies zip-bomb defenses on `.npy` entries (for both variable-axis edges and storage arrays), including shared
/// entry references and sparse expansion budgets.
#[test]
fn zip_bombs_in_npy_entries() {
    let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (262144,), }";
    let zeros = npy(header, &vec![0; 2 << 20]);
    let deflated =
        |entries: &[(&str, &[u8])]| archive_with(entries, ::zip::CompressionMethod::Deflated);
    let edges_json = r#"{"uhi_schema":1,"axes":[{"type":"variable","edges":"b.npy","underflow":true,"overflow":true,"circular":false}],"storage":{"type":"int"}}"#;
    let values_json = JSON.replace("h_storage_values.npy", "b.npy");
    for (json, at) in [
        (edges_json, "h.json:axes[0].edges"),
        (values_json.as_str(), "h.json:storage.values"),
    ] {
        let bomb = deflated(&[("h.json", json.as_bytes()), ("b.npy", &zeros)]);
        assert!(bomb.len() < 16 << 10);
        let error = |bytes: &[u8], limit: u64| {
            let e = ZipReader::new(Cursor::new(bytes))
                .unwrap()
                .with_max_decompressed_bytes(limit)
                .read_all()
                .unwrap_err();
            assert!(matches!(e, Error::Invalid { .. }), "{e:?}");
            e.to_string()
        };
        let entry = format!("{at}: the zip entry \"b.npy\"");
        // Declared size exceeds the limit: rejected from the header before decompressing.
        let left = (1 << 20) - json.len();
        assert_eq!(
            error(&bomb, 1 << 20),
            format!(
                "{entry} claims {} bytes, exceeding the remaining decompressed-byte limit of {left} (max 1048576)",
                zeros.len()
            )
        );
        // Header claims fewer or more bytes than the deflated stream actually yields.
        for (claim, expected) in [
            (100, "yields more than its declared 100 bytes".to_string()),
            (0, "yields more than its declared 0 bytes".to_string()),
            (
                3 << 20,
                format!("holds {} of its 3145728 bytes", zeros.len()),
            ),
        ] {
            let mut lie = bomb.clone();
            patch_uncompressed_size(&mut lie, "b.npy", claim);
            assert_eq!(error(&lie, 1 << 30), format!("{entry} {expected}"));
        }
        // Within the byte limit, the entry decodes cleanly and fails on shape mismatch.
        assert!(error(&bomb, 1 << 30).starts_with(at));
    }

    // Multiple histograms referencing the same `.npy` entry: rejected on the second reference in `read_all`.
    let names: Vec<String> = (0..200).map(|i| format!("h{i}.json")).collect();
    let good = npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }",
        &1.5f64.to_le_bytes(),
    );
    let mut entries: Vec<(&str, &[u8])> = vec![("b.npy", &good)];
    entries.extend(names.iter().map(|n| (n.as_str(), values_json.as_bytes())));
    let shared = deflated(&entries);
    assert_eq!(
        zip::read(Cursor::new(&shared)).unwrap_err().to_string(),
        "h1.json:storage.values: the zip entry \"b.npy\" is the array of an earlier key too"
    );
    // Selective `ZipReader::read` allows reading histograms individually while still charging the cumulative byte budget.
    let limit = 2 * (good.len() + values_json.len()) as u64;
    let mut reader = ZipReader::new(Cursor::new(&shared))
        .unwrap()
        .with_max_decompressed_bytes(limit);
    assert_eq!(reader.read("h0").unwrap().values(true), [1.5]);
    assert_eq!(reader.read("h1").unwrap().values(true), [1.5]);
    let e = reader.read("h2").unwrap_err().to_string();
    assert!(
        e.ends_with(&format!("decompressed-byte limit of 0 (max {limit})")),
        "{e}"
    );

    // Sparse weighted histogram whose dense expansion (2 arrays × (MAX_CELLS/2 + 1)) exceeds the archive's MAX_CELLS budget.
    let sparse = format!(
        r#"{{"uhi_schema":1,"axes":[{{"type":"regular","lower":0,"upper":1,"bins":{},"underflow":false,"overflow":false,"circular":false}}],"storage":{{"type":"weighted","index":[[7]],"values":[1],"variances":[2]}}}}"#,
        MAX_CELLS / 2 + 1
    );
    let bytes = archive(&[("h.json", sparse.as_bytes())]);
    let e = zip::read(Cursor::new(bytes)).unwrap_err().to_string();
    assert!(e.starts_with("h.json:storage"), "{e}");
}

/// Verifies round-trips of zero-cell `.npy` shapes (dense and sparse) even when non-zero dimensions multiply past
/// `usize::MAX`, and rejects mismatched payloads or shapes.
#[test]
fn npy_shapes_without_cells() {
    let nothing = Axis::new(AxisKind::CategoryInt {
        categories: vec![],
        flow: false,
    });
    let huge = Axis::new(AxisKind::Regular {
        bins: MAX_CELLS,
        lower: 0.0,
        upper: 1.0,
        underflow: false,
        overflow: false,
        circular: false,
    });
    for axes in [
        vec![nothing.clone()],
        vec![huge.clone(), huge.clone(), huge.clone(), nothing.clone()],
        vec![nothing.clone(), huge.clone(), huge.clone(), huge],
    ] {
        for storage in [
            StorageType::Int,
            StorageType::Double,
            StorageType::Weighted,
            StorageType::Mean,
            StorageType::WeightedMean,
        ] {
            let h = Histogram::zeros(axes.clone(), storage).unwrap();
            assert_eq!(h.values(true), [0.0; 0]);
            for sparse in [false, true] {
                let options = WriteOptions::new().with_sparse(sparse);
                let bytes = zip::write_with(Cursor::new(Vec::new()), [("h", &h)], &options)
                    .unwrap()
                    .into_inner();
                assert_eq!(zip::read(Cursor::new(&bytes)).unwrap()["h"], h);
            }
        }
    }
    let json = r#"{"uhi_schema":1,"axes":[{"type":"category_int","categories":[],"flow":false}],"storage":{"type":"double","values":"v.npy"}}"#;
    let error = |shape: &str, data: &[u8]| {
        let header = format!("{{'descr': '<f8', 'fortran_order': False, 'shape': {shape}, }}");
        read_error(&[("h.json", json.as_bytes()), ("v.npy", &npy(&header, data))])
    };
    assert_eq!(
        error("(0,)", &[0; 8]),
        "h.json:storage.values (v.npy): 8 bytes of data for shape [0] of <f8 (0 numbers of 8 bytes)"
    );
    for shape in ["()", "(1,)"] {
        assert!(error(shape, &[]).contains("0 bytes of data for shape"));
    }
    assert!(error("(4294967296, 4294967296, 0)", &[]).starts_with(
        "h.json:storage.values: an array of shape [4294967296, 4294967296, 0] for axes of lengths [0]"
    ));
}
