//! Malformed input is an error, never a panic: the fixtures truncated and with bytes changed, and archives whose
//! `.npy` entries are corrupted behind valid zip checksums. Only that nothing panics is checked.

use std::io::{Cursor, Read, Write};

use hep_hist::{json, zip};

fn vector(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/vectors/python/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

/// A deterministic sequence of numbers (an LCG) to choose positions and bytes.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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
            errors += json::from_str_named(&String::from_utf8_lossy(&text[..cut])).is_err() as usize;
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
            z.start_file(name.as_str(), ::zip::write::SimpleFileOptions::default().compression_method(::zip::CompressionMethod::Stored)).unwrap();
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
    let dims = ["0", "1", "2", "3", "4294967296", "9223372036854775808", "18446744073709551615", "18446744073709551616"];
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
                let header = format!("{{'descr': '<f8', 'fortran_order': {fortran}, 'shape': ({},), }}", shape.join(", "));
                let mut npy = b"\x93NUMPY\x01\x00".to_vec();
                npy.extend_from_slice(&(header.len() as u16).to_le_bytes());
                npy.extend_from_slice(header.as_bytes());
                npy.extend(std::iter::repeat_n(0u8, 8 * numbers));
                let mut z = ::zip::ZipWriter::new(Cursor::new(Vec::new()));
                let options = ::zip::write::SimpleFileOptions::default().compression_method(::zip::CompressionMethod::Stored);
                z.start_file("h_storage_values.npy", options).unwrap();
                z.write_all(&npy).unwrap();
                z.start_file("h.json", options).unwrap();
                z.write_all(json).unwrap();
                let read = zip::read(Cursor::new(z.finish().unwrap().into_inner()));
                // Only the shape (2,) with two numbers fits the boolean axis.
                assert_eq!(read.is_ok(), shape == &["2"] && numbers == 2, "{header} with {numbers} numbers");
                cases += 1;
            }
        }
    }
    assert_eq!(cases, shapes.len() * 8);
}
