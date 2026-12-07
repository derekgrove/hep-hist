//! Files written by Python (`tests/vectors/uhi_vectors.py make` with uhi 1.2.1, boost-histogram 1.8.1 and hist
//! 2.12.1), read against the catalogue they were made from and against values worked out by hand.

mod common;

use std::collections::BTreeMap;
use std::io::Cursor;

use common::catalogue::{catalogue, same_content};
use hep_hist::{json, zip, AxisKind, Histogram, MetadataValue, Storage, StorageType};

fn vector(name: &str) -> String {
    format!("{}/tests/vectors/python/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn text(name: &str) -> String {
    std::fs::read_to_string(vector(name)).unwrap()
}

fn check_catalogue(read: &BTreeMap<String, Histogram>) {
    let expected = catalogue();
    assert_eq!(read.len(), expected.len());
    assert_eq!(expected.len(), 95);
    for (name, h) in &expected {
        let got = &read[name];
        same_content(got, h).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            got.writer_info.contains_key("boost-histogram"),
            "{name}: {:?}",
            got.writer_info
        );
    }
}

#[test]
fn the_95_histograms_of_the_catalogue_from_json() {
    check_catalogue(&json::from_str_named(&text("python.json")).unwrap());
}

#[test]
fn the_95_histograms_of_the_catalogue_from_zip() {
    check_catalogue(&zip::read_file(vector("python.zip")).unwrap());
}

#[test]
fn a_few_catalogue_cells_by_hand() {
    let read = json::from_str_named(&text("python.json")).unwrap();
    // int, regular 3 bins with underflow and overflow: 5 cells, values k + 1.
    let h = &read["int/reg_uo"];
    assert_eq!(
        h.storage,
        Storage::Int {
            values: vec![1, 2, 3, 4, 5]
        }
    );
    assert_eq!((h.shape(true), h.shape(false)), (vec![5], vec![3]));
    assert_eq!(h.values(false), [2.0, 3.0, 4.0]);
    // weighted, regular (3 + 2) x categories (3 + flow): cell (2, 1) is k = 2 * 4 + 1 = 9.
    let h = &read["weighted/reg_uo__str_flow"];
    assert_eq!(h.shape(true), [5, 4]);
    let k = h.position(&[2, 1], true).unwrap();
    assert_eq!(k, 9);
    assert_eq!(
        (h.values(true)[k], h.variances(true).unwrap()[k]),
        (5.0, 2.5)
    );
    // Without flow, bin (1, 1) is the same cell: x bin 1 is cell 2 after the underflow.
    assert_eq!(h.position(&[1, 1], false), Some(9));
    assert_eq!(
        h.values(false),
        [2.5, 3.0, 3.5, 4.5, 5.0, 5.5, 6.5, 7.0, 7.5]
    );
    // mean without axes: one cell, k = 0.
    let h = &read["mean/scalar"];
    assert_eq!(
        h.storage,
        Storage::Mean {
            counts: vec![2.0],
            values: vec![0.5],
            variances: vec![0.25]
        }
    );
    assert_eq!(h.shape(true), Vec::<usize>::new());
    assert_eq!(h.position(&[], true), Some(0));
}

#[test]
fn hist_names_labels_and_an_int64_fill() {
    let h = json::from_str(&text("hist.json")).unwrap();
    // Filled at -1, 0.5, 0.5, 2.5 and 7: underflow 1, bins 2 0 1, overflow 1.
    assert_eq!(
        h.storage,
        Storage::Int {
            values: vec![1, 2, 0, 1, 1]
        }
    );
    assert_eq!(h.metadata["name"], MetadataValue::from("jets"));
    assert_eq!(h.metadata["label"].as_str(), Some("Jet p_T"));
    assert_eq!(h.axes[0].metadata["label"].as_str(), Some("p_T [GeV]"));
    assert_eq!(h.writer_info["hist"]["version"].as_str(), Some("2.12.1"));
    assert_eq!(h.axes[0].edges().unwrap(), [0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn python_nan_is_read_as_a_number() {
    // Two fills of weight 1 in bin 0 at 1 and 3: mean 2, weighted variance ((1-2)^2 + (3-2)^2) / (2 - 2/2) = 2.
    // Bin 1 is empty: boost-histogram's variance 0 / (0 - 0/0) is NaN, which Python writes as NaN.
    let h = json::from_str(&text("nan.json")).unwrap();
    let Storage::WeightedMean {
        sum_of_weights,
        sum_of_weights_squared,
        values,
        variances,
    } = &h.storage
    else {
        panic!("{:?}", h.storage)
    };
    assert_eq!(
        (
            sum_of_weights.as_slice(),
            sum_of_weights_squared.as_slice(),
            values.as_slice()
        ),
        (&[2.0, 0.0][..], &[2.0, 0.0][..], &[2.0, 0.0][..])
    );
    assert_eq!(variances[0], 2.0);
    assert!(variances[1].is_nan());
    // Written back as Python writes it, and read again.
    let text = json::to_string(&h).unwrap();
    assert!(text.contains("\"variances\":[2.0,NaN]"), "{text}");
    let again = json::from_str(&text).unwrap();
    assert!(common::catalogue::same_storage(&again.storage, &h.storage));
}

#[test]
fn sparse_storages_become_dense() {
    // Regular(2, 0, 2) x StrCategory(["a", "b"]): fills (0.5, a) w 2, (1.5, b) w 3, (9, z) w 4 at the cells
    // (1, 0), (2, 1) and (3, 2): the overflow of x and the flow bin of the categories.
    for read in [
        json::from_str_named(&text("sparse.json")).unwrap(),
        zip::read_file(vector("sparse.zip")).unwrap(),
    ] {
        let h = &read["double_2d"];
        assert_eq!(h.shape(true), [4, 3]);
        let mut values = vec![0.0; 12];
        values[3] = 2.0;
        values[2 * 3 + 1] = 3.0;
        values[3 * 3 + 2] = 4.0;
        assert_eq!(h.storage, Storage::Double { values });
        // Variable([0, 1, 3], underflow=False): cell 0 has two fills (1 and 3, weight 1), cell 1 one (5, weight 2);
        // the empty overflow cell gets a NaN variance, as uhi.io.from_sparse gives it.
        let h = &read["weighted_mean"];
        let Storage::WeightedMean {
            sum_of_weights,
            values,
            variances,
            ..
        } = &h.storage
        else {
            panic!()
        };
        assert_eq!(
            (sum_of_weights.as_slice(), values.as_slice()),
            (&[2.0, 2.0, 0.0][..], &[2.0, 5.0, 0.0][..])
        );
        assert_eq!(variances[0], 2.0);
        assert!(variances[1].is_nan() && variances[2].is_nan());
    }
}

#[test]
fn empty_storage_and_a_scalar_given_as_a_list_of_one() {
    let read = json::from_str_named(&text("other.json")).unwrap();
    let h = &read["empty"];
    assert_eq!(h.storage, Storage::Empty(StorageType::Mean));
    assert!(matches!(h.axes[0].kind, AxisKind::Variable { .. }));
    assert_eq!(
        (h.values(true), h.variances(false)),
        (vec![0.0; 5], Some(vec![0.0; 3]))
    );
    assert_eq!(
        read["scalar_list"].storage,
        Storage::Weighted {
            values: vec![2.5],
            variances: vec![1.5]
        }
    );
    // Written back, the empty storage stays empty and the scalar becomes a single number.
    let text = json::to_string(&read["scalar_list"]).unwrap();
    assert!(
        text.ends_with(r#""storage":{"type":"weighted","values":2.5,"variances":1.5}}"#),
        "{text}"
    );
    assert!(json::to_string(h)
        .unwrap()
        .ends_with(r#""storage":{"type":"mean"}}"#));
}

#[test]
fn smaller_and_big_endian_dtypes_and_fortran_order() {
    // Axes reg_u (2 bins + underflow) x str_flow (3 + flow), shape [3, 4]; k = 0..12 in row-major order.
    let read = zip::read_file(vector("dtypes.zip")).unwrap();
    let k: Vec<i64> = (0..12).collect();
    let f = |scale: f64| k.iter().map(|&k| k as f64 * scale).collect::<Vec<f64>>();
    assert_eq!(read["f4"].storage, Storage::Double { values: f(0.25) }); // <f4
    assert_eq!(read["i4"].storage, Storage::Int { values: k.clone() }); // <i4
    assert_eq!(read["u1"].storage, Storage::Int { values: k.clone() }); // |u1
    assert_eq!(
        read["i2be"].storage,
        Storage::Int {
            values: k.iter().map(|k| k - 6).collect()
        }
    ); // >i2
       // >f8 values, and variances in Fortran order (column by column), given back in row-major order.
    assert_eq!(
        read["f8be"].storage,
        Storage::Weighted {
            values: f(0.5),
            variances: f(0.125)
        }
    );
}

#[test]
fn a_deflated_archive_is_read() {
    let read = zip::read_file(vector("deflated.zip")).unwrap();
    assert_eq!(read.len(), 1);
    let expected = catalogue()
        .into_iter()
        .find(|(name, _)| name == "double/reg_uo")
        .unwrap()
        .1;
    same_content(&read["h"], &expected).unwrap();
    assert!(read["h"].writer_info.contains_key("boost-histogram"));
}

#[test]
fn npy_entries_are_written_as_numpy_writes_them() {
    // For the one-dimensional histograms (C and Fortran order are the same), each .npy entry hep-hist writes is
    // byte for byte the one numpy.save wrote.
    let bytes = std::fs::read(vector("python.zip")).unwrap();
    let read = zip::read(Cursor::new(&bytes)).unwrap();
    let ours = zip::write(
        Cursor::new(Vec::new()),
        read.iter().filter(|(_, h)| h.axes.len() == 1),
    )
    .unwrap()
    .into_inner();
    let mut theirs = ::zip::ZipArchive::new(Cursor::new(&bytes)).unwrap();
    let mut ours = ::zip::ZipArchive::new(Cursor::new(ours)).unwrap();
    let mut compared = 0;
    for i in 0..ours.len() {
        let mut entry = ours.by_index(i).unwrap();
        let name = entry.name().to_string();
        if !name.ends_with(".npy") {
            continue;
        }
        let mut mine = Vec::new();
        std::io::Read::read_to_end(&mut entry, &mut mine).unwrap();
        let mut other = Vec::new();
        std::io::Read::read_to_end(&mut theirs.by_name(&name).unwrap(), &mut other).unwrap();
        assert_eq!(mine, other, "{name}");
        compared += 1;
    }
    // 13 one-dimensional axis kinds x (1 + 1 + 2 + 3 + 4 arrays) + the 3 variable axes' edges x 5 storages.
    assert_eq!(compared, 13 * 11 + 3 * 5);
}

/// The filled set (hist histograms filled with pseudo-random numbers): the JSON text and the `.npy` bytes Python
/// wrote give the same numbers, bit for bit, so each number of the text is read as Python's `float()` reads it.
#[test]
fn filled_histograms_read_the_same_from_json_and_zip() {
    let from_json = json::from_str_named(&text("filled.json")).unwrap();
    let from_zip = zip::read_file(vector("filled.zip")).unwrap();
    assert_eq!(
        from_json.keys().collect::<Vec<_>>(),
        from_zip.keys().collect::<Vec<_>>()
    );
    assert_eq!(from_json.len(), 37);
    let (mut numbers, mut inexact) = (0, 0);
    for (name, a) in &from_json {
        let b = &from_zip[name];
        assert_eq!(a.storage.storage_type(), b.storage.storage_type(), "{name}");
        for ((key, x), (_, y)) in a.storage.arrays().iter().zip(b.storage.arrays()) {
            let f64s = |a: &hep_hist::ArrayRef| match a {
                hep_hist::ArrayRef::Int(v) => v.iter().map(|&i| i as f64).collect::<Vec<_>>(),
                hep_hist::ArrayRef::Float(v) => v.to_vec(),
            };
            let (x, y) = (f64s(x), f64s(&y));
            assert_eq!(x.len(), y.len(), "{name} {key}");
            for (p, q) in x.iter().zip(&y) {
                assert!(
                    p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()),
                    "{name} {key}: {p:?} from JSON, {q:?} from .npy"
                );
                numbers += 1;
                // Numbers that are not short binary fractions, which the catalogue lacks.
                inexact += usize::from((p * 1024.0).fract() != 0.0);
            }
        }
        for (i, (p, q)) in a.axes.iter().zip(&b.axes).enumerate() {
            let bits =
                |e: Option<Vec<f64>>| e.map(|e| e.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(bits(p.edges()), bits(q.edges()), "{name} axes[{i}]");
            assert_eq!(
                (&p.metadata, &p.writer_info),
                (&q.metadata, &q.writer_info),
                "{name} axes[{i}]"
            );
        }
        assert_eq!(
            (&a.metadata, &a.writer_info),
            (&b.metadata, &b.writer_info),
            "{name}"
        );
    }
    assert!(
        numbers == 735 && inexact == 381,
        "{numbers} numbers, {inexact} inexact"
    );
    // hist's Integer axes keep their mark, and so their integer bounds.
    let integer = &from_json["integer"].axes[0];
    assert_eq!(integer.integer_bounds(), Some((0, 6)));
    assert_eq!(
        integer.writer_info["boost-histogram"]["orig_type"].as_str(),
        Some("Integer")
    );
    let rewritten = json::to_string(&from_json["integer"]).unwrap();
    assert!(
        rewritten.contains(r#""lower":0,"upper":6,"bins":6"#),
        "{rewritten}"
    );
}
