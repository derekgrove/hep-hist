//! Cross-tool oracle harness for UHI 1.2.1 sparse JSON, deflated+sparse ZIP, `Histogram::add`, and Format 1.0
//! UHI-in-RNTuple reading and writing (`tests/vectors/verify_interop.py`).
//!
//!     cargo run --features root --example uhi_interop -- write <dir>
//!     python3 tests/vectors/verify_interop.py check <dir>
//!     cargo run --features root --example uhi_interop -- read <dir>

use std::path::Path;

use hep_hist::root::{self, RntupleOptions};
use hep_hist::zip::{self, Compression, WriteOptions};
use hep_hist::{json, Axis, Histogram, Storage, StorageType};
use hep_root::write::Compression as RootCompression;
use hep_root::{LocalFile, RootFile};

fn write_fixtures(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(dir)?;

    let h_int = Histogram::new(
        vec![Axis::regular(3, 0.0, 3.0), Axis::category_str(["a", "b"])],
        Storage::Int {
            values: vec![0, 0, 5, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 2],
        },
    )?
    .with_metadata("name", "h_int");

    let h_wm_a = Histogram::new(
        vec![Axis::variable([0.0, 1.0, 4.0])],
        Storage::WeightedMean {
            sum_of_weights: vec![0.0, 0.3, 1.0, 0.0],
            sum_of_weights_squared: vec![0.0, 0.09, 0.58, 0.0],
            values: vec![0.0, 10.0, 12.8, 0.0],
            variances: vec![f64::NAN, f64::NAN, 8.0, f64::NAN],
        },
    )?;
    let h_wm_b = Histogram::new(
        vec![Axis::variable([0.0, 1.0, 4.0])],
        Storage::WeightedMean {
            sum_of_weights: vec![0.0, 0.7, 0.5, 0.0],
            sum_of_weights_squared: vec![0.0, 0.49, 0.25, 0.0],
            values: vec![0.0, 14.0, 20.0, 0.0],
            variances: vec![f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        },
    )?;
    let h_wm_sum = h_wm_a.add(&h_wm_b)?;

    let h_scalar = Histogram::new(
        vec![],
        Storage::Weighted {
            values: vec![3.5],
            variances: vec![1.25],
        },
    )?;
    let h_empty = Histogram::new(
        vec![Axis::integer(0, 0)],
        Storage::Empty(StorageType::Double),
    )?;

    json::write_file_named_with(
        dir.join("sparse.json"),
        [
            ("int", &h_int),
            ("wm_a", &h_wm_a),
            ("wm_b", &h_wm_b),
            ("wm_sum", &h_wm_sum),
            ("scalar", &h_scalar),
            ("empty", &h_empty),
        ],
        &json::WriteOptions::new().with_sparse(true),
    )?;
    zip::write_file_with(
        dir.join("deflated_sparse.zip"),
        [
            ("int", &h_int),
            ("wm_sum", &h_wm_sum),
            ("scalar", &h_scalar),
            ("empty", &h_empty),
        ],
        &WriteOptions::new()
            .with_compression(Compression::Deflated)
            .with_sparse(true),
    )?;

    root::write_rntuple_file(
        dir.join("rnt_dense.root"),
        "wm_sum",
        &h_wm_sum,
        &RntupleOptions::new(),
    )?;
    root::write_rntuple_file(
        dir.join("rnt_sparse.root"),
        "h_int",
        &h_int,
        &RntupleOptions::new()
            .with_sparse(true)
            .with_compression(RootCompression::Zlib(6)),
    )?;
    root::write_rntuple_file(
        dir.join("rnt_scalar.root"),
        "scalar",
        &h_scalar,
        &RntupleOptions::new(),
    )?;
    root::write_rntuples_file(
        dir.join("rnt_multi.root"),
        [
            ("wm_sum", &h_wm_sum),
            ("sub/h_int", &h_int),
            ("empty", &h_empty),
        ],
        &RntupleOptions::new().with_sparse(true),
    )?;

    println!("uhi_interop: wrote sparse JSON, deflated+sparse ZIP, and 4 Format 1.0 RNTuple files");
    Ok(())
}

fn read_back(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let expected = json::read_file_named(dir.join("sparse.json"))?;
    let want = &expected["wm_sum"];

    let uproot_path = dir.join("py_uproot_rnt.root");
    if uproot_path.exists() {
        let f = RootFile::open(LocalFile::open(&uproot_path)?)?;
        let h_dense = root::read_rntuple(&f, "py_dense")?;
        let h_sparse = root::read_rntuple(&f, "py_sparse")?;
        assert!(h_dense.eq_bits(want), "uproot dense RNTuple differed");
        assert!(h_sparse.eq_bits(want), "uproot sparse RNTuple differed");
        println!("uhi_interop: verified bit-exact read of uproot dense & sparse RNTuples");
    }

    let root_path = dir.join("py_root_rnt.root");
    if root_path.exists() {
        let f = RootFile::open(LocalFile::open(&root_path)?)?;
        let h_root = root::read_rntuple(&f, "py_root_hist")?;
        assert!(h_root.eq_bits(want), "ROOT RNTuple differed");
        println!("uhi_interop: verified bit-exact read of CERN ROOT RNTuple");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [_, "write", dir] => write_fixtures(Path::new(dir)),
        [_, "read", dir] => read_back(Path::new(dir)),
        _ => Err("usage: uhi_interop write|read <dir>".into()),
    }
}
