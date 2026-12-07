//! The catalogue of histograms that `tests/vectors/compare_root_writers.py` writes with uproot and this writes
//! with `hep_hist::root::to_root`, and the check of what hep-hist's file reads back as.
//!
//!     cargo run --features root --example uhi_to_root -- write <dir>
//!     cargo run --features root --example uhi_to_root -- back <dir>
//!     cargo run --features root --example uhi_to_root -- filled <dir>
//!
//! `write` makes `<dir>` and writes `catalogue.json` (every case, named), `hephist.root` (those `to_root` converts)
//! and `refused.txt` (the others, with the reason). `back` reads `hephist.root` with hep-root, converts each object
//! with `Histogram::try_from`, and compares it with the histogram of `catalogue.json` it was made from, as the
//! `root` module documents the round trip: every cell ROOT keeps, exactly for histograms and to 1e-12 relative for
//! the means and variances of profiles, which ROOT stores as sums. `filled` makes `<dir>` and writes the histograms
//! of `tests/vectors/python/filled.json` (made by hist) that `to_root` converts as `filled.root`, for
//! `tests/vectors/compare_titles.py`.

use std::collections::BTreeMap;

use hep_hist::{json, Axis, AxisKind, Histogram, Storage, StorageType};
use hep_root::{classify, LocalFile, ObjectKind, RootFile};

/// Regular, variable or category axes with the given flow bins.
fn reg(
    bins: usize,
    lower: f64,
    upper: f64,
    underflow: bool,
    overflow: bool,
    circular: bool,
) -> Axis {
    Axis::new(AxisKind::Regular {
        bins,
        lower,
        upper,
        underflow,
        overflow,
        circular,
    })
}

fn var(edges: &[f64], flow: bool) -> Axis {
    Axis::new(AxisKind::Variable {
        edges: edges.to_vec(),
        underflow: flow,
        overflow: flow,
        circular: false,
    })
}

fn cat_str(categories: &[&str], flow: bool) -> Axis {
    Axis::new(AxisKind::CategoryStr {
        categories: categories.iter().map(|c| c.to_string()).collect(),
        flow,
    })
}

fn cat_int(categories: &[i64], flow: bool) -> Axis {
    Axis::new(AxisKind::CategoryInt {
        categories: categories.to_vec(),
        flow,
    })
}

/// Each array's number at flat position `k` a simple function of `k`, exact in binary; the means' counts cycle
/// through 0, 1, 2, 3 so that empty and single-entry cells occur, with the variances boost-histogram gives them
/// (-0 for an empty `mean` cell, NaN for one entry and for an empty `weighted_mean` cell).
fn storage(storage_type: StorageType, cells: usize) -> Storage {
    let k = (0..cells).map(|k| k as f64);
    match storage_type {
        StorageType::Int => Storage::Int {
            values: (0..cells as i64).map(|k| k + 1).collect(),
        },
        StorageType::Double => Storage::Double {
            values: k.map(|k| (k + 1.0) / 2.0 - 2.0).collect(),
        },
        StorageType::Weighted => Storage::Weighted {
            values: k.clone().map(|k| (k + 1.0) / 2.0).collect(),
            variances: k.map(|k| (k + 1.0) / 4.0).collect(),
        },
        StorageType::Mean => {
            let counts: Vec<f64> = (0..cells).map(|k| (k % 4) as f64).collect();
            let variances = (0..cells)
                .map(|k| {
                    [
                        -0.0,
                        f64::NAN,
                        (k as f64 + 1.0) / 4.0,
                        (k as f64 + 1.0) / 4.0,
                    ][k % 4]
                })
                .collect();
            Storage::Mean {
                counts,
                values: k.map(|k| (k + 1.0) / 2.0).collect(),
                variances,
            }
        }
        StorageType::WeightedMean => {
            let w: Vec<f64> = (0..cells).map(|k| (k % 4) as f64 * 0.5).collect();
            // One fill of weight 0.5 (k % 4 == 1): Σw² = w², the variance undefined; more fills: Σw² = w² / 2.
            let w2 = w
                .iter()
                .enumerate()
                .map(|(k, w)| if k % 4 == 1 { w * w } else { w * w / 2.0 })
                .collect();
            let variances = (0..cells)
                .map(|k| {
                    if k % 4 < 2 {
                        f64::NAN
                    } else {
                        (k as f64 + 1.0) / 8.0
                    }
                })
                .collect();
            Storage::WeightedMean {
                sum_of_weights: w,
                sum_of_weights_squared: w2,
                values: k.map(|k| (k + 1.0) / 2.0 - 1.0).collect(),
                variances,
            }
        }
    }
}

/// Every case: name, axes, storage (None: empty, metadata only).
fn catalogue() -> Vec<(String, Histogram)> {
    use StorageType::*;
    let r4 = || reg(4, 0.0, 2.0, true, true, false);
    let v3 = || var(&[0.0, 1.0, 2.5, 5.0], true);
    let cases: Vec<(&str, Vec<Axis>, StorageType, bool)> = vec![
        ("d_reg", vec![r4()], Double, false),
        (
            "i_reg",
            vec![reg(3, -1.0, 2.0, true, true, false)],
            Int,
            false,
        ),
        (
            "w_reg",
            vec![reg(5, 0.0, 5.0, true, true, false)],
            Weighted,
            false,
        ),
        ("w_var", vec![v3()], Weighted, false),
        (
            "d_var_noflow",
            vec![var(&[0.0, 1.0, 3.0], false)],
            Double,
            false,
        ),
        (
            "d_reg_under",
            vec![reg(3, 0.0, 3.0, true, false, false)],
            Double,
            false,
        ),
        (
            "w_circ",
            vec![reg(4, 0.0, 4.0, false, true, true)],
            Weighted,
            false,
        ),
        (
            "d_str_flow",
            vec![cat_str(&["a", "b", "c"], true)],
            Double,
            false,
        ),
        (
            "i_str_noflow",
            vec![cat_str(&["x", "y"], false)],
            Int,
            false,
        ),
        (
            "w_int_flow",
            vec![cat_int(&[3, -1, 7], true)],
            Weighted,
            false,
        ),
        ("d_bool", vec![Axis::boolean()], Double, false),
        (
            "e_weighted",
            vec![reg(3, 0.0, 3.0, true, true, false)],
            Weighted,
            true,
        ),
        ("e_double", vec![v3()], Double, true),
        (
            "m_reg",
            vec![reg(6, 0.0, 3.0, true, true, false)],
            Mean,
            false,
        ),
        (
            "wm_var",
            vec![var(&[0.0, 1.0, 2.0, 4.0, 8.0], true)],
            WeightedMean,
            false,
        ),
        ("m_str", vec![cat_str(&["a", "b", "c"], true)], Mean, false),
        (
            "m_reg_noflow",
            vec![reg(4, 0.0, 4.0, false, false, false)],
            Mean,
            false,
        ),
        (
            "wm_int_noflow",
            vec![cat_int(&[2, 4, 6], false)],
            WeightedMean,
            false,
        ),
        ("e_mean", vec![r4()], Mean, true),
        ("d_reg_var", vec![r4(), v3()], Double, false),
        (
            "w_reg_var",
            vec![reg(3, -1.5, 1.5, true, true, false), v3()],
            Weighted,
            false,
        ),
        (
            "i_var_reg",
            vec![v3(), reg(2, 0.0, 1.0, true, true, false)],
            Int,
            false,
        ),
        (
            "w_reg_str",
            vec![r4(), cat_str(&["e", "mu"], true)],
            Weighted,
            false,
        ),
        (
            "d_bool_int",
            vec![Axis::boolean(), cat_int(&[1, 2, 3], false)],
            Double,
            false,
        ),
        (
            "m_reg_reg",
            vec![
                reg(3, 0.0, 3.0, true, true, false),
                reg(2, -1.0, 1.0, true, true, false),
            ],
            Mean,
            false,
        ),
        (
            "wm_var_reg",
            vec![v3(), reg(2, 0.0, 2.0, true, true, false)],
            WeightedMean,
            false,
        ),
        (
            "m_str_bool",
            vec![cat_str(&["p", "q"], true), Axis::boolean()],
            Mean,
            false,
        ),
        (
            "w_reg_var_reg",
            vec![
                reg(2, 0.0, 2.0, true, true, false),
                v3(),
                reg(2, -1.0, 1.0, true, true, false),
            ],
            Weighted,
            false,
        ),
        (
            "i_var_var_var",
            vec![
                var(&[0.0, 1.0, 3.0], true),
                var(&[-2.0, 0.0, 2.0], true),
                var(&[1.0, 2.0, 4.0, 8.0], true),
            ],
            Int,
            false,
        ),
        (
            "d_reg_str_bool",
            vec![
                reg(2, 0.0, 1.0, true, true, false),
                cat_str(&["u", "v"], true),
                Axis::boolean(),
            ],
            Double,
            false,
        ),
        (
            "d_reg3",
            vec![
                r4(),
                reg(3, 0.0, 3.0, true, true, false),
                reg(2, 0.0, 1.0, true, true, false),
            ],
            Double,
            false,
        ),
        (
            "m_reg3",
            vec![
                reg(2, 0.0, 2.0, true, true, false),
                reg(2, 0.0, 2.0, true, true, false),
                reg(2, 0.0, 2.0, true, true, false),
            ],
            Mean,
            false,
        ),
        (
            "wm_var_reg_str",
            vec![
                var(&[0.0, 1.0, 3.0], true),
                reg(2, -1.0, 1.0, true, true, false),
                cat_str(&["a", "b"], true),
            ],
            WeightedMean,
            false,
        ),
        // Refused: no axis, four, a reversed axis, a category axis without categories, an int
        // that an f64 does not hold.
        ("r_scalar", vec![], Double, false),
        ("r_4d", vec![r4(), r4(), r4(), r4()], Double, false),
        (
            "r_reversed",
            vec![reg(2, 1.0, 0.0, true, true, false)],
            Double,
            false,
        ),
        ("r_empty_cat", vec![cat_str(&[], true)], Double, false),
    ];
    let mut out = vec![];
    for (name, axes, storage_type, empty) in cases {
        let axes: Vec<Axis> = axes
            .into_iter()
            .enumerate()
            .map(|(i, a)| {
                a.with_metadata("name", format!("ax{i}").as_str())
                    .with_metadata("label", format!("{name} axis {i}").as_str())
            })
            .collect();
        let cells = Histogram::zeros(axes.clone(), StorageType::Int)
            .unwrap()
            .cells(true);
        let s = if empty {
            Storage::Empty(storage_type)
        } else {
            storage(storage_type, cells)
        };
        let h = Histogram::new(axes, s)
            .unwrap()
            .with_metadata("name", name)
            .with_metadata("label", format!("{name} title").as_str());
        out.push((name.to_string(), h));
    }
    let big = Histogram::new(
        vec![reg(1, 0.0, 1.0, true, true, false)],
        Storage::Int {
            values: vec![0, (1 << 60) + 1, 0],
        },
    )
    .unwrap()
    .with_metadata("name", "r_int_big");
    out.push(("r_int_big".into(), big));
    out
}

fn write(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir(dir)?;
    let cases = catalogue();
    std::fs::write(
        dir.join("catalogue.json"),
        json::to_string_named(cases.iter().map(|(n, h)| (n.as_str(), h)))?,
    )?;
    let mut file = hep_root::write::Directory::new();
    let (mut written, mut refused) = (0, String::new());
    for (name, h) in &cases {
        match hep_hist::root::add(&mut file, name, h) {
            Ok(()) => written += 1,
            Err(e) => refused.push_str(&format!("{name}: {e}\n")),
        }
    }
    let mut options = hep_root::write::Options::default();
    (options.uuid, options.time) = (Some([7; 16]), Some(1_767_225_600));
    file.write_file(dir.join("hephist.root"), &options)?;
    std::fs::write(dir.join("refused.txt"), &refused)?;
    println!("{} histograms in catalogue.json, {written} written to hephist.root, {} refused:\n{refused}", cases.len(), cases.len() - written);
    Ok(())
}

/// The arrays of a storage, an empty one as zeros.
fn arrays(h: &Histogram) -> Vec<(&'static str, Vec<f64>)> {
    let s = match &h.storage {
        Storage::Empty(t) => Storage::zeros(*t, h.cells(true)),
        other => other.clone(),
    };
    s.arrays()
        .into_iter()
        .map(|(k, a)| {
            let v = match a {
                hep_hist::ArrayRef::Int(v) => v.iter().map(|&x| x as f64).collect(),
                hep_hist::ArrayRef::Float(v) => v.to_vec(),
            };
            (k, v)
        })
        .collect()
}

/// ROOT's bin along an axis read back (regular or variable with both flow bins, or a category axis with only
/// its overflow) of index `i`.
fn root_bin(back: &Axis, i: usize) -> usize {
    i + !back.underflow() as usize
}

/// The index along the original axis of ROOT's bin `r`, as `to_root` places the cells.
fn original_index(axis: &Axis, r: usize, flow: bool) -> Option<usize> {
    let under = axis.underflow() as usize;
    match r {
        0 => (flow && axis.underflow()).then_some(0),
        r if r <= axis.bins() => Some(r - 1 + under),
        _ => (flow && axis.overflow()).then_some(under + axis.bins()),
    }
}

/// The axis `to_root` and `try_from` make of `a`, as `(type, edges or labels)`.
fn expected_axis(a: &Axis) -> (String, String) {
    match &a.kind {
        AxisKind::Regular {
            bins, lower, upper, ..
        } => ("regular".into(), format!("{bins} {lower} {upper}")),
        AxisKind::Variable { edges, .. } => ("variable".into(), format!("{edges:?}")),
        AxisKind::CategoryStr { categories, .. } => {
            ("category_str".into(), format!("{categories:?}"))
        }
        AxisKind::CategoryInt { categories, .. } => (
            "category_str".into(),
            format!(
                "{:?}",
                categories.iter().map(|c| c.to_string()).collect::<Vec<_>>()
            ),
        ),
        AxisKind::Boolean => ("variable".into(), format!("{:?}", [0.0, 1.0, 2.0])),
    }
}

fn back(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let originals: BTreeMap<String, Histogram> =
        json::from_str_named(&std::fs::read_to_string(dir.join("catalogue.json"))?)?;
    let file = RootFile::open(LocalFile::open(dir.join("hephist.root"))?)?;
    let (mut histograms, mut exact, mut close, mut empty_means, mut differences) =
        (0, 0usize, 0usize, 0usize, Vec::<String>::new());
    for key in file.keys().to_vec() {
        let back: Histogram = match classify(&key.class_name) {
            ObjectKind::Histogram { .. } => (&file.any_histogram_at(&key.name)?).try_into()?,
            ObjectKind::Profile { dimension: 1 } => (&file.profile_at(&key.name)?).try_into()?,
            ObjectKind::Profile { dimension: 2 } => (&file.profile2d_at(&key.name)?).try_into()?,
            ObjectKind::Profile { dimension: 3 } => (&file.profile3d_at(&key.name)?).try_into()?,
            _ => continue,
        };
        let o = &originals[&key.name];
        histograms += 1;
        let mut differ = |what: String| differences.push(format!("{}: {what}", key.name));
        let got: Vec<(String, String)> = back
            .axes
            .iter()
            .map(|a| (a.type_name().to_string(), expected_axis(a).1))
            .collect();
        let want: Vec<(String, String)> = o.axes.iter().map(expected_axis).collect();
        if got != want {
            differ(format!("axes {got:?}, expected {want:?}"));
            continue;
        }
        for (i, (a, b)) in o.axes.iter().zip(&back.axes).enumerate() {
            if a.metadata.get("label") != b.metadata.get("label") {
                differ(format!(
                    "axis {i} label {:?}, expected {:?}",
                    b.metadata.get("label"),
                    a.metadata.get("label")
                ));
            }
        }
        if (back.metadata.get("name"), back.metadata.get("label"))
            != (Some(&key.name.as_str().into()), o.metadata.get("label"))
        {
            differ(format!("metadata {:?}", back.metadata));
        }
        let want_type = o.storage.storage_type();
        if back.storage.storage_type() != want_type {
            differ(format!(
                "storage {}, expected {}",
                back.storage.storage_type().name(),
                want_type.name()
            ));
            continue;
        }
        let profile = matches!(want_type, StorageType::Mean | StorageType::WeightedMean);
        // Histograms keep their flow cells only when every axis has both, as uproot writes them; profiles keep all.
        let flow = profile || o.axes.iter().all(|a| a.underflow() && a.overflow());
        let (oa, ba) = (arrays(o), arrays(&back));
        let shape = back.shape(true);
        for ((key_o, ov), (_, bv)) in oa.iter().zip(&ba) {
            let mut index = vec![0usize; shape.len()];
            for (cell, &b) in bv.iter().enumerate() {
                let position = o.axes.iter().zip(&back.axes).zip(&index).try_fold(
                    0usize,
                    |p, ((oa, ba), &i)| {
                        original_index(oa, root_bin(ba, i), flow).map(|j| p * oa.extent() + j)
                    },
                );
                let expected = match position {
                    // ROOT keeps a profile's sums: the mean of an empty cell is not kept, and reads back as 0.
                    Some(p) if profile && *key_o == "values" && oa[0].1[p] == 0.0 => {
                        empty_means += 1;
                        0.0
                    }
                    Some(p) => ov[p],
                    // A cell ROOT has and the original does not: 0, its variance for a profile undefined.
                    None if profile && *key_o == "variances" => b,
                    None => 0.0,
                };
                if b.to_bits() == expected.to_bits()
                    || (b.is_nan() && expected.is_nan())
                    || (b == expected)
                {
                    exact += 1;
                } else if profile && (b - expected).abs() <= 1e-12 * expected.abs() {
                    close += 1;
                } else {
                    differ(format!("{key_o}[{cell}] {b}, expected {expected}"));
                }
                for d in (0..index.len()).rev() {
                    index[d] += 1;
                    if index[d] < shape[d] {
                        break;
                    }
                    index[d] = 0;
                }
            }
        }
    }
    println!("{histograms} objects of hephist.root read back: {exact} numbers equal, {close} within 1e-12 (profiles' means and variances)");
    println!("of those, {empty_means} means of empty profile cells read back as 0, as documented");
    if differences.is_empty() {
        println!("no differences");
    } else {
        differences.iter().for_each(|d| println!("DIFFERENCE {d}"));
    }
    Ok(())
}

fn filled(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir(dir)?;
    let rel = std::path::Path::new("tests/vectors/python/filled.json");
    let path = if rel.exists() {
        rel.to_path_buf()
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/python/filled.json")
    };
    let histograms = hep_hist::json::from_str_named(&std::fs::read_to_string(path)?)?;
    let mut out = hep_root::write::Directory::new();
    let mut written = 0;
    for (name, h) in &histograms {
        match hep_hist::root::add(&mut out, name, h) {
            Ok(()) => written += 1,
            Err(e) => println!("not written: {name}: {e}"),
        }
    }
    let mut options = hep_root::write::Options::default();
    (options.uuid, options.time) = (Some([7; 16]), Some(1_767_225_600));
    out.write_file(dir.join("filled.root"), &options)?;
    println!(
        "{written} of {} histograms of filled.json written to filled.root",
        histograms.len()
    );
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
        [_, "write", dir] => write(std::path::Path::new(dir)),
        [_, "back", dir] => back(std::path::Path::new(dir)),
        [_, "filled", dir] => filled(std::path::Path::new(dir)),
        _ => Err("usage: uhi_to_root write|back|filled <dir>".into()),
    }
}
