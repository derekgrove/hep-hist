//! The 95 histograms of `tests/vectors/uhi_vectors.py`'s catalogue, built the same way: every axis type with each
//! flow setting boost-histogram supports, in one, two and three dimensions and none, times the five storages, the
//! number at position k of each array a simple function of k (see that script).

#![allow(dead_code)]

use hep_hist::{Axis, AxisKind, Histogram, Storage, StorageType};

pub const STORAGES: [StorageType; 5] = [
    StorageType::Int,
    StorageType::Double,
    StorageType::Weighted,
    StorageType::Mean,
    StorageType::WeightedMean,
];

pub const TAGS: [&str; 13] = [
    "reg_uo", "reg_u", "reg_o", "reg", "reg_circ", "var_uo", "var", "var_circ", "str_flow", "str",
    "int_flow", "int", "bool",
];

pub fn combos() -> Vec<Vec<&'static str>> {
    let mut out: Vec<Vec<&str>> = TAGS.iter().map(|t| vec![*t]).collect();
    out.extend([
        vec!["reg_uo", "str_flow"],
        vec!["var_uo", "int"],
        vec!["bool", "reg_circ"],
        vec!["reg_uo", "var_uo", "int_flow"],
        vec!["str_flow", "bool", "reg_u"],
        vec![],
    ]);
    out
}

pub fn axis(tag: &str) -> Axis {
    let regular = |bins, lower, upper, underflow, overflow, circular| AxisKind::Regular {
        bins,
        lower,
        upper,
        underflow,
        overflow,
        circular,
    };
    let variable = |edges: &[f64], underflow, overflow, circular| AxisKind::Variable {
        edges: edges.to_vec(),
        underflow,
        overflow,
        circular,
    };
    let kind = match tag {
        "reg_uo" => regular(3, 0.0, 3.0, true, true, false),
        "reg_u" => regular(2, -1.0, 1.0, true, false, false),
        "reg_o" => regular(2, 0.0, 1.0, false, true, false),
        "reg" => regular(4, 0.0, 4.0, false, false, false),
        "reg_circ" => regular(4, 0.0, 360.0, false, true, true),
        "var_uo" => variable(&[0.0, 1.0, 3.0, 6.0], true, true, false),
        "var" => variable(&[0.5, 1.0], false, false, false),
        "var_circ" => variable(&[0.0, 1.0, 2.5], false, true, true),
        "str_flow" => AxisKind::CategoryStr {
            categories: vec!["a".into(), "b".into(), "c".into()],
            flow: true,
        },
        "str" => AxisKind::CategoryStr {
            categories: vec!["x".into()],
            flow: false,
        },
        "int_flow" => AxisKind::CategoryInt {
            categories: vec![3, -1, 7],
            flow: true,
        },
        "int" => AxisKind::CategoryInt {
            categories: vec![10, 20],
            flow: false,
        },
        "bool" => AxisKind::Boolean,
        other => panic!("no axis {other}"),
    };
    Axis::new(kind)
        .with_metadata("name", tag)
        .with_metadata("label", format!("{tag} axis"))
}

/// The storage of `cells` cells, as the script makes it.
pub fn storage(storage_type: StorageType, cells: usize) -> Storage {
    let k = |f: fn(f64) -> f64| (0..cells).map(|k| f(k as f64)).collect::<Vec<f64>>();
    match storage_type {
        StorageType::Int => Storage::Int {
            values: (0..cells as i64).map(|k| k + 1).collect(),
        },
        StorageType::Double => Storage::Double {
            values: k(|k| (k + 1.0) / 2.0 - 2.0),
        },
        StorageType::Weighted => Storage::Weighted {
            values: k(|k| (k + 1.0) / 2.0),
            variances: k(|k| (k + 1.0) / 4.0),
        },
        StorageType::Mean => Storage::Mean {
            counts: k(|k| k + 2.0),
            values: k(|k| (k + 1.0) / 2.0),
            variances: k(|k| (k + 1.0) / 4.0),
        },
        StorageType::WeightedMean => Storage::WeightedMean {
            sum_of_weights: k(|k| k + 2.0),
            sum_of_weights_squared: k(|k| (k + 2.0) / 2.0),
            values: k(|k| (k + 1.0) / 2.0),
            variances: k(|k| (k + 1.0) / 4.0),
        },
    }
}

/// (name, histogram), in the script's order.
pub fn catalogue() -> Vec<(String, Histogram)> {
    let mut out = vec![];
    for storage_type in STORAGES {
        for tags in combos() {
            let axes: Vec<Axis> = tags.iter().map(|t| axis(t)).collect();
            let cells = axes.iter().map(Axis::extent).product();
            let (joined, name) = if tags.is_empty() {
                ("scalar".to_string(), "scalar".to_string())
            } else {
                (tags.join("__"), tags.join("_"))
            };
            let h = Histogram::new(axes, storage(storage_type, cells))
                .unwrap()
                .with_metadata("name", name);
            out.push((format!("{}/{joined}", storage_type.name()), h));
        }
    }
    out
}

/// Whether two histograms hold the same axes (kinds, flags, edges, categories, metadata), storage and metadata;
/// `writer_info` is not compared (boost-histogram writes its own).
pub fn same_content(a: &Histogram, b: &Histogram) -> Result<(), String> {
    if a.axes.len() != b.axes.len() {
        return Err(format!("{} axes, expected {}", a.axes.len(), b.axes.len()));
    }
    for (i, (x, y)) in a.axes.iter().zip(&b.axes).enumerate() {
        if x.kind != y.kind || x.metadata != y.metadata {
            return Err(format!("axes[{i}]: {x:?}, expected {y:?}"));
        }
    }
    if !same_storage(&a.storage, &b.storage) {
        return Err(format!("storage {:?}, expected {:?}", a.storage, b.storage));
    }
    if a.metadata != b.metadata {
        return Err(format!(
            "metadata {:?}, expected {:?}",
            a.metadata, b.metadata
        ));
    }
    Ok(())
}

/// Equal storages, NaN equal to NaN and -0.0 told from 0.0.
pub fn same_storage(a: &Storage, b: &Storage) -> bool {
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
