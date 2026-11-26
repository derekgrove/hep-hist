//! The JSON form: one histogram (`{"uhi_schema": 1, ...}`) or a dictionary of named histograms, with the arrays
//! inline as nested lists.
//!
//! Python's `json` module, which `uhi` and boost-histogram use, writes a non-finite number as `NaN`, `Infinity`
//! or `-Infinity`, and boost-histogram stores NaN in the `variances` of the empty cells of a `weighted_mean`
//! storage. Those three words are therefore read as numbers, and written the same way, so the files are those
//! Python's `json` reads and writes; strict JSON parsers refuse them, as they refuse Python's. `serde_json` reads
//! the text; the writer is this module's own, since `serde_json` writes non-finite numbers as `null`, which the
//! schema does not allow.
//!
//! Numbers keep their bits both ways. Each number of the text is read as the `f64` nearest to it (the one Python's
//! `float()` gives; serde_json's `float_roundtrip`), and each `f64` is written with the fewest digits that read back
//! as it, always with a fraction or an exponent (`1.0`, `5e-324`), so that Python reads a float. An integer in the
//! text is read as an integer where the schema allows one (int storages, integer categories, metadata) and as the
//! `f64` nearest to it elsewhere. The bounds of boost-histogram's Integer axis are the one place a float is written
//! as an integer: see [`Axis::integer_bounds`].
//!
//! ```
//! use hep_hist::{json, Axis, Histogram, Storage};
//!
//! let h = Histogram::new(vec![Axis::regular(2, 0.0, 1.0)], Storage::Int { values: vec![0, 4, 1, 0] })?;
//! let text = json::to_string(&h)?;
//! assert!(text.starts_with(r#"{"uhi_schema":1,"writer_info":{"hep-hist":{"version":"#));
//! assert_eq!(json::from_str(&text)?, h);
//! # Ok::<(), hep_hist::Error>(())
//! ```

use std::collections::{BTreeMap, HashSet};

use crate::array::{integer, Array, Numbers};
use crate::axis::{Axis, AxisKind};
use crate::error::{invalid, join, Error, Result};
use crate::histogram::{cell_count, too_many, Histogram, MAX_AXES, MAX_CELLS};
use crate::metadata::{Metadata, MetadataValue, WriterInfo};
use crate::npy;
use crate::storage::{ArrayRef, Storage, StorageType};
use crate::tree::{self, Node};

type Map = BTreeMap<String, Node>;

/// Reads a file holding one histogram (the form with `uhi_schema` at the top). A file of named histograms is
/// refused: read it with `from_str_named`.
/// Sparse storages can make it allocate up to 2 GiB whatever the size of the file; the crate documentation
/// ("What reading allocates") says what a file can make it allocate.
pub fn from_str(text: &str) -> Result<Histogram> {
    let mut value = parse(text)?;
    if !is_single(&value) {
        return Err(invalid("", "this file holds named histograms (no uhi_schema at the top): read it with from_str_named"));
    }
    histogram(&mut value, "", &mut NoArrays, &mut Budget::new())
}

/// Reads a file holding a dictionary of named histograms. A file holding one histogram is refused: read it with
/// `from_str`.
/// Sparse storages can make it allocate up to 2 GiB whatever the size of the file; the crate documentation
/// ("What reading allocates") says what a file can make it allocate.
pub fn from_str_named(text: &str) -> Result<BTreeMap<String, Histogram>> {
    let mut value = parse(text)?;
    if is_single(&value) {
        return Err(invalid("", "this file holds one histogram (uhi_schema at the top): read it with from_str"));
    }
    let Node::Map(map) = &mut value else { return Err(invalid("", format!("an object expected, not {}", value.kind()))) };
    let mut budget = Budget::new();
    let mut out = BTreeMap::new();
    for (name, v) in map {
        if name.is_empty() {
            return Err(invalid("", "a histogram name is empty"));
        }
        out.insert(name.clone(), histogram(v, &format!("[{name:?}]"), &mut NoArrays, &mut budget)?);
    }
    Ok(out)
}

/// One histogram as JSON, the arrays inline (checked with `Histogram::validate` first).
pub fn to_string(histogram: &Histogram) -> Result<String> {
    histogram.validate()?;
    let mut out = String::new();
    write_histogram(&mut out, histogram, &mut Sink::Inline);
    Ok(out)
}

/// Named histograms as one JSON object, in the order given. Names must be unique and not empty, and
/// `uhi_schema` is not a name (it marks the file of one histogram).
pub fn to_string_named<'a, N: AsRef<str>>(histograms: impl IntoIterator<Item = (N, &'a Histogram)>) -> Result<String> {
    let mut out = String::from("{");
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        check_name(name, &mut names)?;
        h.validate().map_err(|e| prefixed(e, &format!("[{name:?}]")))?;
        if out.len() > 1 {
            out.push(',');
        }
        push_string(&mut out, name);
        out.push(':');
        write_histogram(&mut out, h, &mut Sink::Inline);
    }
    out.push('}');
    Ok(out)
}

pub(crate) fn check_name(name: &str, names: &mut HashSet<String>) -> Result<()> {
    if name.is_empty() || name == "uhi_schema" {
        return Err(invalid("", format!("{name:?} cannot name a histogram")));
    }
    if !names.insert(name.to_string()) {
        return Err(invalid("", format!("the name {name:?} is given twice")));
    }
    Ok(())
}

pub(crate) fn prefixed(e: Error, prefix: &str) -> Error {
    match e {
        Error::Invalid { at, reason } => invalid(join(prefix, &at), reason),
        other => other,
    }
}

fn is_single(value: &Node) -> bool {
    matches!(value, Node::Map(m) if m.contains_key("uhi_schema"))
}

// ---------------------------------------------------------------------------------------------------------------
// Reading

/// How arrays given as strings (paths to `.npy` entries of a zip file) are loaded.
pub(crate) trait Arrays {
    fn load(&mut self, path: &str, at: &str) -> Result<Array>;
}

struct NoArrays;

impl Arrays for NoArrays {
    fn load(&mut self, path: &str, at: &str) -> Result<Array> {
        Err(invalid(at, format!("the array is the path {path:?}, as in a zip file; a JSON file holds its arrays inline")))
    }
}

/// The numbers that the sparse storages of one file may fill in, all arrays together (`MAX_CELLS`, 2 GiB).
pub(crate) struct Budget {
    sparse_numbers: usize,
}

impl Budget {
    pub(crate) fn new() -> Self {
        Budget { sparse_numbers: MAX_CELLS }
    }
}

/// Parses JSON text that may hold Python's `NaN`, `Infinity` and `-Infinity` (see `tree`).
pub(crate) fn parse(text: &str) -> Result<Node> {
    Ok(tree::parse(text)?)
}

#[derive(Clone, Copy)]
enum Num {
    Int(i64),
    Float(f64),
}

fn number(v: &Node) -> Option<Num> {
    match v {
        Node::Int(i) => Some(Num::Int(*i)),
        Node::Float(x) => Some(Num::Float(*x)),
        _ => None,
    }
}

/// An integer as JSON Schema (draft 7) counts one: any number without a fraction, so `2.0` too.
fn integral(v: &Node) -> Option<i64> {
    match number(v)? {
        Num::Int(i) => Some(i),
        Num::Float(x) => integer(x),
    }
}

fn kind(v: &Node) -> &'static str {
    v.kind()
}

fn object<'v>(v: &'v Node, at: &str) -> Result<&'v Map> {
    match v {
        Node::Map(m) => Ok(m),
        _ => Err(invalid(at, format!("an object expected, not {}", kind(v)))),
    }
}

fn object_mut<'v>(v: &'v mut Node, at: &str) -> Result<&'v mut Map> {
    match v {
        Node::Map(m) => Ok(m),
        _ => Err(invalid(at, format!("an object expected, not {}", kind(v)))),
    }
}

/// `additionalProperties: false`, and the required keys.
fn check_keys(map: &Map, at: &str, what: &str, allowed: &[&str], required: &[&str]) -> Result<()> {
    if let Some(k) = map.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(invalid(at, format!("unknown key {k:?} in {what} (its keys are {})", allowed.join(", "))));
    }
    if let Some(k) = required.iter().find(|k| !map.contains_key(**k)) {
        return Err(invalid(at, format!("{what} needs the key {k:?}")));
    }
    Ok(())
}

fn get_bool(map: &Map, key: &str, at: &str) -> Result<bool> {
    match &map[key] {
        Node::Bool(b) => Ok(*b),
        v => Err(invalid(join(at, key), format!("a boolean expected, not {}", kind(v)))),
    }
}

fn get_f64(map: &Map, key: &str, at: &str) -> Result<f64> {
    let v = &map[key];
    match number(v) {
        Some(Num::Int(i)) => Ok(i as f64),
        Some(Num::Float(x)) => Ok(x),
        None => Err(invalid(join(at, key), format!("a number expected, not {}", kind(v)))),
    }
}

fn metadata(v: &Node, at: &str) -> Result<Metadata> {
    let mut out = Metadata::new();
    for (key, v) in object(v, at)? {
        let value = match (v, number(v)) {
            (Node::Str(s), _) => MetadataValue::String(s.clone()),
            (Node::Bool(b), _) => MetadataValue::Bool(*b),
            (_, Some(Num::Int(i))) => MetadataValue::Integer(i),
            (_, Some(Num::Float(x))) => MetadataValue::Float(x),
            _ => return Err(invalid(join(at, key), format!("a metadata value is a string, a number or a boolean, not {}", kind(v)))),
        };
        out.insert(key.clone(), value);
    }
    Ok(out)
}

fn writer_info(v: &Node, at: &str) -> Result<WriterInfo> {
    let mut out = WriterInfo::new();
    for (library, v) in object(v, at)? {
        out.insert(library.clone(), metadata(v, &join(at, library))?);
    }
    Ok(out)
}

const HISTOGRAM_KEYS: &[&str] = &["uhi_schema", "writer_info", "metadata", "axes", "storage"];

/// One histogram; `at` names it in errors.
pub(crate) fn histogram(v: &mut Node, at: &str, arrays: &mut dyn Arrays, budget: &mut Budget) -> Result<Histogram> {
    let map = object_mut(v, at)?;
    check_keys(map, at, "a histogram", HISTOGRAM_KEYS, &["uhi_schema", "axes", "storage"])?;
    let schema = &map["uhi_schema"];
    match integral(schema) {
        Some(1) => {}
        Some(n) if n > 1 => {
            return Err(Error::Unsupported(format!("{}: uhi_schema {n} (this crate reads uhi_schema 1)", join(at, "uhi_schema"))));
        }
        _ => return Err(invalid(join(at, "uhi_schema"), format!("uhi_schema is 1, not {schema}"))),
    }
    let mut h = Histogram { axes: vec![], storage: Storage::Empty(StorageType::Int), metadata: Metadata::new(), writer_info: WriterInfo::new() };
    if let Some(v) = map.get("metadata") {
        h.metadata = metadata(v, &join(at, "metadata"))?;
    }
    if let Some(v) = map.get("writer_info") {
        h.writer_info = writer_info(v, &join(at, "writer_info"))?;
    }
    let axes_at = join(at, "axes");
    let n = map["axes"].list_len().ok_or_else(|| invalid(&axes_at, format!("a list of axes expected, not {}", kind(&map["axes"]))))?;
    if n > MAX_AXES {
        return Err(invalid(&axes_at, format!("{n} axes (at most {MAX_AXES})")));
    }
    if let Node::Array(a) = &map["axes"] {
        if n > 0 {
            let what = if a.shape.len() > 1 { "a list" } else { "a number" };
            return Err(invalid(format!("{axes_at}[0]"), format!("an object expected, not {what}")));
        }
    }
    let mut axes_list = match map.get_mut("axes") {
        Some(Node::List(list)) => std::mem::take(list),
        _ => vec![],
    };
    for (i, a) in axes_list.iter_mut().enumerate() {
        let axis_at = format!("{axes_at}[{i}]");
        let axis = axis(a, &axis_at, arrays)?;
        axis.validate(&axis_at)?;
        h.axes.push(axis);
    }
    if cell_count(&h.axes, true).is_none() {
        return Err(too_many(&axes_at, &h.axes));
    }
    let storage_node = map.get_mut("storage").expect("checked: a histogram has a storage");
    h.storage = storage(storage_node, &join(at, "storage"), &h.axes, arrays, budget)?;
    h.validate().map_err(|e| prefixed(e, at))?;
    Ok(h)
}

fn axis(v: &mut Node, at: &str, arrays: &mut dyn Arrays) -> Result<Axis> {
    let map = object_mut(v, at)?;
    let Some(t) = map.get("type") else { return Err(invalid(at, "an axis needs the key \"type\"")) };
    let t = t.as_str().ok_or_else(|| invalid(join(at, "type"), format!("a string expected, not {}", kind(t))))?;
    let common = ["type", "metadata", "writer_info"];
    let keys = |own: &[&'static str]| -> Vec<&'static str> { common.iter().chain(own).copied().collect() };
    let what = format!("a {t} axis");
    let kind = match t {
        "regular" => {
            let own = ["lower", "upper", "bins", "underflow", "overflow", "circular"];
            check_keys(map, at, &what, &keys(&own), &own)?;
            let bins = &map["bins"];
            let bins = integral(bins)
                .and_then(|b| usize::try_from(b).ok())
                .ok_or_else(|| invalid(join(at, "bins"), format!("a non-negative integer expected, not {bins}")))?;
            AxisKind::Regular {
                bins,
                lower: get_f64(map, "lower", at)?,
                upper: get_f64(map, "upper", at)?,
                underflow: get_bool(map, "underflow", at)?,
                overflow: get_bool(map, "overflow", at)?,
                circular: get_bool(map, "circular", at)?,
            }
        }
        "variable" => {
            let own = ["edges", "underflow", "overflow", "circular"];
            check_keys(map, at, &what, &keys(&own), &own)?;
            let edges_at = join(at, "edges");
            let edges = array(map.get_mut("edges").expect("checked"), &edges_at, arrays)?;
            if edges.shape.len() != 1 {
                return Err(invalid(&edges_at, format!("a list of edges expected, not an array of shape {:?}", edges.shape)));
            }
            AxisKind::Variable {
                edges: edges.into_f64(),
                underflow: get_bool(map, "underflow", at)?,
                overflow: get_bool(map, "overflow", at)?,
                circular: get_bool(map, "circular", at)?,
            }
        }
        "category_str" | "category_int" => {
            let own = ["categories", "flow"];
            check_keys(map, at, &what, &keys(&own), &own)?;
            let cat_at = join(at, "categories");
            let flow = get_bool(map, "flow", at)?;
            let bad = |k: usize, v: &Node, what: &str| invalid(format!("{cat_at}[{k}]"), format!("{what} expected, not {}", self::kind(v)));
            let list = &map["categories"];
            // The first element of a non-empty array, for an error message: a number, or a list.
            let first = |a: &Array| if a.shape.len() > 1 { Node::List(vec![]) } else { Node::Int(0) };
            match (t, list) {
                ("category_str", Node::Array(a)) if a.shape == [0] => AxisKind::CategoryStr { categories: vec![], flow },
                ("category_str", Node::Array(a)) => return Err(bad(0, &first(a), "a string")),
                ("category_str", Node::List(list)) => {
                    let categories = list
                        .iter()
                        .enumerate()
                        .map(|(k, v)| match v {
                            Node::Str(s) => Ok(s.clone()),
                            v => Err(bad(k, v, "a string")),
                        })
                        .collect::<Result<_>>()?;
                    AxisKind::CategoryStr { categories, flow }
                }
                (_, Node::Array(a)) if a.shape.len() > 1 => return Err(bad(0, &first(a), "an integer")),
                (_, Node::Array(a)) => match &a.numbers {
                    Numbers::Int(v) => AxisKind::CategoryInt { categories: v.clone(), flow },
                    Numbers::Float(v) => {
                        let categories = v.iter().enumerate().map(|(k, &x)| integer(x).ok_or_else(|| bad(k, &Node::Float(x), "an integer"))).collect::<Result<_>>()?;
                        AxisKind::CategoryInt { categories, flow }
                    }
                },
                (_, Node::List(list)) => {
                    let categories = list.iter().enumerate().map(|(k, v)| integral(v).ok_or_else(|| bad(k, v, "an integer"))).collect::<Result<_>>()?;
                    AxisKind::CategoryInt { categories, flow }
                }
                (_, other) => return Err(invalid(&cat_at, format!("a list expected, not {}", self::kind(other)))),
            }
        }
        "boolean" => {
            check_keys(map, at, &what, &common, &[])?;
            AxisKind::Boolean
        }
        other => {
            return Err(invalid(
                join(at, "type"),
                format!("unknown axis type {other:?} (the types are regular, variable, category_str, category_int, boolean)"),
            ))
        }
    };
    let mut axis = Axis::new(kind);
    if let Some(v) = map.get("metadata") {
        axis.metadata = metadata(v, &join(at, "metadata"))?;
    }
    if let Some(v) = map.get("writer_info") {
        axis.writer_info = writer_info(v, &join(at, "writer_info"))?;
    }
    Ok(axis)
}

fn storage(v: &mut Node, at: &str, axes: &[Axis], arrays: &mut dyn Arrays, budget: &mut Budget) -> Result<Storage> {
    let map = object_mut(v, at)?;
    let Some(t) = map.get("type") else { return Err(invalid(at, "a storage needs the key \"type\"")) };
    let name = t.as_str().ok_or_else(|| invalid(join(at, "type"), format!("a string expected, not {}", kind(t))))?;
    let storage_type = StorageType::from_name(name).ok_or_else(|| {
        invalid(join(at, "type"), format!("unknown storage type {name:?} (the types are int, double, weighted, mean, weighted_mean)"))
    })?;
    let keys = storage_type.keys();
    let allowed: Vec<&str> = ["type", "index"].iter().chain(keys).copied().collect();
    let article = if name == "int" { "an" } else { "a" };
    check_keys(map, at, &format!("{article} {name} storage"), &allowed, &[])?;
    if map.len() == 1 {
        return Ok(Storage::Empty(storage_type));
    }
    let sparse = map.contains_key("index");
    if let Some(missing) = keys.iter().find(|k| !map.contains_key(**k)) {
        return Err(invalid(
            at,
            format!(
                "a {} {name} storage needs {} ({missing:?} is missing); with only \"type\" it is empty",
                if sparse { "sparse" } else { "dense" },
                if sparse { format!("index, {}", keys.join(", ")) } else { keys.join(", ") }
            ),
        ));
    }
    let shape: Vec<usize> = axes.iter().map(Axis::extent).collect();
    let cells: usize = shape.iter().product();
    let mut data = Vec::with_capacity(keys.len());
    if !sparse {
        for key in keys {
            let key_at = join(at, key);
            let a = array(map.get_mut(*key).expect("checked"), &key_at, arrays)?;
            let fits = if axes.is_empty() { a.shape.is_empty() || a.shape == [1] } else { a.shape == shape };
            if !fits {
                return Err(invalid(
                    &key_at,
                    format!("an array of shape {:?} for axes of lengths {shape:?} (flow bins included)", a.shape),
                ));
            }
            data.push((key_at, a));
        }
    } else {
        if axes.is_empty() {
            return Err(invalid(join(at, "index"), "a histogram without axes is always dense (no index)"));
        }
        let index_at = join(at, "index");
        let index = array(map.get_mut("index").expect("checked"), &index_at, arrays)?;
        if index.shape.len() != 2 || index.shape[0] != axes.len() {
            return Err(invalid(&index_at, format!("an index of shape {:?}, not (axes = {}, filled cells)", index.shape, axes.len())));
        }
        let filled = index.shape[1];
        let index = index.into_i64(&index_at)?;
        let mut positions = Vec::with_capacity(filled);
        let mut seen = HashSet::with_capacity(filled);
        for j in 0..filled {
            let mut position = 0usize;
            for (d, &extent) in shape.iter().enumerate() {
                let i = index[d * filled + j];
                if i < 0 || i as u64 >= extent as u64 {
                    return Err(invalid(&index_at, format!("filled cell {j} has index {i} on axis {d}, which has {extent} cells (flow included)")));
                }
                position = position * extent + i as usize;
            }
            if !seen.insert(position) {
                return Err(invalid(&index_at, format!("filled cell {j} repeats an earlier one")));
            }
            positions.push(position);
        }
        // `cells` is at most MAX_CELLS and `keys` at most 4 long.
        let numbers = cells * keys.len();
        if numbers > budget.sparse_numbers {
            return Err(invalid(
                at,
                format!("the sparse storages of this file fill in more than {MAX_CELLS} numbers ({cells} cells x {} arrays here)", keys.len()),
            ));
        }
        budget.sparse_numbers -= numbers;
        for key in keys {
            let key_at = join(at, key);
            let a = array(map.get_mut(*key).expect("checked"), &key_at, arrays)?;
            if a.shape != [filled] {
                return Err(invalid(&key_at, format!("an array of shape {:?} for the {filled} filled cells of the index", a.shape)));
            }
            // boost-histogram's empty weighted_mean cells have NaN variances (uhi.io.from_sparse fills them so).
            let empty = if storage_type == StorageType::WeightedMean && *key == "variances" { f64::NAN } else { 0.0 };
            let numbers = match a.numbers {
                Numbers::Int(v) if storage_type == StorageType::Int => {
                    let mut dense = vec![0i64; cells];
                    positions.iter().zip(v).for_each(|(&p, x)| dense[p] = x);
                    Numbers::Int(dense)
                }
                numbers => {
                    let values = Array { shape: a.shape, numbers }.into_f64();
                    let mut dense = vec![empty; cells];
                    positions.iter().zip(values).for_each(|(&p, x)| dense[p] = x);
                    Numbers::Float(dense)
                }
            };
            data.push((key_at, Array { shape: shape.clone(), numbers }));
        }
    }
    // `data` holds one array per key, in the order of `keys`.
    let (mut ints, mut floats) = (vec![], vec![]);
    for (key_at, a) in data {
        if storage_type == StorageType::Int {
            ints = a.into_i64(&key_at)?;
        } else {
            floats.push(a.into_f64());
        }
    }
    let mut floats = floats.into_iter();
    let mut next = || floats.next().unwrap_or_default();
    Ok(match storage_type {
        StorageType::Int => Storage::Int { values: ints },
        StorageType::Double => Storage::Double { values: next() },
        StorageType::Weighted => Storage::Weighted { values: next(), variances: next() },
        StorageType::Mean => Storage::Mean { counts: next(), values: next(), variances: next() },
        StorageType::WeightedMean => Storage::WeightedMean { sum_of_weights: next(), sum_of_weights_squared: next(), values: next(), variances: next() },
    })
}

/// A data array: nested lists, a single number (a histogram without axes), or the path of a zip entry. The
/// numbers are moved out of the tree.
fn array(v: &mut Node, at: &str, arrays: &mut dyn Arrays) -> Result<Array> {
    match v {
        Node::Int(i) => Ok(Array { shape: vec![], numbers: Numbers::Int(vec![*i]) }),
        Node::Float(x) => Ok(Array { shape: vec![], numbers: Numbers::Float(vec![*x]) }),
        Node::Str(path) => arrays.load(path, at),
        Node::Array(a) => Ok(Array { shape: std::mem::take(&mut a.shape), numbers: std::mem::replace(&mut a.numbers, Numbers::Int(vec![])) }),
        Node::List(_) => Err(not_rectangular(v, at)),
        other => Err(invalid(at, format!("an array of numbers expected (nested lists, a number, or a path in a zip file), not {}", kind(other)))),
    }
}

/// Why nested lists that hold something other than numbers, or are not rectangular, are not an array: the shape
/// their first elements give, and the first element that does not fit it.
fn not_rectangular(v: &Node, at: &str) -> Error {
    let mut shape = vec![];
    let mut first = v;
    while let Node::List(list) = first {
        shape.push(list.len());
        match list.first() {
            Some(x) => first = x,
            None => break,
        }
    }
    if let Node::Array(a) = first {
        shape.extend(&a.shape);
    }
    let reason = misfit(v, &shape, 0).unwrap_or_else(|| "a list that is not rectangular".into());
    invalid(at, reason)
}

/// The first element of `v`, at `depth`, that does not fit `shape`.
fn misfit(v: &Node, shape: &[usize], depth: usize) -> Option<String> {
    let rectangular = |depth: usize, what: String| {
        Some(format!("the nested lists are not rectangular: their first elements give the shape {shape:?}, but one at depth {depth} is {what}"))
    };
    if depth == shape.len() {
        return match v {
            Node::Int(_) | Node::Float(_) => None,
            other => Some(format!("{} in a list of numbers of shape {shape:?}", kind(other))),
        };
    }
    match v {
        Node::List(list) if list.len() == shape[depth] => list.iter().find_map(|x| misfit(x, shape, depth + 1)),
        Node::List(list) => rectangular(depth, format!("a list of {}", list.len())),
        Node::Array(a) => {
            let rest = &shape[depth..];
            match a.shape.iter().zip(rest).position(|(s, r)| s != r) {
                Some(k) => rectangular(depth + k, format!("a list of {}", a.shape[k])),
                None if a.shape.len() < rest.len() => rectangular(depth + a.shape.len(), "a number".into()),
                None if a.shape.len() > rest.len() => Some(format!("a list in a list of numbers of shape {shape:?}")),
                None => None,
            }
        }
        other => rectangular(depth, kind(other).into()),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Writing

/// Where the arrays go: inline, or into `.npy` entries of a zip file named as `uhi.io.zip.write` names them
/// (`{name}_storage_{key}.npy`, `{name}_axis_{i}_{key}.npy`), the JSON holding their paths.
pub(crate) enum Sink<'a> {
    Inline,
    Zip { name: &'a str, entries: &'a mut Vec<(String, Vec<u8>)> },
}

impl Sink<'_> {
    fn array(&mut self, out: &mut String, shape: &[usize], array: ArrayRef<'_>, entry: impl FnOnce(&str) -> String) {
        match self {
            Sink::Inline => push_nested(out, shape, array),
            Sink::Zip { name, entries } => {
                let path = entry(name);
                push_string(out, &path);
                entries.push((path, npy::write(shape, array)));
            }
        }
    }
}

pub(crate) fn write_histogram(out: &mut String, h: &Histogram, sink: &mut Sink<'_>) {
    out.push_str("{\"uhi_schema\":1");
    push_maps(out, &h.metadata, &h.writer_info);
    out.push_str(",\"axes\":[");
    for (i, axis) in h.axes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"type\":");
        push_string(out, axis.type_name());
        let flags = |out: &mut String, underflow: bool, overflow: bool, circular: bool| {
            out.push_str(&format!(",\"underflow\":{underflow},\"overflow\":{overflow},\"circular\":{circular}"));
        };
        match &axis.kind {
            AxisKind::Regular { bins, lower, upper, underflow, overflow, circular } => {
                // boost-histogram passes the bounds of its Integer axis to `axis.Integer`, which takes ints only.
                let bounds = axis.integer_bounds();
                out.push_str(",\"lower\":");
                match bounds {
                    Some((l, _)) => out.push_str(&l.to_string()),
                    None => push_f64(out, *lower),
                }
                out.push_str(",\"upper\":");
                match bounds {
                    Some((_, u)) => out.push_str(&u.to_string()),
                    None => push_f64(out, *upper),
                }
                out.push_str(&format!(",\"bins\":{bins}"));
                flags(out, *underflow, *overflow, *circular);
            }
            AxisKind::Variable { edges, underflow, overflow, circular } => {
                out.push_str(",\"edges\":");
                sink.array(out, &[edges.len()], ArrayRef::Float(edges), |name| format!("{name}_axis_{i}_edges.npy"));
                flags(out, *underflow, *overflow, *circular);
            }
            AxisKind::CategoryStr { categories, flow } => {
                out.push_str(",\"categories\":[");
                for (k, c) in categories.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    push_string(out, c);
                }
                out.push_str(&format!("],\"flow\":{flow}"));
            }
            AxisKind::CategoryInt { categories, flow } => {
                let list: Vec<String> = categories.iter().map(i64::to_string).collect();
                out.push_str(&format!(",\"categories\":[{}],\"flow\":{flow}", list.join(",")));
            }
            AxisKind::Boolean => {}
        }
        push_maps(out, &axis.metadata, &axis.writer_info);
        out.push('}');
    }
    out.push_str("],\"storage\":{\"type\":");
    push_string(out, h.storage.storage_type().name());
    let shape = h.shape(true);
    for (key, array) in h.storage.arrays() {
        out.push(',');
        push_string(out, key);
        out.push(':');
        sink.array(out, &shape, array, |name| format!("{name}_storage_{key}.npy"));
    }
    out.push_str("}}");
}

/// `metadata` and `writer_info`, when not empty (as `uhi` leaves an empty `metadata` out).
fn push_maps(out: &mut String, metadata: &Metadata, writer_info: &WriterInfo) {
    if !writer_info.is_empty() {
        out.push_str(",\"writer_info\":{");
        for (k, (library, m)) in writer_info.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            push_string(out, library);
            out.push(':');
            push_metadata(out, m);
        }
        out.push('}');
    }
    if !metadata.is_empty() {
        out.push_str(",\"metadata\":");
        push_metadata(out, metadata);
    }
}

fn push_metadata(out: &mut String, metadata: &Metadata) {
    out.push('{');
    for (k, (key, value)) in metadata.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        push_string(out, key);
        out.push(':');
        match value {
            MetadataValue::String(s) => push_string(out, s),
            MetadataValue::Integer(i) => out.push_str(&i.to_string()),
            MetadataValue::Float(x) => push_f64(out, *x),
            MetadataValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        }
    }
    out.push('}');
}

/// The array as nested lists of its shape (a single number for the shape of a histogram without axes).
fn push_nested(out: &mut String, shape: &[usize], array: ArrayRef<'_>) {
    fn level(out: &mut String, shape: &[usize], offset: usize, push: &dyn Fn(&mut String, usize)) {
        let Some((&n, rest)) = shape.split_first() else {
            push(out, offset);
            return;
        };
        let stride: usize = rest.iter().product();
        out.push('[');
        for i in 0..n {
            if i > 0 {
                out.push(',');
            }
            level(out, rest, offset + i * stride, push);
        }
        out.push(']');
    }
    match array {
        ArrayRef::Int(v) => level(out, shape, 0, &|out, k| out.push_str(&v[k].to_string())),
        ArrayRef::Float(v) => level(out, shape, 0, &|out, k| push_f64(out, v[k])),
    }
}

/// A number as Python's `json` reads it back: the shortest digits that give the same `f64`, with a fraction or an
/// exponent so that it is read as a float (`1.0`, `1e-7`), and `NaN`, `Infinity`, `-Infinity`.
fn push_f64(out: &mut String, x: f64) {
    if x.is_nan() {
        out.push_str("NaN");
    } else if x.is_infinite() {
        out.push_str(if x > 0.0 { "Infinity" } else { "-Infinity" });
    } else {
        // Debug formatting is the shortest round trip, and always marks a float (`1.0`, `1e20`).
        out.push_str(&format!("{x:?}"));
    }
}

/// A JSON string literal.
fn push_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}
