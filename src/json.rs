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
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::Path;
use std::str::FromStr;

use crate::array::{integer, Array, Numbers};
use crate::axis::{Axis, AxisKind};
use crate::error::{invalid, join, Error, Result};
use crate::histogram::{cell_count, too_many, Histogram, MAX_AXES, MAX_CELLS};
use crate::metadata::{Metadata, MetadataValue, WriterInfo};
use crate::storage::{ArrayRef, Storage, StorageType};
use crate::tree::{self, Node};

type Map = BTreeMap<String, Node>;

/// The content of a UHI JSON file (`histograms.schema.json`): either one histogram (`uhi_schema` at the top) or
/// a dictionary of named histograms.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonFile {
    Single(Histogram),
    Named(BTreeMap<String, Histogram>),
}

impl JsonFile {
    /// Reads either form of a UHI JSON file from text.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str) -> Result<JsonFile> {
        read_str(text)
    }

    /// Reads either form of a UHI JSON file from a reader.
    pub fn from_reader<R: Read>(reader: R) -> Result<JsonFile> {
        read_reader(reader)
    }

    /// Reads either form of a UHI JSON file from `path`.
    pub fn read_file(path: impl AsRef<Path>) -> Result<JsonFile> {
        read_any_file(path)
    }
}

impl FromStr for JsonFile {
    type Err = Error;

    fn from_str(text: &str) -> Result<JsonFile> {
        read_str(text)
    }
}

/// Options for writing JSON histograms.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WriteOptions {
    /// Emit sparse storages (`uhi.io.to_sparse` semantics).
    pub sparse: bool,
    /// Format with 2-space indentation.
    pub pretty: bool,
}

impl WriteOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sparse(mut self, sparse: bool) -> Self {
        self.sparse = sparse;
        self
    }

    pub fn with_pretty(mut self, pretty: bool) -> Self {
        self.pretty = pretty;
        self
    }
}

fn read_all<R: Read>(mut reader: R) -> Result<String> {
    let mut text = String::new();
    reader.read_to_string(&mut text)?;
    Ok(text)
}

fn named_from_map(map: &mut Map) -> Result<BTreeMap<String, Histogram>> {
    let mut budget = Budget::new();
    let mut out = BTreeMap::new();
    for (name, v) in map {
        if name.is_empty() {
            return Err(invalid("", "a histogram name is empty"));
        }
        out.insert(
            name.clone(),
            histogram(v, &format!("[{name:?}]"), &mut NoArrays, &mut budget)?,
        );
    }
    Ok(out)
}

/// Reads a file holding one histogram (the form with `uhi_schema` at the top). A file of named histograms is
/// refused: read it with `from_str_named` or `read_str`.
/// Sparse storages can make it allocate up to 2 GiB whatever the size of the file; the crate documentation
/// ("What reading allocates") says what a file can make it allocate.
pub fn from_str(text: &str) -> Result<Histogram> {
    let mut value = parse(text)?;
    if !matches!(value, Node::Map(_)) {
        return Err(invalid(
            "",
            format!("an object expected, not {}", value.kind()),
        ));
    }
    if !is_single(&value) {
        return Err(invalid("", "this file holds named histograms (no uhi_schema at the top): read it with from_str_named"));
    }
    histogram(&mut value, "", &mut NoArrays, &mut Budget::new())
}

/// Reads a file holding a dictionary of named histograms. A file holding one histogram is refused: read it with
/// `from_str` or `read_str`.
/// Sparse storages can make it allocate up to 2 GiB whatever the size of the file; the crate documentation
/// ("What reading allocates") says what a file can make it allocate.
pub fn from_str_named(text: &str) -> Result<BTreeMap<String, Histogram>> {
    let mut value = parse(text)?;
    if is_single(&value) {
        return Err(invalid(
            "",
            "this file holds one histogram (uhi_schema at the top): read it with from_str",
        ));
    }
    let Node::Map(map) = &mut value else {
        return Err(invalid(
            "",
            format!("an object expected, not {}", value.kind()),
        ));
    };
    named_from_map(map)
}

/// Reads either form of a UHI JSON file (`histograms.schema.json`): one histogram (`uhi_schema` at the top) or
/// a dictionary of named histograms, in a single pass.
pub fn read_str(text: &str) -> Result<JsonFile> {
    let mut value = parse(text)?;
    if !matches!(value, Node::Map(_)) {
        return Err(invalid(
            "",
            format!("an object expected, not {}", value.kind()),
        ));
    }
    if is_single(&value) {
        Ok(JsonFile::Single(histogram(
            &mut value,
            "",
            &mut NoArrays,
            &mut Budget::new(),
        )?))
    } else {
        let Node::Map(map) = &mut value else {
            unreachable!()
        };
        Ok(JsonFile::Named(named_from_map(map)?))
    }
}

/// Reads one histogram from a JSON reader.
pub fn from_reader<R: Read>(reader: R) -> Result<Histogram> {
    from_str(&read_all(reader)?)
}

/// Reads a dictionary of named histograms from a JSON reader.
pub fn from_reader_named<R: Read>(reader: R) -> Result<BTreeMap<String, Histogram>> {
    from_str_named(&read_all(reader)?)
}

/// Reads either form of a UHI JSON file from a reader.
pub fn read_reader<R: Read>(reader: R) -> Result<JsonFile> {
    read_str(&read_all(reader)?)
}

/// Reads one histogram from the JSON file at `path`.
pub fn read_file(path: impl AsRef<Path>) -> Result<Histogram> {
    from_str(&std::fs::read_to_string(path)?)
}

/// Reads a dictionary of named histograms from the JSON file at `path`.
pub fn read_file_named(path: impl AsRef<Path>) -> Result<BTreeMap<String, Histogram>> {
    from_str_named(&std::fs::read_to_string(path)?)
}

/// Reads either form of a UHI JSON file from `path`.
pub fn read_any_file(path: impl AsRef<Path>) -> Result<JsonFile> {
    read_str(&std::fs::read_to_string(path)?)
}

/// One histogram as compact JSON, the arrays inline (checked with `Histogram::validate` first).
pub fn to_string(histogram: &Histogram) -> Result<String> {
    to_string_with(histogram, &WriteOptions::default())
}

/// One histogram as 2-space indented JSON, the arrays inline.
pub fn to_string_pretty(histogram: &Histogram) -> Result<String> {
    to_string_with(histogram, &WriteOptions::new().with_pretty(true))
}

/// One histogram as compact JSON with sparse storage (`uhi.io.to_sparse` semantics).
pub fn to_string_sparse(histogram: &Histogram) -> Result<String> {
    to_string_with(histogram, &WriteOptions::new().with_sparse(true))
}

/// One histogram as JSON with the given [`WriteOptions`].
pub fn to_string_with(histogram: &Histogram, options: &WriteOptions) -> Result<String> {
    histogram.validate()?;
    let mut out = String::new();
    write_histogram_sink(&mut out, histogram, &mut InlineSink, options.sparse);
    Ok(if options.pretty { prettify(&out) } else { out })
}

/// Named histograms as one compact JSON object, in the order given. Names must be unique and not empty, and
/// `uhi_schema` is not a name (it marks the file of one histogram).
pub fn to_string_named<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<String> {
    to_string_named_with(histograms, &WriteOptions::default())
}

/// Named histograms as one 2-space indented JSON object, in the order given.
pub fn to_string_named_pretty<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<String> {
    to_string_named_with(histograms, &WriteOptions::new().with_pretty(true))
}

/// Named histograms as one compact JSON object with sparse storages (`uhi.io.to_sparse` semantics).
pub fn to_string_named_sparse<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<String> {
    to_string_named_with(histograms, &WriteOptions::new().with_sparse(true))
}

/// Named histograms as one JSON object with the given [`WriteOptions`], in the order given.
pub fn to_string_named_with<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &WriteOptions,
) -> Result<String> {
    let mut out = String::from("{");
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        check_name(name, &mut names)?;
        h.validate()
            .map_err(|e| prefixed(e, &format!("[{name:?}]")))?;
        if out.len() > 1 {
            out.push(',');
        }
        push_string(&mut out, name);
        out.push(':');
        write_histogram_sink(&mut out, h, &mut InlineSink, options.sparse);
    }
    out.push('}');
    Ok(if options.pretty { prettify(&out) } else { out })
}

/// Writes one histogram as compact JSON to `writer`.
pub fn to_writer<W: Write>(writer: W, histogram: &Histogram) -> Result<()> {
    to_writer_with(writer, histogram, &WriteOptions::default())
}

/// Writes one histogram as JSON to `writer` with the given [`WriteOptions`].
pub fn to_writer_with<W: Write>(
    mut writer: W,
    histogram: &Histogram,
    options: &WriteOptions,
) -> Result<()> {
    let text = to_string_with(histogram, options)?;
    writer.write_all(text.as_bytes())?;
    Ok(())
}

/// Writes named histograms as one compact JSON object to `writer`.
pub fn to_writer_named<'a, W: Write, N: AsRef<str>>(
    writer: W,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<()> {
    to_writer_named_with(writer, histograms, &WriteOptions::default())
}

/// Writes named histograms as one JSON object to `writer` with the given [`WriteOptions`].
pub fn to_writer_named_with<'a, W: Write, N: AsRef<str>>(
    mut writer: W,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &WriteOptions,
) -> Result<()> {
    let text = to_string_named_with(histograms, options)?;
    writer.write_all(text.as_bytes())?;
    Ok(())
}

/// Writes one histogram as compact JSON to a new file at `path`.
pub fn write_file(path: impl AsRef<Path>, histogram: &Histogram) -> Result<()> {
    write_file_with(path, histogram, &WriteOptions::default())
}

/// Writes one histogram as JSON to a new file at `path` with the given [`WriteOptions`].
pub fn write_file_with(
    path: impl AsRef<Path>,
    histogram: &Histogram,
    options: &WriteOptions,
) -> Result<()> {
    let text = to_string_with(histogram, options)?;
    std::fs::write(path, text)?;
    Ok(())
}

/// Writes named histograms as one compact JSON object to a new file at `path`.
pub fn write_file_named<'a, N: AsRef<str>>(
    path: impl AsRef<Path>,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<()> {
    write_file_named_with(path, histograms, &WriteOptions::default())
}

/// Writes named histograms as one JSON object to a new file at `path` with the given [`WriteOptions`].
pub fn write_file_named_with<'a, N: AsRef<str>>(
    path: impl AsRef<Path>,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &WriteOptions,
) -> Result<()> {
    let text = to_string_named_with(histograms, options)?;
    std::fs::write(path, text)?;
    Ok(())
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

/// How arrays given as strings (paths to `.npy` entries of a zip file or RNTuple fields) are loaded.
pub(crate) trait Arrays {
    fn load(&mut self, path: &str, at: &str) -> Result<Array>;
    /// True when external arrays are stored flattened 1D (UHI-in-RNTuple).
    fn flat_arrays(&self) -> bool {
        false
    }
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
        Budget {
            sparse_numbers: MAX_CELLS,
        }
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
        return Err(invalid(
            at,
            format!(
                "unknown key {k:?} in {what} (its keys are {})",
                allowed.join(", ")
            ),
        ));
    }
    if let Some(k) = required.iter().find(|k| !map.contains_key(**k)) {
        return Err(invalid(at, format!("{what} needs the key {k:?}")));
    }
    Ok(())
}

fn get_bool(map: &Map, key: &str, at: &str) -> Result<bool> {
    match &map[key] {
        Node::Bool(b) => Ok(*b),
        v => Err(invalid(
            join(at, key),
            format!("a boolean expected, not {}", kind(v)),
        )),
    }
}

fn get_f64(map: &Map, key: &str, at: &str) -> Result<f64> {
    let v = &map[key];
    match number(v) {
        Some(Num::Int(i)) => Ok(i as f64),
        Some(Num::Float(x)) => Ok(x),
        None => Err(invalid(
            join(at, key),
            format!("a number expected, not {}", kind(v)),
        )),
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
            _ => {
                return Err(invalid(
                    join(at, key),
                    format!(
                        "a metadata value is a string, a number or a boolean, not {}",
                        kind(v)
                    ),
                ))
            }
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
pub(crate) fn histogram(
    v: &mut Node,
    at: &str,
    arrays: &mut dyn Arrays,
    budget: &mut Budget,
) -> Result<Histogram> {
    let map = object_mut(v, at)?;
    check_keys(
        map,
        at,
        "a histogram",
        HISTOGRAM_KEYS,
        &["uhi_schema", "axes", "storage"],
    )?;
    let schema = &map["uhi_schema"];
    match integral(schema) {
        Some(1) => {}
        Some(n) if n > 1 => {
            return Err(Error::Unsupported(format!(
                "{}: uhi_schema {n} (this crate reads uhi_schema 1)",
                join(at, "uhi_schema")
            )));
        }
        _ => {
            return Err(invalid(
                join(at, "uhi_schema"),
                format!("uhi_schema is 1, not {schema}"),
            ))
        }
    }
    let mut h = Histogram {
        axes: vec![],
        storage: Storage::Empty(StorageType::Int),
        metadata: Metadata::new(),
        writer_info: WriterInfo::new(),
    };
    if let Some(v) = map.get("metadata") {
        h.metadata = metadata(v, &join(at, "metadata"))?;
    }
    if let Some(v) = map.get("writer_info") {
        h.writer_info = writer_info(v, &join(at, "writer_info"))?;
    }
    let axes_at = join(at, "axes");
    let n = map["axes"].list_len().ok_or_else(|| {
        invalid(
            &axes_at,
            format!("a list of axes expected, not {}", kind(&map["axes"])),
        )
    })?;
    if n > MAX_AXES {
        return Err(invalid(&axes_at, format!("{n} axes (at most {MAX_AXES})")));
    }
    if let Node::Array(a) = &map["axes"] {
        if n > 0 {
            let what = if a.shape.len() > 1 {
                "a list"
            } else {
                "a number"
            };
            return Err(invalid(
                format!("{axes_at}[0]"),
                format!("an object expected, not {what}"),
            ));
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
    let storage_node = map
        .get_mut("storage")
        .expect("checked: a histogram has a storage");
    h.storage = storage(storage_node, &join(at, "storage"), &h.axes, arrays, budget)?;
    h.validate().map_err(|e| prefixed(e, at))?;
    Ok(h)
}

fn axis(v: &mut Node, at: &str, arrays: &mut dyn Arrays) -> Result<Axis> {
    let map = object_mut(v, at)?;
    let Some(t) = map.get("type") else {
        return Err(invalid(at, "an axis needs the key \"type\""));
    };
    let t = t.as_str().ok_or_else(|| {
        invalid(
            join(at, "type"),
            format!("a string expected, not {}", kind(t)),
        )
    })?;
    let common = ["type", "metadata", "writer_info"];
    let keys =
        |own: &[&'static str]| -> Vec<&'static str> { common.iter().chain(own).copied().collect() };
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
            let (edges, _) = array(map.get_mut("edges").expect("checked"), &edges_at, arrays)?;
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

fn storage(
    v: &mut Node,
    at: &str,
    axes: &[Axis],
    arrays: &mut dyn Arrays,
    budget: &mut Budget,
) -> Result<Storage> {
    let map = object_mut(v, at)?;
    let Some(t) = map.get("type") else {
        return Err(invalid(at, "a storage needs the key \"type\""));
    };
    let name = t.as_str().ok_or_else(|| {
        invalid(
            join(at, "type"),
            format!("a string expected, not {}", kind(t)),
        )
    })?;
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
            let (a, inline) = array(map.get_mut(*key).expect("checked"), &key_at, arrays)?;
            let fits = if axes.is_empty() {
                a.shape.is_empty() || a.shape == [1]
            } else if a.shape == shape {
                true
            } else if inline {
                // Inline JSON arrays stop at the first zero-length dimension: `[0, 5]` serializes as `[]` (`[0]`),
                // `[2, 0, 5]` as `[[], []]` (`[2, 0]`). External `.npy` arrays keep their full shape.
                shape
                    .iter()
                    .position(|&d| d == 0)
                    .is_some_and(|z| a.shape == shape[..=z])
            } else {
                arrays.flat_arrays() && a.shape == [cells]
            };
            if !fits {
                return Err(invalid(
                    &key_at,
                    format!(
                        "an array of shape {:?} for axes of lengths {shape:?} (flow bins included)",
                        a.shape
                    ),
                ));
            }
            data.push((key_at, a));
        }
    } else {
        if axes.is_empty() {
            return Err(invalid(
                join(at, "index"),
                "a histogram without axes is always dense (no index)",
            ));
        }
        let index_at = join(at, "index");
        let (mut index, inline) = array(map.get_mut("index").expect("checked"), &index_at, arrays)?;
        if !inline
            && arrays.flat_arrays()
            && index.shape.len() == 1
            && index.shape[0] % axes.len() == 0
        {
            index.shape = vec![axes.len(), index.shape[0] / axes.len()];
        }
        if index.shape.len() != 2 || index.shape[0] != axes.len() {
            return Err(invalid(
                &index_at,
                format!(
                    "an index of shape {:?}, not (axes = {}, filled cells)",
                    index.shape,
                    axes.len()
                ),
            ));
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
                return Err(invalid(
                    &index_at,
                    format!("filled cell {j} repeats an earlier one"),
                ));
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
            let (a, _) = array(map.get_mut(*key).expect("checked"), &key_at, arrays)?;
            if a.shape != [filled] {
                return Err(invalid(
                    &key_at,
                    format!(
                        "an array of shape {:?} for the {filled} filled cells of the index",
                        a.shape
                    ),
                ));
            }
            let numbers = if storage_type == StorageType::Int {
                let values = a.into_i64(&key_at)?;
                let mut dense = vec![0i64; cells];
                positions
                    .iter()
                    .zip(values)
                    .for_each(|(&p, x)| dense[p] = x);
                Numbers::Int(dense)
            } else {
                // boost-histogram's empty weighted_mean cells have NaN variances (uhi.io.from_sparse fills them so).
                let empty = if storage_type == StorageType::WeightedMean && *key == "variances" {
                    f64::NAN
                } else {
                    0.0
                };
                let values = a.into_f64();
                let mut dense = vec![empty; cells];
                positions
                    .iter()
                    .zip(values)
                    .for_each(|(&p, x)| dense[p] = x);
                Numbers::Float(dense)
            };
            data.push((
                key_at,
                Array {
                    shape: shape.clone(),
                    numbers,
                },
            ));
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
        StorageType::Weighted => Storage::Weighted {
            values: next(),
            variances: next(),
        },
        StorageType::Mean => Storage::Mean {
            counts: next(),
            values: next(),
            variances: next(),
        },
        StorageType::WeightedMean => Storage::WeightedMean {
            sum_of_weights: next(),
            sum_of_weights_squared: next(),
            values: next(),
            variances: next(),
        },
    })
}

/// A data array: nested lists, a single number (a histogram without axes), or the path of a zip/RNTuple entry.
/// Returns `(array, inline)` where `inline` is true for inline JSON arrays and false for external arrays.
/// The numbers are moved out of the tree.
fn array(v: &mut Node, at: &str, arrays: &mut dyn Arrays) -> Result<(Array, bool)> {
    match v {
        Node::Int(i) => Ok((Array { shape: vec![], numbers: Numbers::Int(vec![*i]) }, true)),
        Node::Float(x) => Ok((Array { shape: vec![], numbers: Numbers::Float(vec![*x]) }, true)),
        Node::Str(path) => Ok((arrays.load(path, at)?, false)),
        Node::Array(a) => Ok((
            Array { shape: std::mem::take(&mut a.shape), numbers: std::mem::replace(&mut a.numbers, Numbers::Int(vec![])) },
            true,
        )),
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
            other => Some(format!(
                "{} in a list of numbers of shape {shape:?}",
                kind(other)
            )),
        };
    }
    match v {
        Node::List(list) if list.len() == shape[depth] => {
            list.iter().find_map(|x| misfit(x, shape, depth + 1))
        }
        Node::List(list) => rectangular(depth, format!("a list of {}", list.len())),
        Node::Array(a) => {
            let rest = &shape[depth..];
            match a.shape.iter().zip(rest).position(|(s, r)| s != r) {
                Some(k) => rectangular(depth + k, format!("a list of {}", a.shape[k])),
                None if a.shape.len() < rest.len() => {
                    rectangular(depth + a.shape.len(), "a number".into())
                }
                None if a.shape.len() > rest.len() => {
                    Some(format!("a list in a list of numbers of shape {shape:?}"))
                }
                None => None,
            }
        }
        other => rectangular(depth, kind(other).into()),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Writing

/// Where array payloads are written during JSON serialization (inline, zip `.npy` entries, or RNTuple fields).
pub(crate) trait ArraySink {
    fn storage_array(&mut self, out: &mut String, key: &str, shape: &[usize], array: ArrayRef<'_>);
    fn axis_array(
        &mut self,
        out: &mut String,
        axis_index: usize,
        key: &str,
        shape: &[usize],
        array: ArrayRef<'_>,
    );
}

struct InlineSink;

impl ArraySink for InlineSink {
    fn storage_array(
        &mut self,
        out: &mut String,
        _key: &str,
        shape: &[usize],
        array: ArrayRef<'_>,
    ) {
        push_nested(out, shape, array);
    }

    fn axis_array(
        &mut self,
        out: &mut String,
        _axis_index: usize,
        _key: &str,
        shape: &[usize],
        array: ArrayRef<'_>,
    ) {
        push_nested(out, shape, array);
    }
}

/// Cell positions kept by `uhi.io.to_sparse`: any cell whose arrays differ from the empty sentinel (`0` / `0.0`,
/// or `NaN` for `weighted_mean.variances`).
fn sparse_positions(storage: &Storage, cells: usize) -> Vec<usize> {
    match storage {
        Storage::Empty(_) => vec![],
        Storage::Int { values } => (0..cells).filter(|&c| values[c] != 0).collect(),
        Storage::Double { values } => (0..cells).filter(|&c| values[c] != 0.0).collect(),
        Storage::Weighted { values, variances } => (0..cells)
            .filter(|&c| values[c] != 0.0 || variances[c] != 0.0)
            .collect(),
        Storage::Mean {
            counts,
            values,
            variances,
        } => (0..cells)
            .filter(|&c| counts[c] != 0.0 || values[c] != 0.0 || variances[c] != 0.0)
            .collect(),
        Storage::WeightedMean {
            sum_of_weights,
            sum_of_weights_squared,
            values,
            variances,
        } => (0..cells)
            .filter(|&c| {
                sum_of_weights[c] != 0.0
                    || sum_of_weights_squared[c] != 0.0
                    || values[c] != 0.0
                    || !variances[c].is_nan()
            })
            .collect(),
    }
}

/// Writes compact JSON for `h` using `sink` for array payloads; when `sparse` is true, applies UHI 1.2.1
/// `to_sparse` semantics (keeping scalar and empty histograms unchanged).
pub(crate) fn write_histogram_sink(
    out: &mut String,
    h: &Histogram,
    sink: &mut dyn ArraySink,
    sparse: bool,
) {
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
            let _ = write!(
                out,
                ",\"underflow\":{underflow},\"overflow\":{overflow},\"circular\":{circular}"
            );
        };
        match &axis.kind {
            AxisKind::Regular {
                bins,
                lower,
                upper,
                underflow,
                overflow,
                circular,
            } => {
                // boost-histogram passes the bounds of its Integer axis to `axis.Integer`, which takes ints only.
                let bounds = axis.integer_bounds();
                out.push_str(",\"lower\":");
                match bounds {
                    Some((l, _)) => {
                        let _ = write!(out, "{l}");
                    }
                    None => push_f64(out, *lower),
                }
                out.push_str(",\"upper\":");
                match bounds {
                    Some((_, u)) => {
                        let _ = write!(out, "{u}");
                    }
                    None => push_f64(out, *upper),
                }
                let _ = write!(out, ",\"bins\":{bins}");
                flags(out, *underflow, *overflow, *circular);
            }
            AxisKind::Variable {
                edges,
                underflow,
                overflow,
                circular,
            } => {
                out.push_str(",\"edges\":");
                sink.axis_array(out, i, "edges", &[edges.len()], ArrayRef::Float(edges));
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
                let _ = write!(out, "],\"flow\":{flow}");
            }
            AxisKind::CategoryInt { categories, flow } => {
                out.push_str(",\"categories\":[");
                for (k, c) in categories.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{c}");
                }
                let _ = write!(out, "],\"flow\":{flow}");
            }
            AxisKind::Boolean => {}
        }
        push_maps(out, &axis.metadata, &axis.writer_info);
        out.push('}');
    }
    out.push_str("],\"storage\":{\"type\":");
    push_string(out, h.storage.storage_type().name());
    let shape = h.shape(true);
    if sparse && !h.axes.is_empty() && !matches!(h.storage, Storage::Empty(_)) {
        let cells = h.cells(true);
        let positions = sparse_positions(&h.storage, cells);
        let ndim = shape.len();
        let filled = positions.len();
        let mut index = vec![0i64; ndim * filled];
        for (j, &pos) in positions.iter().enumerate() {
            let mut rem = pos;
            for d in (0..ndim).rev() {
                let extent = shape[d];
                index[d * filled + j] = (rem % extent) as i64;
                rem /= extent;
            }
        }
        out.push_str(",\"index\":");
        sink.storage_array(out, "index", &[ndim, filled], ArrayRef::Int(&index));
        for (key, array) in h.storage.arrays() {
            out.push(',');
            push_string(out, key);
            out.push(':');
            match array {
                ArrayRef::Int(v) => {
                    let vals: Vec<i64> = positions.iter().map(|&p| v[p]).collect();
                    sink.storage_array(out, key, &[filled], ArrayRef::Int(&vals));
                }
                ArrayRef::Float(v) => {
                    let vals: Vec<f64> = positions.iter().map(|&p| v[p]).collect();
                    sink.storage_array(out, key, &[filled], ArrayRef::Float(&vals));
                }
            }
        }
    } else {
        for (key, array) in h.storage.arrays() {
            out.push(',');
            push_string(out, key);
            out.push(':');
            sink.storage_array(out, key, &shape, array);
        }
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
            MetadataValue::Integer(i) => {
                let _ = write!(out, "{i}");
            }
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
        ArrayRef::Int(v) => level(out, shape, 0, &|out, k| {
            let _ = write!(out, "{}", v[k]);
        }),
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
        let _ = write!(out, "{x:?}");
    }
}

/// A JSON string literal.
pub(crate) fn push_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Formats compact JSON produced by this module with 2-space indentation, keeping `NaN`/`Infinity`/`-Infinity`,
/// strings, and numbers verbatim.
fn prettify(compact: &str) -> String {
    let bytes = compact.as_bytes();
    let mut out = String::with_capacity(compact.len() + compact.len() / 2);
    let mut depth = 0usize;
    let mut i = 0usize;
    let indent = |out: &mut String, depth: usize| {
        for _ in 0..depth {
            out.push_str("  ");
        }
    };
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                out.push_str(&compact[start..i]);
            }
            b'{' => {
                if bytes.get(i + 1) == Some(&b'}') {
                    out.push_str("{}");
                    i += 2;
                } else {
                    depth += 1;
                    out.push_str("{\n");
                    indent(&mut out, depth);
                    i += 1;
                }
            }
            b'[' => {
                if bytes.get(i + 1) == Some(&b']') {
                    out.push_str("[]");
                    i += 2;
                } else {
                    depth += 1;
                    out.push_str("[\n");
                    indent(&mut out, depth);
                    i += 1;
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                out.push('\n');
                indent(&mut out, depth);
                out.push(bytes[i] as char);
                i += 1;
            }
            b',' => {
                out.push_str(",\n");
                indent(&mut out, depth);
                i += 1;
            }
            b':' => {
                out.push_str(": ");
                i += 1;
            }
            _ => {
                let start = i;
                i += 1;
                while i < bytes.len()
                    && !matches!(bytes[i], b'"' | b'{' | b'}' | b'[' | b']' | b',' | b':')
                {
                    i += 1;
                }
                out.push_str(&compact[start..i]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlatStore {
        flat: bool,
        arrays: BTreeMap<String, Array>,
    }

    impl Arrays for FlatStore {
        fn load(&mut self, path: &str, at: &str) -> Result<Array> {
            self.arrays
                .get(path)
                .cloned()
                .ok_or_else(|| invalid(at, format!("missing {path:?}")))
        }

        fn flat_arrays(&self) -> bool {
            self.flat
        }
    }

    struct CaptureSink {
        arrays: BTreeMap<String, Array>,
        flat: bool,
    }

    impl CaptureSink {
        fn record(&mut self, field: String, shape: &[usize], array: ArrayRef<'_>) {
            let stored_shape = if self.flat {
                vec![array.len()]
            } else {
                shape.to_vec()
            };
            let numbers = match array {
                ArrayRef::Int(v) => Numbers::Int(v.to_vec()),
                ArrayRef::Float(v) => Numbers::Float(v.to_vec()),
            };
            self.arrays.insert(
                field,
                Array {
                    shape: stored_shape,
                    numbers,
                },
            );
        }
    }

    impl ArraySink for CaptureSink {
        fn storage_array(
            &mut self,
            out: &mut String,
            key: &str,
            shape: &[usize],
            array: ArrayRef<'_>,
        ) {
            push_string(out, key);
            self.record(key.to_string(), shape, array);
        }

        fn axis_array(
            &mut self,
            out: &mut String,
            axis_index: usize,
            key: &str,
            shape: &[usize],
            array: ArrayRef<'_>,
        ) {
            let field = format!("axis_{axis_index}_{key}");
            push_string(out, &field);
            self.record(field, shape, array);
        }
    }

    #[test]
    fn flat_arrays_sink_and_reader_round_trip_dense_sparse_scalar_and_zero_extent() {
        let h_dense = Histogram::new(
            vec![Axis::variable([0.0, 1.0, 3.0]), Axis::boolean()],
            Storage::Weighted {
                values: vec![0.0, 1.5, 0.0, 2.5, 0.0, 0.0, 3.5, 0.0],
                variances: vec![0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.75, 0.0],
            },
        )
        .unwrap();
        let h_scalar = Histogram::new(vec![], Storage::Int { values: vec![42] }).unwrap();
        let h_zero = Histogram::new(
            vec![
                Axis::new(AxisKind::CategoryStr {
                    categories: vec![],
                    flow: false,
                }),
                Axis::regular(3, 0.0, 1.0),
            ],
            Storage::Double { values: vec![] },
        )
        .unwrap();
        let h_empty_sparse = Histogram::zeros(
            vec![Axis::regular(2, 0.0, 1.0), Axis::boolean()],
            StorageType::Int,
        )
        .unwrap();

        for (h, sparse) in [
            (&h_dense, false),
            (&h_dense, true),
            (&h_scalar, false),
            (&h_scalar, true),
            (&h_zero, false),
            (&h_zero, true),
            (&h_empty_sparse, true),
        ] {
            let mut sink = CaptureSink {
                arrays: BTreeMap::new(),
                flat: true,
            };
            let mut text = String::new();
            write_histogram_sink(&mut text, h, &mut sink, sparse);
            let mut node = parse(&text).unwrap();
            let mut store = FlatStore {
                flat: true,
                arrays: sink.arrays,
            };
            let back = histogram(&mut node, "", &mut store, &mut Budget::new()).unwrap();
            assert_eq!(&back, h, "sparse={sparse} text={text}");
        }
    }

    #[test]
    fn flat_arrays_does_not_flatten_inline_json_and_rejects_bad_lengths() {
        // Inline 1D array for 2D axes is rejected even when arrays.flat_arrays() is true.
        let mut node = parse(
            r#"{"uhi_schema":1,"axes":[{"type":"boolean"},{"type":"boolean"}],"storage":{"type":"double","values":[1,2,3,4]}}"#,
        )
        .unwrap();
        let mut store = FlatStore {
            flat: true,
            arrays: BTreeMap::new(),
        };
        let err = histogram(&mut node, "", &mut store, &mut Budget::new())
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "storage.values: an array of shape [4] for axes of lengths [2, 2] (flow bins included)"
        );

        // External non-flat store rejects flattened [4] for [2, 2].
        let mut arrays = BTreeMap::new();
        arrays.insert(
            "values".into(),
            Array {
                shape: vec![4],
                numbers: Numbers::Float(vec![1.0, 2.0, 3.0, 4.0]),
            },
        );
        let mut node = parse(
            r#"{"uhi_schema":1,"axes":[{"type":"boolean"},{"type":"boolean"}],"storage":{"type":"double","values":"values"}}"#,
        )
        .unwrap();
        let mut store = FlatStore {
            flat: false,
            arrays: arrays.clone(),
        };
        let err = histogram(&mut node, "", &mut store, &mut Budget::new())
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "storage.values: an array of shape [4] for axes of lengths [2, 2] (flow bins included)"
        );

        // External flat store accepts [4] for [2, 2], rejects wrong length [3].
        let mut node = parse(
            r#"{"uhi_schema":1,"axes":[{"type":"boolean"},{"type":"boolean"}],"storage":{"type":"double","values":"values"}}"#,
        )
        .unwrap();
        let mut store = FlatStore { flat: true, arrays };
        let h = histogram(&mut node, "", &mut store, &mut Budget::new()).unwrap();
        assert_eq!(
            h.storage,
            Storage::Double {
                values: vec![1.0, 2.0, 3.0, 4.0]
            }
        );

        // Flat sparse index whose length is not a multiple of axes.len() is rejected cleanly.
        let mut bad_idx = BTreeMap::new();
        bad_idx.insert(
            "index".into(),
            Array {
                shape: vec![3],
                numbers: Numbers::Int(vec![0, 1, 0]),
            },
        );
        bad_idx.insert(
            "values".into(),
            Array {
                shape: vec![1],
                numbers: Numbers::Int(vec![5]),
            },
        );
        let mut node = parse(
            r#"{"uhi_schema":1,"axes":[{"type":"boolean"},{"type":"boolean"}],"storage":{"type":"int","index":"index","values":"values"}}"#,
        )
        .unwrap();
        let mut store = FlatStore {
            flat: true,
            arrays: bad_idx,
        };
        let err = histogram(&mut node, "", &mut store, &mut Budget::new())
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "storage.index: an index of shape [3], not (axes = 2, filled cells)"
        );

        // Non-flat external store rejects [0] for [0, 5] (strict on external .npy shapes).
        let mut zero_arr = BTreeMap::new();
        zero_arr.insert(
            "values".into(),
            Array {
                shape: vec![0],
                numbers: Numbers::Float(vec![]),
            },
        );
        let mut node = parse(
            r#"{"uhi_schema":1,"axes":[{"type":"category_str","categories":[],"flow":false},{"type":"boolean"}],"storage":{"type":"double","values":"values"}}"#,
        )
        .unwrap();
        let mut store = FlatStore {
            flat: false,
            arrays: zero_arr,
        };
        let err = histogram(&mut node, "", &mut store, &mut Budget::new())
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "storage.values: an array of shape [0] for axes of lengths [0, 2] (flow bins included)"
        );
    }
}
