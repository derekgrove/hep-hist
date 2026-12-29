//! UHI JSON serialization: either a single histogram (`{"uhi_schema": 1, ...}`) or a map of named histograms, with
//! arrays stored inline as nested lists.
//!
//! Python's `json` module (used by `uhi` and `boost-histogram`) emits non-finite floats as `NaN`, `Infinity`, and
//! `-Infinity`, and `boost-histogram` stores `NaN` in empty cells of `weighted_mean.variances`. This module reads and
//! writes those three tokens directly for Python compatibility (strict JSON parsers reject them). `serde_json`
//! parses the text; writing uses a custom serializer because `serde_json` encodes non-finite floats as `null`, which
//! the UHI schema forbids.
//!
//! Floating-point values round-trip bit-for-bit: input numbers are parsed to the nearest `f64` (matching Python's
//! `float()` via `serde_json/float_roundtrip`), and output `f64` values use the shortest round-trip representation
//! with a decimal point or exponent (`1.0`, `5e-324`) so Python decodes them as floats. Integer literals stay `i64`
//! where the schema expects integers (`int` storages, `category_int`, `metadata`) and convert to the nearest `f64`
//! elsewhere. The bounds of a `boost-histogram` `Integer` axis are the one exception written as JSON integers; see
//! [`Axis::integer_bounds`].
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

use crate::array::{cell_count, integer, row_major, Array, Numbers};
use crate::axis::{Axis, AxisKind};
use crate::error::{invalid, join, Error, Result};
use crate::histogram::{Histogram, MAX_AXES, MAX_CELLS};
use crate::metadata::{Metadata, MetadataValue, WriterInfo};
use crate::storage::{ArrayMut, ArrayRef, Storage, StorageType};
use crate::tree::{parse, Node};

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

/// Parses the top-level JSON object and reports whether it represents a single histogram (`uhi_schema` key present).
fn parse_file(text: &str) -> Result<(Map, bool)> {
    let map = object(parse(text)?, "")?;
    let single = map.contains_key("uhi_schema");
    Ok((map, single))
}

fn single(map: Map) -> Result<Histogram> {
    let mut budget = MAX_CELLS;
    inline_histogram(Node::Map(map), "", &mut budget)
}

fn named(map: Map) -> Result<BTreeMap<String, Histogram>> {
    let mut budget = MAX_CELLS;
    let read = |(name, v): (String, Node)| {
        if name.is_empty() {
            return Err(invalid("", "a histogram name is empty"));
        }
        let h = inline_histogram(v, &format!("[{name:?}]"), &mut budget)?;
        Ok((name, h))
    };
    map.into_iter().map(read).collect()
}

/// Reads a single histogram from JSON (`uhi_schema` at top level); rejects named-histogram dictionaries (use
/// [`from_str_named`] or [`read_str`] instead).
///
/// Sparse storages can allocate up to 2 GiB regardless of input size; see crate-level "What reading allocates".
pub fn from_str(text: &str) -> Result<Histogram> {
    match parse_file(text)? {
        (map, true) => single(map),
        _ => Err(invalid("", "this file holds named histograms (no uhi_schema at the top): read it with from_str_named")),
    }
}

/// Reads a dictionary of named histograms from JSON; rejects single-histogram files (use [`from_str`] or
/// [`read_str`] instead).
///
/// Sparse storages can allocate up to 2 GiB regardless of input size; see crate-level "What reading allocates".
pub fn from_str_named(text: &str) -> Result<BTreeMap<String, Histogram>> {
    match parse_file(text)? {
        (map, false) => named(map),
        _ => Err(invalid(
            "",
            "this file holds one histogram (uhi_schema at the top): read it with from_str",
        )),
    }
}

/// Reads either form of a UHI JSON file (`histograms.schema.json`): a single histogram or a map of named histograms,
/// in one pass.
pub fn read_str(text: &str) -> Result<JsonFile> {
    match parse_file(text)? {
        (map, true) => Ok(JsonFile::Single(single(map)?)),
        (map, false) => Ok(JsonFile::Named(named(map)?)),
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

/// Serializes one histogram as compact JSON with inline arrays (validates with [`Histogram::validate`] first).
pub fn to_string(histogram: &Histogram) -> Result<String> {
    to_string_with(histogram, &WriteOptions::default())
}

/// Serializes one histogram as 2-space indented JSON with inline arrays.
pub fn to_string_pretty(histogram: &Histogram) -> Result<String> {
    to_string_with(histogram, &WriteOptions::new().with_pretty(true))
}

/// Serializes one histogram as compact JSON with sparse storage (`uhi.io.to_sparse` semantics).
pub fn to_string_sparse(histogram: &Histogram) -> Result<String> {
    to_string_with(histogram, &WriteOptions::new().with_sparse(true))
}

/// Serializes one histogram as JSON using `options`.
pub fn to_string_with(histogram: &Histogram, options: &WriteOptions) -> Result<String> {
    histogram.validate()?;
    let mut out = String::new();
    write_histogram(&mut out, histogram, options.sparse, &mut push_inline);
    Ok(if options.pretty { prettify(&out) } else { out })
}

/// Serializes named histograms as a compact JSON object in iteration order.
///
/// Names must be unique, non-empty, and not `"uhi_schema"` (which identifies a single-histogram file).
pub fn to_string_named<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<String> {
    to_string_named_with(histograms, &WriteOptions::default())
}

/// Serializes named histograms as a 2-space indented JSON object in iteration order.
pub fn to_string_named_pretty<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<String> {
    to_string_named_with(histograms, &WriteOptions::new().with_pretty(true))
}

/// Serializes named histograms as a compact JSON object with sparse storages (`uhi.io.to_sparse` semantics).
pub fn to_string_named_sparse<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<String> {
    to_string_named_with(histograms, &WriteOptions::new().with_sparse(true))
}

/// Serializes named histograms as a JSON object using `options`, in iteration order.
pub fn to_string_named_with<'a, N: AsRef<str>>(
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &WriteOptions,
) -> Result<String> {
    let mut out = String::from("{");
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        check_name(name, &mut names)?;
        h.validate().map_err(|e| e.within(&format!("[{name:?}]")))?;
        if out.len() > 1 {
            out.push(',');
        }
        push_string(&mut out, name);
        out.push(':');
        write_histogram(&mut out, h, options.sparse, &mut push_inline);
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
    Ok(writer.write_all(to_string_with(histogram, options)?.as_bytes())?)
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
    Ok(writer.write_all(to_string_named_with(histograms, options)?.as_bytes())?)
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
    Ok(std::fs::write(path, to_string_with(histogram, options)?)?)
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
    Ok(std::fs::write(
        path,
        to_string_named_with(histograms, options)?,
    )?)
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

// ---------------------------------------------------------------------------------------------------------------
// Reading

/// Loader for external array references (e.g., `.npy` zip entries or RNTuple fields) and shared sparse-expansion budget.
pub(crate) struct Source<'a> {
    /// Loads the array named by `path` (first argument); `at` (second argument) provides the error location.
    pub load: &'a mut dyn FnMut(&str, &str) -> Result<Array>,
    /// True when externally loaded arrays are flattened 1D vectors regardless of axis rank (UHI-in-RNTuple).
    pub flat: bool,
    /// Remaining dense elements allowed across all sparse storages in the file (initialized to `MAX_CELLS`).
    pub budget: &'a mut usize,
}

/// Decodes a histogram from standalone JSON where all arrays must be inline.
fn inline_histogram(v: Node, at: &str, budget: &mut usize) -> Result<Histogram> {
    let load = &mut |path: &str, at: &str| {
        Err(invalid(at, format!("the array is the path {path:?}, as in a zip file; a JSON file holds its arrays inline")))
    };
    let flat = false;
    histogram(v, at, &mut Source { load, flat, budget })
}

/// Builds a type-mismatch `Error::Invalid` at `at`.
fn unexpected(v: &Node, expected: &str, at: impl Into<String>) -> Error {
    invalid(at, format!("{expected} expected, not {}", v.kind()))
}

fn object(v: Node, at: &str) -> Result<Map> {
    match v {
        Node::Map(map) => Ok(map),
        other => Err(unexpected(&other, "an object", at)),
    }
}

/// Extracts an integer per JSON Schema draft 7 (any finite number without a fractional part, e.g. `2.0`).
fn integral(v: &Node) -> Option<i64> {
    match v {
        Node::Int(i) => Some(*i),
        Node::Float(x) => integer(*x),
        _ => None,
    }
}

fn metadata(v: Node, at: &str) -> Result<Metadata> {
    let value = |(key, v): (String, Node)| {
        let value = match v {
            Node::Str(s) => s.into(),
            Node::Bool(b) => b.into(),
            Node::Int(i) => i.into(),
            Node::Float(x) => x.into(),
            other => {
                return Err(invalid(
                    join(at, &key),
                    format!(
                        "a metadata value is a string, a number or a boolean, not {}",
                        other.kind()
                    ),
                ))
            }
        };
        Ok((key, value))
    };
    object(v, at)?.into_iter().map(value).collect()
}

fn writer_info(v: Node, at: &str) -> Result<WriterInfo> {
    let library = |(library, v): (String, Node)| {
        let metadata = metadata(v, &join(at, &library))?;
        Ok((library, metadata))
    };
    object(v, at)?.into_iter().map(library).collect()
}

/// Helper for validating and extracting keys from a JSON object at location `at`.
struct Fields<'a> {
    map: Map,
    at: &'a str,
}

impl<'a> Fields<'a> {
    fn new(v: Node, at: &'a str) -> Result<Self> {
        let map = object(v, at)?;
        Ok(Fields { map, at })
    }

    /// Formats the location path for child `key`.
    fn at(&self, key: &str) -> String {
        join(self.at, key)
    }

    /// Enforces `additionalProperties: false` and checks that every `required` key is present.
    fn check(&self, what: &str, allowed: &[&str], required: &[&str]) -> Result<()> {
        if let Some(k) = self.map.keys().find(|k| !allowed.contains(&k.as_str())) {
            let keys = allowed.join(", ");
            let reason = format!("unknown key {k:?} in {what} (its keys are {keys})");
            return Err(invalid(self.at, reason));
        }
        match required.iter().find(|k| !self.map.contains_key(**k)) {
            Some(k) => Err(invalid(self.at, format!("{what} needs the key {k:?}"))),
            None => Ok(()),
        }
    }

    /// Removes and returns `key` (or `Node::Null` if absent).
    fn take(&mut self, key: &str) -> Node {
        self.map.remove(key).unwrap_or(Node::Null)
    }

    /// Removes and validates the required string `"type"` discriminator.
    fn take_type(&mut self, what: &str) -> Result<String> {
        match self.map.remove("type") {
            Some(Node::Str(name)) => Ok(name),
            Some(other) => Err(unexpected(&other, "a string", self.at("type"))),
            None => Err(invalid(self.at, format!("{what} needs the key \"type\""))),
        }
    }

    fn take_bool(&mut self, key: &str) -> Result<bool> {
        match self.take(key) {
            Node::Bool(b) => Ok(b),
            other => Err(unexpected(&other, "a boolean", self.at(key))),
        }
    }

    fn take_f64(&mut self, key: &str) -> Result<f64> {
        match self.take(key) {
            Node::Int(i) => Ok(i as f64),
            Node::Float(x) => Ok(x),
            other => Err(unexpected(&other, "a number", self.at(key))),
        }
    }

    /// Removes list `key` and converts each element with `element`, using `expected` in mismatch errors.
    fn take_list<T>(
        &mut self,
        key: &str,
        expected: &str,
        element: impl Fn(Node) -> Result<T, Node>,
    ) -> Result<Vec<T>> {
        let at = self.at(key);
        let list = self.take(key).into_elements();
        list.map_err(|v| unexpected(&v, "a list", &at))?
            .enumerate()
            .map(|(k, v)| element(v).map_err(|v| unexpected(&v, expected, format!("{at}[{k}]"))))
            .collect()
    }

    /// Removes optional `metadata` and `writer_info` maps.
    fn take_metadata(&mut self) -> Result<(Metadata, WriterInfo)> {
        let (m, w) = (self.map.remove("metadata"), self.map.remove("writer_info"));
        let m = m.map(|v| metadata(v, &self.at("metadata"))).transpose()?;
        let w = w.map(|v| writer_info(v, &self.at("writer_info")));
        Ok((m.unwrap_or_default(), w.transpose()?.unwrap_or_default()))
    }
}

/// Decodes one histogram from a parsed JSON node; `at` prefixes error locations.
pub(crate) fn histogram(v: Node, at: &str, source: &mut Source<'_>) -> Result<Histogram> {
    let mut fields = Fields::new(v, at)?;
    fields.check(
        "a histogram",
        &["uhi_schema", "writer_info", "metadata", "axes", "storage"],
        &["uhi_schema", "axes", "storage"],
    )?;
    let schema = fields.take("uhi_schema");
    let schema_at = fields.at("uhi_schema");
    match integral(&schema) {
        Some(1) => {}
        Some(n) if n > 1 => {
            return Err(Error::Unsupported(format!(
                "{schema_at}: uhi_schema {n} (this crate reads uhi_schema 1)"
            )))
        }
        _ => return Err(invalid(schema_at, format!("uhi_schema is 1, not {schema}"))),
    }
    let (metadata, writer_info) = fields.take_metadata()?;
    let axes_at = fields.at("axes");
    let axes = fields.take("axes").into_elements();
    let axes = axes.map_err(|v| unexpected(&v, "a list of axes", &axes_at))?;
    if axes.len() > MAX_AXES {
        let reason = format!("{} axes (at most {MAX_AXES})", axes.len());
        return Err(invalid(axes_at, reason));
    }
    let axes = axes
        .enumerate()
        .map(|(i, v)| axis(v, &format!("{axes_at}[{i}]"), source))
        .collect::<Result<_>>()?;
    let mut h = Histogram {
        axes,
        storage: Storage::Empty(StorageType::Int),
        metadata,
        writer_info,
    };
    // Validate axes, cell counts, and metadata before allocating or decoding storage arrays.
    h.validate().map_err(|e| e.within(at))?;
    let storage_at = fields.at("storage");
    h.storage = storage(fields.take("storage"), &storage_at, &h.shape(true), source)?;
    Ok(h)
}

fn axis(v: Node, at: &str, source: &mut Source<'_>) -> Result<Axis> {
    let mut fields = Fields::new(v, at)?;
    let name = fields.take_type("an axis")?;
    let own: &[&str] = match name.as_str() {
        "regular" => &[
            "lower",
            "upper",
            "bins",
            "underflow",
            "overflow",
            "circular",
        ],
        "variable" => &["edges", "underflow", "overflow", "circular"],
        "category_str" | "category_int" => &["categories", "flow"],
        "boolean" => &[],
        _ => {
            return Err(invalid(
                fields.at("type"),
                format!(
                    "unknown axis type {name:?} (the types are regular, variable, category_str, \
                     category_int, boolean)"
                ),
            ))
        }
    };
    let allowed = [&["type", "metadata", "writer_info"], own].concat();
    fields.check(&format!("a {name} axis"), &allowed, own)?;
    let mut axis = Axis::new(match name.as_str() {
        "regular" => {
            let bins = fields.take("bins");
            let count = integral(&bins).and_then(|b| usize::try_from(b).ok());
            AxisKind::Regular {
                bins: count.ok_or_else(|| {
                    let reason = format!("a non-negative integer expected, not {bins}");
                    invalid(fields.at("bins"), reason)
                })?,
                lower: fields.take_f64("lower")?,
                upper: fields.take_f64("upper")?,
                underflow: fields.take_bool("underflow")?,
                overflow: fields.take_bool("overflow")?,
                circular: fields.take_bool("circular")?,
            }
        }
        "variable" => {
            let edges_at = fields.at("edges");
            let (edges, _) = array(fields.take("edges"), &edges_at, source)?;
            if edges.shape.len() != 1 {
                let shape = edges.shape;
                let reason = format!("a list of edges expected, not an array of shape {shape:?}");
                return Err(invalid(edges_at, reason));
            }
            AxisKind::Variable {
                edges: edges.numbers.into_f64(),
                underflow: fields.take_bool("underflow")?,
                overflow: fields.take_bool("overflow")?,
                circular: fields.take_bool("circular")?,
            }
        }
        "category_str" => AxisKind::CategoryStr {
            flow: fields.take_bool("flow")?,
            categories: fields.take_list("categories", "a string", |v| match v {
                Node::Str(s) => Ok(s),
                other => Err(other),
            })?,
        },
        "category_int" => AxisKind::CategoryInt {
            flow: fields.take_bool("flow")?,
            categories: fields.take_list("categories", "an integer", |v| integral(&v).ok_or(v))?,
        },
        _ => AxisKind::Boolean,
    });
    (axis.metadata, axis.writer_info) = fields.take_metadata()?;
    Ok(axis)
}

/// Decodes a histogram storage for validated axis extents `shape` (whose product is at most `MAX_CELLS`).
fn storage(v: Node, at: &str, shape: &[usize], source: &mut Source<'_>) -> Result<Storage> {
    let mut fields = Fields::new(v, at)?;
    let name = fields.take_type("a storage")?;
    let storage_type = StorageType::from_name(&name).ok_or_else(|| {
        invalid(
            fields.at("type"),
            format!(
                "unknown storage type {name:?} (the types are int, double, weighted, mean, \
                 weighted_mean)"
            ),
        )
    })?;
    let keys = storage_type.keys();
    let article = if name == "int" { "an" } else { "a" };
    let allowed = [&["type", "index"], keys].concat();
    fields.check(&format!("{article} {name} storage"), &allowed, &[])?;
    if fields.map.is_empty() {
        return Ok(Storage::Empty(storage_type));
    }
    let index = fields.map.remove("index");
    if let Some(missing) = keys.iter().find(|k| !fields.map.contains_key(**k)) {
        let (kind, index) = match index {
            Some(_) => ("sparse", "index, "),
            None => ("dense", ""),
        };
        let keys = keys.join(", ");
        return Err(invalid(
            at,
            format!(
                "a {kind} {name} storage needs {index}{keys} ({missing:?} is missing); with only \
                 \"type\" it is empty"
            ),
        ));
    }
    let cells = cell_count(shape);
    let mut filled = None;
    if let Some(index) = index {
        let index_at = fields.at("index");
        if shape.is_empty() {
            let reason = "a histogram without axes is always dense (no index)";
            return Err(invalid(index_at, reason));
        }
        // `cells <= MAX_CELLS` and `keys.len() <= 4`, so `cells * keys.len()` cannot overflow.
        let left = source.budget.checked_sub(cells * keys.len());
        *source.budget = left.ok_or_else(|| {
            invalid(
                at,
                format!(
                    "the sparse storages of this file fill in more than {MAX_CELLS} numbers \
                     ({cells} cells x {} arrays here)",
                    keys.len()
                ),
            )
        })?;
        filled = Some(filled_cells(index, &index_at, shape, source)?);
    }
    let mut storage = Storage::zeros(storage_type, 0);
    for (key, values) in storage.arrays_mut() {
        let at = fields.at(key);
        let (array, inline) = array(fields.take(key), &at, source)?;
        let (fits, expected) = match &filled {
            Some(filled) => (
                array.shape == [filled.len()],
                format!("the {} filled cells of the index", filled.len()),
            ),
            None => (
                fits_axes(&array.shape, shape, inline, source.flat),
                format!("axes of lengths {shape:?} (flow bins included)"),
            ),
        };
        if !fits {
            let reason = format!("an array of shape {:?} for {expected}", array.shape);
            return Err(invalid(at, reason));
        }
        let filled = filled.as_deref();
        match values {
            ArrayMut::Int(values) => {
                *values = fill_in(array.numbers.into_i64(&at)?, filled, cells, 0)
            }
            ArrayMut::Float(values) => {
                let empty = storage_type.empty_cell(key);
                *values = fill_in(array.numbers.into_f64(), filled, cells, empty)
            }
        }
    }
    Ok(storage)
}

/// Checks whether an array of shape `found` matches axis extents `shape`.
///
/// Inline JSON nested lists terminate at the first zero-length axis (`[0, 5]` serializes as `[]` with shape `[0]`,
/// and `[2, 0, 5]` as `[[], []]` with shape `[2, 0]`). External flat sources (RNTuple) match `[cell_count(shape)]`.
/// Scalar (0D) histograms accept either `[]` or `[1]`.
fn fits_axes(found: &[usize], shape: &[usize], inline: bool, flat: bool) -> bool {
    let first_empty = shape.iter().position(|&length| length == 0);
    found == shape
        || shape.is_empty() && found == [1]
        || inline && first_empty.is_some_and(|k| found == &shape[..=k])
        || !inline && flat && found == [cell_count(shape)]
}

/// Decodes a sparse storage `index` of shape `(axes, filled_cells)` into unique flat cell positions.
fn filled_cells(
    index: Node,
    at: &str,
    shape: &[usize],
    source: &mut Source<'_>,
) -> Result<Vec<usize>> {
    let (index, inline) = array(index, at, source)?;
    let axes = shape.len();
    let filled = match index.shape[..] {
        [n] if source.flat && !inline && n % axes == 0 => n / axes,
        [n, filled] if n == axes => filled,
        _ => {
            let found = index.shape;
            let reason = format!("an index of shape {found:?}, not (axes = {axes}, filled cells)");
            return Err(invalid(at, reason));
        }
    };
    let index = index.numbers.into_i64(at)?;
    let mut positions = Vec::with_capacity(filled);
    let mut seen = vec![false; cell_count(shape)];
    for j in 0..filled {
        let mut position = 0usize;
        for (d, &extent) in shape.iter().enumerate() {
            let i = index[d * filled + j];
            if !(0..extent as i64).contains(&i) {
                return Err(invalid(
                    at,
                    format!(
                        "filled cell {j} has index {i} on axis {d}, which has {extent} cells \
                         (flow included)"
                    ),
                ));
            }
            // Saturation can occur only when a later axis has extent 0, in which case its index check fails.
            position = position.saturating_mul(extent).saturating_add(i as usize);
        }
        if std::mem::replace(&mut seen[position], true) {
            return Err(invalid(
                at,
                format!("filled cell {j} repeats an earlier one"),
            ));
        }
        positions.push(position);
    }
    Ok(positions)
}

/// Scatters sparse `numbers` into a dense `cells`-length vector initialized to `empty`, or returns dense `numbers`
/// unchanged when `filled` is `None`.
fn fill_in<T: Copy>(numbers: Vec<T>, filled: Option<&[usize]>, cells: usize, empty: T) -> Vec<T> {
    let Some(filled) = filled else {
        return numbers;
    };
    let mut all = vec![empty; cells];
    for (&position, x) in filled.iter().zip(numbers) {
        all[position] = x;
    }
    all
}

/// Decodes a data array from inline nested lists, a scalar number (0D histogram), or an external path string,
/// returning `(array, is_inline)`.
fn array(v: Node, at: &str, source: &mut Source<'_>) -> Result<(Array, bool)> {
    let numbers = match v {
        Node::Array(array) => return Ok((*array, true)),
        Node::Str(path) => return Ok(((source.load)(&path, at)?, false)),
        Node::Int(i) => Numbers::Int(vec![i]),
        Node::Float(x) => Numbers::Float(vec![x]),
        Node::List(_) => return Err(invalid(at, not_rectangular(v))),
        other => {
            let expected =
                "an array of numbers expected (nested lists, a number, or a path in a zip file)";
            return Err(invalid(at, format!("{expected}, not {}", other.kind())));
        }
    };
    let shape = vec![];
    Ok((Array { shape, numbers }, true))
}

/// Explains why a `Node::List` is not a rectangular numeric array, naming the inferred shape and first mismatch.
fn not_rectangular(v: Node) -> String {
    let mut shape = vec![];
    let mut first = Some(&v);
    while let Some(Node::List(list)) = first {
        shape.push(list.len());
        first = list.first();
    }
    if let Some(Node::Array(a)) = first {
        shape.extend(&a.shape);
    }
    misfit(v, &shape, 0).unwrap_or_else(|| "a list that is not rectangular".into())
}

/// Finds the first element of `v` at `depth` that violates `shape`.
fn misfit(v: Node, shape: &[usize], depth: usize) -> Option<String> {
    let kind = v.kind();
    let found = match (v.into_elements(), shape.get(depth)) {
        (Ok(mut list), Some(&n)) if list.len() == n => {
            return list.find_map(|x| misfit(x, shape, depth + 1))
        }
        (Ok(list), Some(_)) => format!("a list of {}", list.len()),
        (Err(_), Some(_)) => kind.to_string(),
        (Err(Node::Int(_) | Node::Float(_)), None) => return None,
        (_, None) => return Some(format!("{kind} in a list of numbers of shape {shape:?}")),
    };
    Some(format!(
        "the nested lists are not rectangular: their first elements give the shape {shape:?}, but \
         one at depth {depth} is {found}"
    ))
}

// ---------------------------------------------------------------------------------------------------------------
// Writing

/// Callback that writes a histogram array to its target (inline JSON, `.npy` zip entry, or RNTuple column) and
/// appends either the inline values or the reference path into `out`.
///
/// Arguments: `(json_out, axis_index_or_none_for_storage, key, shape, values)`.
pub(crate) type ArraySink<'a> =
    dyn FnMut(&mut String, Option<usize>, &str, &[usize], ArrayRef<'_>) + 'a;

/// Writes compact JSON for `h`, delegating array encoding to `sink`.
///
/// When `sparse` is `true`, applies UHI 1.2.1 `to_sparse` semantics (scalar and empty histograms remain unchanged).
pub(crate) fn write_histogram(
    out: &mut String,
    h: &Histogram,
    sparse: bool,
    sink: &mut ArraySink<'_>,
) {
    out.push_str("{\"uhi_schema\":1");
    push_metadata(out, &h.metadata, &h.writer_info);
    out.push_str(",\"axes\":");
    push_items(out, "[]", h.axes.iter().enumerate(), |out, (i, axis)| {
        push_axis(out, axis, &mut |out, edges| {
            let edges = ArrayRef::Float(edges);
            sink(out, Some(i), "edges", &[edges.len()], edges)
        });
    });
    let storage = &h.storage;
    let name = storage.storage_type().name();
    let _ = write!(out, ",\"storage\":{{\"type\":\"{name}\"");
    let mut push_array = |key: &str, shape: &[usize], array: ArrayRef<'_>| {
        let _ = write!(out, ",\"{key}\":");
        sink(out, None, key, shape, array);
    };
    let shape = h.shape(true);
    if sparse && !shape.is_empty() && !storage.is_empty() {
        let positions = sparse_positions(storage, cell_count(&shape));
        let filled = [positions.len()];
        let axis_index = |(stride, extent): (usize, &usize)| {
            let index = move |p: &usize| (p / stride % extent) as i64;
            positions.iter().map(index).collect::<Vec<_>>()
        };
        let strides = row_major(&shape).into_iter();
        let index: Vec<i64> = strides.zip(&shape).flat_map(axis_index).collect();
        push_array("index", &[shape.len(), filled[0]], ArrayRef::Int(&index));
        for (key, array) in storage.arrays() {
            match array {
                ArrayRef::Int(v) => {
                    let v: Vec<i64> = positions.iter().map(|&p| v[p]).collect();
                    push_array(key, &filled, ArrayRef::Int(&v));
                }
                ArrayRef::Float(v) => {
                    let v: Vec<f64> = positions.iter().map(|&p| v[p]).collect();
                    push_array(key, &filled, ArrayRef::Float(&v));
                }
            }
        }
    } else {
        for (key, array) in storage.arrays() {
            push_array(key, &shape, array);
        }
    }
    out.push_str("}}");
}

/// Returns flat cell indices retained by `uhi.io.to_sparse` (any cell differing from its empty default: `0`/`0.0`,
/// or `NaN` for `weighted_mean.variances`).
fn sparse_positions(storage: &Storage, cells: usize) -> Vec<usize> {
    let mut filled = vec![false; cells];
    for (key, array) in storage.arrays() {
        let empty_is_nan = storage.storage_type().empty_cell(key).is_nan();
        match array {
            ArrayRef::Int(v) => filled.iter_mut().zip(v).for_each(|(f, &x)| *f |= x != 0),
            ArrayRef::Float(v) if empty_is_nan => filled
                .iter_mut()
                .zip(v)
                .for_each(|(f, x)| *f |= !x.is_nan()),
            ArrayRef::Float(v) => filled.iter_mut().zip(v).for_each(|(f, &x)| *f |= x != 0.0),
        }
    }
    (0..cells).filter(|&c| filled[c]).collect()
}

fn push_axis(out: &mut String, axis: &Axis, push_edges: &mut dyn FnMut(&mut String, &[f64])) {
    let _ = write!(out, "{{\"type\":\"{}\"", axis.type_name());
    match &axis.kind {
        AxisKind::Regular {
            bins, lower, upper, ..
        } => {
            // boost-histogram passes the bounds of its Integer axis to `axis.Integer`, which takes ints only.
            let _ = match axis.integer_bounds() {
                Some((lower, upper)) => write!(out, ",\"lower\":{lower},\"upper\":{upper}"),
                None => write!(out, ",\"lower\":{lower:?},\"upper\":{upper:?}"),
            };
            let _ = write!(out, ",\"bins\":{bins}");
        }
        AxisKind::Variable { edges, .. } => {
            out.push_str(",\"edges\":");
            push_edges(out, edges);
        }
        AxisKind::CategoryStr { categories, .. } => {
            out.push_str(",\"categories\":");
            push_items(out, "[]", categories, |out, c| push_string(out, c));
        }
        AxisKind::CategoryInt { categories, .. } => {
            out.push_str(",\"categories\":");
            push_items(out, "[]", categories, |out, &c| push_i64(out, c));
        }
        AxisKind::Boolean => {}
    }
    let (underflow, overflow) = (axis.underflow(), axis.overflow());
    let _ = match &axis.kind {
        AxisKind::Regular { circular, .. } | AxisKind::Variable { circular, .. } => write!(
            out,
            ",\"underflow\":{underflow},\"overflow\":{overflow},\"circular\":{circular}"
        ),
        AxisKind::CategoryStr { .. } | AxisKind::CategoryInt { .. } => {
            write!(out, ",\"flow\":{overflow}")
        }
        AxisKind::Boolean => Ok(()),
    };
    push_metadata(out, &axis.metadata, &axis.writer_info);
    out.push('}');
}

/// Appends `writer_info` and `metadata` fields when non-empty (matching `uhi`, which omits empty maps).
fn push_metadata(out: &mut String, metadata: &Metadata, writer_info: &WriterInfo) {
    fn push_map(out: &mut String, metadata: &Metadata) {
        push_items(out, "{}", metadata, |out, (key, value)| {
            push_string(out, key);
            out.push(':');
            match value {
                MetadataValue::String(s) => push_string(out, s),
                MetadataValue::Integer(i) => push_i64(out, *i),
                MetadataValue::Float(x) => push_f64(out, *x),
                MetadataValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            }
        });
    }
    if !writer_info.is_empty() {
        out.push_str(",\"writer_info\":");
        push_items(out, "{}", writer_info, |out, (library, metadata)| {
            push_string(out, library);
            out.push(':');
            push_map(out, metadata);
        });
    }
    if !metadata.is_empty() {
        out.push_str(",\"metadata\":");
        push_map(out, metadata);
    }
}

/// Writes `items` separated by commas and wrapped in the two single-byte delimiters in `brackets` (`"[]"` or `"{}"`).
fn push_items<T>(
    out: &mut String,
    brackets: &str,
    items: impl IntoIterator<Item = T>,
    mut push: impl FnMut(&mut String, T),
) {
    out.push_str(&brackets[..1]);
    for (k, item) in items.into_iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        push(out, item);
    }
    out.push_str(&brackets[1..]);
}

/// [`ArraySink`] implementation for standalone JSON files (writes arrays inline).
fn push_inline(
    out: &mut String,
    _axis: Option<usize>,
    _key: &str,
    shape: &[usize],
    array: ArrayRef<'_>,
) {
    match array {
        ArrayRef::Int(v) => push_nested(out, shape, v, &push_i64),
        ArrayRef::Float(v) => push_nested(out, shape, v, &push_f64),
    }
}

/// Recursively writes `numbers` as nested JSON lists matching `shape` (a scalar number when `shape` is empty).
fn push_nested<T: Copy>(
    out: &mut String,
    shape: &[usize],
    numbers: &[T],
    push: &impl Fn(&mut String, T),
) {
    match shape {
        [] => push(out, numbers[0]),
        [_] => push_items(out, "[]", numbers, |out, &x| push(out, x)),
        [n, shape @ ..] => {
            let size = cell_count(shape);
            push_items(out, "[]", 0..*n, |out, i| {
                let row = if size == 0 {
                    0..0
                } else {
                    i * size..(i + 1) * size
                };
                push_nested(out, shape, &numbers[row], push)
            })
        }
    }
}

fn push_i64(out: &mut String, i: i64) {
    let _ = write!(out, "{i}");
}

/// Formats an `f64` for Python's `json` module: shortest round-trip representation with a decimal point or exponent
/// (`1.0`, `1e-7`), or `NaN` / `Infinity` / `-Infinity`.
fn push_f64(out: &mut String, x: f64) {
    if x.is_nan() {
        out.push_str("NaN");
    } else if x.is_infinite() {
        out.push_str(if x > 0.0 { "Infinity" } else { "-Infinity" });
    } else {
        // `f64::Debug` emits the shortest round-trip float literal (always containing `.` or `e`).
        let _ = write!(out, "{x:?}");
    }
}

/// Appends `s` as an escaped JSON string literal.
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

/// Formats compact JSON produced by this module with 2-space indentation, preserving `NaN`/`Infinity`/`-Infinity`,
/// strings, and numbers verbatim.
fn prettify(compact: &str) -> String {
    let bytes = compact.as_bytes();
    let mut out = String::with_capacity(compact.len() + compact.len() / 2);
    let (mut depth, mut copied) = (0, 0);
    let (mut in_string, mut escaped) = (false, false);
    for (k, &byte) in bytes.iter().enumerate() {
        if in_string {
            in_string = byte != b'"' || escaped;
            escaped = byte == b'\\' && !escaped;
            continue;
        }
        // Start each item and closing delimiter on its own line; keep empty `{}` and `[]` compact.
        let end = match byte {
            b'{' | b'[' if !matches!(bytes.get(k + 1), Some(b'}' | b']')) => {
                depth += 1;
                k + 1
            }
            b'}' | b']' if k > 0 && !matches!(bytes[k - 1], b'{' | b'[') => {
                depth -= 1;
                k
            }
            b',' | b':' => k + 1,
            _ => {
                in_string = byte == b'"';
                continue;
            }
        };
        out.push_str(&compact[copied..end]);
        copied = end;
        if byte == b':' {
            out.push(' ');
        } else {
            out.push('\n');
            out.extend(std::iter::repeat_n("  ", depth));
        }
    }
    out.push_str(&compact[copied..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    type Arrays = BTreeMap<String, Array>;

    /// Reads JSON whose arrays may reference entries in `arrays`.
    fn read(text: &str, arrays: &Arrays, flat: bool) -> Result<Histogram> {
        let load = &mut |path: &str, at: &str| {
            let array = arrays.get(path).cloned();
            array.ok_or_else(|| invalid(at, format!("missing {path:?}")))
        };
        let mut budget = MAX_CELLS;
        histogram(
            parse(text)?,
            "",
            &mut Source {
                load,
                flat,
                budget: &mut budget,
            },
        )
    }

    /// Serializes `h` with external field references and flattened 1D arrays (as stored in an RNTuple).
    fn write_flat(h: &Histogram, sparse: bool) -> (String, Arrays) {
        let (mut text, mut arrays) = (String::new(), Arrays::new());
        write_histogram(&mut text, h, sparse, &mut |out, axis, key, _, array| {
            let field = axis.map_or(key.to_string(), |i| format!("axis_{i}_{key}"));
            push_string(out, &field);
            let numbers = match array {
                ArrayRef::Int(v) => Numbers::Int(v.to_vec()),
                ArrayRef::Float(v) => Numbers::Float(v.to_vec()),
            };
            let shape = vec![array.len()];
            arrays.insert(field, Array { shape, numbers });
        });
        (text, arrays)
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
            let (text, arrays) = write_flat(h, sparse);
            let back = read(&text, &arrays, true).unwrap();
            assert_eq!(&back, h, "sparse={sparse} text={text}");
        }
    }

    #[test]
    fn flat_arrays_does_not_flatten_inline_json_and_rejects_bad_lengths() {
        let two_booleans = |storage: &str| {
            format!(
                r#"{{"uhi_schema":1,"axes":[{{"type":"boolean"}},{{"type":"boolean"}}],"storage":{storage}}}"#
            )
        };
        let one = |name: &str, shape: Vec<usize>, numbers: Numbers| {
            Arrays::from([(name.to_string(), Array { shape, numbers })])
        };
        let error = |text: &str, arrays: &Arrays, flat| {
            let e = read(text, arrays, flat).unwrap_err();
            e.to_string()
        };

        // Inline 1D array for 2D axes is rejected even when the source's arrays are flat.
        let inline = two_booleans(r#"{"type":"double","values":[1,2,3,4]}"#);
        assert_eq!(
            error(&inline, &Arrays::new(), true),
            "storage.values: an array of shape [4] for axes of lengths [2, 2] (flow bins included)"
        );

        // External non-flat store rejects flattened [4] for [2, 2].
        let four = Numbers::Float(vec![1.0, 2.0, 3.0, 4.0]);
        let arrays = one("values", vec![4], four);
        let external = two_booleans(r#"{"type":"double","values":"values"}"#);
        assert_eq!(
            error(&external, &arrays, false),
            "storage.values: an array of shape [4] for axes of lengths [2, 2] (flow bins included)"
        );

        // External flat store accepts [4] for [2, 2], rejects wrong length [3].
        assert_eq!(
            read(&external, &arrays, true).unwrap().storage,
            Storage::Double {
                values: vec![1.0, 2.0, 3.0, 4.0]
            }
        );
        let three = one("values", vec![3], Numbers::Float(vec![1.0, 2.0, 3.0]));
        assert_eq!(
            error(&external, &three, true),
            "storage.values: an array of shape [3] for axes of lengths [2, 2] (flow bins included)"
        );

        // Flat sparse index whose length is not a multiple of axes.len() is rejected cleanly.
        let mut bad_index = one("index", vec![3], Numbers::Int(vec![0, 1, 0]));
        bad_index.extend(one("values", vec![1], Numbers::Int(vec![5])));
        let sparse = two_booleans(r#"{"type":"int","index":"index","values":"values"}"#);
        assert_eq!(
            error(&sparse, &bad_index, true),
            "storage.index: an index of shape [3], not (axes = 2, filled cells)"
        );

        // Non-flat external store rejects [0] for [0, 2] (strict on external .npy shapes).
        let zero_extent = r#"{"uhi_schema":1,"axes":[{"type":"category_str","categories":[],"flow":false},{"type":"boolean"}],"storage":{"type":"double","values":"values"}}"#;
        assert_eq!(
            error(
                zero_extent,
                &one("values", vec![0], Numbers::Float(vec![])),
                false
            ),
            "storage.values: an array of shape [0] for axes of lengths [0, 2] (flow bins included)"
        );
    }
}
