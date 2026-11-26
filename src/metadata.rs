//! `metadata` and `writer_info`: maps of strings, numbers and booleans, on a histogram and on each axis.

use std::collections::BTreeMap;

use crate::error::{invalid, join, Result};

/// One metadata value: the schema allows a string, a number or a boolean, nothing else (no null, no list).
///
/// A JSON number is an `Integer` when it is written without a fraction or exponent and fits an `i64`, and a
/// `Float` otherwise (so an integer above `i64::MAX` becomes the nearest `f64`).
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    String(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
}

impl MetadataValue {
    /// The string, if this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s),
            _ => None,
        }
    }
}

impl From<&str> for MetadataValue {
    fn from(s: &str) -> Self {
        MetadataValue::String(s.to_string())
    }
}

impl From<String> for MetadataValue {
    fn from(s: String) -> Self {
        MetadataValue::String(s)
    }
}

impl From<i64> for MetadataValue {
    fn from(v: i64) -> Self {
        MetadataValue::Integer(v)
    }
}

impl From<f64> for MetadataValue {
    fn from(v: f64) -> Self {
        MetadataValue::Float(v)
    }
}

impl From<bool> for MetadataValue {
    fn from(v: bool) -> Self {
        MetadataValue::Bool(v)
    }
}

/// A `metadata` map. hist keeps a histogram's and each axis's `name` and `label` here.
pub type Metadata = BTreeMap<String, MetadataValue>;

/// A `writer_info` map: per library (`boost-histogram`, `hist`, `hep-hist`), that library's own metadata.
pub type WriterInfo = BTreeMap<String, Metadata>;

/// The schema's `patternProperties: {".+": ...}` with `additionalProperties: false`: every key is non-empty.
pub(crate) fn check_metadata(metadata: &Metadata, at: &str) -> Result<()> {
    if metadata.contains_key("") {
        return Err(invalid(at, "a metadata key is empty"));
    }
    Ok(())
}

pub(crate) fn check_writer_info(info: &WriterInfo, at: &str) -> Result<()> {
    if info.contains_key("") {
        return Err(invalid(at, "a writer_info library name is empty"));
    }
    for (library, metadata) in info {
        check_metadata(metadata, &join(at, library))?;
    }
    Ok(())
}
