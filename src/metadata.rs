//! `metadata` and `writer_info`: maps of strings, numbers and booleans, on a histogram and on each axis.

use std::collections::BTreeMap;
use std::fmt;

use crate::error::{invalid, join, Result};

/// NaN-aware bit-exact `f64` comparison: all NaNs are equal, and non-NaNs match by `to_bits()` (so `-0.0 != 0.0`).
pub(crate) fn f64_eq_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

pub(crate) fn slice_f64_eq_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| f64_eq_bits(x, y))
}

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

    /// The integer, if this is an `Integer`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            MetadataValue::Integer(i) => Some(*i),
            _ => None,
        }
    }

    /// The number as `f64`, if this is a `Float` or an `Integer`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetadataValue::Float(x) => Some(*x),
            MetadataValue::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// The boolean, if this is a `Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetadataValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Bit-exact equality: all `NaN` floats compare equal and non-NaN floats are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (MetadataValue::String(a), MetadataValue::String(b)) => a == b,
            (MetadataValue::Integer(a), MetadataValue::Integer(b)) => a == b,
            (MetadataValue::Float(a), MetadataValue::Float(b)) => f64_eq_bits(*a, *b),
            (MetadataValue::Bool(a), MetadataValue::Bool(b)) => a == b,
            _ => false,
        }
    }
}

impl fmt::Display for MetadataValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetadataValue::String(s) => f.write_str(s),
            MetadataValue::Integer(i) => write!(f, "{i}"),
            MetadataValue::Float(x) => write!(f, "{x}"),
            MetadataValue::Bool(b) => write!(f, "{b}"),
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

impl From<i32> for MetadataValue {
    fn from(v: i32) -> Self {
        MetadataValue::Integer(i64::from(v))
    }
}

impl From<u32> for MetadataValue {
    fn from(v: u32) -> Self {
        MetadataValue::Integer(i64::from(v))
    }
}

impl From<i64> for MetadataValue {
    fn from(v: i64) -> Self {
        MetadataValue::Integer(v)
    }
}

impl From<f32> for MetadataValue {
    fn from(v: f32) -> Self {
        MetadataValue::Float(f64::from(v))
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

pub(crate) fn metadata_eq_bits(a: &Metadata, b: &Metadata) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((k1, v1), (k2, v2))| k1 == k2 && v1.eq_bits(v2))
}

pub(crate) fn writer_info_eq_bits(a: &WriterInfo, b: &WriterInfo) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((k1, m1), (k2, m2))| k1 == k2 && metadata_eq_bits(m1, m2))
}
