//! `metadata` and `writer_info` maps attached to histograms and axes.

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

/// A single metadata value. The UHI schema allows strings, numbers, and booleans (no null or lists).
///
/// JSON numbers without a fraction or exponent that fit in `i64` are stored as `Integer`; all other numbers
/// (including integers above `i64::MAX`) become `Float`.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    String(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
}

impl MetadataValue {
    /// Returns the string slice if this value is `MetadataValue::String`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns the integer if this value is `MetadataValue::Integer`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            MetadataValue::Integer(i) => Some(*i),
            _ => None,
        }
    }

    /// Returns the numeric value as `f64` if this value is `Float` or `Integer`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetadataValue::Float(x) => Some(*x),
            MetadataValue::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// Returns the boolean if this value is `MetadataValue::Bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetadataValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Bit-exact equality: all `NaN` floats compare equal and non-NaN floats are compared by `to_bits()`.
    pub fn eq_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (MetadataValue::Float(a), MetadataValue::Float(b)) => f64_eq_bits(*a, *b),
            _ => self == other,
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

macro_rules! metadata_value_from {
    ($($from:ty => $variant:ident),+ $(,)?) => {$(
        impl From<$from> for MetadataValue {
            fn from(value: $from) -> Self {
                MetadataValue::$variant(value.into())
            }
        }
    )+};
}

metadata_value_from! {
    &str => String,
    String => String,
    i32 => Integer,
    u32 => Integer,
    i64 => Integer,
    f32 => Float,
    f64 => Float,
    bool => Bool,
}

/// Metadata map (`hist` stores histogram and axis `name` and `label` entries here).
pub type Metadata = BTreeMap<String, MetadataValue>;

/// Per-library metadata map (keyed by library name such as `boost-histogram`, `hist`, or `hep-hist`).
pub type WriterInfo = BTreeMap<String, Metadata>;

/// Returns `metadata[key]` if it is a string.
pub(crate) fn text<'a>(metadata: &'a Metadata, key: &str) -> Option<&'a str> {
    metadata.get(key).and_then(MetadataValue::as_str)
}

/// Sets `info[library][key] = value`.
pub(crate) fn set_info(
    info: &mut WriterInfo,
    library: &str,
    key: &str,
    value: impl Into<MetadataValue>,
) {
    let library = info.entry(library.to_string()).or_default();
    library.insert(key.to_string(), value.into());
}

/// Validates that no key in `metadata` or `writer_info` is empty (per the schema's `patternProperties: {".+": ...}`).
pub(crate) fn check_keys(metadata: &Metadata, info: &WriterInfo) -> Result<()> {
    let nameless = "a metadata key is empty";
    if metadata.contains_key("") {
        return Err(invalid("metadata", nameless));
    }
    if info.contains_key("") {
        return Err(invalid(
            "writer_info",
            "a writer_info library name is empty",
        ));
    }
    match info.iter().find(|(_, m)| m.contains_key("")) {
        Some((library, _)) => Err(invalid(join("writer_info", library), nameless)),
        None => Ok(()),
    }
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
